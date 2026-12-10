"""Play a task list in one session, with the orchestrator choosing each task, and report it."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from emulator import GbaEmulator
from nima import CORE, KNOWLEDGE, ROM, STATE
from nima.actor import Actor
from nima.attempt import ATTEMPT_LIMIT, MAX_ATTEMPTS, BetweenTurns, HandOff, play_hand_off
from nima.chat import read_settings
from nima.knowledge import Knowledge, Learned, read_learned
from nima.model import ChatModel
from nima.orchestrator import (
    ChatOrchestrator,
    Choice,
    Orchestrator,
    OrchestratorError,
    OrchestratorInput,
    Reopen,
    Task,
    TaskList,
    orchestrate,
)
from nima.ram_state import check_rom
from nima.review import ChatReviewer, Reviewer, ReviewError
from nima.run_log import RunLog
from nima.session import Checkpoint, GameplaySession, read_checkpoint

if TYPE_CHECKING:
    from collections.abc import Iterator

    from nima.model import Model

# Enough for four given tasks of three attempts each. Added tasks and explorations share it, so
# a run that adds or explores can end before every given task has had all its attempts.
MAX_RUN_ATTEMPTS = 12

RunEnding = Literal["none_chosen", "none_open", "attempt_cap", "error"]


@dataclass(frozen=True)
class RunResult:
    """How a run ended (None while it goes on), its tasks and the attempts it played."""

    ended: RunEnding | None
    error: str | None
    tasks: tuple[Task, ...]
    attempts: int


def read_tasks(path: Path) -> tuple[str, ...]:
    """Read one task per line, skipping blank lines.

    Raises:
        ValueError: when the file holds no tasks.
    """
    tasks = tuple(line.strip() for line in path.read_text().splitlines() if line.strip())
    if not tasks:
        raise ValueError(f"{path} holds no tasks")
    return tasks


class TaskRun:
    """A task list played in one session: before each attempt the orchestrator updates the
    list and chooses the next task, which the actor then plays. Choosing the task just
    played resumes it, and returning to one played earlier starts it with its last
    progress. Attempts are numbered from ``attempts``, which may outlive the list."""

    def __init__(self, tasks: TaskList, actor: Actor, known: Knowledge, log: RunLog,
                 session: GameplaySession, orchestrator: Orchestrator, reviewer: Reviewer,
                 attempts: Iterator[int], limit: int = ATTEMPT_LIMIT) -> None:
        self.tasks = tasks
        self._actor, self._known, self._log, self._session = actor, known, log, session
        self._orchestrator, self._reviewer = orchestrator, reviewer
        self._attempts, self._limit = attempts, limit
        self._playing: tuple[int, str] | None = None  # the task the actor has, with its text
        self._last: int | None = None  # the attempt that just ended
        # The entries each task's own reviews learned, and those learned in the attempts a
        # reopen cites, which the actor reads on that task whatever the orchestrator chooses.
        self._own: dict[int, set[int]] = {}
        self._learned_in: dict[int, set[int]] = {}  # by attempt number
        self.choice: Choice | None = None  # the orchestrator's latest accepted choice

    def choose(self) -> int | None | OrchestratorError:
        """Ask the orchestrator for its update and next task and apply them; return the task
        to play, set up for the actor, or None when it chose none."""
        input = OrchestratorInput(self.tasks.tasks, self._known.text(), self._known.shown(),
                                  self._last, self.tasks.explorations_left)
        choice = orchestrate(self._orchestrator, self.tasks, input, lambda asked, result: (
            self._log.record_orchestration(asked, result, self._orchestrator.last_response)))
        if isinstance(choice, OrchestratorError):
            return choice
        chosen = self.tasks.apply(choice, input.entries)
        self.choice = choice
        if isinstance(choice.update, Reopen):
            self._own.setdefault(choice.update.task, set()).update(*(
                self._learned_in.get(cite.number, set()) if cite.kind == "attempt"
                else {cite.number} for cite in choice.update.cites))
        if chosen is None:
            return None
        task = self.tasks.task(chosen)
        if (task.id, task.text) != self._playing:
            self._actor.start_task(task.text, task.progress())
            self._playing = (task.id, task.text)
        self._actor.set_guidance(choice.guidance)
        self._actor.retrieve(None if choice.entries is None
                             else tuple(sorted({*choice.entries, *self._own.get(task.id, ())})))
        return chosen

    def play(self, id: int,
             between_turns: BetweenTurns = lambda _turn, _ended: None) -> HandOff:
        """Play one attempt of task ``id``, as ``choose`` returned it, review it and record it
        in the list."""
        task = self.tasks.task(id)
        before = set(self._known.shown())
        hand_off = play_hand_off(self._actor, self._session, self._log, self._reviewer,
                                 task.text, next(self._attempts), self._limit, between_turns)
        number = hand_off.attempt.number
        self._learned_in[number] = set(self._known.shown()) - before
        self._own.setdefault(id, set()).update(self._learned_in[number])
        self._last = number
        self.tasks.record(id, hand_off, MAX_ATTEMPTS, max(self._known.shown(), default=0))
        return hand_off


def play_tasks(game: GbaEmulator, texts: tuple[str, ...], model: Model, reviewer: Reviewer,
               orchestrator: Orchestrator, checkpoint: Checkpoint, output: Path,
               knowledge: str = "", limit: int = ATTEMPT_LIMIT, start: str = "",
               learned: tuple[Learned, ...] = (),
               max_run_attempts: int = MAX_RUN_ATTEMPTS) -> RunResult:
    """Play the task list in one session from ``checkpoint`` (see ``TaskRun``). The run ends
    when the orchestrator chooses none, after ``max_run_attempts`` attempts, or at the first
    model, review or orchestrator error. The actor starts with ``learned``, and what it
    learns carries to later tasks. ``tasks.json`` and ``report.md`` in ``output`` are
    rewritten as the list changes; ``start`` names the checkpoint in the run's configuration.

    Raises:
        ValueError: when the action limit or the run's attempt cap is less than one.
    """
    if limit < 1 or max_run_attempts < 1:
        raise ValueError("limit and max_run_attempts must be positive")
    known = Knowledge(knowledge, learned)
    log = RunLog(output, model, {"kind": "task_list", "tasks": list(texts), "start": start,
                                 "start_sha256": hashlib.sha256(checkpoint.state).hexdigest(),
                                 "attempt_limit": limit, "max_attempts": MAX_ATTEMPTS,
                                 "max_run_attempts": max_run_attempts},
                 known)
    session = GameplaySession(game, output)
    session.load(checkpoint)
    run = TaskRun(TaskList(texts), Actor(log.model, known), known, log, session, orchestrator,
                  reviewer, itertools.count(1), limit)
    played = 0

    def end(ended: RunEnding, error: str | None = None) -> RunResult:
        result = RunResult(ended, error, run.tasks.tasks, played)
        report(result, output)
        return result

    while played < max_run_attempts:
        chosen = run.choose()
        if isinstance(chosen, OrchestratorError):
            return end("error", chosen.message)
        report(RunResult(None, None, run.tasks.tasks, played), output)
        if chosen is None:
            return end("none_chosen")
        hand_off = run.play(chosen)
        played += 1
        if hand_off.attempt.ended == "model_error":
            return end("error", f"model error: {hand_off.attempt.error}")
        if isinstance(hand_off.review, ReviewError):
            return end("error", f"review error: {hand_off.review.message}")
        report(RunResult(None, None, run.tasks.tasks, played), output)
    if not any(task.state == "open" for task in run.tasks.tasks):
        return end("none_open")
    return end("attempt_cap")


def report(result: RunResult, output: Path) -> None:
    """Write the tasks and their hand-offs to tasks.json, and a table to report.md."""
    (output / "tasks.json").write_text(json.dumps(
        {"ended": result.ended, "error": result.error, "attempts": result.attempts,
         "tasks": [dataclasses.asdict(task) for task in result.tasks]}, indent=2) + "\n")
    lines = ["# Task list", "", f"Ended: {result.ended or 'not yet'}"
             + (f" ({_cell(result.error)})" if result.error else ""), "",
             "| Task | State | Attempts | Actions | Last review |", "|---|---|---:|---:|---|"]
    for task in result.tasks:
        actions = sum(hand_off.attempt.actions for hand_off in task.hand_offs)
        progress = task.progress()
        last = f"{progress.verdict}: {progress.summary}" if progress else ""
        state = f"{task.state}: {task.reason}" if task.reason else task.state
        lines.append(f"| {_cell(task.text)} | {_cell(state)} | {len(task.hand_offs)} | "
                     f"{actions} | {_cell(last)} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="text file, one task per line")
    parser.add_argument("--state", type=Path, default=STATE,
                        help="save state to start from (default: [game] state)")
    parser.add_argument("--rom", type=Path, default=ROM)
    parser.add_argument("--core", type=Path, default=CORE)
    parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE,
                        help="text the agent starts out knowing")
    parser.add_argument("--learned", type=Path,
                        help="knowledge.jsonl of an earlier run: the entries, retractions and "
                             "confirmations "
                             "the agent starts with")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parser.add_argument("--output", type=Path, default=Path("runs/tasks") / timestamp,
                        help="run directory (default: timestamped directory in runs/tasks)")
    args = parser.parse_args()
    texts = read_tasks(args.tasks)
    check_rom(args.rom)
    checkpoint = read_checkpoint(args.state)
    settings = read_settings()
    model = ChatModel(settings)  # fails on a missing key before any output exists
    reviewer, orchestrator = ChatReviewer(settings), ChatOrchestrator(settings)
    knowledge = args.knowledge.read_text()
    learned = read_learned(args.learned.read_text()) if args.learned else ()
    args.output.mkdir(parents=True, exist_ok=False)
    with GbaEmulator(args.rom, args.core) as game:
        result = play_tasks(game, texts, model, reviewer, orchestrator, checkpoint,
                            args.output, knowledge, start=str(args.state), learned=learned)
    print(f"{result.ended} after {result.attempts} attempts"
          + (f": {result.error}" if result.error else ""))
    for task in result.tasks:
        print(f"{task.state}: {task.text} ({len(task.hand_offs)} attempts)")


if __name__ == "__main__":
    main()
