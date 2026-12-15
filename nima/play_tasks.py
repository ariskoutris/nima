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
from nima import CORE, GAME_INSTRUCTIONS, ROM, STATE
from nima.actor import Actor
from nima.attempt import ATTEMPT_LIMIT, BetweenTurns, HandOff, play_hand_off
from nima.chat import read_settings
from nima.knowledge import KNOWLEDGE_FILE, KnowledgeBase
from nima.memory import Progress
from nima.model import ChatModel
from nima.orchestrator import (
    ChatOrchestrator,
    Choice,
    Orchestrator,
    OrchestratorError,
    OrchestratorInput,
    Played,
    Task,
    TaskList,
    orchestrate,
)
from nima.ram_state import check_rom
from nima.reconcile import ChatReconciler, Reconciler
from nima.review import ChatReviewer, Review, Reviewer, ReviewError
from nima.run_log import RunLog
from nima.session import Checkpoint, GameplaySession, read_checkpoint

if TYPE_CHECKING:
    from collections.abc import Iterator

    from nima.model import Model

# Three attempts, a benchmark case's cap, for each of four given tasks. Added tasks share the
# budget, so a run that adds tasks can end before every given task has had three.
MAX_RUN_ATTEMPTS = 12

RunEnding = Literal["none_chosen", "attempt_cap", "error"]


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
    """A task list played in one session: before each attempt the orchestrator reads the
    list, ``game_instructions``, the knowledge base and the current screen and chooses the next
    task, which the actor then plays. Choosing the task just played resumes it, and returning
    to one played earlier starts it with its last progress. Attempts are numbered from
    ``attempts``, which may outlive the list."""

    def __init__(self, tasks: TaskList, actor: Actor, game_instructions: str,
                 knowledge: KnowledgeBase, log: RunLog, session: GameplaySession,
                 orchestrator: Orchestrator, reviewer: Reviewer, attempts: Iterator[int],
                 limit: int = ATTEMPT_LIMIT) -> None:
        self.tasks = tasks
        self._actor, self._knowledge, self._log, self._session = actor, knowledge, log, session
        self._game_instructions = game_instructions
        self._orchestrator, self._reviewer = orchestrator, reviewer
        self._attempts, self._limit = attempts, limit
        self._playing: int | None = None  # the task the actor has
        self.choice: Choice | None = None  # the orchestrator's latest accepted choice

    def choose(self) -> int | None | OrchestratorError:
        """Ask the orchestrator for its choice and apply it; return the task to play, set up
        for the actor, or None when it chose none."""
        input = OrchestratorInput(self.tasks.tasks, self._game_instructions,
                                  self._knowledge.read(), self._session.last_observation)
        choice = orchestrate(self._orchestrator, input, lambda asked, result: (
            self._log.record_orchestration(asked, result, self._orchestrator.last_response)))
        if isinstance(choice, OrchestratorError):
            return choice
        chosen = self.tasks.apply(choice)
        self.choice = choice
        if chosen is None:
            return None
        task = self.tasks.task(chosen)
        if task.id != self._playing:
            progress = task.progress()
            self._actor.start_task(task.text, None if progress is None
                                   else Progress(task.text, progress))
            self._playing = task.id
        self._actor.set_guidance(choice.guidance)
        return chosen

    def edit(self, id: int, text: str) -> None:
        """Make task ``id`` the new command ``text``, which the actor starts afresh when it is
        next chosen, even with the same text.

        Raises:
            ValueError: for empty text or an unknown task id.
        """
        self.tasks.edit(id, text)
        if id == self._playing:
            self._playing = None

    def play(self, id: int,
             between_turns: BetweenTurns = lambda _turn, _ended: None) -> HandOff:
        """Play one attempt of task ``id``, as ``choose`` returned it, review it and record it
        in the list with the progress its review wrote."""
        task = self.tasks.task(id)
        hand_off = play_hand_off(self._actor, self._session, self._log, self._reviewer,
                                 self._knowledge, task.text, next(self._attempts), self._limit,
                                 between_turns)
        reviewed = hand_off.review
        self.tasks.record(id, Played(hand_off.attempt, reviewed.progress
                                     if isinstance(reviewed, Review) else None))
        return hand_off


def play_tasks(game: GbaEmulator, texts: tuple[str, ...], model: Model, reviewer: Reviewer,
               reconciler: Reconciler, orchestrator: Orchestrator, checkpoint: Checkpoint,
               output: Path, game_instructions: str = "", limit: int = ATTEMPT_LIMIT,
               start: str = "", max_run_attempts: int = MAX_RUN_ATTEMPTS) -> RunResult:
    """Play the task list in one session from ``checkpoint`` (see ``TaskRun``). The run ends
    when the orchestrator chooses none, after ``max_run_attempts`` attempts, or at the first
    model, review or orchestrator error. The knowledge base starts empty, in
    ``knowledge.md`` in ``output``, and what it learns carries to later tasks.
    ``tasks.json`` and ``report.md`` in ``output`` are rewritten as the list changes;
    ``start`` names the checkpoint in the run's configuration.

    Raises:
        ValueError: when the action limit or the run's attempt cap is less than one.
    """
    if limit < 1 or max_run_attempts < 1:
        raise ValueError("limit and max_run_attempts must be positive")
    log = RunLog(output, model, {"kind": "task_list", "tasks": list(texts), "start": start,
                                 "start_sha256": hashlib.sha256(checkpoint.state).hexdigest(),
                                 "attempt_limit": limit, "max_run_attempts": max_run_attempts},
                 game_instructions)
    known = KnowledgeBase(output / KNOWLEDGE_FILE, reconciler, game_instructions)
    session = GameplaySession(game, output)
    session.load(checkpoint)
    run = TaskRun(TaskList(texts), Actor(log.model, game_instructions), game_instructions, known,
                  log, session, orchestrator, reviewer, itertools.count(1), limit)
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
    return end("attempt_cap")


def report(result: RunResult, output: Path) -> None:
    """Write the tasks and their hand-offs to tasks.json, and a table to report.md."""
    (output / "tasks.json").write_text(json.dumps(
        {"ended": result.ended, "error": result.error, "attempts": result.attempts,
         "tasks": [dataclasses.asdict(task) for task in result.tasks]}, indent=2) + "\n")
    lines = ["# Task list", "", f"Ended: {result.ended or 'not yet'}"
             + (f" ({_cell(result.error)})" if result.error else ""), "",
             "| Task | Attempts | Actions | Latest progress |", "|---|---:|---:|---|"]
    for task in result.tasks:
        actions = sum(played.attempt.actions for played in task.played)
        lines.append(f"| {_cell(task.text)} | {len(task.played)} | {actions} | "
                     f"{_cell(task.progress() or '')} |")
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
    parser.add_argument("--game-instructions", type=Path, default=GAME_INSTRUCTIONS,
                        help="how the game works and what the agent may do "
                             "(default: [game] instructions)")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parser.add_argument("--output", type=Path, default=Path("runs/tasks") / timestamp,
                        help="run directory (default: timestamped directory in runs/tasks)")
    args = parser.parse_args()
    texts = read_tasks(args.tasks)
    check_rom(args.rom)
    checkpoint = read_checkpoint(args.state)
    settings = read_settings()
    model = ChatModel(settings)  # fails on a missing key before any output exists
    reviewer, reconciler = ChatReviewer(settings), ChatReconciler(settings)
    orchestrator = ChatOrchestrator(settings)
    game_instructions = args.game_instructions.read_text()
    args.output.mkdir(parents=True, exist_ok=False)
    with GbaEmulator(args.rom, args.core) as game:
        result = play_tasks(game, texts, model, reviewer, reconciler, orchestrator, checkpoint,
                            args.output, game_instructions, start=str(args.state))
    print(f"{result.ended} after {result.attempts} attempts"
          + (f": {result.error}" if result.error else ""))
    for task in result.tasks:
        print(f"{task.text} ({len(task.played)} attempts)")


if __name__ == "__main__":
    main()
