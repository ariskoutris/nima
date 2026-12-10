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
from nima.attempt import ATTEMPT_LIMIT, MAX_ATTEMPTS, play_hand_off
from nima.chat import read_settings
from nima.knowledge import Knowledge, Learned, read_learned
from nima.model import ChatModel
from nima.orchestrator import (
    ChatOrchestrator,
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


def play_tasks(game: GbaEmulator, texts: tuple[str, ...], model: Model, reviewer: Reviewer,
               orchestrator: Orchestrator, checkpoint: Checkpoint, output: Path,
               knowledge: str = "", limit: int = ATTEMPT_LIMIT, start: str = "",
               learned: tuple[Learned, ...] = (),
               max_run_attempts: int = MAX_RUN_ATTEMPTS) -> RunResult:
    """Play the task list in one session from ``checkpoint``. Before each attempt the
    orchestrator updates the list and chooses the next task; choosing the task just played
    resumes it, and returning to one played earlier starts it with its last progress. The
    run ends when the orchestrator chooses none, after ``max_run_attempts`` attempts, or at
    the first model, review or orchestrator error. The actor starts with ``learned``, and
    what it learns carries to later tasks. ``tasks.json`` and ``report.md`` in ``output``
    are rewritten as the list changes; ``start`` names the checkpoint in the run's
    configuration.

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
    actor = Actor(log.model, known)
    session = GameplaySession(game, output)
    session.load(checkpoint)
    tasks = TaskList(texts)
    numbers = itertools.count(1)
    current = last = None
    played = 0
    # The entries each task's own reviews learned, and those learned in the attempts a reopen
    # cites, which the actor reads on that task whatever the orchestrator chooses.
    own: dict[int, set[int]] = {}
    learned_in: dict[int, set[int]] = {}  # by attempt number

    def end(ended: RunEnding, error: str | None = None) -> RunResult:
        result = RunResult(ended, error, tasks.tasks, played)
        report(result, output)
        return result

    while played < max_run_attempts:
        input = OrchestratorInput(tasks.tasks, known.text(), known.shown(), last,
                                  tasks.explorations_left)
        choice = orchestrate(orchestrator, tasks, input, lambda asked, result: (
            log.record_orchestration(asked, result, orchestrator.last_response)))
        if isinstance(choice, OrchestratorError):
            return end("error", choice.message)
        chosen = tasks.apply(choice, input.entries)
        if isinstance(choice.update, Reopen):
            own.setdefault(choice.update.task, set()).update(*(
                learned_in.get(cite.number, set()) if cite.kind == "attempt" else {cite.number}
                for cite in choice.update.cites))
        report(RunResult(None, None, tasks.tasks, played), output)
        if chosen is None:
            return end("none_chosen")
        task = tasks.task(chosen)
        if task.id != current:
            actor.start_task(task.text, task.progress())
            current = task.id
        actor.set_guidance(choice.guidance)
        actor.retrieve(None if choice.entries is None
                       else tuple(sorted({*choice.entries, *own.get(task.id, ())})))
        before = set(known.shown())
        hand_off = play_hand_off(actor, session, log, reviewer, task.text, next(numbers), limit)
        learned_in[hand_off.attempt.number] = set(known.shown()) - before
        own.setdefault(task.id, set()).update(learned_in[hand_off.attempt.number])
        played, last = played + 1, hand_off.attempt.number
        tasks.record(task.id, hand_off, MAX_ATTEMPTS, max(known.shown(), default=0))
        if hand_off.attempt.ended == "model_error":
            return end("error", f"model error: {hand_off.attempt.error}")
        if isinstance(hand_off.review, ReviewError):
            return end("error", f"review error: {hand_off.review.message}")
        report(RunResult(None, None, tasks.tasks, played), output)
    if not any(task.state == "open" for task in tasks.tasks):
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
