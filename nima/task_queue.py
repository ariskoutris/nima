"""Read and play a task queue, and report its results."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from emulator import GbaEmulator
from nima import CORE, KNOWLEDGE, ROM, STATE
from nima.actor import Actor
from nima.attempt import ATTEMPT_LIMIT, MAX_ATTEMPTS, Attempt, HandOff, TaskResult, play_task
from nima.chat import read_settings
from nima.knowledge import Knowledge, Learned, read_learned
from nima.model import ChatModel
from nima.ram_state import check_rom
from nima.review import ChatReviewer, Review, Reviewer, ReviewError
from nima.run_log import RunLog
from nima.session import Checkpoint, GameplaySession, read_checkpoint

if TYPE_CHECKING:
    from nima.model import Model


def read_tasks(path: Path) -> tuple[str, ...]:
    """Read one task per line, skipping blank lines.

    Raises:
        ValueError: when the file holds no tasks.
    """
    tasks = tuple(line.strip() for line in path.read_text().splitlines() if line.strip())
    if not tasks:
        raise ValueError(f"{path} holds no tasks")
    return tasks


def play_queue(game: GbaEmulator, tasks: Sequence[str], model: Model, reviewer: Reviewer,
               checkpoint: Checkpoint, output: Path, knowledge: str = "",
               limit: int = ATTEMPT_LIMIT, start: str = "",
               learned: tuple[Learned, ...] = ()) -> list[TaskResult]:
    """Play the tasks in order in one session from ``checkpoint``, each from wherever the game
    is after the one before, until they are all played or one ends in an error. The actor
    starts with ``learned``, and what it learns carries to later tasks. The report in
    ``output`` is rewritten after each task; ``start`` names the checkpoint in the run's
    configuration."""
    known = Knowledge(knowledge, learned)
    log = RunLog(output, model, {"kind": "task_queue", "tasks": list(tasks), "start": start,
                                 "start_sha256": hashlib.sha256(checkpoint.state).hexdigest(),
                                 "attempt_limit": limit, "max_attempts": MAX_ATTEMPTS},
                 known)
    actor = Actor(log.model, known)
    session = GameplaySession(game, output)
    session.load(checkpoint)
    numbers = itertools.count(1)
    results: list[TaskResult] = []
    for task in tasks:
        results.append(play_task(actor, session, log, reviewer, task, numbers, limit))
        report(results, output)
        if results[-1].status == "error":
            break
    return results


def report(results: Sequence[TaskResult], output: Path) -> None:
    """Write each task's status and hand-offs to results.json and report.md."""
    (output / "results.json").write_text(
        json.dumps([asdict(result) for result in results], indent=2) + "\n")
    lines = ["# Task queue", "", "| Task | Status | Attempts | Actions | Last review |",
             "|---|---|---:|---:|---|"]
    for result in results:
        actions = sum(hand_off.attempt.actions for hand_off in result.hand_offs)
        lines.append(f"| {_cell(result.task)} | {result.status} | {len(result.hand_offs)} | "
                     f"{actions} | {_cell(_last_review(result))} |")
    lines.append("")
    (output / "report.md").write_text("\n".join(lines))


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def _last_review(result: TaskResult) -> str:
    match result.hand_offs[-1]:
        case HandOff(attempt=Attempt(ended="model_error", error=error)):
            return f"model error: {error}"
        case HandOff(review=Review(summary=summary, verdict=verdict)):
            return f"{verdict}: {summary}"
        case HandOff(review=ReviewError(message=message)):
            return f"review error: {message}"
    raise ValueError(f"a hand-off without a review must follow a model error: {result}")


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
                        help="knowledge.jsonl of an earlier run: the entries and retractions "
                             "the agent starts with")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parser.add_argument("--output", type=Path, default=Path("runs/queue") / timestamp,
                        help="run directory (default: timestamped directory in runs/queue)")
    args = parser.parse_args()
    tasks = read_tasks(args.tasks)
    check_rom(args.rom)
    checkpoint = read_checkpoint(args.state)
    settings = read_settings()
    model = ChatModel(settings)  # fails on a missing key before any output exists
    reviewer = ChatReviewer(settings)
    knowledge = args.knowledge.read_text()
    learned = read_learned(args.learned.read_text()) if args.learned else ()
    args.output.mkdir(parents=True, exist_ok=False)
    with GbaEmulator(args.rom, args.core) as game:
        results = play_queue(game, tasks, model, reviewer, checkpoint, args.output, knowledge,
                             start=str(args.state), learned=learned)
    for result in results:
        print(f"{result.status}: {result.task} ({len(result.hand_offs)} attempts)")


if __name__ == "__main__":
    main()
