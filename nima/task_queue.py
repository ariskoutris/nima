"""Play a queue of tasks in attempts, reviewing each attempt and handing off to the next step."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from emulator import GbaEmulator
from nima import CORE, KNOWLEDGE, ROM, STATE
from nima.agent import Agent
from nima.attempt import Attempt, play_attempt
from nima.model import ChatModel, read_settings
from nima.ram_state import check_rom
from nima.review import ChatReviewer, Review, Reviewer, ReviewError, review
from nima.run_log import RunLog
from nima.session import Checkpoint, GameplaySession, read_checkpoint

if TYPE_CHECKING:
    from nima.model import Model

# Every task in the logged benchmark rounds finished within 25 turns, except talking to all
# five in Pokémon Square (44 to 55).
ATTEMPT_LIMIT = 30
MAX_ATTEMPTS = 3

Step = Literal["done", "resume", "stopped", "capped"]
TaskStatus = Literal["done", "stopped", "capped", "error"]


@dataclass(frozen=True)
class HandOff:
    """One attempt and the review of the task's turns after it; None after a model error on
    the attempt's first turn."""

    attempt: Attempt
    review: Review | ReviewError | None


@dataclass(frozen=True)
class TaskResult:
    task: str
    status: TaskStatus
    hand_offs: tuple[HandOff, ...]


def next_step(attempt: Attempt, review: Review, attempts: int) -> Step:
    """What follows an attempt, given the review of the task's turns and the attempts so far.

    Only a complete verdict makes a task done. A Stop of any kind ends it; an attempt that
    reached its limit resumes it, up to MAX_ATTEMPTS.
    """
    match attempt.ended:
        case "model_error":
            raise ValueError("an attempt that ended in a model error has no next step")
        case _ if review.verdict == "complete":
            return "done"
        case "stop":
            return "stopped"
        case "limit":
            return "capped" if attempts >= MAX_ATTEMPTS else "resume"


def play_task(agent: Agent, session: GameplaySession, log: RunLog, reviewer: Reviewer,
              task: str, numbers: Iterator[int], limit: int = ATTEMPT_LIMIT,
              between_turns: Callable[[], object] = lambda: None) -> TaskResult:
    """Play ``task`` from wherever the game is, starting it afresh in the agent, until a
    hand-off ends it. Attempts take their numbers from ``numbers``; each saves the game as it
    ended. Each review gets the task's progress and the attempt's turns, and its answer becomes
    the progress."""
    agent.start_task(task)
    hand_offs: list[HandOff] = []
    while True:
        attempt = play_attempt(agent, session, log, number=next(numbers), task=task,
                               limit=limit, between_turns=between_turns)
        session.save_state(f"attempt-{attempt.number:04d}.state")
        reviewed = None  # a model error on the attempt's first turn leaves nothing new
        if attempt.turns:
            reviewed = review(reviewer, task, agent.turns, session.last_observation,
                              progress=agent.progress, previous_task=agent.previous_task)
            log.record_review(task, reviewed)
            if isinstance(reviewed, Review):
                agent.record_review(task, reviewed)
        hand_offs.append(HandOff(attempt, reviewed))
        if attempt.ended == "model_error" or isinstance(reviewed, ReviewError):
            return _end(log, task, "error", hand_offs)
        step = next_step(attempt, reviewed, len(hand_offs))
        if step != "resume":
            return _end(log, task, step, hand_offs)


def _end(log: RunLog, task: str, status: TaskStatus, hand_offs: list[HandOff]) -> TaskResult:
    log.record_task_end(task, status)
    return TaskResult(task, status, tuple(hand_offs))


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
               limit: int = ATTEMPT_LIMIT, start: str = "") -> list[TaskResult]:
    """Play the tasks in order in one session from ``checkpoint``, each from wherever the game
    is after the one before, until they are all played or one ends in an error. The report in
    ``output`` is rewritten after each task; ``start`` names the checkpoint in the run's
    configuration."""
    log = RunLog(output, model, {"kind": "task_queue", "tasks": list(tasks), "start": start,
                                 "start_sha256": hashlib.sha256(checkpoint.state).hexdigest(),
                                 "attempt_limit": limit, "max_attempts": MAX_ATTEMPTS},
                 knowledge)
    agent = Agent(log.model, knowledge)
    session = GameplaySession(game, output)
    session.load(checkpoint)
    numbers = itertools.count(1)
    results: list[TaskResult] = []
    for task in tasks:
        results.append(play_task(agent, session, log, reviewer, task, numbers, limit))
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
    args.output.mkdir(parents=True, exist_ok=False)
    with GbaEmulator(args.rom, args.core) as game:
        results = play_queue(game, tasks, model, reviewer, checkpoint, args.output, knowledge,
                             start=str(args.state))
    for result in results:
        print(f"{result.status}: {result.task} ({len(result.hand_offs)} attempts)")


if __name__ == "__main__":
    main()
