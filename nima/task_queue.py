"""Play tasks in attempts, reviewing each attempt and handing off to the next step."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from nima.attempt import Attempt, play_attempt
from nima.review import Review, Reviewer, ReviewError, review

if TYPE_CHECKING:
    from nima.agent import Agent
    from nima.run_log import RunLog
    from nima.session import GameplaySession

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
    """Play ``task`` from wherever the game is, with fresh short-term memory, until a hand-off
    ends it. Attempts take their numbers from ``numbers``; each saves the game as it ended."""
    agent.clear_memory()
    hand_offs: list[HandOff] = []
    while True:
        attempt = play_attempt(agent, session, log, number=next(numbers), task=task,
                               limit=limit, between_turns=between_turns)
        session.save_state(f"attempt-{attempt.number:04d}.state")
        reviewed = None  # a model error on the attempt's first turn leaves nothing new
        if attempt.turns:
            reviewed = review(reviewer, task, agent.turns, session.last_observation)
            log.record_review(task, reviewed)
        hand_offs.append(HandOff(attempt, reviewed))
        if attempt.ended == "model_error" or isinstance(reviewed, ReviewError):
            return _end(log, task, "error", hand_offs)
        step = next_step(attempt, reviewed, len(hand_offs))
        if step != "resume":
            return _end(log, task, step, hand_offs)


def _end(log: RunLog, task: str, status: TaskStatus, hand_offs: list[HandOff]) -> TaskResult:
    log.record_task_end(task, status)
    return TaskResult(task, status, tuple(hand_offs))
