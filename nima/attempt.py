"""Execute play: one turn, one attempt, and a task with its reviews and resumes."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from nima.actions import Stop
from nima.actor import Actor
from nima.memory import ModelError, Progress, Turn
from nima.review import Review, ReviewError, review
from nima.session import RealtimeSession

if TYPE_CHECKING:
    from nima.actions import Outcome
    from nima.knowledge import KnowledgeBase
    from nima.review import Reviewer
    from nima.run_log import RunLog
    from nima.session import GameplaySession, Observation, Transition


# Every task in the logged benchmark rounds finished within 25 turns, except talking to all
# five in Pokémon Square (44 to 55).
ATTEMPT_LIMIT = 30
MAX_ATTEMPTS = 3

# How an attempt ended: the actor stopped, it reached its limit, its model failed, or the
# operator interrupted it by replacing the game it played.
Ending = Literal["stop", "limit", "model_error", "interrupted"]
# Called with the game halted, with the task's turn number and None before each turn, and once
# with how the attempt ended after it ends (except when interrupted).
BetweenTurns = Callable[[int, "Ending | None"], object]
Step = Literal["resume", "stopped", "capped"]
TaskStatus = Literal["stopped", "capped", "error"]


class Interrupted(Exception):
    """Raised by ``between_turns`` to end an attempt before its next turn, or before the
    review of one that ended."""


@dataclass(frozen=True)
class Attempt:
    """How one attempt went. ``actions`` and ``turns`` count this attempt's only."""

    number: int  # the attempt's id within its run, from 1
    task: str
    ended: Ending
    outcome: Outcome | None  # the Stop's, None for any other ending
    actions: int
    turns: int
    error: str | None  # the model error's message
    seconds: float  # without what follows the attempt, such as its review
    reasoning: str | None  # the Stop's, None for any other ending


@dataclass(frozen=True)
class HandOff:
    """One attempt and its review. A model error on the first turn, or an interruption,
    leaves no review."""

    attempt: Attempt
    review: Review | ReviewError | None


@dataclass(frozen=True)
class TaskResult:
    task: str
    status: TaskStatus
    hand_offs: tuple[HandOff, ...]


def take_turn(
    actor: Actor, realtime: RealtimeSession,
) -> tuple[Turn | ModelError, Transition | None]:
    """Take a turn and halt the game when it ends."""
    try:
        return actor.act(realtime)
    finally:
        realtime.halt()  # Stop and model errors end the turn without an action


def play_attempt(actor: Actor, session: GameplaySession, log: RunLog, *, number: int, task: str,
                 limit: int, between_turns: BetweenTurns = lambda _turn, _ended: None) -> Attempt:
    """Play the actor on ``task`` from wherever the game is, at most ``limit`` actions.

    The game runs while the model thinks and is halted when this returns. ``between_turns``
    is called before each turn, and once after the attempt ends, when the game has been
    observed as it ended (see ``BetweenTurns``); raising Interrupted ends the attempt as
    interrupted, even after its last turn. The log gets the RAM state before each turn and
    after the attempt ends, unless an interruption ends it.
    """
    actor.set_task(task)
    log.record_attempt_start(number, task)
    realtime = RealtimeSession(session)
    started = time.monotonic()
    ended: Ending = "limit"
    outcome = error = reasoning = None
    actions = turns = unsent = 0
    while actions < limit:
        try:
            between_turns(actor.turn_number, None)
        except Interrupted:
            ended = "interrupted"
            break
        log.record_ram(session.ram_state(), None)
        result, transition = take_turn(actor, realtime)
        match result:
            case ModelError(message=message):
                log.record_model_error(result)
                ended, error = "model_error", message
                break
            case Turn(action=Stop(outcome=claimed)):
                log.record_turn(result, transition)
                turns += 1
                ended, outcome, reasoning = "stop", claimed, result.reasoning
                break
            case Turn():
                log.record_turn(result, transition)
                turns += 1
                # A press the session did not send spends none of the budget, up to the
                # limit's worth of them, so a window that keeps changing still ends the attempt.
                unsent += transition is not None and not transition.sent
                actions += transition is not None and (transition.sent or unsent > limit)
    if ended in ("stop", "model_error"):
        session.observe()  # the game ran on while the model thought
    if ended != "interrupted":
        try:
            between_turns(actor.turn_number, ended)
        except Interrupted:
            ended, outcome, reasoning = "interrupted", None, None
        else:
            log.record_ram(session.ram_state(), ended)
    log.record_attempt_end(ended, outcome, actions, limit, session.last_observation.screenshot)
    return Attempt(number, task, ended, outcome, actions, turns, error,
                   round(time.monotonic() - started, 2), reasoning)


def review_turns(actor: Actor, reviewer: Reviewer, knowledge: KnowledgeBase, log: RunLog,
                 final: Observation, attempt: int | None) -> Review | ReviewError:
    """Review the actor's turns since its last review with what ``knowledge`` holds, and log
    the result. On success, keep its progress as the task's, which the actor reads from its
    next turn, and reconcile what it learned into the knowledge base."""
    input = actor.review_input(final, knowledge.read())
    result = review(reviewer, input)
    log.record_review(input.task, result, attempt, reviewer.last_responses)
    if isinstance(result, Review):
        actor.accept_review(input, Progress(input.task, result.progress))
        if (reconciled := knowledge.learn(result.learned, attempt)) is not None:
            log.record_reconcile(reconciled, knowledge.text, knowledge.last_response)
    return result


def next_step(attempt: Attempt, attempts: int, max_attempts: int) -> Step:
    """What follows an attempt, given the attempts the task has had: a Stop ends the task, and
    an attempt that reached its limit resumes it while the task has attempts left.

    Raises:
        ValueError: when the attempt ended in a model error or was interrupted.
    """
    match attempt.ended:
        case "model_error" | "interrupted":
            raise ValueError(f"an attempt that ended as {attempt.ended} has no next step")
        case "stop":
            return "stopped"
        case "limit":
            return "capped" if attempts >= max_attempts else "resume"


def play_task(actor: Actor, session: GameplaySession, log: RunLog, reviewer: Reviewer,
              knowledge: KnowledgeBase, task: str, numbers: Iterator[int],
              limit: int = ATTEMPT_LIMIT, max_attempts: int = MAX_ATTEMPTS,
              between_turns: BetweenTurns = lambda _turn, _ended: None) -> TaskResult:
    """Play ``task`` from wherever the game is, starting it afresh in the actor, until a
    hand-off ends it. Attempts take their numbers from ``numbers`` and save the game as it
    ended. Each review gets the task's progress and the attempt's turns. A successful review
    supplies the task's progress for the next attempt.

    Raises:
        ValueError: when the action limit or attempt cap is less than one.
    """
    if limit < 1 or max_attempts < 1:
        raise ValueError("limit and max_attempts must be positive")
    actor.start_task(task)
    hand_offs: list[HandOff] = []
    while True:
        hand_offs.append(play_hand_off(actor, session, log, reviewer, knowledge, task,
                                       next(numbers), limit, between_turns))
        attempt, reviewed = hand_offs[-1].attempt, hand_offs[-1].review
        if attempt.ended == "model_error" or isinstance(reviewed, ReviewError):
            return _end(log, task, "error", hand_offs)
        step = next_step(attempt, len(hand_offs), max_attempts)
        if step != "resume":
            return _end(log, task, step, hand_offs)


def play_hand_off(actor: Actor, session: GameplaySession, log: RunLog, reviewer: Reviewer,
                  knowledge: KnowledgeBase, task: str, number: int, limit: int = ATTEMPT_LIMIT,
                  between_turns: BetweenTurns = lambda _turn, _ended: None) -> HandOff:
    """Play attempt ``number`` of ``task``, save the game as it ended and review the attempt's
    turns; a model error on its first turn leaves nothing to review, and an interrupted
    attempt is not reviewed, since the game it played was replaced."""
    attempt = play_attempt(actor, session, log, number=number, task=task, limit=limit,
                           between_turns=between_turns)
    session.save_state(f"attempt-{attempt.number:04d}.state")
    reviewed = None
    if attempt.turns and attempt.ended != "interrupted":
        reviewed = review_turns(actor, reviewer, knowledge, log, session.last_observation,
                                attempt.number)
    return HandOff(attempt, reviewed)


def _end(log: RunLog, task: str, status: TaskStatus, hand_offs: list[HandOff]) -> TaskResult:
    log.record_task_end(task, status)
    return TaskResult(task, status, tuple(hand_offs))
