"""Play one attempt of the agent on a task in real time."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nima.actions import Stop
from nima.agent import Agent
from nima.memory import ModelError, Turn
from nima.session import RealtimeSession

if TYPE_CHECKING:
    from nima.actions import Outcome
    from nima.run_log import Ending, RunLog
    from nima.session import GameplaySession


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


def play_attempt(agent: Agent, session: GameplaySession, log: RunLog, *, number: int, task: str,
                 limit: int, between_turns: Callable[[], object] = lambda: None) -> Attempt:
    """Play the agent on ``task`` from wherever the game is, at most ``limit`` actions.

    The game runs while the model thinks and is halted when this returns. ``between_turns``
    runs with the game halted before each turn and once after the attempt ends, when the game
    has been observed as it ended.
    """
    agent.set_task(task)
    log.record_attempt_start(number, task)
    realtime = RealtimeSession(session)
    started = time.monotonic()
    ended: Ending = "limit"
    outcome = error = None
    actions = turns = 0
    while True:
        between_turns()
        if actions >= limit:
            break
        try:
            result, transition = agent.act(realtime)
        finally:
            realtime.halt()  # Stop and model errors end the turn without an action
        match result:
            case ModelError(message=message):
                log.record_model_error(result)
                ended, error = "model_error", message
                break
            case Turn(action=Stop(outcome=claimed)):
                log.record_turn(result, transition)
                turns += 1
                ended, outcome = "stop", claimed
                break
            case Turn():
                log.record_turn(result, transition)
                turns += 1
                actions += 1
    if ended != "limit":
        session.observe()  # the game ran on while the model thought
        between_turns()
    log.record_attempt_end(ended, outcome, actions, limit, session.last_observation.screenshot)
    return Attempt(number, task, ended, outcome, actions, turns, error,
                   round(time.monotonic() - started, 2))
