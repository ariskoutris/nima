"""An attempt plays the actor's turns in real time until a Stop, its limit or a model error."""

import dataclasses
import itertools
import json
import time

import pytest
from fakes import Game, ScriptedModel, ScriptedReconciler, ScriptedReviewer, rows, votes

from nima.actor import Actor
from nima.attempt import Attempt, Interrupted, play_attempt, play_hand_off, play_task, take_turn
from nima.knowledge import KnowledgeBase
from nima.memory import ModelError
from nima.run_log import RunLog
from nima.session import GameplaySession, RealtimeSession


def setup(tmp_path, model, game=None):
    game = game or Game()
    log = RunLog(tmp_path / "run", model, {"kind": "test"})
    session = GameplaySession(game, tmp_path / "run")
    return game, log, Actor(log.model), session


def test_the_limit_counts_only_the_attempts_own_actions(tmp_path):
    game, log, actor, session = setup(tmp_path, ScriptedModel(["A"]))
    first = play_attempt(actor, session, log, number=1, task="Find exit", limit=2)
    second = play_attempt(actor, session, log, number=2, task="Find exit", limit=3)
    assert (first.ended, first.actions, first.turns) == ("limit", 2, 2)
    assert (second.ended, second.actions) == ("limit", 3)
    assert session.action_count == 5
    assert len(actor.turns) == 5  # the same task keeps its turns across attempts
    logged = rows(tmp_path / "run/turns.jsonl")
    assert [row["attempt"] for row in logged] == [1] * 4 + [2] * 5
    assert [row["task"] for row in logged if row["event"] == "attempt_start"] == ["Find exit"] * 2


def test_a_stop_ends_the_attempt_without_an_action(tmp_path):
    _, log, actor, session = setup(
        tmp_path, ScriptedModel(["A"], votes(False, True), outcome="stuck"))
    attempt = play_attempt(actor, session, log, number=1, task="Find exit", limit=5)
    assert attempt == Attempt(1, "Find exit", "stop", "stuck", 1, 2, None, attempt.seconds,
                              "Scripted.")
    assert session.action_count == 1


def test_a_model_error_ends_the_attempt_with_its_message(tmp_path):
    _, log, actor, session = setup(tmp_path, ScriptedModel(error=RuntimeError("down")))
    attempt = play_attempt(actor, session, log, number=1, task="Find exit", limit=5)
    assert (attempt.ended, attempt.error, attempt.turns) == ("model_error", "RuntimeError: down",
                                                           0)
    assert [row["event"] for row in rows(tmp_path / "run/turns.jsonl")] == [
        "attempt_start", "model_error", "attempt_end"]


def test_take_turn_halts_on_model_error(tmp_path):
    game, _, actor, session = setup(tmp_path, ScriptedModel(error=RuntimeError("down")))
    actor.set_task("Find exit")
    result, transition = take_turn(actor, RealtimeSession(session))
    assert isinstance(result, ModelError) and transition is None
    steps = len(game.steps)
    time.sleep(0.05)
    assert len(game.steps) == steps


@pytest.mark.parametrize("bounds", [{"limit": 0}, {"max_attempts": 0}])
def test_play_task_rejects_nonpositive_limits(tmp_path, bounds):
    _, log, actor, session = setup(tmp_path, ScriptedModel())
    with pytest.raises(ValueError, match="must be positive"):
        play_task(actor, session, log, ScriptedReviewer(),
                  KnowledgeBase(tmp_path / "knowledge.md", ScriptedReconciler()), "Find exit",
                  itertools.count(1), **bounds)


def test_between_turns_runs_before_each_turn_and_after_the_attempt_ends(tmp_path):
    calls = []
    model = ScriptedModel(["A"], votes(False, False, True))
    _, log, actor, session = setup(tmp_path, model)
    play_attempt(actor, session, log, number=1, task="Find exit", limit=5,
                 between_turns=lambda turn_number, ended: calls.append(
                     (turn_number, ended, len(model.calls))))
    assert calls == [(0, None, 0), (1, None, 1), (2, None, 2), (3, "stop", 3)]


def test_the_log_gets_the_ram_state_before_each_turn_and_after_the_attempt_ends(tmp_path):
    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"], votes(False, True)))
    play_attempt(actor, session, log, number=1, task="Find exit", limit=5)
    states = rows(tmp_path / "run/ram.jsonl")
    assert [(row["attempt"], row["after_turn"], row["ended"]) for row in states] == [
        (1, 0, None), (1, 1, None), (1, 2, "stop")]
    assert states[-1]["state"] == json.loads(json.dumps(dataclasses.asdict(session.ram_state())))


def test_an_interrupted_attempt_logs_no_state_after_the_interruption(tmp_path):
    def interrupt_at_second_turn(turn_number, _ended):
        if turn_number == 1:
            raise Interrupted

    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"]))
    play_attempt(actor, session, log, number=1, task="Find exit", limit=5,
                 between_turns=interrupt_at_second_turn)
    assert [(row["after_turn"], row["ended"]) for row in rows(tmp_path / "run/ram.jsonl")] == [
        (0, None)]


def test_the_game_is_halted_when_the_attempt_returns(tmp_path):
    game, log, actor, session = setup(tmp_path, ScriptedModel(["A"], votes(False, True)))
    play_attempt(actor, session, log, number=1, task="Find exit", limit=5)
    steps = len(game.steps)
    time.sleep(0.05)
    assert len(game.steps) == steps


def test_between_turns_can_interrupt_the_attempt_which_is_not_reviewed(tmp_path):
    def interrupt_at_second_turn(turn_number, _ended):
        if turn_number == 1:
            raise Interrupted

    reviewer = ScriptedReviewer()
    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"]))
    actor.start_task("Find exit")
    known = KnowledgeBase(tmp_path / "knowledge.md", ScriptedReconciler())
    hand_off = play_hand_off(actor, session, log, reviewer, known, "Find exit", 1, 5,
                             interrupt_at_second_turn)
    assert (hand_off.attempt.ended, hand_off.attempt.turns, hand_off.review) == (
        "interrupted", 1, None)
    assert reviewer.reviews == []
    assert rows(tmp_path / "run/turns.jsonl")[-1]["ended"] == "interrupted"


def test_an_interruption_after_a_stop_ends_the_attempt_as_interrupted(tmp_path):
    def interrupt_after_the_stop(_turn_number, ended):
        if ended == "stop":
            raise Interrupted

    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"], votes(True)))
    attempt = play_attempt(actor, session, log, number=1, task="Find exit", limit=5,
                           between_turns=interrupt_after_the_stop)
    assert (attempt.ended, attempt.outcome, attempt.turns) == ("interrupted", None, 1)


def test_an_attempt_at_its_limit_is_announced_ended_once(tmp_path):
    calls = []
    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"]))
    play_attempt(actor, session, log, number=1, task="Find exit", limit=2,
                 between_turns=lambda turn_number, ended: calls.append((turn_number, ended)))
    assert calls == [(0, None), (1, None), (2, "limit")]
