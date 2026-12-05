"""A task is played in attempts with a review and a hand-off after each."""

import itertools
import time

import pytest
from fakes import Game, ScriptedModel, ScriptedReviewer, rows, votes

from nima.agent import Agent
from nima.attempt import Attempt
from nima.review import Review
from nima.run_log import RunLog
from nima.session import GameplaySession
from nima.task_queue import MAX_ATTEMPTS, next_step, play_task


def setup(tmp_path, model, game=None):
    game = game or Game()
    log = RunLog(tmp_path / "run", model, {"kind": "test"})
    session = GameplaySession(game, tmp_path / "run")
    return game, log, Agent(log.model), session


def play(tmp_path, model, reviewer, limit=2, game=None):
    game, log, agent, session = setup(tmp_path, model, game)
    result = play_task(agent, session, log, reviewer, "Find exit", itertools.count(1), limit)
    return result, agent


def logged(tmp_path):
    return rows(tmp_path / "run/turns.jsonl")


def attempt(ended, number=1):
    return Attempt(number, "Find exit", ended, "complete" if ended == "stop" else None, 1, 1,
                   None, 0.0)


def review(verdict):
    return Review("Summary.", verdict, "Evidence.", (), (1,))


@pytest.mark.parametrize(("ended", "verdict", "attempts", "step"), [
    ("stop", "complete", 1, "done"),
    ("limit", "complete", 1, "done"),
    ("stop", "incomplete", 1, "stopped"),
    ("limit", "incomplete", 1, "resume"),
    ("limit", "incomplete", MAX_ATTEMPTS, "capped"),
])
def test_next_step_trusts_only_the_verdict_and_resumes_only_at_the_limit(ended, verdict,
                                                                          attempts, step):
    assert next_step(attempt(ended), review(verdict), attempts) == step


def test_a_task_at_its_limit_resumes_with_its_notes_and_memory(tmp_path):
    model = ScriptedModel(["A"], notes=["Found: the exit is north."])
    result, agent = play(tmp_path, model, ScriptedReviewer(verdicts=["incomplete", "complete"]))
    assert result.status == "done"
    assert [hand_off.attempt.number for hand_off in result.hand_offs] == [1, 2]
    assert agent.notes == ("Found: the exit is north.",)
    _, context, _ = model.calls[2]  # the first turn of attempt 2
    assert len(context.memory) == 2


def test_each_review_reads_all_the_tasks_turns_so_far(tmp_path):
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"])
    play(tmp_path, ScriptedModel(["A"]), reviewer)
    assert [len(turns) for _, turns, _ in reviewer.reviews] == [2, 4]


def test_a_stuck_stop_with_a_complete_verdict_is_done(tmp_path):
    model = ScriptedModel(["A"], votes(True), outcome="stuck")
    result, _ = play(tmp_path, model, ScriptedReviewer(verdicts=["complete"]))
    assert result.status == "done"


def test_a_complete_stop_with_an_incomplete_verdict_is_stopped(tmp_path):
    model = ScriptedModel(["A"], votes(True))
    result, _ = play(tmp_path, model, ScriptedReviewer(verdicts=["incomplete"]))
    assert result.status == "stopped" and len(result.hand_offs) == 1


def test_a_task_is_capped_after_its_last_attempt(tmp_path):
    result, _ = play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(verdicts=["incomplete"]))
    assert result.status == "capped" and len(result.hand_offs) == MAX_ATTEMPTS
    assert [row["status"] for row in logged(tmp_path) if row["event"] == "task_end"] == [
        "capped"]


def test_a_model_error_ends_the_task_without_a_review(tmp_path):
    reviewer = ScriptedReviewer()
    result, _ = play(tmp_path, ScriptedModel(error=RuntimeError("down")), reviewer)
    assert result.status == "error" and reviewer.reviews == []
    assert result.hand_offs[0].review is None


def test_a_model_error_after_new_turns_reviews_them_and_ends_the_task(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"])
    game, log, agent, session = setup(tmp_path, model)
    numbers = itertools.count(1)
    original = model.call

    def failing(context, frame):
        if len(model.calls) == 3:  # the second turn of attempt 2
            model.error = RuntimeError("down")
        return original(context, frame)

    model.call = failing
    result = play_task(agent, session, log, reviewer, "Find exit", numbers, 2)
    assert result.status == "error"
    assert [len(turns) for _, turns, _ in reviewer.reviews] == [2, 3]
    assert result.hand_offs[-1].review.verdict == "complete"


def test_next_step_refuses_an_attempt_that_ended_in_a_model_error():
    with pytest.raises(ValueError, match="model error"):
        next_step(attempt("model_error"), review("complete"), 1)


def test_a_failed_review_ends_the_task(tmp_path):
    result, _ = play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(error=RuntimeError("x")))
    assert result.status == "error" and len(result.hand_offs) == 1
    assert [row["event"] for row in logged(tmp_path)][-2:] == ["review", "task_end"]


def test_the_game_is_halted_during_the_review(tmp_path):
    game = Game()

    scripted, steps = ScriptedReviewer(), []

    class SlowReviewer:
        def review(self, task, turns, final):
            before = len(game.steps)
            time.sleep(0.05)
            steps.append((before, len(game.steps)))
            return scripted.review(task, turns, final)

    play(tmp_path, ScriptedModel(["A"]), SlowReviewer(), game=game)
    assert steps and all(before == after for before, after in steps)


def test_each_attempt_saves_the_game_as_it_ended(tmp_path):
    play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(verdicts=["incomplete", "complete"]))
    states = sorted(path.name for path in (tmp_path / "run/states").iterdir())
    assert states == ["attempt-0001.state", "attempt-0002.state"]
