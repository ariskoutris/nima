"""A task is played in attempts with a review and a hand-off after each."""

import itertools
import time
from pathlib import Path

import pytest
from fakes import Dungeon, Game, ScriptedModel, ScriptedReconciler, ScriptedReviewer, rows, votes

from nima.actor import Actor
from nima.attempt import MAX_ATTEMPTS, Attempt, next_step, play_attempt, play_task
from nima.memory import Memory, Progress, ReviewInput
from nima.ram_state import DUNGEON_MENU_WINDOWS, DUNGEON_WINDOW_KIND
from nima.review import Review, ReviewError
from nima.run_log import RunLog
from nima.session import TICK_SECONDS, GameplaySession


def setup(tmp_path, model, game=None):
    game = game or Game()
    log = RunLog(tmp_path / "run", model, {"kind": "test"})
    session = GameplaySession(game, tmp_path / "run")
    return game, log, Actor(log.model), session


def memory(tmp_path, reconciler=None):
    """A memory in the run directory ``setup`` made, starting empty."""
    return Memory(tmp_path / "run/memory.md", reconciler or ScriptedReconciler())


def play(tmp_path, model, reviewer, limit=2, game=None, max_attempts=MAX_ATTEMPTS,
         reconciler=None):
    game, log, actor, session = setup(tmp_path, model, game)
    result = play_task(actor, session, log, reviewer, memory(tmp_path, reconciler),
                       "Find exit", itertools.count(1), limit, max_attempts)
    return result, actor


def logged(tmp_path):
    return rows(tmp_path / "run/turns.jsonl")


def attempt(ended, number=1):
    return Attempt(number, "Find exit", ended, "complete" if ended == "stop" else None, 1, 1,
                   None, 0.0, None)


@pytest.mark.parametrize(("ended", "attempts", "step"), [
    ("stop", 1, "stopped"),
    ("limit", 1, "resume"),
    ("limit", MAX_ATTEMPTS, "capped"),
])
def test_a_stop_ends_the_task_and_the_limit_resumes_it_until_the_cap(ended, attempts, step):
    assert next_step(attempt(ended), attempts, MAX_ATTEMPTS) == step


def test_next_step_caps_a_task_at_one_attempt():
    assert next_step(attempt("limit"), 1, max_attempts=1) == "capped"


def test_a_task_at_its_limit_resumes_with_its_memory_and_progress(tmp_path):
    model = ScriptedModel(["A"], votes(False, False, True))
    result, actor = play(tmp_path, model, ScriptedReviewer())
    assert result.status == "stopped"
    assert [hand_off.attempt.number for hand_off in result.hand_offs] == [1, 2]
    _, context, _ = model.calls[2]  # the first turn of attempt 2
    assert len(context.recent_turns) == 2
    assert context.progress == Progress("Find exit", "Scripted progress 1.")


@pytest.mark.parametrize("outcome", ["complete", "stuck", "invalid"])
def test_a_stop_ends_the_task_whatever_its_outcome(tmp_path, outcome):
    model = ScriptedModel(["A"], votes(True), outcome=outcome)
    result, _ = play(tmp_path, model, ScriptedReviewer())
    assert result.status == "stopped" and len(result.hand_offs) == 1


def test_a_task_is_capped_after_its_last_attempt(tmp_path):
    result, _ = play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer())
    assert result.status == "capped" and len(result.hand_offs) == MAX_ATTEMPTS
    assert [row["status"] for row in logged(tmp_path) if row["event"] == "task_end"] == [
        "capped"]


def test_a_model_error_ends_the_task_without_a_review(tmp_path):
    reviewer = ScriptedReviewer()
    result, _ = play(tmp_path, ScriptedModel(error=RuntimeError("down")), reviewer)
    assert result.status == "error" and reviewer.reviews == []
    assert result.hand_offs[0].review is None


def test_a_first_turn_model_error_produces_one_hand_off(tmp_path: Path) -> None:
    result, _ = play(tmp_path, ScriptedModel(error=RuntimeError("down")), ScriptedReviewer())
    [hand_off] = result.hand_offs
    assert hand_off.attempt.ended == "model_error"
    assert hand_off.attempt.turns == 0


def test_a_model_error_after_new_turns_reviews_them_and_ends_the_task(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer()
    game, log, actor, session = setup(tmp_path, model)
    numbers = itertools.count(1)
    original = model.call

    def failing(context, frame):
        if len(model.calls) == 3:  # the second turn of attempt 2
            model.error = RuntimeError("down")
        return original(context, frame)

    model.call = failing
    result = play_task(actor, session, log, reviewer, memory(tmp_path), "Find exit", numbers,
                       2)
    assert result.status == "error"
    assert [len(input.turns) for input in reviewer.reviews] == [2, 1]
    assert result.hand_offs[-1].review.progress == "Scripted progress 2."


def test_next_step_refuses_an_attempt_that_ended_in_a_model_error():
    with pytest.raises(ValueError, match="model_error"):
        next_step(attempt("model_error"), 1, MAX_ATTEMPTS)


def test_a_resume_gets_the_progress_and_its_review_only_the_new_turns(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer()
    play(tmp_path, model, reviewer, max_attempts=2)
    progress = Progress("Find exit", "Scripted progress 1.")
    assert [context.progress for _, context, _ in model.calls] == [None, None, progress,
                                                                   progress]
    first, second = reviewer.reviews
    assert len(first.turns) == len(second.turns) == 2
    assert set(first.turns).isdisjoint(second.turns)
    assert (first.progress, second.progress) == (None, progress)


def test_reviews_record_the_attempt_they_follow(tmp_path: Path) -> None:
    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"]))
    play_task(actor, session, log, ScriptedReviewer(), memory(tmp_path), "Find exit",
              iter([4, 9]), limit=2, max_attempts=2)
    assert [row["attempt"] for row in logged(tmp_path) if row["event"] == "review"] == [4, 9]


def test_a_failed_review_ends_the_task(tmp_path):
    result, _ = play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(error=RuntimeError("x")))
    assert result.status == "error" and len(result.hand_offs) == 1
    assert [row["event"] for row in logged(tmp_path)][-2:] == ["review", "task_end"]


def test_a_failed_review_records_the_error_and_keeps_its_turns(tmp_path: Path) -> None:
    reviewer = ScriptedReviewer(error=RuntimeError("down"))
    result, actor = play(tmp_path, ScriptedModel(), reviewer)
    [hand_off] = result.hand_offs
    assert hand_off.review == ReviewError("RuntimeError: down")
    [input] = reviewer.reviews
    assert len(input.turns) == 2
    assert actor.turns == input.turns


def test_the_game_is_halted_during_the_review(tmp_path):
    game = Game()

    scripted, steps = ScriptedReviewer(), []

    class SlowReviewer:
        last_responses: list[dict] = []

        def review(self, input: ReviewInput) -> Review:
            before = len(game.steps)
            time.sleep(0.05)
            steps.append((before, len(game.steps)))
            return scripted.review(input)

    play(tmp_path, ScriptedModel(["A"]), SlowReviewer(), game=game)
    assert steps and all(before == after for before, after in steps)


def test_each_attempt_saves_the_game_as_it_ended(tmp_path):
    play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(), max_attempts=2)
    states = sorted(path.name for path in (tmp_path / "run/states").iterdir())
    assert states == ["attempt-0001.state", "attempt-0002.state"]


def test_reset_removes_the_previous_task_from_the_next_review_and_context(
    tmp_path: Path,
) -> None:
    model = ScriptedModel(stop=votes(True, True))
    reviewer = ScriptedReviewer()
    _, log, actor, session = setup(tmp_path, model)
    numbers = itertools.count(1)

    run_memory = memory(tmp_path)
    assert play_task(actor, session, log, reviewer, run_memory, "Find exit",
                     numbers).status == "stopped"
    assert actor.progress == Progress("Find exit", "Scripted progress 1.")
    actor.reset()
    assert play_task(actor, session, log, reviewer, run_memory, "Talk to Granbull",
                     numbers).status == "stopped"

    _, context, _ = model.calls[1]
    assert context.task == "Talk to Granbull"
    assert context.previous_task is None
    assert [input.previous_task for input in reviewer.reviews] == [None, None]


STAIRS = "The stairs look like a barred white tile."


def test_what_a_review_learned_reaches_the_next_review_and_never_the_actor(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer([STAIRS])
    play(tmp_path, model, reviewer, max_attempts=2)
    learned = f"- {STAIRS} (attempt 1)"
    assert not any(STAIRS in repr(context) for _, context, _ in model.calls)
    first, second = reviewer.reviews
    assert learned not in first.memory
    assert learned in second.memory


def test_each_reconcile_is_logged_with_the_memory_it_wrote(tmp_path):
    play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer([STAIRS]), max_attempts=2)
    reconciles = [row for row in logged(tmp_path) if row["event"] == "reconcile"]
    assert [(row["attempt"], row["learned"], row["error"]) for row in reconciles] == [
        (1, [STAIRS], None), (2, [STAIRS], None)]
    assert reconciles[-1]["memory"] == (tmp_path / "run/memory.md").read_text()


def test_a_review_that_learned_nothing_reconciles_nothing(tmp_path):
    reconciler = ScriptedReconciler()
    play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(), reconciler=reconciler)
    assert reconciler.calls == []
    assert "reconcile" not in [row["event"] for row in logged(tmp_path)]


def test_a_failed_reconcile_keeps_its_lines_for_the_next_review_and_play_goes_on(tmp_path):
    reviewer = ScriptedReviewer([STAIRS])
    result, _ = play(tmp_path, ScriptedModel(["A"]), reviewer, max_attempts=2,
                     reconciler=ScriptedReconciler(TimeoutError("busy"), TimeoutError("busy")))
    assert result.status == "capped"
    assert f"## Unreconciled lines\n- (attempt 1) {STAIRS}" in reviewer.reviews[1].memory
    first, second = (row for row in logged(tmp_path) if row["event"] == "reconcile")
    assert (first["error"], second["error"]) == ("TimeoutError: busy", None)
    assert (first["retried"], second["retried"]) == ("TimeoutError: busy", None)


class SlowModel(ScriptedModel):
    """A scripted model that takes a few ticks of real time to answer."""

    def call(self, context, frame):
        time.sleep(10 * TICK_SECONDS)
        return super().call(context, frame)


def test_a_press_the_session_did_not_send_spends_none_of_the_limit(tmp_path):
    # The menu opens while the first reply is awaited, so that press is not sent.
    game, log, actor, session = setup(tmp_path, SlowModel(["UP"]), Dungeon(menu_from=1,
                                                                           menu_until=10**6))
    attempt = play_attempt(actor, session, log, number=1, task="Find exit", limit=2)
    assert (attempt.turns, attempt.actions) == (3, 2)
    assert [row["sent"] for row in rows(tmp_path / "run/turns.jsonl")
            if row["event"] == "action"] == [False, True, True]
    assert [buttons for _, buttons in game.steps if buttons] == [("UP",), ("UP",)]
    first = actor.recent_turns[0]
    assert not first.sent


class ChangingMenu(Dungeon):
    """A dungeon with a menu open whose kind changes each time the model is called."""

    def __init__(self) -> None:
        super().__init__(menu_until=10**6)
        self.kinds = itertools.cycle(sorted(DUNGEON_MENU_WINDOWS))
        self.kind = next(self.kinds)

    def read_memory(self, address: int, size: int) -> bytes:
        if address != DUNGEON_WINDOW_KIND:
            return super().read_memory(address, size)
        return self.kind.to_bytes(size, "little")


class MenuChangingModel(ScriptedModel):
    """A scripted model during whose call the dungeon's menu becomes another."""

    def __init__(self, actions, game: ChangingMenu) -> None:
        super().__init__(actions)
        self.game = game

    def call(self, context, frame):
        self.game.kind = next(self.game.kinds)
        return super().call(context, frame)


def test_unsent_presses_beyond_the_limit_spend_it(tmp_path):
    dungeon = ChangingMenu()
    game, log, actor, session = setup(tmp_path, MenuChangingModel(["UP"], dungeon), dungeon)
    attempt = play_attempt(actor, session, log, number=1, task="Find exit", limit=2)
    assert attempt.ended == "limit" and (attempt.turns, attempt.actions) == (4, 2)
    assert not any(buttons for _, buttons in game.steps)
