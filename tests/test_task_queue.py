"""A task is played in attempts with a review and a hand-off after each."""

import itertools
import json
import time
from pathlib import Path

import pytest
from fakes import Dungeon, Game, ScriptedModel, ScriptedReviewer, rows, votes

from nima.actor import Actor
from nima.attempt import MAX_ATTEMPTS, Attempt, next_step, play_attempt, play_task
from nima.knowledge import Entry
from nima.memory import Progress, ReviewInput
from nima.ram_state import DUNGEON_MENU_WINDOWS, DUNGEON_WINDOW_KIND
from nima.review import Contradiction, Finding, Review, ReviewError
from nima.run_log import RunLog
from nima.session import TICK_SECONDS, Checkpoint, GameplaySession
from nima.task_queue import play_queue, read_tasks


def setup(tmp_path, model, game=None):
    game = game or Game()
    log = RunLog(tmp_path / "run", model, {"kind": "test"})
    session = GameplaySession(game, tmp_path / "run")
    return game, log, Actor(log.model), session


def play(tmp_path, model, reviewer, limit=2, game=None):
    game, log, actor, session = setup(tmp_path, model, game)
    result = play_task(actor, session, log, reviewer, "Find exit", itertools.count(1), limit)
    return result, actor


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
    assert next_step(attempt(ended), review(verdict), attempts, MAX_ATTEMPTS) == step


def test_next_step_caps_an_incomplete_task_at_one_attempt():
    assert next_step(attempt("limit"), review("incomplete"), 1, max_attempts=1) == "capped"


def test_a_task_at_its_limit_resumes_with_its_memory_and_progress_in_place_of_notes(tmp_path):
    model = ScriptedModel(["A"], notes=["Found: the exit is north."])
    result, actor = play(tmp_path, model, ScriptedReviewer(verdicts=["incomplete", "complete"]))
    assert result.status == "done"
    assert [hand_off.attempt.number for hand_off in result.hand_offs] == [1, 2]
    _, context, _ = model.calls[2]  # the first turn of attempt 2
    assert len(context.memory) == 2 and context.notes == ()
    assert context.progress is not None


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


def test_a_first_turn_model_error_produces_one_hand_off(tmp_path: Path) -> None:
    result, _ = play(tmp_path, ScriptedModel(error=RuntimeError("down")), ScriptedReviewer())
    [hand_off] = result.hand_offs
    assert hand_off.attempt.ended == "model_error"
    assert hand_off.attempt.turns == 0


def test_a_model_error_after_new_turns_reviews_them_and_ends_the_task(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"])
    game, log, actor, session = setup(tmp_path, model)
    numbers = itertools.count(1)
    original = model.call

    def failing(context, frame):
        if len(model.calls) == 3:  # the second turn of attempt 2
            model.error = RuntimeError("down")
        return original(context, frame)

    model.call = failing
    result = play_task(actor, session, log, reviewer, "Find exit", numbers, 2)
    assert result.status == "error"
    assert [len(input.turns) for input in reviewer.reviews] == [2, 1]
    assert result.hand_offs[-1].review.verdict == "complete"


def test_next_step_refuses_an_attempt_that_ended_in_a_model_error():
    with pytest.raises(ValueError, match="model error"):
        next_step(attempt("model_error"), review("complete"), 1, MAX_ATTEMPTS)


def test_a_resume_gets_the_progress_and_its_review_only_the_new_turns(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"])
    play(tmp_path, model, reviewer)
    progress = Progress("Find exit", "incomplete", "Scripted summary.", "Scripted evidence.")
    assert [context.progress for _, context, _ in model.calls] == [None, None, progress,
                                                                   progress]
    first, second = reviewer.reviews
    assert len(first.turns) == len(second.turns) == 2
    assert set(first.turns).isdisjoint(second.turns)
    assert (first.progress, second.progress) == (None, progress)


def test_reviews_record_the_attempt_they_follow(tmp_path: Path) -> None:
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"])
    _, log, actor, session = setup(tmp_path, ScriptedModel(["A"]))
    play_task(actor, session, log, reviewer, "Find exit", iter([4, 9]), limit=2)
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
        def review(self, input: ReviewInput) -> Review:
            before = len(game.steps)
            time.sleep(0.05)
            steps.append((before, len(game.steps)))
            return scripted.review(input)

    play(tmp_path, ScriptedModel(["A"]), SlowReviewer(), game=game)
    assert steps and all(before == after for before, after in steps)


def test_each_attempt_saves_the_game_as_it_ended(tmp_path):
    play(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(verdicts=["incomplete", "complete"]))
    states = sorted(path.name for path in (tmp_path / "run/states").iterdir())
    assert states == ["attempt-0001.state", "attempt-0002.state"]


def queue(tmp_path, model, reviewer, tasks=("Find exit", "Talk to Granbull")):
    return play_queue(Game(), tasks, model, reviewer, Checkpoint(b"state"), tmp_path / "run",
                      limit=2)


def test_read_tasks_takes_one_task_per_line_and_skips_blank_lines(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("Find exit\n\n  Talk to Granbull  \n")
    assert read_tasks(path) == ("Find exit", "Talk to Granbull")
    path.write_text("\n \n")
    with pytest.raises(ValueError, match="no tasks"):
        read_tasks(path)


def test_tasks_chain_in_one_session_carrying_memory_and_the_previous_review(tmp_path):
    model = ScriptedModel(["A"], votes(False, True), notes=["Found: the exit is north."])
    reviewer = ScriptedReviewer()
    results = queue(tmp_path, model, reviewer)
    assert [(result.task, result.status) for result in results] == [
        ("Find exit", "done"), ("Talk to Granbull", "done")]
    assert [hand_off.attempt.number for result in results for hand_off in result.hand_offs] == [
        1, 2]
    _, first_of_second_task, _ = model.calls[2]
    assert first_of_second_task.notes == ()
    assert [entry.task for entry in first_of_second_task.memory] == ["Find exit"]
    previous = Progress("Find exit", "complete", "Scripted summary.", "Scripted evidence.")
    assert first_of_second_task.previous_task == previous
    assert [input.previous_task for input in reviewer.reviews] == [None, previous]
    starts = [row for row in logged(tmp_path) if row["event"] == "attempt_start"]
    assert [row["task"] for row in starts] == ["Find exit", "Talk to Granbull"]


def test_reset_removes_the_previous_task_from_the_next_review_and_context(
    tmp_path: Path,
) -> None:
    model = ScriptedModel(stop=votes(True, True))
    reviewer = ScriptedReviewer()
    _, log, actor, session = setup(tmp_path, model)
    numbers = itertools.count(1)

    assert play_task(actor, session, log, reviewer, "Find exit", numbers).status == "done"
    assert actor.progress == Progress("Find exit", "complete", "Scripted summary.",
                                      "Scripted evidence.")
    actor.reset()
    assert play_task(actor, session, log, reviewer, "Talk to Granbull", numbers).status == "done"

    _, context, _ = model.calls[1]
    assert context.task == "Talk to Granbull"
    assert context.previous_task is None
    assert [input.previous_task for input in reviewer.reviews] == [None, None]


def test_the_queue_ends_at_the_first_error(tmp_path):
    results = queue(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(error=RuntimeError("x")))
    assert [result.status for result in results] == ["error"]
    assert "review error: RuntimeError: x" in (tmp_path / "run/report.md").read_text()


def test_the_report_names_a_model_error_even_after_a_review(tmp_path):
    model = ScriptedModel(["A"], votes(False, True))
    original = model.call

    def failing(context, frame):
        if len(model.calls) == 1:  # the second turn of the first task
            model.error = RuntimeError("down")
        return original(context, frame)

    model.call = failing
    results = queue(tmp_path, model, ScriptedReviewer(), tasks=("Find exit | quickly",))
    assert results[0].hand_offs[0].review is not None
    assert "| Find exit / quickly | error | 1 | 1 | model error: RuntimeError: down |" in (
        tmp_path / "run/report.md").read_text()


def test_the_report_lists_each_task_and_its_attempts(tmp_path):
    results = queue(tmp_path, ScriptedModel(["A"]),
                    ScriptedReviewer(verdicts=["incomplete", "complete", "incomplete"]))
    assert [result.status for result in results] == ["done", "capped"]
    report = (tmp_path / "run/report.md").read_text()
    assert "| Find exit | done | 2 | 4 |" in report
    assert "| Talk to Granbull | capped | 3 | 6 |" in report
    saved = json.loads((tmp_path / "run/results.json").read_text())
    assert [len(task["hand_offs"]) for task in saved] == [2, 3]
    assert saved[0]["hand_offs"][1]["review"]["verdict"] == "complete"


STAIRS = Finding("other", "The stairs look like a barred white tile.", "in dungeons",
                 "frames/000002.png", None)


def test_a_reviews_findings_reach_the_next_attempt_and_its_review(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer([STAIRS], verdicts=["incomplete", "complete"])
    play(tmp_path, model, reviewer)
    learned = "in dungeons: The stairs look like a barred white tile."
    assert [learned in context.knowledge for _, context, _ in model.calls] == [
        False, False, True, True]
    first, second = reviewer.reviews
    assert learned not in first.knowledge
    assert learned in second.knowledge


def test_the_run_logs_each_entry_once_with_the_run_task_and_attempt_that_made_it(tmp_path):
    reviewer = ScriptedReviewer([STAIRS], verdicts=["incomplete", "complete"])
    play(tmp_path, ScriptedModel(["A"]), reviewer)
    assert rows(tmp_path / "run/knowledge.jsonl") == [
        {"kind": "other", "text": STAIRS.text, "where": "in dungeons",
         "run": str((tmp_path / "run").resolve()), "task": "Find exit", "attempt": 1,
         "screenshot": "frames/000002.png", "position": None}]


def test_a_queue_starts_with_loaded_entries_and_carries_what_it_learns(tmp_path):
    loaded = Entry("mechanic", "A opens doors.", "", "runs/earlier", "Open", 3,
                   "frames/000009.png", None)
    model = ScriptedModel(stop=votes(True, True))
    results = play_queue(Game(), ("Find exit", "Talk to Granbull"), model,
                         ScriptedReviewer([STAIRS]), Checkpoint(b"state"), tmp_path / "run",
                         "# Game facts", limit=2, learned=(loaded,))
    assert [result.status for result in results] == ["done", "done"]
    first, second = (context.knowledge for _, context, _ in model.calls)
    assert first.startswith("# Game facts\n\n# Learned in play")
    assert "- [1] A opens doors." in first and STAIRS.text not in first
    assert STAIRS.text in second
    assert [row["run"] for row in rows(tmp_path / "run/knowledge.jsonl")] == [
        "runs/earlier", str((tmp_path / "run").resolve())]
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["entries_loaded"] == 1


def test_a_contradicted_entry_leaves_the_next_attempt_and_is_logged_retracted(tmp_path):
    loaded = Entry("mechanic", "A opens doors.", "", "runs/earlier", "Open", 3,
                   "frames/000009.png", None)
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"],
                                contradicted=[Contradiction(1, "A did nothing at the door.")])
    play_queue(Game(), ("Find exit",), model, reviewer, Checkpoint(b"state"), tmp_path / "run",
               limit=2, learned=(loaded,))
    assert ["A opens doors." in context.knowledge for _, context, _ in model.calls] == [
        True, True, False, False]
    first, second = reviewer.reviews
    assert (first.entries, second.entries) == ((1,), ())
    assert rows(tmp_path / "run/knowledge.jsonl")[1:] == [
        {"entry": 1, "evidence": "A did nothing at the door.",
         "run": str((tmp_path / "run").resolve()), "task": "Find exit", "attempt": 1}]


def test_a_review_contradicting_an_entry_it_was_not_shown_ends_the_task_in_error(tmp_path):
    reviewer = ScriptedReviewer(verdicts=["incomplete"],
                                contradicted=[Contradiction(2, "Not shown.")])
    results = play_queue(Game(), ("Find exit",), ScriptedModel(["A"]), reviewer,
                         Checkpoint(b"state"), tmp_path / "run", limit=1)
    assert results[0].status == "error"
    assert "contradicted entries not shown" in results[0].hand_offs[0].review.message
    assert rows(tmp_path / "run/knowledge.jsonl") == []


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
    first = actor.memory[0]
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
