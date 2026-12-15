"""A task list is played in one session, with the orchestrator choosing each task."""

import json

import pytest
from fakes import (
    Game,
    ScriptedModel,
    ScriptedOrchestrator,
    ScriptedReconciler,
    ScriptedReviewer,
    rows,
    votes,
)

from nima.chat import InvalidAnswer
from nima.memory import Progress
from nima.orchestrator import Choice, NewTask
from nima.play_tasks import play_tasks, read_tasks
from nima.session import Checkpoint

STAIRS = "The stairs look like a barred white tile."
TASKS = ("Find exit", "Talk to Granbull")
END = Choice("Nothing left.", None, "")


def choose(*ids: int) -> list[Choice]:
    """Choices of the tasks ``ids`` in order, then the end."""
    return [*(Choice("Go.", id, "") for id in ids), END]


def run(tmp_path, model, reviewer, orchestrator=None, tasks=TASKS, reconciler=None, **options):
    options.setdefault("limit", 2)
    return play_tasks(Game(), tasks, model, reviewer, reconciler or ScriptedReconciler(),
                      orchestrator or ScriptedOrchestrator(), Checkpoint(b"state"),
                      tmp_path / "run", **options)


def logged(tmp_path):
    return rows(tmp_path / "run/turns.jsonl")


def test_read_tasks_takes_one_task_per_line_and_skips_blank_lines(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("Find exit\n\n  Talk to Granbull  \n")
    assert read_tasks(path) == TASKS
    path.write_text("\n \n")
    with pytest.raises(ValueError, match="no tasks"):
        read_tasks(path)


def test_tasks_play_in_one_session_carrying_memory_and_the_previous_progress(tmp_path):
    model = ScriptedModel(["A"], votes(False, True))
    reviewer = ScriptedReviewer()
    result = run(tmp_path, model, reviewer, ScriptedOrchestrator(choose(1, 2)))
    assert result.ended == "none_chosen" and result.attempts == 2
    _, first_of_second_task, _ = model.calls[2]
    assert first_of_second_task.progress is None
    assert [recent.task for recent in first_of_second_task.recent_turns] == ["Find exit"]
    previous = Progress("Find exit", "Scripted progress 1.")
    assert first_of_second_task.previous_task == previous
    assert [input.previous_task for input in reviewer.reviews] == [None, previous]


def test_the_orchestrator_sees_each_attempt_with_its_progress_and_the_screen_now(tmp_path):
    orchestrator = ScriptedOrchestrator(choose(1, 2))
    reviewer = ScriptedReviewer()
    run(tmp_path, ScriptedModel(stop=votes(True, True)), reviewer, orchestrator)
    played = [[[(entry.attempt.number, entry.progress) for entry in task.played]
               for task in input.tasks] for input in orchestrator.inputs]
    assert played == [[[], []], [[(1, "Scripted progress 1.")], []],
                      [[(1, "Scripted progress 1.")], [(2, "Scripted progress 2.")]]]
    # The screen each attempt ended on, which its review saw last.
    assert [input.screen for input in orchestrator.inputs[1:]] == [
        review.final for review in reviewer.reviews]
    calls = [row for row in logged(tmp_path) if row["event"] == "orchestrator"]
    assert [row["choice"]["next"] for row in calls] == [1, 2, None]
    sent = rows(tmp_path / "run/orchestrator_calls.jsonl")
    assert [row["response"] for row in sent] == [{"scripted": 1}, {"scripted": 2},
                                                 {"scripted": 3}]
    assert "Task 1: Find exit" in sent[2]["input"]


def test_returning_to_a_task_restores_its_last_progress(tmp_path):
    model = ScriptedModel(["A"])
    result = run(tmp_path, model, ScriptedReviewer(), ScriptedOrchestrator(choose(1, 2, 1)),
                 limit=1)
    assert [len(task.played) for task in result.tasks] == [2, 1]
    _, back, _ = model.calls[2]
    assert back.task == "Find exit"
    assert back.progress == Progress("Find exit", "Scripted progress 1.")


def test_a_limit_below_one_is_refused(tmp_path):
    with pytest.raises(ValueError, match="must be positive"):
        run(tmp_path, ScriptedModel(), ScriptedReviewer(), limit=0)


def test_an_answer_out_of_format_twice_ends_the_run_in_error(tmp_path):
    orchestrator = ScriptedOrchestrator(error=InvalidAnswer("cut off"))
    result = run(tmp_path, ScriptedModel(), ScriptedReviewer(), orchestrator)
    assert (result.ended, result.attempts) == ("error", 0)
    assert result.error == "InvalidAnswer: cut off"
    assert orchestrator.inputs[1].rejected == "cut off"
    calls = rows(tmp_path / "run/orchestrator_calls.jsonl")
    assert "Your last answer was rejected. cut off" in calls[1]["input"]
    errors = [row for row in logged(tmp_path) if row["event"] == "orchestrator"]
    assert [row["error"] for row in errors] == ["InvalidAnswer: cut off"] * 2


def test_an_orchestrator_failure_ends_the_run_before_any_attempt(tmp_path):
    result = run(tmp_path, ScriptedModel(), ScriptedReviewer(),
                 ScriptedOrchestrator(error=RuntimeError("down")))
    assert (result.ended, result.attempts) == ("error", 0)
    assert result.error == "RuntimeError: down"


def test_the_run_ends_after_its_attempt_cap(tmp_path):
    result = run(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(), max_run_attempts=2)
    assert (result.ended, result.attempts) == ("attempt_cap", 2)


def test_a_review_error_ends_the_run(tmp_path):
    result = run(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(error=RuntimeError("x")))
    assert result.ended == "error" and result.error == "review error: RuntimeError: x"
    [played] = result.tasks[0].played
    assert played.progress is None
    assert "Ended: error (review error: RuntimeError: x)" in (
        tmp_path / "run/report.md").read_text()


def test_a_model_error_ends_the_run(tmp_path):
    result = run(tmp_path, ScriptedModel(error=RuntimeError("down")), ScriptedReviewer())
    assert result.ended == "error" and result.error == "model error: RuntimeError: down"
    [played] = result.tasks[0].played
    assert played.attempt.ended == "model_error" and played.progress is None


def test_the_report_lists_each_task_its_attempts_and_latest_progress(tmp_path):
    result = run(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(),
                 ScriptedOrchestrator(choose(1, 1, 2)))
    assert [len(task.played) for task in result.tasks] == [2, 1]
    report = (tmp_path / "run/report.md").read_text()
    assert "| Find exit | 2 | 4 | Scripted progress 2. |" in report
    assert "| Talk to Granbull | 1 | 2 | Scripted progress 3. |" in report
    saved = json.loads((tmp_path / "run/tasks.json").read_text())
    assert [len(task["played"]) for task in saved["tasks"]] == [2, 1]
    assert saved["tasks"][0]["played"][1]["progress"] == "Scripted progress 2."


def test_what_reviews_learn_reaches_the_orchestrator_and_later_reviews_but_never_the_actor(
    tmp_path,
):
    model = ScriptedModel(stop=votes(True, True))
    orchestrator = ScriptedOrchestrator(choose(1, 2))
    reviewer = ScriptedReviewer([STAIRS])
    run(tmp_path, model, reviewer, orchestrator)
    assert not any(STAIRS in repr(context) for _, context, _ in model.calls)
    assert STAIRS not in orchestrator.inputs[0].knowledge
    assert STAIRS in orchestrator.inputs[1].knowledge
    assert (STAIRS not in reviewer.reviews[0].knowledge
            and STAIRS in reviewer.reviews[1].knowledge)
    assert STAIRS in (tmp_path / "run/knowledge.md").read_text()


def test_every_request_reads_the_same_game_instructions(tmp_path):
    model = ScriptedModel(stop=votes(True, True))
    orchestrator = ScriptedOrchestrator(choose(1, 2))
    reviewer, reconciler = ScriptedReviewer([STAIRS]), ScriptedReconciler()
    run(tmp_path, model, reviewer, orchestrator, reconciler=reconciler,
        game_instructions="# Game instructions")
    actor = [context for _, context, _ in model.calls]
    assert actor and reviewer.reviews and orchestrator.inputs and reconciler.calls
    inputs = [*actor, *reviewer.reviews, *orchestrator.inputs, *reconciler.calls]
    assert {input.game_instructions for input in inputs} == {"# Game instructions"}
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["run"]["kind"] == "task_list"
    assert config["game_instructions"]["file"] == "game-instructions.md"
    assert (tmp_path / "run/game-instructions.md").read_text() == "# Game instructions"


def test_the_actor_gets_the_guidance_chosen_with_its_task_until_the_next_choice(tmp_path):
    model = ScriptedModel(["A"])
    orchestrator = ScriptedOrchestrator([Choice("Go.", 1, "The shop is west of the plaza."),
                                         Choice("Again.", 1, ""), END])
    reviewer = ScriptedReviewer()
    run(tmp_path, model, reviewer, orchestrator, tasks=("Find exit",), limit=1)
    assert [context.guidance for _, context, _ in model.calls] == [
        "The shop is west of the plaza.", ""]
    assert [input.guidance for input in reviewer.reviews] == ["The shop is west of the plaza.", ""]


def test_a_new_task_is_played_and_written_to_the_task_list(tmp_path):
    added = Choice("Persian holds the money.", NewTask("Talk to Persian"), "")
    orchestrator = ScriptedOrchestrator([Choice("Go.", 1, ""), added, END])
    model = ScriptedModel(stop=votes(True, True))
    result = run(tmp_path, model, ScriptedReviewer(), orchestrator, tasks=("Store money",))
    assert [(task.text, len(task.played)) for task in result.tasks] == [
        ("Store money", 1), ("Talk to Persian", 1)]
    assert model.calls[1][1].task == "Talk to Persian"
    saved = json.loads((tmp_path / "run/tasks.json").read_text())
    assert saved["tasks"][1]["text"] == "Talk to Persian"
    logged_add = [row for row in logged(tmp_path) if row["event"] == "orchestrator"][1]
    assert (logged_add["choice"]["next"], logged_add["choice"]["new"]) == (
        "new", "Talk to Persian")
