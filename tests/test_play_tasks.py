"""A task list is played in one session, with the orchestrator choosing each task."""

import json

import pytest
from fakes import (
    Game,
    ScriptedModel,
    ScriptedOrchestrator,
    ScriptedReviewer,
    rows,
    votes,
)

from nima.knowledge import Entry
from nima.memory import Progress
from nima.orchestrator import Add, Choice, Cite, Explore, Reopen, Stall
from nima.play_tasks import play_tasks, read_tasks
from nima.review import Contradiction, Finding
from nima.session import Checkpoint

STAIRS = Finding("other", "The stairs look like a barred white tile.", "in dungeons",
                 "frames/000002.png", None)
TASKS = ("Find exit", "Talk to Granbull")


FIRST = (Cite("attempt", 1),)


def run(tmp_path, model, reviewer, orchestrator=None, tasks=TASKS, **options):
    options.setdefault("limit", 2)
    return play_tasks(Game(), tasks, model, reviewer, orchestrator or ScriptedOrchestrator(),
                      Checkpoint(b"state"), tmp_path / "run", **options)


def logged(tmp_path):
    return rows(tmp_path / "run/turns.jsonl")


def test_read_tasks_takes_one_task_per_line_and_skips_blank_lines(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("Find exit\n\n  Talk to Granbull  \n")
    assert read_tasks(path) == TASKS
    path.write_text("\n \n")
    with pytest.raises(ValueError, match="no tasks"):
        read_tasks(path)


def test_tasks_play_in_one_session_carrying_memory_and_the_previous_review(tmp_path):
    model = ScriptedModel(["A"], votes(False, True), notes=["Found: the exit is north."])
    reviewer = ScriptedReviewer()
    result = run(tmp_path, model, reviewer)
    assert result.ended == "none_chosen" and result.attempts == 2
    assert [(task.text, task.state) for task in result.tasks] == [
        ("Find exit", "done"), ("Talk to Granbull", "done")]
    _, first_of_second_task, _ = model.calls[2]
    assert first_of_second_task.notes == ()
    assert [recent.task for recent in first_of_second_task.memory] == ["Find exit"]
    previous = Progress("Find exit", "complete", "Scripted summary.", "Scripted evidence.")
    assert first_of_second_task.previous_task == previous
    assert [input.previous_task for input in reviewer.reviews] == [None, previous]


def test_the_orchestrator_sees_each_hand_off_and_the_attempt_that_just_ended(tmp_path):
    orchestrator = ScriptedOrchestrator()
    run(tmp_path, ScriptedModel(stop=votes(True, True)), ScriptedReviewer(), orchestrator)
    assert [input.last for input in orchestrator.inputs] == [None, 1, 2]
    assert [[task.state for task in input.tasks] for input in orchestrator.inputs] == [
        ["open", "open"], ["done", "open"], ["done", "done"]]
    calls = [row for row in logged(tmp_path) if row["event"] == "orchestrator"]
    assert [row["choice"]["next"] for row in calls] == [1, 2, None]
    sent = rows(tmp_path / "run/orchestrator_calls.jsonl")
    assert [row["response"] for row in sent] == [{"scripted": 1}, {"scripted": 2},
                                                 {"scripted": 3}]
    assert "Task 1 (done): Find exit" in sent[2]["input"]


def test_a_stalled_task_is_skipped_and_the_run_ends_when_none_is_open(tmp_path):
    stall = Choice("No money.", Stall(1, "Money is 0.", FIRST, "missing"), 2, "", None)
    orchestrator = ScriptedOrchestrator([Choice("Start.", None, 1, "", None), stall])
    result = run(tmp_path, ScriptedModel(stop=votes(True)), ScriptedReviewer(
        verdicts=["incomplete", "complete"]), orchestrator)
    assert [(task.state, task.reason) for task in result.tasks] == [
        ("stalled", "Money is 0."), ("done", "")]
    assert result.ended == "none_chosen"
    saved = json.loads((tmp_path / "run/tasks.json").read_text())
    assert [task["state"] for task in saved["tasks"]] == ["stalled", "done"]
    assert "| Find exit | stalled: Money is 0. | 1 |" in (tmp_path / "run/report.md").read_text()


def test_returning_to_a_task_restores_its_last_progress(tmp_path):
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete", "complete"])
    orchestrator = ScriptedOrchestrator([Choice("Start.", None, 1, "", None),
                                         Choice("Other first.", None, 2, "", None),
                                         Choice("Back.", None, 1, "", None)])
    result = run(tmp_path, model, reviewer, orchestrator, limit=1)
    assert [task.state for task in result.tasks] == ["done", "done"]
    _, back, _ = model.calls[2]
    assert back.task == "Find exit"
    assert back.progress == Progress("Find exit", "incomplete", "Scripted summary.",
                                     "Scripted evidence.")


def test_a_capped_task_reopened_after_a_newer_attempt_gets_its_attempts_again(tmp_path):
    reviewer = ScriptedReviewer(verdicts=["incomplete"] * 3 + ["complete", "complete"])
    reopen = Choice("Granbull talked.", Reopen(1, "Attempt 4.", (Cite("attempt", 4),)), 1, "", None)
    orchestrator = ScriptedOrchestrator([Choice("Go.", None, 1, "", None)] * 3
                                        + [Choice("Next.", None, 2, "", None), reopen])
    result = run(tmp_path, ScriptedModel(["A"]), reviewer, orchestrator, limit=1)
    assert orchestrator.inputs[3].tasks[0].state == "capped"
    assert [task.state for task in result.tasks] == ["done", "done"]
    assert result.attempts == 5 and result.tasks[0].reason == "Attempt 4."


def test_reopening_with_nothing_newer_than_the_stall_is_refused(tmp_path):
    stall = Choice("No money.", Stall(1, "Money is 0.", FIRST, "missing"), 2, "", None)
    reopen = Choice("Try again.", Reopen(1, "Again.", (Cite("attempt", 1),)), 1, "", None)
    result = run(tmp_path, ScriptedModel(stop=votes(True)), ScriptedReviewer(
        verdicts=["incomplete", "incomplete"]),
        ScriptedOrchestrator([Choice("Go.", None, 1, "", None), stall, reopen, reopen]))
    assert result.ended == "error"
    assert "must cite an attempt after 1 or an entry after 0" in result.error


def test_a_task_that_keeps_stopping_is_capped_after_its_attempts(tmp_path):
    result = run(tmp_path, ScriptedModel(stop=votes(True)), ScriptedReviewer(
        verdicts=["incomplete"] * 3), tasks=("Find exit",))
    assert (result.tasks[0].state, len(result.tasks[0].hand_offs)) == ("capped", 3)
    assert result.ended == "none_chosen"


def test_a_limit_below_one_is_refused(tmp_path):
    with pytest.raises(ValueError, match="must be positive"):
        run(tmp_path, ScriptedModel(), ScriptedReviewer(), limit=0)


def test_a_rule_broken_twice_ends_the_run_in_error_without_changing_the_list(tmp_path):
    stall = Choice("Uncited.", Stall(1, "No reason shown.", (), "missing"), None, "", None)
    result = run(tmp_path, ScriptedModel(stop=votes(True)), ScriptedReviewer(
        verdicts=["incomplete"]),
        ScriptedOrchestrator([Choice("Go.", None, 1, "", None), stall, stall]))
    assert result.ended == "error" and "must cite" in result.error
    assert result.tasks[0].state == "open"
    errors = [row for row in logged(tmp_path) if row["event"] == "orchestrator"][-2:]
    assert all(row["choice"] is None and "must cite" in row["error"] for row in errors)


def test_a_broken_rule_is_asked_again_with_the_rule(tmp_path):
    uncited = Choice("Uncited.", Stall(1, "No reason shown.", (), "missing"), None, "", None)
    cited = Choice("Cited.", Stall(1, "Money is 0.", FIRST, "missing"), None, "", None)
    orchestrator = ScriptedOrchestrator([Choice("Go.", None, 1, "", None), uncited, cited])
    result = run(tmp_path, ScriptedModel(stop=votes(True)), ScriptedReviewer(
        verdicts=["incomplete"]), orchestrator, tasks=("Find exit",))
    assert (result.ended, result.tasks[0].state) == ("none_chosen", "stalled")
    assert orchestrator.inputs[1].rejected is None
    assert orchestrator.inputs[2].rejected == "stall must cite what shows it"
    calls = rows(tmp_path / "run/orchestrator_calls.jsonl")
    assert "Your last answer was rejected: stall must cite" in calls[2]["input"]


def test_an_orchestrator_failure_ends_the_run_before_any_attempt(tmp_path):
    result = run(tmp_path, ScriptedModel(), ScriptedReviewer(),
                 ScriptedOrchestrator(error=RuntimeError("down")))
    assert (result.ended, result.attempts) == ("error", 0)
    assert result.error == "RuntimeError: down"


def test_the_run_ends_after_its_attempt_cap(tmp_path):
    result = run(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(verdicts=["incomplete"] * 9),
                 max_run_attempts=2)
    assert (result.ended, result.attempts) == ("attempt_cap", 2)


def test_a_review_error_ends_the_run(tmp_path):
    result = run(tmp_path, ScriptedModel(["A"]), ScriptedReviewer(error=RuntimeError("x")))
    assert result.ended == "error" and result.error == "review error: RuntimeError: x"
    assert len(result.tasks[0].hand_offs) == 1
    assert "Ended: error (review error: RuntimeError: x)" in (
        tmp_path / "run/report.md").read_text()


def test_a_model_error_ends_the_run(tmp_path):
    model = ScriptedModel(["A"], votes(False, True), error=RuntimeError("down"))
    result = run(tmp_path, model, ScriptedReviewer())
    assert result.ended == "error" and result.error == "model error: RuntimeError: down"
    assert len(result.tasks[0].hand_offs) == 1 and result.tasks[0].state == "open"


def test_the_report_lists_each_task_and_its_attempts(tmp_path):
    result = run(tmp_path, ScriptedModel(["A"]),
                 ScriptedReviewer(verdicts=["incomplete", "complete", "incomplete"]))
    assert [task.state for task in result.tasks] == ["done", "capped"]
    report = (tmp_path / "run/report.md").read_text()
    assert "| Find exit | done | 2 | 4 |" in report
    assert "| Talk to Granbull | capped | 3 | 6 |" in report
    saved = json.loads((tmp_path / "run/tasks.json").read_text())
    assert [len(task["hand_offs"]) for task in saved["tasks"]] == [2, 3]
    assert saved["tasks"][0]["hand_offs"][1]["review"]["verdict"] == "complete"


def test_a_run_starts_with_loaded_entries_and_carries_what_it_learns(tmp_path):
    loaded = Entry("mechanic", "A opens doors.", "", "runs/earlier", "Open", 3,
                   "frames/000009.png", None)
    model = ScriptedModel(stop=votes(True, True))
    orchestrator = ScriptedOrchestrator()
    result = run(tmp_path, model, ScriptedReviewer([STAIRS]), orchestrator,
                 knowledge="# Game facts", learned=(loaded,))
    assert [task.state for task in result.tasks] == ["done", "done"]
    first, second = (context.knowledge for _, context, _ in model.calls)
    assert first.startswith("# Game facts\n\n# Learned in play")
    assert "- (entry 1) A opens doors." in first and STAIRS.text not in first
    assert STAIRS.text in second
    assert [input.entries for input in orchestrator.inputs] == [(1,), (1, 2), (1, 2)]
    assert [row["run"] for row in rows(tmp_path / "run/knowledge.jsonl")] == [
        "runs/earlier", str((tmp_path / "run").resolve())]
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["entries_loaded"] == 1 and config["run"]["kind"] == "task_list"


def test_a_contradicted_entry_leaves_the_next_attempt_and_is_logged_retracted(tmp_path):
    loaded = Entry("mechanic", "A opens doors.", "", "runs/earlier", "Open", 3,
                   "frames/000009.png", None)
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"],
                                contradicted=[Contradiction(1, "A did nothing at the door.")])
    run(tmp_path, model, reviewer, tasks=("Find exit",), learned=(loaded,))
    assert ["A opens doors." in context.knowledge for _, context, _ in model.calls] == [
        True, True, False, False]
    first, second = reviewer.reviews
    assert (first.entries, second.entries) == ((1,), ())
    assert rows(tmp_path / "run/knowledge.jsonl")[1:] == [
        {"entry": 1, "evidence": "A did nothing at the door.",
         "run": str((tmp_path / "run").resolve()), "task": "Find exit", "attempt": 1}]


def test_a_review_contradicting_an_entry_it_was_not_shown_ends_the_run_in_error(tmp_path):
    reviewer = ScriptedReviewer(verdicts=["incomplete"],
                                contradicted=[Contradiction(2, "Not shown.")])
    result = run(tmp_path, ScriptedModel(["A"]), reviewer, tasks=("Find exit",), limit=1)
    assert result.ended == "error" and "contradicted entries not shown" in result.error
    assert rows(tmp_path / "run/knowledge.jsonl") == []


def test_the_actor_gets_the_guidance_chosen_with_its_task_until_the_next_choice(tmp_path):
    model = ScriptedModel(["A"])
    orchestrator = ScriptedOrchestrator([
        Choice("Go.", None, 1, "The shop is west of the plaza.", None),
        Choice("Again.", None, 1, "", None)])
    reviewer = ScriptedReviewer(verdicts=["incomplete", "complete"])
    run(tmp_path, model, reviewer, orchestrator, tasks=("Find exit",), limit=1)
    assert [context.guidance for _, context, _ in model.calls] == [
        "The shop is west of the plaza.", ""]
    assert [input.guidance for input in reviewer.reviews] == ["The shop is west of the plaza.", ""]


def test_an_added_task_is_played_and_written_to_the_task_list(tmp_path):
    added = Choice("Persian holds the money.", Add("Talk to Persian", "Attempt 1 shows him.",
                                                   (Cite("attempt", 1),)), 2, "", None)
    orchestrator = ScriptedOrchestrator([Choice("Go.", None, 1, "", None), added])
    result = run(tmp_path, ScriptedModel(stop=votes(True)),
                 ScriptedReviewer(verdicts=["incomplete", "complete", "complete"]), orchestrator,
                 tasks=("Store money",))
    assert [(task.text, task.state, task.origin) for task in result.tasks] == [
        ("Store money", "done", "given"), ("Talk to Persian", "done", "added")]
    saved = json.loads((tmp_path / "run/tasks.json").read_text())
    assert saved["tasks"][1]["cites"] == [{"kind": "attempt", "number": 1}]
    logged_add = [row for row in logged(tmp_path) if row["event"] == "orchestrator"][1]
    assert logged_add["choice"]["update"]["task"] == 2


def test_the_actor_and_its_review_read_only_the_entries_chosen_for_the_task(tmp_path):
    learned = tuple(Entry("other", f"Fact {number}.", "", "runs/earlier", "Old", 1,
                          "frames/000001.png", None) for number in range(1, 33))
    model = ScriptedModel(stop=votes(True))
    reviewer = ScriptedReviewer(verdicts=["complete"])
    orchestrator = ScriptedOrchestrator([Choice("Go.", None, 1, "", (2, 7))])
    play_tasks(Game(), ("Find exit",), model, reviewer, orchestrator, Checkpoint(b"state"),
               tmp_path / "run", limit=2, learned=learned)
    knowledge = model.calls[0][1].knowledge
    assert "- (entry 2) Fact 2." in knowledge and "- (entry 7) Fact 7." in knowledge
    assert "Fact 3." not in knowledge
    assert len(reviewer.reviews[0].entries) == 32  # the review reads every entry
    assert len(orchestrator.inputs[0].entries) == 32


def test_an_entry_a_task_learned_stays_with_its_next_attempts_whatever_is_chosen(tmp_path):
    learned = tuple(Entry("other", f"Fact {number}.", "", "runs/earlier", "Old", 1,
                          "frames/000001.png", None) for number in range(1, 32))
    model = ScriptedModel(["A"])
    reviewer = ScriptedReviewer([STAIRS], verdicts=["incomplete", "complete"])
    orchestrator = ScriptedOrchestrator([Choice("Go.", None, 1, "", (2,)),
                                         Choice("Again.", None, 1, "", (2,))])
    play_tasks(Game(), ("Find exit",), model, reviewer, orchestrator, Checkpoint(b"state"),
               tmp_path / "run", limit=1, learned=learned)
    assert "- (entry 32)" not in model.calls[0][1].knowledge
    assert f"- (entry 32) in dungeons: {STAIRS.text}" in model.calls[1][1].knowledge
    assert "Fact 3." not in model.calls[1][1].knowledge


def test_a_run_whose_last_allowed_attempt_ends_every_task_says_none_is_open(tmp_path):
    result = run(tmp_path, ScriptedModel(stop=votes(True)), ScriptedReviewer(),
                 tasks=("Find exit",), max_run_attempts=1)
    assert result.ended == "none_open"


def test_an_exploration_finds_a_lead_and_the_task_set_aside_is_reopened(tmp_path):
    stall = Choice("No shop.", Stall(1, "No shop seen.", FIRST, "no_lead"), Explore(), "", None)
    reopen = Choice("A buyer.", Reopen(1, "Attempt 2 found a buyer.", (Cite("attempt", 2),)),
                    1, "", None)
    model = ScriptedModel(stop=votes(True))
    result = run(tmp_path, model, ScriptedReviewer(verdicts=["incomplete", "complete",
                                                             "complete"]),
                 ScriptedOrchestrator([Choice("Go.", None, 1, "", None), stall, reopen]),
                 tasks=("Buy a berry",))
    assert [(task.origin, task.state) for task in result.tasks] == [
        ("given", "done"), ("explore", "done")]
    assert model.calls[1][1].task.startswith("Explore to find leads for tasks that were set")
    assert result.ended == "none_chosen"


class ExplorationFinds(ScriptedReviewer):
    """Finds the stairs only in the second review, the exploration's."""

    def review(self, input):
        self.findings = (STAIRS,) if len(self.reviews) == 1 else ()
        return super().review(input)


def test_a_reopened_task_reads_the_entries_its_cited_exploration_learned(tmp_path):
    learned = tuple(Entry("other", f"Fact {number}.", "", "runs/earlier", "Old", 1,
                          "frames/000001.png", None) for number in range(1, 32))
    model = ScriptedModel(stop=votes(True))
    stall = Choice("No shop.", Stall(1, "No shop seen.", FIRST, "no_lead"), Explore(), "", (2,))
    reopen = Choice("Shop.", Reopen(1, "Seen.", (Cite("attempt", 2),)), 1, "", (2,))
    orchestrator = ScriptedOrchestrator([Choice("Go.", None, 1, "", (2,)), stall, reopen])
    reviewer = ExplorationFinds(verdicts=["incomplete", "complete", "complete"])
    play_tasks(Game(), ("Buy a berry",), model, reviewer, orchestrator, Checkpoint(b"state"),
               tmp_path / "run", limit=2, learned=learned)
    assert f"- (entry 32) in dungeons: {STAIRS.text}" in model.calls[-1][1].knowledge
    explore_row = [row for row in logged(tmp_path) if row["event"] == "orchestrator"][1]
    assert (explore_row["choice"]["next"], explore_row["choice"]["exploration"]) == (
        "explore", 2)
