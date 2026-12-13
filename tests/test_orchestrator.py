"""The task list's rules and the chat orchestrator's request and answer."""

import io
import json

import pytest

from nima import chat
from nima.attempt import Attempt, HandOff
from nima.chat import ChatSettings, InvalidAnswer
from nima.orchestrator import (
    GUIDANCE_LENGTH,
    INSTRUCTIONS,
    MAX_IDLE_EXPLORATIONS,
    REJECTION_SHOWN,
    RETRIEVE_ABOVE,
    RETRIEVE_MAX,
    ChatOrchestrator,
    Choice,
    Explore,
    NewTask,
    OrchestratorError,
    OrchestratorInput,
    RuleBreak,
    SetAside,
    TaskList,
    orchestrate,
    render,
)
from nima.review import Review

SETTINGS = ChatSettings("http://endpoint/v1/chat/completions", "vendor/model", "TEST_KEY")


def hand_off(number, ended="limit", verdict="incomplete", reasoning=None):
    outcome = "stuck" if ended == "stop" else None
    return HandOff(Attempt(number, "Buy a berry", ended, outcome, 5, 5, None, 1.0, reasoning),
                   Review(f"Summary {number}.", verdict, f"Evidence {number}.", (), ()))


def played(*hand_offs, texts=("Buy a berry", "Store money")):
    tasks = TaskList(texts)
    for item in hand_offs:
        tasks.record(1, item, max_attempts=3)
    return tasks


def each_played(ended="limit"):
    """Two open tasks with one attempt each."""
    tasks = played(hand_off(1, ended))
    tasks.record(2, hand_off(2, ended), max_attempts=3)
    return tasks


def asked(tasks, knowledge="", entries=(), last=None):
    return OrchestratorInput(tasks.tasks, knowledge, entries, last, tasks.explorations_left)


def choice(next, *set_aside, entries=None):
    return Choice("Why.", tuple(SetAside(id, "missing", "Money is 0.") for id in set_aside),
                  next, "", entries)


def test_the_operator_gives_edits_and_removes_tasks():
    tasks = TaskList()
    assert tasks.give(" Buy a berry ").text == "Buy a berry"
    with pytest.raises(ValueError, match="already in the list"):
        tasks.give("buy a berry.")
    with pytest.raises(ValueError, match="needs text"):
        tasks.give("  ")
    tasks.give("Store money")
    for number in (1, 2, 3):
        tasks.record(1, hand_off(number), max_attempts=3)
    edited = tasks.edit(1, "Buy an Oran Berry")
    assert (edited.text, edited.state, edited.reason) == (
        "Buy an Oran Berry", "open", "edited by the operator")
    tasks.record(1, hand_off(4), max_attempts=3)
    assert tasks.task(1).state == "open"  # its attempts count from the edit
    assert tasks.remove(1).text == "Buy an Oran Berry"
    assert [task.id for task in tasks.tasks] == [2]
    with pytest.raises(ValueError, match="no task 1"):
        tasks.remove(1)
    assert tasks.give("Talk to Persian").id == 3  # a removed task's id isn't used again


def test_the_operator_cannot_edit_an_exploration():
    tasks = played(hand_off(1), texts=("Buy a berry",))
    id = tasks.apply(Choice("x", (SetAside(1, "no_lead", "No shop."),), Explore(), "", None), ())
    with pytest.raises(ValueError, match="exploration"):
        tasks.edit(id, "Go west")


def test_a_complete_review_makes_a_task_done_and_its_third_attempt_sets_it_aside():
    tasks = played(hand_off(1), hand_off(2))
    assert tasks.task(1).state == "open"
    tasks.record(1, hand_off(3), max_attempts=3)
    assert (tasks.task(1).state, tasks.task(1).blocker, tasks.task(1).reason) == (
        "set_aside", "no_lead", "capped after 3 attempts")
    tasks.record(2, hand_off(4, verdict="complete"), max_attempts=3)
    assert tasks.task(2).state == "done"


def test_only_an_open_task_takes_a_hand_off():
    tasks = played(hand_off(1), hand_off(2), hand_off(3))
    with pytest.raises(ValueError, match="not open"):
        tasks.record(1, hand_off(4), max_attempts=3)


def test_a_hand_off_without_a_review_leaves_the_state():
    tasks = played()
    tasks.record(1, HandOff(hand_off(1).attempt, None), max_attempts=1)
    assert tasks.task(1).state == "open"


def test_set_aside_names_open_tasks_and_next_any_task_not_done():
    tasks = played(hand_off(1, verdict="complete"))
    with pytest.raises(RuleBreak, match="task 1 is done"):
        tasks.check(choice(2, 1), entries=())
    with pytest.raises(RuleBreak, match="task 1 is done, so next can't choose it"):
        tasks.check(choice(1), entries=())
    with pytest.raises(RuleBreak, match="no task 9"):
        tasks.check(choice(9), entries=())


def test_a_task_set_aside_and_chosen_in_one_answer_is_played_and_stays_open():
    tasks = each_played()
    assert tasks.apply(choice(1, 1, 2), entries=()) == 1
    assert tasks.task(1).state == "open"
    assert (tasks.task(2).state, tasks.task(2).blocker, tasks.task(2).reason) == (
        "set_aside", "missing", "Money is 0.")


def test_choosing_a_task_set_aside_opens_it_with_its_attempts_ahead():
    tasks = played(hand_off(1), hand_off(2), hand_off(3))
    assert tasks.task(1).state == "set_aside"
    tasks.apply(choice(1), entries=())
    task = tasks.task(1)
    assert (task.state, task.reason, task.opened_at) == ("open", "", 3)
    tasks.record(1, hand_off(4), max_attempts=3)
    assert tasks.task(1).state == "open"


def test_only_a_task_played_since_it_was_opened_is_set_aside(monkeypatch):
    tasks = played(hand_off(1))
    with pytest.raises(RuleBreak, match="task 2 has no attempt since it was opened"):
        tasks.check(choice(1, 2), entries=())
    sent = []
    answering(monkeypatch, answer("task 2"), sent)
    ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["set_aside"]["items"]["properties"]["task"]["enum"] == ["task 1"]
    assert schema["required"][:4] == ["reasoning", "next", "new", "set_aside"]


def test_no_next_task_is_allowed_only_once_no_task_is_open():
    tasks = each_played()
    with pytest.raises(RuleBreak, match="task 2 is open: choose it, or set it aside first"):
        tasks.check(choice(None, 1), entries=())
    assert tasks.apply(choice(None, 1, 2), entries=()) is None
    assert {task.state for task in tasks.tasks} == {"set_aside"}


def test_a_choice_that_breaks_a_rule_changes_nothing():
    tasks = played()
    with pytest.raises(RuleBreak):
        tasks.apply(choice(None, 1), entries=())
    assert {task.state for task in tasks.tasks} == {"open"}


def test_a_new_task_is_added_open_and_played():
    tasks = played(hand_off(1))
    id = tasks.apply(Choice("Seen.", (), NewTask("Talk to Persian at the bank"), "", None), ())
    task = tasks.task(id)
    assert (id, task.text, task.state, task.origin) == (
        3, "Talk to Persian at the bank", "open", "added")
    assert "Task 3 (added, open): Talk to Persian" in render(asked(tasks, "", (), 1))


def test_a_new_task_must_have_new_text():
    tasks = played(hand_off(1))
    with pytest.raises(RuleBreak, match="already in the list"):
        tasks.check(Choice("x", (), NewTask("buy a berry."), "", None), entries=())


def test_a_task_progress_is_its_latest_review():
    tasks = played(hand_off(1), hand_off(2))
    progress = tasks.task(1).progress()
    assert (progress.task, progress.summary) == ("Buy a berry", "Summary 2.")
    assert tasks.task(2).progress() is None


def test_the_input_shows_each_attempt_in_a_line_and_only_the_latest_review():
    tasks = played(hand_off(1), hand_off(2, "stop", reasoning="Kecleon said I have no money."))
    tasks.apply(choice(2, 1), entries=())
    text = render(asked(tasks, "# Game facts", (), 2))
    assert text.startswith("# Game facts\n\n# Task list")
    assert "Task 1 (set aside, missing: Money is 0.): Buy a berry" in text
    assert "  Attempt 1: ran out of its actions. Review: incomplete." in text
    assert ("  Attempt 2: stopped as stuck after 5 actions: Kecleon said I have no money.. "
            "Review: incomplete." in text)
    assert "  Latest review: Summary 2.\n  Evidence: Evidence 2." in text
    assert "Summary 1." not in text
    assert "Task 2 (open): Store money\n  Not attempted yet." in text
    assert text.endswith("Attempt 2 just ended.")


def answering(monkeypatch, answer, sent):
    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        body = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]})
        return io.BytesIO(body.encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)


def answer(next="task 1", set_aside=(), new="", guidance="", **more):
    return {"reasoning": " Why. ", "set_aside": list(set_aside), "next": next, "new": new,
            "guidance": guidance, **more}


def test_the_chat_orchestrator_reads_a_choice_and_limits_labels_to_the_list(monkeypatch):
    sent = []
    answering(monkeypatch, answer("end", [{"task": "task 1", "blocker": "missing",
                                           "reason": " Money is 0. "},
                                          {"task": "task 2", "blocker": "no_lead",
                                           "reason": "No bank."}],
                                  guidance=" West. "), sent)
    tasks = each_played("stop")
    orchestrator = ChatOrchestrator(SETTINGS)
    assert orchestrator.choose(asked(tasks, "", (), 1)) == Choice(
        "Why.", (SetAside(1, "missing", "Money is 0."), SetAside(2, "no_lead", "No bank.")),
        None, "West.", None)
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["next"]["enum"] == [
        "task 1", "task 2", "new task", "explore", "end"]
    items = schema["properties"]["set_aside"]["items"]["properties"]
    assert items["task"]["enum"] == ["task 1", "task 2"]
    assert items["blocker"]["enum"] == ["missing", "no_lead"]
    assert schema["properties"]["guidance"]["maxLength"] == GUIDANCE_LENGTH
    assert orchestrator.last_response is not None


def test_the_schema_offers_no_done_task_and_no_set_aside_once_none_is_open(monkeypatch):
    sent = []
    answering(monkeypatch, answer("end"), sent)
    tasks = played(hand_off(1, verdict="complete"), texts=("Buy a berry",))
    ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["next"]["enum"] == ["new task", "end"]
    assert schema["properties"]["set_aside"]["maxItems"] == 0


def test_the_chat_orchestrator_reads_a_new_task(monkeypatch):
    answering(monkeypatch, answer("new task", new=" Talk to Persian "), [])
    choice = ChatOrchestrator(SETTINGS).choose(asked(played(hand_off(1)), "", (), 1))
    assert choice.next == NewTask("Talk to Persian")


@pytest.mark.parametrize("bad", [
    {"reasoning": "x", "next": "task 1", "guidance": ""},
    answer(next=1),
    answer(guidance=["x"]),
    answer(guidance="x" * (GUIDANCE_LENGTH + 1)),
    answer(set_aside=[{"task": "task 1"}]),
    answer(set_aside=[{"task": "attempt 1", "reason": "x"}]),
    answer(next="new task"),
    answer(next="task 1", new="Talk to Persian"),
])
def test_a_malformed_answer_is_rejected(monkeypatch, bad):
    answering(monkeypatch, bad, [])
    with pytest.raises(InvalidAnswer, match="must|new holds"):
        ChatOrchestrator(SETTINGS).choose(asked(played(), "", (), None))


def test_an_answer_that_breaks_a_rule_becomes_an_orchestrator_error(monkeypatch):
    answering(monkeypatch, answer("end"), [])
    tasks = played(hand_off(1, "stop"))
    result = orchestrate(ChatOrchestrator(SETTINGS), tasks, asked(tasks, "", (), 1))
    assert isinstance(result, OrchestratorError) and "task 1 is open" in result.message


MANY = tuple(range(1, RETRIEVE_ABOVE + 2))


def test_entries_are_chosen_only_above_the_threshold_and_at_most_retrieve_max():
    tasks = played(hand_off(1))
    with pytest.raises(RuleBreak, match="only above"):
        tasks.check(choice(1, entries=(1,)), entries=(1,))
    with pytest.raises(RuleBreak, match="at most"):
        tasks.check(choice(1, entries=MANY[:RETRIEVE_MAX + 1]), entries=MANY)
    with pytest.raises(RuleBreak, match=r"entries \[99\] are not shown"):
        tasks.check(choice(1, entries=(99,)), entries=MANY)
    with pytest.raises(RuleBreak, match="choose the entries the actor reads"):
        tasks.check(choice(1), entries=MANY)
    tasks.check(choice(1, entries=(3, 5)), entries=MANY)


def test_above_the_threshold_the_answer_must_choose_entries(monkeypatch):
    sent = []
    answering(monkeypatch, answer(entries=["entry 5", "entry 3", "entry 5"]), sent)
    tasks = played()
    assert ChatOrchestrator(SETTINGS).choose(asked(tasks, "", MANY, None)).entries == (5, 3)
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert "entries" in schema["required"]
    assert schema["properties"]["entries"]["maxItems"] == RETRIEVE_MAX
    with pytest.raises(InvalidAnswer, match="must have the fields"):
        ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (1,), None))


def explore(*set_aside, blocker="no_lead"):
    return Choice("Nothing to play.",
                  tuple(SetAside(id, blocker, "No shop seen.") for id in set_aside),
                  Explore(), "", None)


def test_exploring_adds_a_one_attempt_task_for_the_tasks_set_aside():
    tasks = played(hand_off(1), texts=("Buy a berry",))
    with pytest.raises(RuleBreak, match="task 1 is open: choose it, or set it aside first"):
        tasks.check(explore(), entries=())
    with pytest.raises(RuleBreak, match='tasks set aside as "no_lead"'):
        tasks.check(explore(1, blocker="missing"), entries=())
    id = tasks.apply(explore(1), entries=())
    task = tasks.task(id)
    assert (id, task.origin, task.state) == (2, "explore", "open")
    assert "'Buy a berry' (No shop seen.)" in task.text
    tasks.record(2, hand_off(2), max_attempts=3)
    assert (tasks.task(2).state, tasks.task(2).reason) == (
        "set_aside", "explorations are played once")
    with pytest.raises(RuleBreak, match="task 2 is an exploration, so next can't choose it"):
        tasks.check(choice(2), entries=())
    text = render(asked(tasks, "", (), 2))
    assert "Task 2 (exploration, set aside: explorations are played once): Explore" in text


def test_explorations_in_a_row_are_limited_until_a_task_is_reopened():
    tasks = played(hand_off(1), texts=("Buy a berry",))
    tasks.apply(explore(1), entries=())
    tasks.record(2, hand_off(2), max_attempts=3)
    tasks.apply(explore(), entries=())
    tasks.record(3, hand_off(3), max_attempts=3)
    assert tasks.explorations_left == 0
    with pytest.raises(RuleBreak, match="2 explorations in a row"):
        tasks.check(explore(), entries=())
    tasks.apply(choice(1), ())
    assert tasks.explorations_left == MAX_IDLE_EXPLORATIONS


def test_the_schema_offers_explore_while_explorations_are_left(monkeypatch):
    sent = []
    answering(monkeypatch, answer("explore"), sent)
    choice = ChatOrchestrator(SETTINGS).choose(asked(played(hand_off(1)), "", (), 1))
    assert choice.next == Explore()
    assert "explore" in sent[0]["response_format"]["json_schema"]["schema"]["properties"][
        "next"]["enum"]


class FailsOnce:
    """Raises ``error`` on its first call, then returns ``choice``."""

    last_response = None

    def __init__(self, error, choice):
        self.error, self.choice, self.inputs = error, choice, []

    def choose(self, input):
        self.inputs.append(input)
        if len(self.inputs) == 1:
            raise self.error
        return self.choice


def test_an_invalid_answer_is_asked_again_with_why_and_other_failures_are_not():
    tasks = played()
    orchestrator = FailsOnce(InvalidAnswer("exhausted max_tokens " + "x" * 1000), choice(1))
    assert orchestrate(orchestrator, tasks, asked(tasks)) == orchestrator.choice
    assert orchestrator.inputs[1].rejected.startswith("exhausted max_tokens")
    assert len(orchestrator.inputs[1].rejected) == REJECTION_SHOWN
    for error in (OSError("down"), ValueError("no choices")):
        failing = FailsOnce(error, choice(1))
        assert orchestrate(failing, tasks, asked(tasks)) == OrchestratorError(
            f"{type(error).__name__}: {error}")
        assert len(failing.inputs) == 1


def test_a_new_task_gets_something_missing_only_by_selling_an_item_held_several_times():
    assert ("never a way to get something missing, except selling an item the reviews or "
            "entries show the team holds several of" in " ".join(INSTRUCTIONS.split()))


def test_a_step_of_a_listed_task_is_played_as_that_task_and_end_waits_for_explore():
    text = " ".join(INSTRUCTIONS.split())
    assert "Never a step of a listed task or a narrower version of one" in text
    assert '"end" only when no task is open and the answer format doesn\'t offer "explore"' in text


def test_the_schema_offers_explore_only_for_a_task_that_lacks_a_lead(monkeypatch):
    sent = []
    answering(monkeypatch, answer("end"), sent)
    tasks = played(hand_off(1), texts=("Buy a berry",))
    tasks.apply(choice(None, 1), entries=())  # set aside as missing money
    ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    assert sent[0]["response_format"]["json_schema"]["schema"]["properties"]["next"][
        "enum"] == ["task 1", "new task", "end"]


def test_a_task_set_aside_may_be_named_again_with_a_new_reason():
    tasks = each_played()
    tasks.apply(choice(2, 1), entries=())
    assert tasks.task(1).state == "set_aside"
    tasks.apply(Choice("x", (SetAside(1, "no_lead", "No shop seen."),), 2, "", None), ())
    assert (tasks.task(1).state, tasks.task(1).blocker, tasks.task(1).reason) == (
        "set_aside", "no_lead", "No shop seen.")


def test_the_schema_offers_explore_only_once_a_task_was_played(monkeypatch):
    sent = []
    answering(monkeypatch, answer("task 1"), sent)
    ChatOrchestrator(SETTINGS).choose(asked(played(), "", (), None))
    assert "explore" not in sent[0]["response_format"]["json_schema"]["schema"]["properties"][
        "next"]["enum"]


def test_an_open_task_is_chosen_or_set_aside_before_exploring():
    tasks = each_played()
    tasks.apply(choice(2, 1), entries=())
    tasks.apply(Choice("x", (SetAside(1, "no_lead", "No shop seen."),), 2, "", None), ())
    with pytest.raises(RuleBreak, match="task 2 is open"):
        tasks.check(explore(), entries=())
    assert tasks.task(tasks.apply(explore(2), entries=())).origin == "explore"


def test_the_orchestrator_does_not_add_back_a_task_the_operator_removed():
    tasks = played(hand_off(1))
    tasks.remove(2)
    with pytest.raises(RuleBreak, match="the operator removed the task 'store money'"):
        tasks.check(Choice("x", (), NewTask("store money"), "", None), entries=())
    assert tasks.give("Store money").id == 3  # the operator may give it again
