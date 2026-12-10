"""The task list's rules and the chat orchestrator's request and answer."""

import io
import json

import pytest

from nima import chat
from nima.attempt import Attempt, HandOff
from nima.chat import ChatSettings, InvalidAnswer
from nima.orchestrator import (
    INSTRUCTIONS,
    MAX_IDLE_EXPLORATIONS,
    REJECTION_SHOWN,
    RETRIEVE_ABOVE,
    RETRIEVE_MAX,
    Abandon,
    Add,
    ChatOrchestrator,
    Choice,
    Cite,
    Explore,
    OrchestratorError,
    OrchestratorInput,
    Reopen,
    RuleBreak,
    Stall,
    TaskList,
    can_add,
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
        tasks.record(1, item, max_attempts=3, newest_entry=0)
    return tasks


def asked(tasks, knowledge="", entries=(), last=None):
    return OrchestratorInput(tasks.tasks, knowledge, entries, last, tasks.explorations_left)


FIRST = (Cite("attempt", 1),)


def stall(task=1, cites=FIRST, next=2):
    return Choice("Why.", Stall(task, "Money is 0.", cites, "missing"), next, "", None)


def test_the_operator_gives_edits_and_removes_tasks():
    tasks = TaskList()
    assert tasks.give(" Buy a berry ").text == "Buy a berry"
    with pytest.raises(ValueError, match="already in the list"):
        tasks.give("buy a berry.")
    with pytest.raises(ValueError, match="needs text"):
        tasks.give("  ")
    for number in (1, 2, 3):
        tasks.record(1, hand_off(number), max_attempts=3, newest_entry=0)
    edited = tasks.edit(1, "Buy an Oran Berry")
    assert (edited.text, edited.state, edited.reason) == (
        "Buy an Oran Berry", "open", "edited by the operator")
    tasks.record(1, hand_off(4), max_attempts=3, newest_entry=0)
    assert tasks.task(1).state == "open"  # its attempts count from the edit
    removed = tasks.remove(1)
    assert (removed.state, removed.reason) == ("abandoned", "removed by the operator")
    with pytest.raises(ValueError, match="already abandoned"):
        tasks.remove(1)


def test_the_operator_cannot_edit_an_exploration():
    tasks = played(hand_off(1), hand_off(2), hand_off(3), texts=("Buy a berry",))
    tasks.apply(Choice("Why.", None, Explore(), "", None), entries=())
    with pytest.raises(ValueError, match="exploration"):
        tasks.edit(2, "Walk west")


def test_a_complete_review_makes_a_task_done_and_its_third_attempt_caps_it():
    assert played(hand_off(1, verdict="complete")).task(1).state == "done"
    assert played(hand_off(1), hand_off(2)).task(1).state == "open"
    assert played(hand_off(1), hand_off(2), hand_off(3)).task(1).state == "capped"
    assert played(hand_off(1, "stop"), hand_off(2, "stop"), hand_off(3, "stop")).task(
        1).state == "capped"


def test_only_an_open_task_takes_a_hand_off():
    tasks = played(hand_off(1, verdict="complete"))
    with pytest.raises(ValueError, match="task 1 is done, not open"):
        tasks.record(1, hand_off(2), max_attempts=3, newest_entry=0)


def test_an_update_must_cite_an_attempt_of_the_run_or_a_shown_entry():
    tasks = played(hand_off(1, "stop"))
    with pytest.raises(ValueError, match="must cite"):
        tasks.check(stall(cites=()), entries=())
    with pytest.raises(ValueError, match="attempt 7 is not in this run"):
        tasks.check(stall(cites=(Cite("attempt", 7),)), entries=())
    with pytest.raises(ValueError, match="entry 2 is not in this run"):
        tasks.check(stall(cites=(Cite("entry", 2),)), entries=(1,))
    tasks.check(stall(cites=(Cite("entry", 1),)), entries=(1,))


def test_an_update_applies_only_to_a_task_in_a_state_it_changes():
    tasks = played(hand_off(1, verdict="complete"))
    for update in (Stall(1, "x", FIRST, "missing"), Abandon(1, "x", FIRST), Reopen(1, "x", FIRST)):
        with pytest.raises(ValueError, match="it is done"):
            tasks.check(Choice("Why.", update, None, "", None), entries=())
    with pytest.raises(ValueError, match="no task 3"):
        tasks.check(stall(task=3), entries=())


def test_the_next_task_must_be_open_once_the_update_applies():
    tasks = played(hand_off(1, "stop"))
    with pytest.raises(ValueError, match="task 1 is open and your update makes it stalled"):
        tasks.check(stall(next=1), entries=())
    tasks.apply(stall(next=2), entries=())
    with pytest.raises(ValueError, match="the next task must be open: task 1 is stalled"):
        tasks.check(Choice("Why.", None, 1, "", None), entries=())
    with pytest.raises(ValueError, match="task 5 is not in the list"):
        tasks.check(Choice("Why.", None, 5, "", None), entries=())


def test_a_new_task_is_chosen_only_with_the_add_that_creates_it():
    tasks = played(hand_off(1, "stop"))
    abandon = Abandon(1, "Never sold here.", FIRST)
    with pytest.raises(RuleBreak, match="no add: an answer makes one update, so add now"):
        tasks.check(Choice("Why.", abandon, 3, "", None), entries=())
    tasks.check(Choice("Why.", Add("Talk to Kecleon", "Seen.", FIRST), 3, "", None), entries=())
    tasks.apply(stall(next=2), entries=())
    with pytest.raises(RuleBreak, match='task 1 is stalled; to play the task your add creates, '
                                        'answer next "new task"'):
        tasks.check(Choice("Why.", Add("Talk to Kecleon", "Seen.", FIRST), 1, "", None), entries=())


def test_a_stall_says_what_a_capped_task_waits_for():
    tasks = played(hand_off(1), hand_off(2), hand_off(3), texts=("Buy a berry",))
    choice = Choice("Why.", Stall(1, "Money is 0.", FIRST, "missing"), None, "", None)
    tasks.apply(choice, entries=())
    assert (tasks.task(1).state, tasks.task(1).blocker) == ("stalled", "missing")
    with pytest.raises(RuleBreak, match="never for missing money"):
        tasks.check(Choice("Why.", None, Explore(), "", None), entries=())


def test_a_choice_that_breaks_a_rule_changes_nothing():
    tasks = played(hand_off(1, "stop"))
    with pytest.raises(ValueError):
        tasks.apply(stall(next=1), entries=())
    assert tasks.task(1).state == "open"


def test_a_reopen_must_cite_something_newer_than_the_set_aside():
    tasks = played(hand_off(1, "stop"))
    tasks.apply(stall(next=2), entries=(1,))
    tasks.record(2, hand_off(2, verdict="complete"), max_attempts=3, newest_entry=1)
    with pytest.raises(ValueError, match="an attempt after 1 or an entry after 0"):
        tasks.check(Choice("Why.", Reopen(1, "x", (Cite("attempt", 1),)), 1, "", None),
                    entries=(1,))
    tasks.apply(Choice("Why.", Reopen(1, "Store done.", (Cite("attempt", 2),)), 1, "", None),
                entries=(1,))
    assert (tasks.task(1).state, tasks.task(1).reason) == ("open", "Store done.")


def test_what_a_capped_task_s_last_attempt_found_can_reopen_it():
    tasks = TaskList(("Buy a berry",))
    for number, newest in ((1, 1), (2, 2), (3, 4)):
        tasks.record(1, hand_off(number), max_attempts=3, newest_entry=newest)
    with pytest.raises(RuleBreak, match="an attempt after 2 or an entry after 2"):
        tasks.check(Choice("Why.", Reopen(1, "x", (Cite("attempt", 2),)), 1, "", None),
                    entries=(1, 2, 3, 4))
    for cite in (Cite("attempt", 3), Cite("entry", 3)):
        tasks.check(Choice("Why.", Reopen(1, "Found Kecleon.", (cite,)), 1, "", None),
                    entries=(1, 2, 3, 4))


def test_a_reopened_task_is_capped_only_after_its_attempts_since():
    tasks = played(hand_off(1), hand_off(2), hand_off(3))
    tasks.record(2, hand_off(4, verdict="complete"), max_attempts=3, newest_entry=0)
    tasks.apply(Choice("Why.", Reopen(1, "x", (Cite("attempt", 4),)), 1, "", None), entries=())
    tasks.record(1, hand_off(5), max_attempts=3, newest_entry=0)
    assert tasks.task(1).state == "open"


def test_abandon_ends_a_stalled_task():
    tasks = played(hand_off(1, "stop"))
    tasks.apply(stall(), entries=())
    tasks.apply(Choice("Why.", Abandon(1, "Never sold here.", (Cite("attempt", 1),)), 2, "",
                       None),
                entries=())
    assert tasks.task(1).state == "abandoned"


def test_no_next_task_is_allowed_only_once_no_task_is_open():
    tasks = played(hand_off(1, "stop"), texts=("Buy a berry",))
    with pytest.raises(RuleBreak, match="task 1 is open: choose it, or stall or abandon it"):
        tasks.check(Choice("Done here.", None, None, "", None), entries=())
    tasks.check(stall(next=None), entries=())


def test_a_task_progress_is_its_latest_review():
    tasks = played(hand_off(1), hand_off(2))
    progress = tasks.task(1).progress()
    assert (progress.task, progress.summary) == ("Buy a berry", "Summary 2.")
    assert tasks.task(2).progress() is None


def test_the_input_shows_each_task_its_attempts_and_the_last_one():
    tasks = played(hand_off(1, "stop", reasoning="Kecleon said I have no money."))
    tasks.apply(stall(next=2), entries=())
    text = render(asked(tasks, "# Game facts", (), 1))
    assert text.startswith("# Game facts\n\n# Task list")
    assert ("Task 1 (stalled: Money is 0.; a reopen must cite an attempt after 1 or an entry "
            "after 0): Buy a berry") in text
    assert ("  Attempt 1: stopped as stuck after 5 actions: Kecleon said I have no money."
            in text)
    assert "    Review: incomplete. Summary 1." in text
    assert "Task 2 (open): Store money\n  Not attempted yet." in text
    assert text.endswith("Attempt 1 just ended.")


def answering(monkeypatch, answer, sent):
    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        body = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]})
        return io.BytesIO(body.encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)


def test_the_chat_orchestrator_reads_a_choice_and_limits_ids_to_the_list(monkeypatch):
    sent = []
    answering(monkeypatch, {"reasoning": " No money. ", "next": "end", "guidance": [], "update": {
        "kind": "stall", "task": "task 1", "reason": " Money is 0. ", "cites": ["attempt 1"],
        "blocker": "missing"}}, sent)
    tasks = played(hand_off(1, "stop"))
    orchestrator = ChatOrchestrator(SETTINGS)
    choice = orchestrator.choose(asked(tasks, "", (), 1))
    assert choice == Choice("No money.", Stall(1, "Money is 0.", FIRST, "missing"), None, "", None)
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["next"]["enum"] == [
        "task 1", "task 2", "new task", "explore", "end"]
    assert orchestrator.last_response is not None


def test_an_answer_that_breaks_a_rule_becomes_an_orchestrator_error(monkeypatch):
    answering(monkeypatch, {"reasoning": "Go.", "next": "task 1", "guidance": [], "update": {
        "kind": "stall", "task": "task 1", "reason": "x", "cites": [], "blocker": "missing"}}, [])
    tasks = played(hand_off(1, "stop"))
    result = orchestrate(ChatOrchestrator(SETTINGS), tasks,
                         asked(tasks, "", (), 1))
    assert isinstance(result, OrchestratorError) and "must cite" in result.message


@pytest.mark.parametrize("answer", [
    {"reasoning": "x", "next": 1, "update": None, "guidance": []},
    {"reasoning": "x", "next": "task 1", "guidance": []},
    {"reasoning": "x", "next": "task 1", "update": None, "guidance": [1]},
    {"reasoning": "x", "next": "task 1", "update": None, "guidance": ["x" * 201]},
    {"reasoning": "x", "next": "task 1", "update": None, "guidance": ["x"] * 5},
    {"reasoning": "x", "next": "task 1", "guidance": [], "update": {
        "kind": "add", "task": "task 1", "reason": "", "cites": []}},
    {"reasoning": "x", "next": "task 1", "guidance": [], "update": {
        "kind": "stall", "task": "task 1", "reason": "", "cites": ["turn 1"],
        "blocker": "missing"}},
])
def test_a_malformed_answer_is_rejected(monkeypatch, answer):
    answering(monkeypatch, answer, [])
    tasks = played()
    with pytest.raises(InvalidAnswer, match="must"):
        ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), None))


def test_the_answer_schema_offers_each_update_only_for_tasks_it_applies_to(monkeypatch):
    sent = []
    answering(monkeypatch, {"reasoning": "x", "next": "end", "guidance": [], "update": None}, sent)
    tasks = played(hand_off(1), hand_off(2), hand_off(3), texts=("Buy a berry", "Store money"))
    ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (4,), 3))
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    updates = {variant["properties"]["kind"]["enum"][0]: variant
               for variant in schema["properties"]["update"]["anyOf"] if "properties" in variant}
    assert {kind: variant["properties"]["task"]["enum"] for kind, variant in updates.items()
            if kind != "add"} == {"stall": ["task 1", "task 2"], "reopen": ["task 1"],
                                  "abandon": ["task 1", "task 2"]}
    assert updates["add"]["required"] == ["kind", "text", "reason", "cites"]
    cites = updates["stall"]["properties"]["cites"]
    assert cites["minItems"] == 1
    assert cites["items"]["enum"] == ["attempt 1", "attempt 2", "attempt 3", "entry 4"]
    assert schema["properties"]["next"]["enum"] == ["task 1", "task 2", "new task", "explore",
                                                    "end"]


def test_with_nothing_to_cite_the_schema_allows_no_update(monkeypatch):
    sent = []
    answering(monkeypatch, {"reasoning": "x", "next": "task 1", "guidance": [], "update": None},
              sent)
    tasks = played()
    ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), None))
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["update"]["anyOf"] == [{"type": "null"}]


def add(text, cites=FIRST, next=1):
    return Choice("Why.", Add(text, "Attempt 1 shows it.", cites), next, "", None)


def test_an_added_task_is_open_top_level_and_can_be_chosen_at_once():
    tasks = played(hand_off(1))
    tasks.apply(add("Talk to Persian at the bank", next=3), entries=())
    task = tasks.task(3)
    assert (task.text, task.state, task.origin, task.cites) == (
        "Talk to Persian at the bank", "open", "added", FIRST)
    assert "(open: Attempt 1 shows it.; added on attempt 1): Talk to Persian" in render(
        asked(tasks, "", (), 1))


def test_an_added_task_must_be_new_and_open_added_tasks_are_limited():
    tasks = played(hand_off(1))
    with pytest.raises(RuleBreak, match="already in the list"):
        tasks.check(add("buy a berry."), entries=())
    tasks.apply(add("Talk to Persian"), entries=())
    tasks.apply(add("Talk to Kecleon"), entries=())
    assert not can_add(tasks.tasks)
    with pytest.raises(RuleBreak, match="2 added tasks are already open"):
        tasks.check(add("Talk to Gulpin"), entries=())


def test_the_schema_drops_add_once_the_open_added_tasks_reach_the_limit(monkeypatch):
    sent = []
    answering(monkeypatch, {"reasoning": "x", "next": "end", "guidance": [], "update": None}, sent)
    tasks = played(hand_off(1))
    tasks.apply(add("Talk to Persian"), entries=())
    tasks.apply(add("Talk to Kecleon"), entries=())
    ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    kinds = [variant["properties"]["kind"]["enum"][0]
             for variant in schema["properties"]["update"]["anyOf"] if "properties" in variant]
    assert "add" not in kinds and "new task" not in schema["properties"]["next"]["enum"]


def test_the_chat_orchestrator_reads_an_added_task(monkeypatch):
    answering(monkeypatch, {"reasoning": "x", "next": "new task", "guidance": [], "update": {
        "kind": "add", "text": " Talk to Persian ", "reason": "Seen.", "cites": ["attempt 1"]}},
              [])
    tasks = played(hand_off(1))
    choice = ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    assert (choice.update, choice.next) == (Add("Talk to Persian", "Seen.", FIRST), 3)


def test_an_added_task_needs_text():
    with pytest.raises(RuleBreak, match="needs text"):
        played(hand_off(1)).check(add("  "), entries=())


def test_reopening_an_added_task_may_not_exceed_the_open_added_limit():
    tasks = played(hand_off(1))
    tasks.apply(add("Talk to Persian", next=3), entries=())
    tasks.record(3, hand_off(2), max_attempts=3, newest_entry=0)
    tasks.apply(Choice("No lead.", Stall(3, "No lead.", (Cite("attempt", 2),), "no_lead"), 1, "",
                       None), ())
    tasks.apply(add("Talk to Kecleon"), entries=())
    tasks.apply(add("Talk to Gulpin"), entries=())
    with pytest.raises(RuleBreak, match="more than 2 added tasks open"):
        tasks.check(Choice("x", Reopen(3, "x", (Cite("attempt", 2),)), None, "", None), entries=())


MANY = tuple(range(1, RETRIEVE_ABOVE + 2))


def test_entries_are_chosen_only_above_the_threshold_and_at_most_retrieve_max():
    tasks = played(hand_off(1))
    with pytest.raises(RuleBreak, match="only above"):
        tasks.check(Choice("x", None, 1, "", (1,)), entries=(1,))
    with pytest.raises(RuleBreak, match="at most"):
        tasks.check(Choice("x", None, 1, "", MANY[:RETRIEVE_MAX + 1]), entries=MANY)
    with pytest.raises(RuleBreak, match=r"entries \[99\] are not shown"):
        tasks.check(Choice("x", None, 1, "", (99,)), entries=MANY)
    with pytest.raises(RuleBreak, match="choose the entries the actor reads"):
        tasks.check(Choice("x", None, 1, "", None), entries=MANY)
    tasks.check(Choice("x", None, 1, "", (3, 5)), entries=MANY)


def test_above_the_threshold_the_answer_must_choose_entries(monkeypatch):
    sent = []
    answering(monkeypatch, {"reasoning": "x", "next": "task 1", "guidance": [], "update": None,
                            "entries": ["entry 5", "entry 3", "entry 5"]}, sent)
    tasks = played()
    choice = ChatOrchestrator(SETTINGS).choose(asked(tasks, "", MANY, None))
    assert choice.entries == (5, 3)
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert "entries" in schema["required"]
    assert schema["properties"]["entries"]["maxItems"] == RETRIEVE_MAX
    with pytest.raises(InvalidAnswer, match="must have the fields"):
        ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (1,), None))


def explore(update=None):
    return Choice("No task is open.", update, Explore(), "", None)


def test_exploring_adds_a_one_attempt_task_for_the_tasks_set_aside():
    tasks = played(hand_off(1), texts=("Buy a berry",))
    with pytest.raises(RuleBreak, match="task 1 is open"):
        tasks.check(explore(), entries=())
    with pytest.raises(RuleBreak, match="capped or stalled for no lead"):
        tasks.check(explore(Stall(1, "Money is 0.", FIRST, "missing")), entries=())
    id = tasks.apply(explore(Stall(1, "No shop seen.", FIRST, "no_lead")), entries=())
    task = tasks.task(id)
    assert (id, task.origin, task.state) == (2, "explore", "open")
    assert "'Buy a berry' (No shop seen.)" in task.text
    tasks.record(2, hand_off(2), max_attempts=3, newest_entry=0)
    assert tasks.task(2).state == "capped"
    with pytest.raises(RuleBreak, match="exploration, which no update changes"):
        tasks.check(Choice("x", Reopen(2, "x", (Cite("attempt", 2),)), 2, "", None), ())


def test_explorations_in_a_row_are_limited_until_a_reopen_or_add():
    tasks = played(hand_off(1), texts=("Buy a berry",))
    tasks.apply(explore(Stall(1, "No shop seen.", FIRST, "no_lead")), entries=())
    tasks.record(2, hand_off(2), max_attempts=3, newest_entry=0)
    tasks.apply(explore(), entries=())
    tasks.record(3, hand_off(3), max_attempts=3, newest_entry=0)
    assert tasks.explorations_left == 0
    with pytest.raises(RuleBreak, match="2 explorations in a row"):
        tasks.check(explore(), entries=())
    tasks.apply(Choice("Seen.", Reopen(1, "A shop.", (Cite("attempt", 3),)), 1, "", None), ())
    assert tasks.explorations_left == MAX_IDLE_EXPLORATIONS


def test_explore_needs_a_task_set_aside():
    tasks = played(hand_off(1, verdict="complete"), texts=("Buy a berry",))
    with pytest.raises(RuleBreak, match="capped or stalled for no lead"):
        tasks.check(explore(), entries=())


def test_the_schema_offers_explore_while_explorations_are_left(monkeypatch):
    sent = []
    answering(monkeypatch, {"reasoning": "x", "next": "explore", "guidance": [],
                            "update": None}, sent)
    tasks = played(hand_off(1))
    choice = ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    assert choice.next == Explore()
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert "explore" in schema["properties"]["next"]["enum"]


def test_an_exploration_is_labelled_and_offers_no_reopen():
    tasks = played(hand_off(1), texts=("Buy a berry",))
    tasks.apply(explore(Stall(1, "No shop seen.", FIRST, "no_lead")), entries=())
    tasks.record(2, hand_off(2), max_attempts=3, newest_entry=0)
    text = render(asked(tasks, "", (), 2))
    assert "Task 1 (stalled: No shop seen. (no lead); a reopen must cite" in text
    assert "Task 2 (exploration, capped): Explore" in text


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
    orchestrator = FailsOnce(InvalidAnswer("exhausted max_tokens " + "x" * 1000),
                             Choice("Go.", None, 1, "", None))
    assert orchestrate(orchestrator, tasks, asked(tasks)) == orchestrator.choice
    assert orchestrator.inputs[1].rejected.startswith("exhausted max_tokens")
    assert len(orchestrator.inputs[1].rejected) == REJECTION_SHOWN
    for error in (OSError("down"), ValueError("no choices")):
        failing = FailsOnce(error, Choice("Go.", None, 1, "", None))
        assert orchestrate(failing, tasks, asked(tasks)) == OrchestratorError(
            f"{type(error).__name__}: {error}")
        assert len(failing.inputs) == 1


def test_guidance_lines_are_joined_and_a_new_task_needs_an_add(monkeypatch):
    answering(monkeypatch, {"reasoning": "x", "next": "new task", "update": None,
                            "guidance": [" West of the plaza. ", "", "Kecleon sells."]}, [])
    tasks = played(hand_off(1))
    choice = ChatOrchestrator(SETTINGS).choose(asked(tasks, "", (), 1))
    assert (choice.guidance, choice.next) == ("West of the plaza.\nKecleon sells.", 3)
    with pytest.raises(RuleBreak, match="this answer has no add"):
        tasks.check(choice, entries=())


def test_an_add_gets_something_missing_only_by_selling_an_item_held_several_times():
    assert ("Never a way to get something missing (stall instead), except selling an item that "
            "the reviews or entries show the team holds several of" in INSTRUCTIONS)
