"""Short-term memory rules for recent actions, task turns and reviews, and how memory
learns, rewrites and recovers from failed requests and writes."""

import os
from dataclasses import fields, replace
from pathlib import Path

import pytest
from fakes import FRAME, ScriptedReconciler, ScriptedReviewer

from nima import GAME_INSTRUCTIONS
from nima.actions import Action, Press, Stop
from nima.chat import InvalidAnswer
from nima.memory import (
    RECENT_TURNS,
    Memory,
    Progress,
    RecentTurn,
    Reconciled,
    ShortTermMemory,
    Turn,
)
from nima.reconcile import ReconcileInput
from nima.review import ReviewError, review
from nima.session import GameState, Observation, Transition

STATE = GameState(None, None, None)
SCREEN = Observation(FRAME, "frames/000000.png", STATE)
FINAL = Observation(FRAME, "frames/000001.png", STATE)
TRANSITION = Transition(SCREEN, FINAL, 0, 1, 0, 12)
ACTION = Press("A")
EXIT_PROGRESS = Progress("Find exit", "Walked north.")
EXIT_COMPLETE = Progress("Find exit", "Left by the north exit.")


@pytest.fixture
def short_term() -> ShortTermMemory:
    result = ShortTermMemory()
    result.start_task("Find exit")
    return result


def record(short_term: ShortTermMemory, *, action: Action = ACTION, note: str = "") -> Turn:
    turn = Turn(SCREEN, short_term.context("", STATE), action, "Look around.", note=note)
    short_term.record_turn(turn, None if isinstance(action, Stop) else TRANSITION)
    return turn


def accept(short_term: ShortTermMemory, progress: Progress = EXIT_PROGRESS) -> None:
    short_term.accept_review(short_term.review_input(FINAL, "", ""), progress)


def test_recent_turns_outlast_a_task_change_with_each_turn_labelled_by_its_task(short_term):
    record(short_term)
    short_term.set_task("Talk to Granbull")
    turn = record(short_term)
    assert [entry.task for entry in turn.context.recent_turns] == ["Find exit"]
    assert [recent.task for recent in short_term.recent_turns] == ["Find exit", "Talk to Granbull"]


def test_the_previous_task_is_the_last_review_of_the_task_before(short_term):
    record(short_term)
    accept(short_term)
    record(short_term)
    accept(short_term, EXIT_COMPLETE)

    short_term.set_task("Talk to Granbull")
    assert record(short_term).context.previous_task == EXIT_COMPLETE
    accept(short_term, Progress("Talk to Granbull", "Granbull not found."))
    short_term.set_task("Talk to Granbull")
    assert record(short_term).context.previous_task == EXIT_COMPLETE

    complete = Progress("Talk to Granbull", "Talked to Granbull.")
    accept(short_term, complete)
    short_term.set_task("Shop")
    assert record(short_term).context.previous_task == complete


def test_a_task_that_acts_after_its_review_has_no_previous_task(short_term):
    record(short_term)
    accept(short_term)
    record(short_term)
    short_term.set_task("Talk to Granbull")
    assert record(short_term).context.previous_task is None


def test_a_manual_action_after_a_review_leaves_no_previous_task(short_term):
    record(short_term)
    accept(short_term)
    short_term.record_manual(Press("B"), TRANSITION)

    assert short_term.recent_turns[-1] == RecentTurn(SCREEN, Press("B"), None, "Find exit")
    assert short_term.turns == () and short_term.turn_number == 1
    assert short_term.progress == EXIT_PROGRESS
    short_term.start_task("Talk to Granbull")
    assert short_term.previous_task is None


def test_a_review_becomes_the_task_progress_until_another_task_starts(short_term):
    assert record(short_term).context.progress is None
    accept(short_term)
    record(short_term)
    assert record(short_term).context.progress == EXIT_PROGRESS == short_term.progress
    short_term.start_task("Find exit")
    assert record(short_term).context.progress is None


def test_a_review_of_another_task_is_refused(short_term):
    record(short_term)
    input = short_term.review_input(FINAL, "", "")
    other_task = Progress("Talk to Granbull", "Talked.")
    with pytest.raises(ValueError, match="not of the current task"):
        short_term.accept_review(input, other_task)
    assert short_term.turns == input.turns
    assert short_term.progress is None


def test_setting_the_current_task_again_keeps_its_turns(short_term):
    record(short_term)
    short_term.set_task("  Find exit ")
    assert len(short_term.turns) == 1


def test_a_task_left_before_its_review_has_no_previous_task(short_term):
    record(short_term)
    accept(short_term, EXIT_COMPLETE)
    short_term.set_task("Talk to Granbull")
    short_term.set_task("Shop")
    assert record(short_term).context.previous_task is None


def test_starting_the_same_task_again_forgets_its_turns_but_not_the_recent_turns(short_term):
    record(short_term)
    short_term.start_task("Find exit")
    assert short_term.turns == () and len(short_term.recent_turns) == 1


def test_reset_forgets_the_previous_task(short_term):
    record(short_term)
    accept(short_term, EXIT_COMPLETE)
    short_term.set_task("Talk to Granbull")
    short_term.reset()
    assert record(short_term).context.previous_task is None


def test_the_task_keeps_its_turns_for_the_review(short_term):
    turns = [record(short_term) for _ in range(RECENT_TURNS + 1)]
    assert short_term.turns == tuple(turns)
    short_term.set_task("Talk to Granbull")
    assert short_term.turns == ()
    record(short_term)
    short_term.reset()
    assert short_term.turns == ()
    record(short_term)
    accept(short_term, Progress("Talk to Granbull", "Looked around."))
    assert short_term.turns == () and len(short_term.recent_turns) == 1


def test_turn_holds_what_the_actor_produced_and_whether_its_action_was_sent():
    assert {field.name for field in fields(Turn)} == {
        "observation", "context", "action", "reasoning", "sent", "note"}


def test_review_removes_exactly_the_pending_prefix_and_records_progress(short_term):
    reviewed_turn = record(short_term)
    input = short_term.review_input(FINAL, "", "")
    pending_turn = record(short_term)

    short_term.accept_review(replace(input, turns=(replace(reviewed_turn),)), EXIT_PROGRESS)

    assert short_term.turns == (pending_turn,)
    assert short_term.progress == EXIT_PROGRESS
    assert short_term.review_input(FINAL, "", "").progress == EXIT_PROGRESS
    short_term.start_task("Talk to Granbull")
    assert short_term.previous_task is None  # a turn came after the review


def test_the_notes_are_those_of_the_turns_the_progress_does_not_cover(short_term):
    record(short_term, note="The door is locked.")
    record(short_term)
    input = short_term.review_input(FINAL, "", "")
    record(short_term, note="The key is in the pot.")
    assert short_term.context("", STATE).notes == ("The door is locked.", "The key is in the pot.")
    short_term.accept_review(input, EXIT_PROGRESS)
    assert short_term.context("", STATE).notes == ("The key is in the pot.",)
    short_term.start_task("Talk to Granbull")
    assert short_term.context("", STATE).notes == ()


def test_review_rejects_a_nonmatching_prefix(short_term):
    record(short_term)
    input = short_term.review_input(FINAL, "", "")
    later = record(short_term)
    with pytest.raises(ValueError, match="pending turns"):
        short_term.accept_review(replace(input, turns=(later,)), EXIT_PROGRESS)
    assert short_term.turns == (*input.turns, later)
    assert short_term.progress is None


def test_review_input_from_an_earlier_start_is_refused_even_for_equal_turns(short_term):
    record(short_term, action=Stop("complete"))
    input = short_term.review_input(FINAL, "", "")
    short_term.start_task("Find exit")
    assert (record(short_term, action=Stop("complete")),) == input.turns
    with pytest.raises(ValueError, match="pending turns"):
        short_term.accept_review(input, EXIT_PROGRESS)


def test_reset_keeps_task_text_and_clears_entries_pending_reviews_and_turn_count(short_term):
    record(short_term)
    accept(short_term, EXIT_COMPLETE)
    short_term.start_task("Talk to Granbull")
    record(short_term)
    input = short_term.review_input(FINAL, "", "")
    progress = Progress("Talk to Granbull", "Found the pond.")
    record(short_term)
    short_term.accept_review(input, progress)
    assert short_term.previous_task == EXIT_COMPLETE and short_term.progress == progress

    short_term.reset()

    assert short_term.task == "Talk to Granbull"
    assert short_term.recent_turns == short_term.turns == ()
    assert short_term.progress is short_term.previous_task is None
    assert short_term.turn_number == 0
    short_term.start_task("Shop")
    assert short_term.previous_task is None


def test_turn_number_counts_stop_and_reviewed_turns_until_the_next_start(short_term):
    record(short_term)
    record(short_term, action=Stop("complete"))
    assert short_term.turn_number == 2
    accept(short_term)
    assert short_term.turn_number == 2
    record(short_term)
    assert short_term.turn_number == 3
    short_term.start_task("Find exit")
    assert short_term.turn_number == 0


def test_failed_review_leaves_turns_for_the_next_input(short_term):
    first = record(short_term)
    input = short_term.review_input(FINAL, "", "")
    result = review(ScriptedReviewer(error=RuntimeError("down")), input)

    assert result == ReviewError("RuntimeError: down")
    assert short_term.turns == (first,)
    second = record(short_term)
    assert short_term.review_input(FINAL, "", "").turns == (first, second)


def test_review_input_requires_pending_turns(short_term):
    with pytest.raises(ValueError, match="no turns to review"):
        short_term.review_input(FINAL, "", "")


def test_guidance_is_kept_for_its_task_and_cleared_when_a_task_starts():
    short_term = ShortTermMemory()
    short_term.start_task("Buy a berry")
    short_term.set_guidance(" The shop is west. ")
    assert short_term.context("", STATE).guidance == "The shop is west."
    short_term.start_task("Store money")
    assert short_term.context("", STATE).guidance == ""


def test_learning_rewrites_the_file_with_the_reconciled_memory(tmp_path: Path) -> None:
    path = tmp_path / "memory.md"
    reconciler = ScriptedReconciler("## Doors")
    memory = Memory(path, reconciler, "# Game instructions", "## Gate")
    assert path.read_text() == "## Gate"
    assert memory.learn((" Key ", " ", "Lock"), 2) == Reconciled(("Key", "Lock"), 2, None)
    assert reconciler.calls == [ReconcileInput("# Game instructions", "## Gate",
                                               ("Key", "Lock"), 2)]
    assert memory.text == path.read_text() == "## Doors"
    assert memory.read() == (
        "# Memory\n"
        "Learned in play, with attempts cited. It can be wrong. Trust the screen when it disagrees."
        "\n\n## Doors")


def test_nothing_learned_makes_no_request_and_an_empty_memory_reads_as_nothing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "memory.md"
    reconciler = ScriptedReconciler()
    memory = Memory(path, reconciler, "# Game instructions")
    assert memory.learn((), 1) is None
    assert memory.learn((" ", "\n"), None) is None
    assert reconciler.calls == []
    assert memory.read() == path.read_text() == ""
    assert Memory(path, reconciler, text="## Keys").read().startswith("# Memory\n")


def test_failed_rewrites_reach_the_next_request(tmp_path: Path) -> None:
    path = tmp_path / "memory.md"
    reconciler = ScriptedReconciler(ValueError("bad answer"), TimeoutError("busy"),
                                    TimeoutError("still busy"), "## Keys")
    memory = Memory(path, reconciler, text="## Doors")
    assert memory.learn(("Locked", "Key"), 4) == Reconciled(
        ("Locked", "Key"), 4, "ValueError: bad answer")
    first = "## Doors\n\n## Unreconciled lines\n- (attempt 4) Locked\n- (attempt 4) Key"
    assert memory.text == path.read_text() == first
    assert memory.learn(("Open",), None) == Reconciled(
        ("Open",), None, "TimeoutError: still busy", "TimeoutError: busy")
    assert memory.text == path.read_text() == first + "\n- Open"
    assert memory.learn(("Closed",), 6) == Reconciled(("Closed",), 6, None)
    assert reconciler.calls[3].memory == first + "\n- Open"
    assert memory.text == path.read_text() == "## Keys"


def test_an_invalid_rewrite_is_asked_again_with_why_and_only_once(tmp_path: Path) -> None:
    reconciler = ScriptedReconciler(InvalidAnswer("the rewrite kept 6 of 8000 characters"),
                                    "## Keys")
    memory = Memory(tmp_path / "memory.md", reconciler, text="## Doors")
    assert memory.learn(("Key",), 3) == Reconciled(
        ("Key",), 3, None, "InvalidAnswer: the rewrite kept 6 of 8000 characters")
    assert memory.text == "## Keys"
    assert memory.last_responses == (None, None)  # one for each ask
    first, second = reconciler.calls
    assert first.rejected == ""
    assert second == replace(first, rejected="the rewrite kept 6 of 8000 characters")
    reconciler = ScriptedReconciler(InvalidAnswer("cut off"), InvalidAnswer("cut off"), "## Keys")
    memory = Memory(tmp_path / "other.md", reconciler, text="## Doors")
    assert memory.learn(("Key",), 4).error == "InvalidAnswer: cut off"
    assert len(reconciler.calls) == 2
    assert memory.text == "## Doors\n\n## Unreconciled lines\n- (attempt 4) Key"
    assert memory.learn(("Lock",), 5).retried is None
    assert len(memory.last_responses) == 1


def test_failed_write_preserves_the_file_and_the_text(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "memory.md"
    memory = Memory(path, ScriptedReconciler("## Keys"), text="## Doors")

    def fail(source: str, destination: Path) -> None:
        assert Path(source).parent == tmp_path
        assert Path(source).read_text() == "## Keys"
        assert destination == path
        raise OSError("write failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="write failed"):
        memory.learn(("Key",), 1)
    assert memory.text == path.read_text() == "## Doors"
    assert list(tmp_path.iterdir()) == [path]


def test_append_stays_under_its_heading(tmp_path: Path) -> None:
    text = "## Unreconciled lines\n- Key\n\n## Doors\n- Locked"
    memory = Memory(tmp_path / "memory.md", ScriptedReconciler(OSError()), text=text)
    memory.learn(("Open",), None)
    assert memory.text == "## Unreconciled lines\n- Key\n- Open\n\n## Doors\n- Locked"


def test_the_game_instructions_say_what_the_agent_may_do() -> None:
    text = GAME_INSTRUCTIONS.read_text()
    assert "\n## What you may do\n" in text  # the review checks the player kept to it
    assert "sell only an item you hold several of" in text
