"""Short-term memory rules for recent actions, task turns and reviews."""

from dataclasses import fields, replace

import pytest
from fakes import FRAME, ScriptedReviewer

from nima.actions import Action, Press, Stop
from nima.memory import MEMORY_TURNS, Progress, RecentTurn, ShortTermMemory, Turn
from nima.review import ReviewError, review
from nima.session import GameState, Observation, Transition

STATE = GameState(None, None, None)
SCREEN = Observation(FRAME, "frames/000000.png", STATE)
FINAL = Observation(FRAME, "frames/000001.png", STATE)
TRANSITION = Transition(SCREEN, FINAL, 0, 1, 0, 12)
ACTION = Press("A")
EXIT_PROGRESS = Progress("Find exit", "incomplete", "Walked north.", "Evidence.")
EXIT_COMPLETE = Progress("Find exit", "complete", "Left by the north exit.", "Evidence.")


@pytest.fixture
def memory() -> ShortTermMemory:
    result = ShortTermMemory()
    result.start_task("Find exit")
    return result


def record(memory: ShortTermMemory, note: str | None = None, *, action: Action = ACTION) -> Turn:
    turn = Turn(SCREEN, memory.context("", STATE), action, "Look around.",
                memory.accept_note(note))
    memory.record_turn(turn, None if isinstance(action, Stop) else TRANSITION)
    return turn


def accept(memory: ShortTermMemory, progress: Progress = EXIT_PROGRESS) -> None:
    memory.accept_review(memory.review_input(FINAL, "", ()), progress)


def test_memory_outlasts_a_task_change_with_each_turn_labelled_by_its_task(memory):
    record(memory)
    memory.set_task("Talk to Granbull")
    turn = record(memory)
    assert [entry.task for entry in turn.context.memory] == ["Find exit"]
    assert [recent.task for recent in memory.recent] == ["Find exit", "Talk to Granbull"]


def test_the_previous_task_is_the_last_review_of_the_task_before(memory):
    record(memory)
    accept(memory)
    record(memory)
    accept(memory, EXIT_COMPLETE)

    memory.set_task("Talk to Granbull")
    assert record(memory).context.previous_task == EXIT_COMPLETE
    accept(memory, Progress("Talk to Granbull", "incomplete", "Granbull not found.", "Evidence."))
    memory.set_task("Talk to Granbull")
    assert record(memory).context.previous_task == EXIT_COMPLETE

    complete = Progress("Talk to Granbull", "complete", "Talked to Granbull.", "Evidence.")
    accept(memory, complete)
    memory.set_task("Shop")
    assert record(memory).context.previous_task == complete


def test_a_task_that_acts_after_its_review_has_no_previous_task(memory):
    record(memory)
    accept(memory)
    record(memory)
    memory.set_task("Talk to Granbull")
    assert record(memory).context.previous_task is None


def test_a_manual_action_after_a_review_leaves_no_previous_task(memory):
    record(memory)
    accept(memory)
    memory.record_manual(Press("B"), TRANSITION)

    assert memory.recent[-1] == RecentTurn(SCREEN, Press("B"), None, "Find exit")
    assert memory.turns == () and memory.turn_number == 1
    assert memory.progress == EXIT_PROGRESS
    memory.start_task("Talk to Granbull")
    assert memory.previous_task is None


def test_a_review_becomes_the_task_progress_until_another_task_starts(memory):
    assert record(memory).context.progress is None
    accept(memory)
    record(memory)
    assert record(memory).context.progress == EXIT_PROGRESS == memory.progress
    memory.start_task("Find exit")
    assert record(memory).context.progress is None


def test_a_review_of_another_task_is_refused(memory):
    record(memory)
    input = memory.review_input(FINAL, "", ())
    other_task = Progress("Talk to Granbull", "complete", "Talked.", "Evidence.")
    with pytest.raises(ValueError, match="not of the current task"):
        memory.accept_review(input, other_task)
    assert memory.turns == input.turns
    assert memory.progress is None


def test_setting_the_current_task_again_keeps_its_notes_and_turns(memory):
    record(memory, "Done: a line.")
    memory.set_task("  Find exit ")
    assert memory.notes == ("Done: a line.",) and len(memory.turns) == 1


def test_a_task_left_before_its_review_has_no_previous_task(memory):
    record(memory)
    accept(memory, EXIT_COMPLETE)
    memory.set_task("Talk to Granbull")
    memory.set_task("Shop")
    assert record(memory).context.previous_task is None


def test_starting_the_same_task_again_forgets_its_notes_but_not_memory(memory):
    record(memory, "Done: a line.")
    memory.start_task("Find exit")
    assert memory.notes == () and memory.turns == () and len(memory.recent) == 1


def test_reset_forgets_the_previous_task(memory):
    record(memory)
    accept(memory, EXIT_COMPLETE)
    memory.set_task("Talk to Granbull")
    memory.reset()
    assert record(memory).context.previous_task is None


def test_a_new_task_or_reset_forgets_the_notes(memory):
    record(memory, "Done: a line.")
    memory.set_task("Find exit")
    assert memory.notes == ("Done: a line.",)
    memory.set_task("Talk to Granbull")
    assert memory.notes == ()
    record(memory, "Done: a line.")
    memory.reset()
    assert memory.notes == ()


def test_the_task_keeps_its_turns_for_the_review(memory):
    turns = [record(memory) for _ in range(MEMORY_TURNS + 1)]
    assert memory.turns == tuple(turns)
    memory.set_task("Talk to Granbull")
    assert memory.turns == ()
    record(memory)
    memory.reset()
    assert memory.turns == ()
    record(memory)
    accept(memory, Progress("Talk to Granbull", "incomplete", "Looked around.", "Evidence."))
    assert memory.turns == () and len(memory.recent) == 1


def test_turn_holds_what_the_actor_produced_and_whether_its_action_was_sent():
    assert {field.name for field in fields(Turn)} == {
        "observation", "context", "action", "reasoning", "note", "sent"}


def test_notes_come_from_pending_turns_in_order(memory):
    assert memory.accept_note("Found: a map.") == "Found: a map."
    assert memory.notes == ()
    first = record(memory, "Found: a map.")
    record(memory)
    last = record(memory, "Done: read the map.", action=Stop("complete"))
    assert memory.notes == (first.note, last.note)


def test_repeated_and_empty_notes_are_dropped(memory):
    record(memory, "Found: a map.")
    assert record(memory, "found: A MAP").note is None
    assert record(memory, "").note is None
    accept(memory)
    assert memory.accept_note("found: A MAP") == "found: A MAP"


def test_review_removes_exactly_the_pending_prefix_and_records_progress(memory):
    reviewed_turn = record(memory, "Found: a map.")
    input = memory.review_input(FINAL, "", ())
    pending_turn = record(memory, "Done: read the map.")

    memory.accept_review(replace(input, turns=(replace(reviewed_turn),)), EXIT_PROGRESS)

    assert memory.turns == (pending_turn,)
    assert memory.notes == (pending_turn.note,)
    assert memory.progress == EXIT_PROGRESS
    assert memory.review_input(FINAL, "", ()).progress == EXIT_PROGRESS
    memory.start_task("Talk to Granbull")
    assert memory.previous_task is None  # a turn came after the review


def test_review_rejects_a_nonmatching_prefix(memory):
    record(memory, "Found: a map.")
    input = memory.review_input(FINAL, "", ())
    later = record(memory, "Done: read the map.")
    with pytest.raises(ValueError, match="pending turns"):
        memory.accept_review(replace(input, turns=(later,)), EXIT_PROGRESS)
    assert memory.turns == (*input.turns, later)
    assert memory.progress is None


def test_review_input_from_an_earlier_start_is_refused_even_for_equal_turns(memory):
    record(memory, action=Stop("complete"))
    input = memory.review_input(FINAL, "", ())
    memory.start_task("Find exit")
    assert (record(memory, action=Stop("complete")),) == input.turns
    with pytest.raises(ValueError, match="pending turns"):
        memory.accept_review(input, EXIT_PROGRESS)


def test_reset_keeps_task_text_and_clears_entries_pending_reviews_and_turn_count(memory):
    record(memory)
    accept(memory, EXIT_COMPLETE)
    memory.start_task("Talk to Granbull")
    record(memory, "Found: the pond.")
    input = memory.review_input(FINAL, "", ())
    progress = Progress("Talk to Granbull", "incomplete", "Found the pond.", "Evidence.")
    record(memory, "Done: read the sign.")
    memory.accept_review(input, progress)
    assert memory.previous_task == EXIT_COMPLETE and memory.progress == progress

    memory.reset()

    assert memory.task == "Talk to Granbull"
    assert memory.recent == memory.turns == memory.notes == ()
    assert memory.progress is memory.previous_task is None
    assert memory.turn_number == 0
    memory.start_task("Shop")
    assert memory.previous_task is None


def test_turn_number_counts_stop_and_reviewed_turns_until_the_next_start(memory):
    record(memory)
    record(memory, action=Stop("complete"))
    assert memory.turn_number == 2
    accept(memory)
    assert memory.turn_number == 2
    record(memory)
    assert memory.turn_number == 3
    memory.start_task("Find exit")
    assert memory.turn_number == 0


def test_failed_review_leaves_turns_for_the_next_input(memory):
    first = record(memory, "Found: a map.")
    input = memory.review_input(FINAL, "", ())
    result = review(ScriptedReviewer(error=RuntimeError("down")), input)

    assert result == ReviewError("RuntimeError: down")
    assert memory.turns == (first,)
    assert memory.notes == (first.note,)
    second = record(memory)
    assert memory.review_input(FINAL, "", ()).turns == (first, second)


def test_review_input_requires_pending_turns(memory):
    with pytest.raises(ValueError, match="no turns to review"):
        memory.review_input(FINAL, "", ())


def test_guidance_is_kept_for_its_task_and_cleared_when_a_task_starts():
    memory = ShortTermMemory()
    memory.start_task("Buy a berry")
    memory.set_guidance(" The shop is west. ")
    assert memory.context("", STATE).guidance == "The shop is west."
    memory.start_task("Store money")
    assert memory.context("", STATE).guidance == ""
