"""Long-term memory keeps the game facts and the entries learned from reviews."""

import json

import pytest

from nima.knowledge import Entry, Knowledge, read_learned, to_row

STAIRS = "The stairs look like a barred white tile."
MENU = "Stepping onto the stairs opens a Stairs menu."


def test_findings_become_entries_tagged_with_their_run_task_and_attempt():
    knowledge = Knowledge("# Game facts")
    new = knowledge.learn([STAIRS, MENU], run="runs/a", task="Find the stairs", attempt=2)
    assert new == (Entry(STAIRS, "runs/a", "Find the stairs", 2),
                   Entry(MENU, "runs/a", "Find the stairs", 2))
    assert knowledge.entries == new


def test_the_model_reads_the_facts_then_the_learned_entries():
    knowledge = Knowledge("# Game facts\n- A talks.\n")
    assert knowledge.text() == "# Game facts\n- A talks."
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find the stairs", attempt=1)
    facts, learned = knowledge.text().split("\n\n")
    assert facts == "# Game facts\n- A talks."
    assert learned.splitlines()[0] == "# Learned in play"
    assert learned.splitlines()[-2:] == [f"- (entry 1) {STAIRS}", f"- (entry 2) {MENU}"]


def test_no_facts_and_no_entries_read_as_nothing():
    assert Knowledge().text() == ""


def test_entries_read_back_from_their_rows():
    knowledge = Knowledge()
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find", attempt=None)
    text = "\n".join(json.dumps(to_row(entry)) for entry in knowledge.entries) + "\n\n"
    assert read_learned(text) == knowledge.entries
    assert Knowledge(learned=read_learned(text)).text() == knowledge.text()


@pytest.mark.parametrize("change", [{"text": " "}, {"attempt": "1"}, {"run": None},
                                    {"extra": 1}])
def test_a_row_that_is_not_an_entry_is_refused(change):
    row = to_row(Entry("A sign.", "runs/a", "Find", 1))
    with pytest.raises(ValueError, match="line 1 is not a knowledge entry"):
        read_learned(json.dumps(row | change))


def test_a_finding_repeating_an_entry_is_not_learned_again():
    knowledge = Knowledge(learned=Knowledge().learn([STAIRS], run="runs/a", task="Find",
                                                    attempt=1))
    repeat = "the stairs look like a barred white tile"
    assert knowledge.learn([repeat, MENU, MENU], run="runs/b", task="Find", attempt=2) == (
        Entry(MENU, "runs/b", "Find", 2),)
    assert len(knowledge.entries) == 2


def test_a_line_that_is_not_json_names_its_line():
    with pytest.raises(ValueError, match="line 2 is not a knowledge entry"):
        read_learned("\n{truncated")


def test_the_model_can_read_only_some_learned_entries_with_their_numbers():
    knowledge = Knowledge("# Game facts")
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find the stairs", attempt=1)
    assert knowledge.shown((2, 9)) == (2,) and knowledge.shown(()) == ()
    assert knowledge.text((2,)).splitlines()[-1] == f"- (entry 2) {MENU}"
    assert knowledge.text(()) == "# Game facts"
