"""Long-term memory keeps the game facts and the entries learned from reviews."""

import json

import pytest

from nima.knowledge import Entry, Knowledge, read_entries, to_row
from nima.review import Finding

STAIRS = Finding("other", "The stairs look like a barred white tile.", "in dungeons",
                 "frames/000040.png", None)
MENU = Finding("mechanic", "Stepping onto the stairs opens a Stairs menu.", "",
               "frames/000041.png", (12, 7))


def test_findings_become_entries_tagged_with_their_run_task_and_attempt():
    knowledge = Knowledge("# Game facts")
    new = knowledge.learn([STAIRS, MENU], run="runs/a", task="Find the stairs", attempt=2)
    assert new == (
        Entry("other", STAIRS.text, "in dungeons", "runs/a", "Find the stairs", 2,
              "frames/000040.png", None),
        Entry("mechanic", MENU.text, "", "runs/a", "Find the stairs", 2, "frames/000041.png",
              (12, 7)))
    assert knowledge.entries == new


def test_the_model_reads_the_facts_then_the_learned_entries():
    knowledge = Knowledge("# Game facts\n- A talks.\n")
    assert knowledge.text() == "# Game facts\n- A talks."
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find the stairs", attempt=1)
    facts, learned = knowledge.text().split("\n\n")
    assert facts == "# Game facts\n- A talks."
    assert learned.splitlines()[0] == "# Learned in play"
    assert learned.splitlines()[-2:] == [
        "- in dungeons: The stairs look like a barred white tile.",
        "- Stepping onto the stairs opens a Stairs menu."]


def test_no_facts_and_no_entries_read_as_nothing():
    assert Knowledge().text() == ""


def test_entries_read_back_from_their_rows():
    knowledge = Knowledge()
    entries = knowledge.learn([STAIRS, MENU], run="runs/a", task="Find", attempt=None)
    text = "\n".join(json.dumps(to_row(entry)) for entry in entries) + "\n\n"
    assert read_entries(text) == entries


@pytest.mark.parametrize("change", [{"kind": "rumour"}, {"text": " "}, {"attempt": "1"},
                                    {"position": [1]}, {"extra": 1}])
def test_a_row_that_is_not_an_entry_is_refused(change):
    row = to_row(Entry("other", "A sign.", "", "runs/a", "Find", 1, "frames/000001.png",
                       None))
    with pytest.raises(ValueError, match="line 1 is not a knowledge entry"):
        read_entries(json.dumps(row | change))


def test_a_finding_repeating_an_entry_is_not_learned_again():
    knowledge = Knowledge(entries=Knowledge().learn([STAIRS], run="runs/a", task="Find",
                                                    attempt=1))
    repeat = Finding("other", "the stairs look like a barred white tile", "", "f.png", None)
    assert knowledge.learn([repeat, MENU, MENU], run="runs/b", task="Find", attempt=2) == (
        Entry("mechanic", MENU.text, "", "runs/b", "Find", 2, "frames/000041.png", (12, 7)),)
    assert len(knowledge.entries) == 2


def test_a_line_that_is_not_json_names_its_line():
    with pytest.raises(ValueError, match="line 2 is not a knowledge entry"):
        read_entries("\n{truncated")
