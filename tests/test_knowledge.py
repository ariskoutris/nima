"""Long-term memory keeps the game facts, the entries learned from reviews and their retractions."""

import json

import pytest

from nima.knowledge import Confirmation, Entry, Knowledge, Retraction, read_learned, to_row
from nima.review import Contradiction, Finding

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
        "- (entry 1) in dungeons: The stairs look like a barred white tile.",
        "- (entry 2) Stepping onto the stairs opens a Stairs menu."]


def test_no_facts_and_no_entries_read_as_nothing():
    assert Knowledge().text() == ""


def test_entries_and_retractions_read_back_from_their_rows():
    knowledge = Knowledge()
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find", attempt=None)
    knowledge.retract([Contradiction(1, "The stairs were blue.")], run="runs/a", task="Find",
                      attempt=None)
    text = "\n".join(json.dumps(to_row(item)) for item in knowledge.learned) + "\n\n"
    assert read_learned(text) == knowledge.learned
    assert Knowledge(learned=read_learned(text)).text() == knowledge.text()


@pytest.mark.parametrize("change", [{"kind": "rumour"}, {"text": " "}, {"attempt": "1"},
                                    {"position": [1]}, {"extra": 1}])
def test_a_row_that_is_not_an_entry_is_refused(change):
    row = to_row(Entry("other", "A sign.", "", "runs/a", "Find", 1, "frames/000001.png",
                       None))
    with pytest.raises(ValueError, match="line 1 is not a knowledge entry"):
        read_learned(json.dumps(row | change))


def test_a_finding_repeating_an_entry_is_not_learned_again():
    knowledge = Knowledge(learned=Knowledge().learn([STAIRS], run="runs/a", task="Find",
                                                    attempt=1))
    repeat = Finding("other", "the stairs look like a barred white tile", "", "f.png", None)
    assert knowledge.learn([repeat, MENU, MENU], run="runs/b", task="Find", attempt=2) == (
        Entry("mechanic", MENU.text, "", "runs/b", "Find", 2, "frames/000041.png", (12, 7)),)
    assert len(knowledge.entries) == 2


def test_a_line_that_is_not_json_names_its_line():
    with pytest.raises(ValueError, match="line 2 is not a knowledge entry"):
        read_learned("\n{truncated")


def test_a_retracted_entry_leaves_the_text_and_keeps_its_number():
    knowledge = Knowledge("# Game facts")
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find", attempt=1)
    new = knowledge.retract([Contradiction(1, "The stairs were blue."),
                             Contradiction(1, "Again.")], run="runs/a", task="Find", attempt=2)
    assert new == (Retraction(1, "The stairs were blue.", "runs/a", "Find", 2),)
    assert knowledge.shown() == (2,)
    assert knowledge.text().splitlines()[-1] == f"- (entry 2) {MENU.text}"
    assert STAIRS.text not in knowledge.text()
    assert knowledge.retract([Contradiction(1, "Still.")], run="runs/a", task="Find",
                             attempt=3) == ()
    knowledge.retract([Contradiction(2, "No menu.")], run="runs/a", task="Find", attempt=3)
    assert knowledge.text() == "# Game facts"


@pytest.mark.parametrize("number", [0, 3])
def test_retracting_an_entry_that_does_not_exist_raises(number):
    knowledge = Knowledge()
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find", attempt=1)
    with pytest.raises(ValueError, match=f"no knowledge entry {number}"):
        knowledge.retract([Contradiction(number, "x")], run="runs/a", task="Find", attempt=2)
    with pytest.raises(ValueError, match=f"no knowledge entry {number}"):
        Knowledge(learned=(*knowledge.learned, Retraction(number, "x", "runs/a", "Find", 2)))


@pytest.mark.parametrize("change", [{"entry": "1"}, {"entry": True}, {"evidence": None},
                                    {"attempt": "1"}, {"extra": 1}])
def test_a_row_that_is_not_a_retraction_is_refused(change):
    row = to_row(Retraction(1, "A wall.", "runs/a", "Find", 1))
    with pytest.raises(ValueError, match="line 1 is not a knowledge entry"):
        read_learned(json.dumps(row | change))


def test_a_retracted_fact_can_be_learned_again():
    knowledge = Knowledge()
    knowledge.learn([STAIRS], run="runs/a", task="Find", attempt=1)
    knowledge.retract([Contradiction(1, "Blue.")], run="runs/a", task="Find", attempt=2)
    assert len(knowledge.learn([STAIRS], run="runs/a", task="Find", attempt=3)) == 1
    assert knowledge.shown() == (2,)


def test_the_model_can_read_only_some_learned_entries_with_their_numbers():
    knowledge = Knowledge("# Game facts")
    knowledge.learn([STAIRS, MENU], run="runs/a", task="Find the stairs", attempt=1)
    knowledge.retract([Contradiction(1, "No.")], run="runs/a", task="x", attempt=2)
    assert knowledge.shown((1, 2)) == (2,) and knowledge.shown(()) == ()
    assert knowledge.text((2,)).splitlines()[-1] == (
        "- (entry 2) Stepping onto the stairs opens a Stairs menu.")
    assert knowledge.text(()) == "# Game facts"


def test_a_repeat_confirms_its_entry_and_a_repeat_of_the_facts_is_dropped():
    knowledge = Knowledge("# Game facts\n- A talks.")
    knowledge.learn([STAIRS], run="runs/a", task="Find the stairs", attempt=1)
    again = Finding("other", "Stairs: a white barred tile.", "", "frames/000050.png", None, 1)
    facts = Finding("mechanic", "A talked to Lombre.", "", "frames/000051.png", None, "facts")
    new = knowledge.learn([again, facts], run="runs/a", task="Find the stairs", attempt=2)
    assert new == (Confirmation(1, "frames/000050.png", "runs/a", "Find the stairs", 2),)
    assert len(knowledge.entries) == 1 and knowledge.times_confirmed(1) == 1
    assert knowledge.text().endswith(f"- (entry 1) in dungeons: {STAIRS.text} (seen again once)")
    rows = "\n".join(json.dumps(to_row(item)) for item in knowledge.learned)
    assert Knowledge("", read_learned(rows)).times_confirmed(1) == 1


def test_a_repeat_of_no_entry_is_refused():
    with pytest.raises(ValueError, match="no knowledge entry 3"):
        Knowledge().learn([Finding("other", "x", "", "f.png", None, 3)], run="r", task="t",
                          attempt=1)


def test_one_review_confirms_an_entry_once_and_never_a_retracted_one():
    knowledge = Knowledge()
    knowledge.learn([STAIRS, MENU], run="runs/a", task="t", attempt=1)
    knowledge.retract([Contradiction(2, "No menu.")], run="runs/a", task="t", attempt=2)
    again = [Finding("other", "x", "", "f.png", None, 1), Finding("other", "y", "", "f.png",
                                                                  None, 1),
             Finding("other", "z", "", "f.png", None, 2)]
    assert len(knowledge.learn(again, run="runs/a", task="t", attempt=2)) == 1
    assert (knowledge.times_confirmed(1), knowledge.times_confirmed(2)) == (1, 0)


def test_a_bad_repeat_leaves_the_knowledge_unchanged():
    knowledge = Knowledge()
    with pytest.raises(ValueError):
        knowledge.learn([STAIRS, Finding("other", "x", "", "f.png", None, 9)], run="r",
                        task="t", attempt=1)
    assert knowledge.entries == ()
