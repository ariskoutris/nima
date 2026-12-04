"""The chat reviewer reads an attempt's turns as text with key screenshots and returns its
summary, verdict and findings."""

import io
import json

import pytest
from fakes import FRAME, ScriptedReviewer

from nima import model
from nima.actions import Press, Stop
from nima.agent import Context, Turn
from nima.model import ChatSettings
from nima.review import (
    REVIEW_INSTRUCTIONS,
    REVIEW_MAX_TOKENS,
    ChatReviewer,
    Finding,
    Review,
    ReviewError,
    review,
)
from nima.session import Character, GameState, Observation

SETTINGS = ChatSettings("http://endpoint/v1/chat/completions", "vendor/model", "TEST_KEY")
STATE = GameState((100, 100), None, "down", characters=(
    Character("Lombre", (100, 116), "up"),))
FINAL = Observation(FRAME, "frames/000009.png", GameState((100, 100), None, "down"))
PRESS_A = Press("A")
ANSWER = {"summary": " Talked to Lombre. ", "evidence": "Turn 2 shows the box.",
          "verdict": "complete",
          "findings": [{"kind": "dialogue", "text": " Lombre: 'Hello\n there.' "}]}


def turn(reasoning="Lombre is below.", action=PRESS_A, note=None) -> Turn:
    observation = Observation(FRAME, "frames/000001.png", STATE)
    return Turn(observation, Context("Talk to Lombre", "", (), STATE), action, reasoning, note)


def answering(monkeypatch, answer):
    """Answer every request with ``answer``; return the requests sent."""
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(answer)}}]}).encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(model, "urlopen", fake_urlopen)
    return sent


def test_one_request_reads_every_turn_and_sees_key_screens(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    turns = [turn(), turn(), turn(note="Done: Lombre answered."), turn(),
             turn("Done.", Stop("complete"))]
    result = ChatReviewer(SETTINGS).review("Talk to Lombre", turns, FINAL)
    assert result == Review("Talked to Lombre.", "complete", "Turn 2 shows the box.",
                            (Finding("dialogue", "Lombre: 'Hello there.'"),))
    [payload] = sent
    assert payload["messages"][0]["content"] == REVIEW_INSTRUCTIONS
    assert payload["max_tokens"] == REVIEW_MAX_TOKENS
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["summary", "evidence", "verdict", "findings"]
    content = payload["messages"][1]["content"]
    headings = [part["text"].split("\n")[0] for part in content if part["type"] == "text"
                and part["text"].startswith("#")]
    assert headings == ["# Task", *(f"## Turn {number}" for number in range(1, 6)),
                        "# Final screen"]
    screens = [content[index - 1]["text"] for index, part in enumerate(content)
               if part["type"] == "image_url"]
    # The first turn, the turn with a note, the last turn and the final screen.
    assert screens == ["## Turn 1", "## Turn 3", "## Turn 5", "# Final screen"]
    texts = [part["text"] for part in content if part["type"] == "text"]
    assert ("Game state: player position (100, 100) pixels, facing down\n"
            "Characters on screen, offset from you in pixels:\n"
            "- Lombre: 16 down, facing up\n"
            "Reasoning: Lombre is below.\nAction: A\nNote: Done: Lombre answered.") in texts
    assert texts[-1] == "Game state: player position (100, 100) pixels, facing down"


def test_no_turns_raise_without_a_request(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    with pytest.raises(ValueError, match="no turns"):
        ChatReviewer(SETTINGS).review("Talk to Lombre", [], FINAL)
    assert sent == []


@pytest.mark.parametrize("change", [
    {"verdict": "done"},
    {"summary": " "},
    {"evidence": None},
    {"findings": [{"kind": "rumour", "text": "Lombre likes rain."}]},
    {"findings": [{"kind": "dialogue", "text": " "}]},
    {"findings": [{"kind": "dialogue"}]},
    {"findings": "Lombre: 'Hello.'"},
    {"facts": []},
])
def test_invalid_reviews_raise(monkeypatch, change):
    answering(monkeypatch, {**ANSWER, **change})
    with pytest.raises(ValueError, match="invalid"):
        ChatReviewer(SETTINGS).review("Talk to Lombre", [turn()], FINAL)


def test_a_failed_review_becomes_a_review_error():
    reviewer = ScriptedReviewer(error=TimeoutError("timed out"))
    assert review(reviewer, "Talk to Lombre", [turn()], FINAL) == ReviewError(
        "TimeoutError: timed out")
    assert reviewer.reviews == [("Talk to Lombre", (turn(),), FINAL)]


def test_the_reviewer_keeps_the_raw_responses_of_its_latest_review(monkeypatch):
    answering(monkeypatch, ANSWER)
    reviewer = ChatReviewer(SETTINGS)
    reviewer.review("Talk to Lombre", [turn()], FINAL)
    [response] = reviewer.last_responses
    assert json.loads(response["choices"][0]["message"]["content"]) == ANSWER
    answering(monkeypatch, {**ANSWER, "verdict": "done"})
    with pytest.raises(ValueError, match="invalid verdict"):
        reviewer.review("Talk to Lombre", [turn()], FINAL)
    [failed] = reviewer.last_responses  # only the latest review's, kept when it fails
    assert json.loads(failed["choices"][0]["message"]["content"])["verdict"] == "done"
