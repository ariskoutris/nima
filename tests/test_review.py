"""The chat reviewer reads an attempt's turns as text with key screenshots and returns its
summary, verdict and findings."""

import io
import json
from collections.abc import Sequence
from dataclasses import replace

import pytest
from fakes import FRAME, ScriptedReviewer

from emulator import Frame
from nima import chat
from nima.actions import Press, Stop
from nima.chat import ChatSettings, image
from nima.memory import Context, Progress, ReviewInput, Turn
from nima.review import (
    KEY_TURN_SPACING,
    MAX_SCREENSHOTS_PER_CALL,
    MAX_SCREENSHOTS_PER_REVIEW,
    REVIEW_INSTRUCTIONS,
    REVIEW_MAX_TOKENS,
    ChatReviewer,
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
          "verdict": "complete", "findings": [" Lombre by the pond: 'Hello\n there.' ", " "]}


def turn(reasoning="Lombre is below.", action=PRESS_A, frame=FRAME) -> Turn:
    observation = Observation(frame, "frames/000001.png", STATE)
    return Turn(observation, Context("Talk to Lombre", "", (), STATE), action, reasoning)


def review_input(turns: Sequence[Turn], *, progress: Progress | None = None,
                 previous_task: Progress | None = None, knowledge: str = "",
                 guidance: str = "") -> ReviewInput:
    return ReviewInput(1, "Talk to Lombre", tuple(turns), progress, previous_task, FINAL,
                       knowledge, guidance)


def frame(number: int) -> Frame:
    """A frame of one shade, so each turn's screenshot can be told apart."""
    return Frame(16, 16, bytes([number]) * 16 * 16 * 4)


def numbered_turns(count: int) -> list[Turn]:
    """Turns, each with its own frame."""
    return [turn(frame=frame(number)) for number in range(1, count + 1)]


def answering(monkeypatch, answer):
    """Answer every request with ``answer``; return the requests sent."""
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(answer)}}]}).encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)
    return sent


def responding(monkeypatch, *responses):
    """Answer requests with ``responses`` in order; return the requests sent."""
    sent = []
    replies = iter(responses)

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps(next(replies)).encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)
    return sent


def answered(answer=ANSWER):
    return {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps(answer)}}]}


def loading(*calls):
    """A response calling screenshots once per argument object in ``calls``."""
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [
            {"id": f"call-{index}", "type": "function", "function": {
                "name": "screenshots", "arguments": json.dumps(arguments)}}
            for index, arguments in enumerate(calls)]}}]}


def test_one_request_reads_every_turn_and_sees_key_screens(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    turns = [turn(frame=frame(1)), turn(frame=frame(2)),
             turn(frame=frame(3)), turn(frame=frame(4)),
             turn("Done.", Stop("complete"), frame=frame(5))]
    result = ChatReviewer(SETTINGS).review(review_input(turns))
    assert result == Review("Talked to Lombre.", "complete", "Turn 2 shows the box.",
                            ("Lombre by the pond: 'Hello there.'",), (1, 5))
    [payload] = sent
    assert payload["messages"][0]["content"] == REVIEW_INSTRUCTIONS
    [tool] = payload["tools"]
    assert tool["function"]["name"] == "screenshots"
    assert "turns 1 to 5" in tool["function"]["description"]
    assert tool["function"]["parameters"]["properties"]["turns"]["items"]["maximum"] == 5
    assert payload["max_tokens"] == REVIEW_MAX_TOKENS
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["summary", "evidence", "verdict", "findings"]
    assert schema["properties"]["findings"]["items"] == {"type": "string"}
    content = payload["messages"][1]["content"]
    headings = [part["text"].split("\n")[0] for part in content if part["type"] == "text"
                and part["text"].startswith("#")]
    assert headings == ["# Task", *(f"## Turn {number}" for number in range(1, 6)),
                        "# Final screen"]
    screens = [content[index - 1]["text"] for index, part in enumerate(content)
               if part["type"] == "image_url"]
    # The first turn, the last turn and the final screen.
    assert screens == ["## Turn 1", "## Turn 5", "# Final screen"]
    assert [part for part in content if part["type"] == "image_url"] == [
        image(frame(1)), image(frame(5)), image(FINAL.frame)]
    texts = [part["text"] for part in content if part["type"] == "text"]
    assert ("Game state: player position (100, 100) pixels, facing down\n"
            "Characters on screen, offset from you in pixels:\n"
            "- Lombre: 16 down, facing up\n"
            "Reasoning: Lombre is below.\nAction: A") in texts
    assert texts[-1] == "Game state: player position (100, 100) pixels, facing down"


def test_the_progress_comes_before_the_turns_since(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    progress = Progress("Talk to Lombre", "incomplete", "Walked to Lombre.",
                        "Talk: nothing shows it.")
    ChatReviewer(SETTINGS).review(review_input([turn()], progress=progress))
    content = sent[0]["messages"][1]["content"]
    assert content[0]["text"] == (
        "# Task\nTalk to Lombre\n\n# Progress so far\nReview (incomplete): Walked to Lombre.\n"
        "Parts of the task: Talk: nothing shows it.\n\n# Turns since")
    assert content[1]["text"] == "## Turn 1"


def test_review_receives_the_game_knowledge_used_for_the_turns(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    knowledge = "Dungeon movement is on a grid."

    ChatReviewer(SETTINGS).review(review_input([turn()], knowledge=knowledge))

    assert sent[0]["messages"][1]["content"][0]["text"] == (
        f"# Task\nTalk to Lombre\n\n# Knowledge\n{knowledge}\n\n# Turns"
    )


def test_review_receives_the_guidance_the_turns_were_played_with(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    ChatReviewer(SETTINGS).review(review_input([turn()], guidance="Lombre is north."))
    assert sent[0]["messages"][1]["content"][0]["text"] == (
        "# Task\nTalk to Lombre\n\n# Guidance the player was given\nLombre is north.\n\n# Turns"
    )


def test_resume_review_sends_the_previous_task_progress_and_new_turns_in_order(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    previous = Progress("Find Lombre", "complete", "Found Lombre by the pond.", "Lombre is here.")
    progress = Progress("Talk to Lombre", "incomplete", "Walked to Lombre.",
                        "Talk: nothing shows it.")
    input = review_input([turn()], progress=progress,
                         previous_task=previous)

    ChatReviewer(SETTINGS).review(input)

    assert sent[0]["messages"][1]["content"] == [
        {"type": "text", "text": (
            "# Task\nTalk to Lombre\n\n# Previous task\nFind Lombre\n"
            "Review (complete): Found Lombre by the pond.\n\n# Progress so far\n"
            "Review (incomplete): Walked to Lombre.\n"
            "Parts of the task: Talk: nothing shows it.\n\n# Turns since"
        )},
        {"type": "text", "text": "## Turn 1"},
        image(FRAME),
        {"type": "text", "text": (
            "Game state: player position (100, 100) pixels, facing down\n"
            "Characters on screen, offset from you in pixels:\n"
            "- Lombre: 16 down, facing up\n"
            "Reasoning: Lombre is below.\nAction: A"
        )},
        {"type": "text", "text": "# Final screen"},
        image(FINAL.frame),
        {"type": "text", "text": "Game state: player position (100, 100) pixels, facing down"},
    ]


def test_the_previous_task_comes_after_the_task(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    previous = Progress("Leave north", "complete", "Walked off the north edge.", "Exit: left.")
    ChatReviewer(SETTINGS).review(review_input([turn()], previous_task=previous))
    assert sent[0]["messages"][1]["content"][0]["text"] == (
        "# Task\nTalk to Lombre\n\n# Previous task\nLeave north\n"
        "Review (complete): Walked off the north edge.\n\n# Turns")


def test_no_turns_raise_without_a_request(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    with pytest.raises(ValueError, match="no turns"):
        ChatReviewer(SETTINGS).review(review_input([]))
    assert sent == []


@pytest.mark.parametrize("change", [
    {"verdict": "done"},
    {"summary": " "},
    {"evidence": None},
    {"findings": [{"text": "Lombre likes rain."}]},
    {"findings": [1]},
    {"findings": "Lombre: 'Hello.'"},
    {"facts": []},
])
def test_invalid_reviews_raise(monkeypatch, change):
    answering(monkeypatch, {**ANSWER, **change})
    with pytest.raises(ValueError, match="invalid"):
        ChatReviewer(SETTINGS).review(review_input([turn()]))


def test_a_failed_review_becomes_a_review_error():
    reviewer = ScriptedReviewer(error=TimeoutError("timed out"))
    input = review_input([turn()])
    assert review(reviewer, input) == ReviewError("TimeoutError: timed out")
    assert reviewer.reviews == [input]


def test_the_reviewer_keeps_the_raw_responses_of_its_latest_review(monkeypatch):
    answering(monkeypatch, ANSWER)
    reviewer = ChatReviewer(SETTINGS)
    reviewer.review(review_input([turn()]))
    [response] = reviewer.last_responses
    assert json.loads(response["choices"][0]["message"]["content"]) == ANSWER
    answering(monkeypatch, {**ANSWER, "verdict": "done"})
    with pytest.raises(ValueError, match="invalid verdict"):
        reviewer.review(review_input([turn()]))
    [failed] = reviewer.last_responses  # only the latest review's, kept when it fails
    assert json.loads(failed["choices"][0]["message"]["content"])["verdict"] == "done"


def test_the_review_loads_screenshots_of_other_turns(monkeypatch):
    sent = responding(monkeypatch, loading({"turns": [4, 2]}), answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(6)))
    assert result.shown_turns == (1, 2, 4, 6)
    *_, tool, shown = sent[1]["messages"]
    assert tool == {"role": "tool", "tool_call_id": "call-0",
                    "content": "The screenshots of turns 2, 4 follow."}
    assert shown == {"role": "user", "content": [
        {"type": "text", "text": "## Turn 2"}, image(frame(2)),
        {"type": "text", "text": "## Turn 4"}, image(frame(4))]}


def test_turns_already_shown_are_not_sent_again(monkeypatch):
    sent = responding(monkeypatch, loading({"turns": [1, 2]}), loading({"turns": [2, 3]}),
                      answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(6)))
    assert result.shown_turns == (1, 2, 3, 6)
    first, second = ([message["content"] for message in payload["messages"]
                      if message["role"] == "tool"][-1] for payload in sent[1:])
    assert first == "The screenshots of turn 2 follow. Already shown, so not sent again: turn 1."
    assert second == "The screenshots of turn 3 follow. Already shown, so not sent again: turn 2."
    assert sent[2]["messages"][-1] == {"role": "user", "content": [
        {"type": "text", "text": "## Turn 3"}, image(frame(3))]}


def test_loading_only_shown_turns_sends_no_screenshots(monkeypatch):
    sent = responding(monkeypatch, loading({"turns": [6]}), answered())
    ChatReviewer(SETTINGS).review(review_input(numbered_turns(6)))
    assert sent[1]["messages"][-1] == {"role": "tool", "tool_call_id": "call-0",
                                       "content": "Already shown, so not sent again: turn 6."}


@pytest.mark.parametrize("arguments", [
    {}, {"turns": [2], "why": "dialogue"}, {"turns": []}, {"turns": "2"}, {"turns": [True]},
    {"turns": [2.0]}, {"turns": [0]}, {"turns": [7]}])
def test_invalid_screenshot_arguments_are_rejected_back_to_the_model(monkeypatch, arguments):
    sent = responding(monkeypatch, loading(arguments), answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(6)))
    assert sent[1]["messages"][-1]["content"].startswith(
        "Error: invalid screenshots arguments")
    assert result.shown_turns == (1, 6)  # only the key turns
    [call] = result.tool_calls
    assert call.name == "screenshots" and call.arguments == arguments
    assert call.error.startswith("invalid screenshots arguments")


def key_turns(count: int) -> list[int]:
    return sorted({*range(1, count + 1, KEY_TURN_SPACING), count})


def other_turns(count: int) -> list[int]:
    return [number for number in range(1, count + 1) if number not in key_turns(count)]


def test_key_turns_are_every_spacing_th_turn_and_the_last(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    count = 2 * KEY_TURN_SPACING + 5
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(count)))
    assert result.shown_turns == (1, KEY_TURN_SPACING + 1, 2 * KEY_TURN_SPACING + 1, count)
    content = sent[0]["messages"][1]["content"]
    assert sum(part["type"] == "image_url" for part in content) == 5  # and the final screen


def test_one_call_loads_at_most_its_share_of_new_turns(monkeypatch):
    count = MAX_SCREENSHOTS_PER_CALL + 5
    allowed, extra = other_turns(count)[:MAX_SCREENSHOTS_PER_CALL], other_turns(count)[-1]
    responding(monkeypatch, loading({"turns": [1, *allowed, count]}), answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(count)))
    # key turns already shown don't count
    assert result.shown_turns == tuple(sorted({*key_turns(count), *allowed}))
    sent = responding(monkeypatch, loading({"turns": [*allowed, extra]}), answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(count)))
    assert f"at most {MAX_SCREENSHOTS_PER_CALL} new" in sent[1]["messages"][-1]["content"]
    assert result.shown_turns == tuple(key_turns(count))


def test_a_review_loads_at_most_its_budget_across_calls_and_responses(monkeypatch):
    count = MAX_SCREENSHOTS_PER_REVIEW + 10
    others = other_turns(count)
    batches = [others[start:start + MAX_SCREENSHOTS_PER_CALL]
               for start in range(0, MAX_SCREENSHOTS_PER_REVIEW, MAX_SCREENSHOTS_PER_CALL)]
    calls = [{"turns": batch} for batch in batches]
    shown = len(key_turns(count)) + MAX_SCREENSHOTS_PER_REVIEW
    responding(monkeypatch, loading(*calls), answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(count)))
    assert len(result.shown_turns) == shown
    sent = responding(monkeypatch, loading(calls[0]), loading(calls[1]),
                      loading(calls[2], {"turns": [others[-1]]}), answered())
    result = ChatReviewer(SETTINGS).review(review_input(numbered_turns(count)))
    rejection = next(message for message in sent[3]["messages"]
                     if message.get("tool_call_id") == "call-1")
    assert f"at most {MAX_SCREENSHOTS_PER_REVIEW} in all" in rejection["content"]
    assert len(result.shown_turns) == shown


def test_no_tool_is_offered_when_every_turn_was_shown(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    result = ChatReviewer(SETTINGS).review(review_input([turn(), turn()]))
    assert "tools" not in sent[0] and result.shown_turns == (1, 2)


def test_the_review_reads_which_actions_were_not_sent(monkeypatch):
    sent = answering(monkeypatch, ANSWER)
    unsent = replace(turn(), sent=False)
    ChatReviewer(SETTINGS).review(review_input([unsent]))
    texts = [part.get("text") or "" for part in sent[0]["messages"][1]["content"]]
    assert any("Action: A (not sent: the screen changed before it arrived)" in text
               for text in texts)
