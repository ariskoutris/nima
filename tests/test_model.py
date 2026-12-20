"""The chat model sends the actor's prompt with ordered screenshots and reads typed answers."""

import io
import json
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError

import pytest
from fakes import FRAME

from emulator import Frame
from nima import chat
from nima.actions import Press, Stop, Wait
from nima.chat import ChatSettings, internal_reasoning, read_settings, scaled, token_usage
from nima.memory import Context, Progress, RecentTurn
from nima.model import ChatModel, Reply
from nima.prompts import ACTOR_PROMPT
from nima.session import Character, GameState, Observation, Teammate

UNKNOWN = GameState(None, None, None)
RECENT_TURNS = (RecentTurn(Observation(FRAME, "before.png", UNKNOWN), Press("UP"),
                      "Walk up to the door.", "Find the exit"),
          RecentTurn(Observation(FRAME, "manual.png", UNKNOWN), Press("A"), None,
                      "Find the exit"))
SETTINGS = ChatSettings("http://endpoint/v1/chat/completions", "vendor/model", "TEST_KEY", 512,
                        {"reasoning": {"effort": "low"}})


def answering(monkeypatch, *responses):
    """Answer requests in order; return the requests sent."""
    sent = []
    replies = iter(responses)

    def fake_urlopen(request, timeout):
        sent.append(request)
        return io.BytesIO(json.dumps(next(replies)).encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)
    return sent


def reply(answer, finish_reason="stop"):
    return {"choices": [{"finish_reason": finish_reason, "message": {
        "content": json.dumps(answer), "reasoning": "The NPC is ahead."}}],
        "usage": {"completion_tokens": 50}}


def test_request_carries_the_prompt_settings_and_recent_turns(monkeypatch):
    sent = answering(monkeypatch, reply({
        "reasoning": " The door is ahead. ", "note": "", "action": "DOWN"}))
    chat_model = ChatModel(SETTINGS)
    context = Context("Find the exit", "# Game instructions\nAvoid walls", RECENT_TURNS, UNKNOWN)
    answer = chat_model.call(context, FRAME)
    assert answer == Reply(Press("DOWN"), "The door is ahead.")
    assert sent[0].full_url == "http://endpoint/v1/chat/completions"
    assert sent[0].get_header("Authorization") == "Bearer secret"
    payload = json.loads(sent[0].data)
    # The actor's request offers no tools.
    assert set(payload) == {"reasoning", "model", "messages", "response_format", "max_tokens"}
    assert payload["model"] == "vendor/model" and payload["max_tokens"] == 512
    assert payload["reasoning"]["effort"] == "low"  # the settings' request extras
    system, user = payload["messages"]
    assert system["content"] == ACTOR_PROMPT
    assert "# Task\nFind the exit" in user["content"][0]["text"]
    assert "# Game instructions\nAvoid walls\n\n# Actions" in user["content"][0]["text"]
    assert user["content"][0]["text"].endswith("# Earlier turns (oldest first)")
    texts = [part.get("text") for part in user["content"]]
    assert texts == [user["content"][0]["text"],
                     "## Turn -2", None,
                     "Game state: unknown\nReasoning: Walk up to the door.\nAction: UP",
                     "## Turn -1 (operator)", None, "Game state: unknown\nAction: A",
                     "# Current screenshot", None, "# Game state\nunknown"]
    assert all(part["image_url"]["url"].startswith("data:image/png;base64,")
               for part in user["content"] if part["type"] == "image_url")
    schema = payload["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["reasoning", "note", "action"]
    assert schema["required"] == ["reasoning", "note", "action"]
    assert {"WAIT", "STOP_STUCK"} <= set(schema["properties"]["action"]["enum"])
    assert chat_model.last_response["choices"][0]["message"]["reasoning"] == "The NPC is ahead."


@pytest.mark.parametrize("action,outcome", [
    ("STOP_COMPLETE", "complete"), ("STOP_STUCK", "stuck"), ("STOP_INVALID", "invalid")])
def test_each_stop_action_carries_its_outcome(monkeypatch, action, outcome):
    answering(monkeypatch, reply({"reasoning": "The dialogue closed.", "note": "",
                                  "action": action}))
    answer = ChatModel(SETTINGS).call(Context("Find the exit", "", RECENT_TURNS, UNKNOWN), FRAME)
    assert answer == Reply(Stop(outcome), "The dialogue closed.")


def test_endpoints_without_a_key_get_no_authorization(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Wait.", "note": "", "action": "WAIT"}))
    local = ChatModel(ChatSettings("http://localhost/v1/chat/completions", "local"))
    local.call(Context("Talk", "", (), UNKNOWN), FRAME)
    assert sent[0].get_header("Authorization") is None
    assert local.name == "local"


def test_a_named_key_must_be_set(monkeypatch):
    monkeypatch.delenv("TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_KEY is required"):
        ChatModel(SETTINGS)


def test_settings_come_from_each_role_table(tmp_path):
    for role in ("actor", "review", "orchestrator", "reconcile"):
        settings = read_settings(role)  # the repository's config.toml
        assert settings.url.endswith("/chat/completions") and settings.name
    config = tmp_path / "config.toml"
    config.write_text('[actor]\nurl = "http://x"\nname = "m"\n'
                      '[review]\nurl = "http://x"\nname = "m"\ntemperature = 0\n')
    assert read_settings("actor", config) == ChatSettings("http://x", "m")
    with pytest.raises(TypeError):
        read_settings("review", config)


@pytest.mark.parametrize("exc, worth", [
    (chat.InvalidAnswer("cut off"), True),
    (chat.NoChoices("no choices: {'code': 502}"), True),
    (HTTPError("u", 404, "Not Found", {}, None), True),
    (HTTPError("u", 429, "Too Many Requests", {}, None), True),
    (HTTPError("u", 502, "Bad Gateway", {}, None), True),
    (HTTPError("u", 400, "Bad Request", {}, None), False),
    (HTTPError("u", 402, "Payment Required", {}, None), False),
    (URLError("refused"), True),
    (TimeoutError("timed out"), True),
    (ConnectionResetError("reset"), True),
    (IncompleteRead(b""), True),
    (json.JSONDecodeError("truncated", "{", 1), True),
    (RuntimeError("bug"), False),
])
def test_passing_failures_are_worth_retrying_and_permanent_ones_are_not(exc, worth):
    assert chat.worth_retrying(exc) is worth


def test_a_rejected_answer_is_named_after_the_game_state(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Press A.", "note": "", "action": "A"}))
    context = Context("Talk", "", (), UNKNOWN, rejected="m returned an invalid answer")
    ChatModel(SETTINGS).call(context, FRAME)
    last = json.loads(sent[0].data)["messages"][1]["content"][-1]
    assert last == {"type": "text", "text": (
        "Your last answer was rejected. m returned an invalid answer\n"
        "Answer again with only the JSON object.")}


@pytest.mark.parametrize("response,message", [
    (reply({"reasoning": "Start.", "note": "", "action": "START"}), "unknown action"),
    (reply({"reasoning": "Press A.", "note": "", "action": ["A"]}), "unknown action"),
    (reply({"reasoning": " ", "note": "", "action": "A"}), "no reasoning"),
    (reply({"reasoning": "Press A.", "note": None, "action": "A"}), "invalid note"),
    (reply({"reasoning": "Press A.", "extra": "", "action": "A"}), "invalid answer"),
    (reply({"action": "A"}), "invalid answer"),
    (reply({"button": "A"}), "invalid answer"),
    (reply({}, finish_reason="length"), "max_tokens"),
    ({"error": {"message": "No endpoints found.", "code": 404}},
     "returned no choices: .*No endpoints found"),
    ({"choices": []}, "returned no choices"),
])
def test_invalid_answers_raise_and_keep_the_response(monkeypatch, response, message):
    answering(monkeypatch, response)
    chat_model = ChatModel(SETTINGS)
    with pytest.raises(ValueError, match=message):
        chat_model.call(Context("Talk", "", (), UNKNOWN), FRAME)
    assert chat_model.last_response == response


@pytest.mark.parametrize("message, expected", [
    ({"content": "{}", "reasoning": "OpenRouter."}, "OpenRouter."),
    ({"content": "{}", "reasoning_content": "vLLM."}, "vLLM."),
    ({"content": "{}"}, None),
])
def test_internal_reasoning_reads_either_provider_field(message, expected):
    assert internal_reasoning({"choices": [{"message": message}]}) == expected
    assert internal_reasoning(None) is None


def test_token_usage_splits_reasoning_out_of_output_and_keeps_cost():
    usage = {"prompt_tokens": 900, "completion_tokens": 60, "cost": 0.0002,
             "completion_tokens_details": {"reasoning_tokens": 20}}
    assert token_usage({"usage": usage}) == {"prompt": 900, "output": 40, "reasoning": 20,
                                             "cost": 0.0002}


def test_token_usage_without_reasoning_cost_or_usage():
    usage = {"prompt_tokens": 900, "completion_tokens": 60}
    assert token_usage({"usage": usage}) == {"prompt": 900, "output": 60, "reasoning": None,
                                             "cost": None}
    assert token_usage({"choices": []}) is None
    assert token_usage(None) is None


def test_scaled_repeats_each_pixel_across_and_down():
    red, blue = bytes([255, 0, 0, 255]), bytes([0, 0, 255, 255])
    big = scaled(Frame(2, 1, red + blue), 2)
    assert (big.width, big.height) == (4, 2)
    assert big.rgba == (red * 2 + blue * 2) * 2


def test_game_state_follows_each_screenshot_it_belongs_to(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Blocked.", "note": "", "action": "DOWN"}))
    recent_turns = (RecentTurn(Observation(FRAME, "before.png", GameState((120, 88), None, "west")),
                          Press("LEFT"), "Step left.", "Find the exit"),)
    context = Context("Find the exit", "", recent_turns, GameState(None, (4, 7), "west"))
    ChatModel(SETTINGS).call(context, FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    texts = [part.get("text") for part in user[1:]]
    assert texts == ["## Turn -1", None,
                     "Game state: player position (120, 88) pixels, facing west\n"
                     "Reasoning: Step left.\nAction: LEFT",
                     "# Current screenshot", None,
                     "# Game state\nplayer tile (4, 7), facing west"]


def test_on_screen_characters_are_described_relative_to_the_player(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Face it.", "note": "", "action": "DOWN"}))
    state = GameState((464, 332), None, "west", (
        Character("Granbull", (456, 352), "south"), Character("Lombre", (464, 332), "east")),
        "Quilava")
    ChatModel(SETTINGS).call(Context("Talk", "", (), state), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[-1]["text"] == (
        "# Game state\nYou play as Quilava.\nplayer position (464, 332) pixels, facing west\n"
        "Characters on screen, offset from you in pixels:\n"
        "- Granbull: 8 left, 20 down, facing south\n"
        "- Lombre: same position, facing east")


def test_teammates_are_described_by_hp_and_tile_offset(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Help her.", "note": "", "action": "LEFT"}))
    state = GameState(None, (35, 16), "south", hp=(30, 34),
                      team=(Teammate("Treecko", (34, 18), 12, 36),))
    ChatModel(SETTINGS).call(Context("Explore", "", (), state), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[-1]["text"] == (
        "# Game state\nplayer tile (35, 16), facing south, HP 30/34\n"
        "Your teammates on this floor, offset from you in tiles:\n"
        "- Treecko: HP 12/36, 1 left, 2 down")


def test_turns_of_an_earlier_task_are_labelled_and_the_previous_task_follows_the_task(
        monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go back.", "note": "", "action": "DOWN"}))
    recent_turns = (RecentTurn(Observation(FRAME, "exit.png", UNKNOWN), Press("UP"), "Leave.",
                          "Leave north"),
              RecentTurn(Observation(FRAME, "manual.png", UNKNOWN), Press("B"), None,
                          "Leave north"),
              RecentTurn(Observation(FRAME, "back.png", UNKNOWN), Press("DOWN"), "Go back.",
                          "Talk to Mew"))
    previous = Progress("Leave north", "Walked off the north edge.")
    ChatModel(SETTINGS).call(Context("Talk to Mew", "", recent_turns, UNKNOWN,
                                     previous_task=previous), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nTalk to Mew\n\n# Previous task\nLeave north\n"
        "Progress: Walked off the north edge.\n\n# Actions")
    headings = [part["text"] for part in user if part.get("text", "").startswith("## Turn")]
    assert headings == ["## Turn -3 (earlier task: Leave north)",
                        "## Turn -2 (operator, earlier task: Leave north)", "## Turn -1"]


def test_operator_turns_from_before_any_task_are_labelled(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", "note": "", "action": "UP"}))
    recent_turns = (RecentTurn(Observation(FRAME, "manual.png", UNKNOWN), Press("B"), None, ""),)
    ChatModel(SETTINGS).call(Context("Find the exit", "", recent_turns, UNKNOWN), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert "## Turn -1 (operator, no task)" in [part.get("text") for part in user]


def test_the_task_progress_follows_the_task(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", "note": "", "action": "UP"}))
    progress = Progress("Talk to the five", "Talked to two.")
    ChatModel(SETTINGS).call(Context("Talk to the five", "", (), UNKNOWN, progress=progress),
                             FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nTalk to the five\n\n# Progress so far\nTalked to two.\n\n# Actions")


def test_the_notes_follow_the_progress_oldest_first(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", "note": "", "action": "UP"}))
    progress = Progress("Talk to the five", "Talked to two.")
    ChatModel(SETTINGS).call(Context("Talk to the five", "", (), UNKNOWN, progress=progress,
                                     notes=("Lombre is by the pond.", "Mew isn't here.")),
                             FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nTalk to the five\n\n# Progress so far\nTalked to two.\n\n"
        "# Your notes (oldest first)\n- Lombre is by the pond.\n- Mew isn't here.\n\n# Actions")


def test_the_note_is_read_on_one_line(monkeypatch):
    answering(monkeypatch, reply({"reasoning": "Blocked.", "note": " The east door\n is locked. ",
                                  "action": "WAIT"}))
    answer = ChatModel(SETTINGS).call(Context("Find the exit", "", (), UNKNOWN), FRAME)
    assert answer == Reply(Wait(), "Blocked.", "The east door is locked.")


def test_guidance_follows_the_task(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", "note": "", "action": "UP"}))
    ChatModel(SETTINGS).call(Context("Buy a berry", "", (), UNKNOWN,
                                     guidance="The shop is west of the plaza."), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nBuy a berry\n\n# Guidance\nThe shop is west of the plaza."
        "\n\n# Actions")


def test_an_action_the_session_did_not_send_says_so(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "A menu.", "note": "", "action": "B"}))
    recent_turns = (RecentTurn(Observation(FRAME, "before.png", UNKNOWN), Press("UP"), "Step up.",
                          "Find the exit", sent=False),)
    ChatModel(SETTINGS).call(Context("Find the exit", "", recent_turns, UNKNOWN), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert ("Action: UP (not sent: the screen changed before it arrived)"
            in user[3]["text"])

