"""The chat model sends the instructions with ordered screenshots and reads typed answers."""

import io
import json

import pytest
from fakes import FRAME

from emulator import Frame
from nima import chat
from nima.actions import Press, Stop
from nima.chat import ChatSettings, internal_reasoning, read_settings, scaled, token_usage
from nima.memory import Context, Progress, RecentTurn
from nima.model import ChatModel, Reply
from nima.prompts import INSTRUCTIONS
from nima.session import Character, GameState, Observation

UNKNOWN = GameState(None, None, None)
MEMORY = (RecentTurn(Observation(FRAME, "before.png", UNKNOWN), Press("UP"),
                      "Walk up to the door.", "Find the exit"),
          RecentTurn(Observation(FRAME, "manual.png", UNKNOWN), Press("A"), None,
                      "Find the exit"))
SETTINGS = ChatSettings("http://endpoint/v1/chat/completions", "vendor/model", "TEST_KEY", 512,
                        {"reasoning": {"effort": "low"}})
EMPTY = {"note": ""}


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


def test_request_carries_instructions_settings_and_memory(monkeypatch):
    sent = answering(monkeypatch, reply({
        "reasoning": " The door is ahead. ", "note": " Done: found\n the door. ",
        "action": "DOWN"}))
    chat_model = ChatModel(SETTINGS)
    context = Context("Find the exit", "Avoid walls", MEMORY, UNKNOWN,
                      notes=("Done: left the bedroom.", "Failed: the east door is locked."))
    answer = chat_model.call(context, FRAME)
    assert answer == Reply(Press("DOWN"), "The door is ahead.", "Done: found the door.")
    assert sent[0].full_url == "http://endpoint/v1/chat/completions"
    assert sent[0].get_header("Authorization") == "Bearer secret"
    payload = json.loads(sent[0].data)
    # The actor's request offers no tools.
    assert set(payload) == {"reasoning", "model", "messages", "response_format", "max_tokens"}
    assert payload["model"] == "vendor/model" and payload["max_tokens"] == 512
    assert payload["reasoning"]["effort"] == "low"  # the settings' request extras
    system, user = payload["messages"]
    assert system["content"] == INSTRUCTIONS
    assert "outcome you've already observed" in system["content"]
    assert "# Task\nFind the exit" in user["content"][0]["text"]
    assert ("# Knowledge\nAvoid walls\n\n# Your notes\n- Done: left the bedroom.\n"
            "- Failed: the east door is locked.\n\n# Actions" in user["content"][0]["text"])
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
    answering(monkeypatch, reply({"reasoning": "The dialogue closed.", **EMPTY,
                                  "action": action}))
    answer = ChatModel(SETTINGS).call(Context("Find the exit", "", MEMORY, UNKNOWN), FRAME)
    assert answer == Reply(Stop(outcome), "The dialogue closed.", None)


def test_a_blank_note_is_no_note_and_an_empty_memory_is_shown_as_none_yet(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Wait.", "note": " \n ",
                                         "action": "WAIT"}))
    answer = ChatModel(SETTINGS).call(Context("Talk", "", (), UNKNOWN), FRAME)
    assert answer.note is None
    text = json.loads(sent[0].data)["messages"][1]["content"][0]["text"]
    assert "# Task\nTalk\n\n# Your notes\n(none yet)\n\n# Actions" in text


def test_endpoints_without_a_key_get_no_authorization(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Wait.", **EMPTY, "action": "WAIT"}))
    local = ChatModel(ChatSettings("http://localhost/v1/chat/completions", "local"))
    local.call(Context("Talk", "", (), UNKNOWN), FRAME)
    assert sent[0].get_header("Authorization") is None
    assert local.name == "local"


def test_a_named_key_must_be_set(monkeypatch):
    monkeypatch.delenv("TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_KEY is required"):
        ChatModel(SETTINGS)


def test_settings_come_from_the_model_table(tmp_path):
    settings = read_settings()  # the repository's config.toml
    assert settings.url.endswith("/chat/completions") and settings.name
    config = tmp_path / "config.toml"
    config.write_text('[model]\nurl = "http://x"\nname = "m"\ntemperature = 0\n')
    with pytest.raises(TypeError):
        read_settings(config)


@pytest.mark.parametrize("response,message", [
    (reply({"reasoning": "Start.", **EMPTY, "action": "START"}), "unknown action"),
    (reply({"reasoning": "Press A.", **EMPTY, "action": ["A"]}), "unknown action"),
    (reply({"reasoning": " ", **EMPTY, "action": "A"}), "no reasoning"),
    (reply({"reasoning": "Press A.", "note": None, "action": "A"}), "invalid note"),
    (reply({"reasoning": "Press A.", "note": ["Done."], "action": "A"}), "invalid note"),
    (reply({"reasoning": "Press A.", **EMPTY, "extra": "", "action": "A"}), "invalid answer"),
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


def test_token_usage_splits_reasoning_out_of_output():
    usage = {"prompt_tokens": 900, "completion_tokens": 60,
             "completion_tokens_details": {"reasoning_tokens": 20}}
    assert token_usage({"usage": usage}) == {"prompt": 900, "output": 40, "reasoning": 20}


def test_token_usage_without_reasoning_or_usage():
    usage = {"prompt_tokens": 900, "completion_tokens": 60}
    assert token_usage({"usage": usage}) == {"prompt": 900, "output": 60, "reasoning": None}
    assert token_usage({"choices": []}) is None
    assert token_usage(None) is None


def test_scaled_repeats_each_pixel_across_and_down():
    red, blue = bytes([255, 0, 0, 255]), bytes([0, 0, 255, 255])
    big = scaled(Frame(2, 1, red + blue), 2)
    assert (big.width, big.height) == (4, 2)
    assert big.rgba == (red * 2 + blue * 2) * 2


def test_game_state_follows_each_screenshot_it_belongs_to(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Blocked.", **EMPTY, "action": "DOWN"}))
    memory = (RecentTurn(Observation(FRAME, "before.png", GameState((120, 88), None, "west")),
                          Press("LEFT"), "Step left.", "Find the exit"),)
    context = Context("Find the exit", "", memory, GameState(None, (4, 7), "west"))
    ChatModel(SETTINGS).call(context, FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    texts = [part.get("text") for part in user[1:]]
    assert texts == ["## Turn -1", None,
                     "Game state: player position (120, 88) pixels, facing west\n"
                     "Reasoning: Step left.\nAction: LEFT",
                     "# Current screenshot", None,
                     "# Game state\nplayer tile (4, 7), facing west"]


def test_on_screen_characters_are_described_relative_to_the_player(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Face it.", **EMPTY, "action": "DOWN"}))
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


def test_turns_of_an_earlier_task_are_labelled_and_the_previous_task_follows_the_task(
        monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go back.", **EMPTY, "action": "DOWN"}))
    memory = (RecentTurn(Observation(FRAME, "exit.png", UNKNOWN), Press("UP"), "Leave.",
                          "Leave north"),
              RecentTurn(Observation(FRAME, "manual.png", UNKNOWN), Press("B"), None,
                          "Leave north"),
              RecentTurn(Observation(FRAME, "back.png", UNKNOWN), Press("DOWN"), "Go back.",
                          "Talk to Mew"))
    previous = Progress("Leave north", "complete", "Walked off the north edge.", "Exit: left.")
    ChatModel(SETTINGS).call(Context("Talk to Mew", "", memory, UNKNOWN,
                                     previous_task=previous), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nTalk to Mew\n\n# Previous task\nLeave north\n"
        "Review (complete): Walked off the north edge.\n\n# Your notes")
    headings = [part["text"] for part in user if part.get("text", "").startswith("## Turn")]
    assert headings == ["## Turn -3 (earlier task: Leave north)",
                        "## Turn -2 (operator, earlier task: Leave north)", "## Turn -1"]


def test_operator_turns_from_before_any_task_are_labelled(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", **EMPTY, "action": "UP"}))
    memory = (RecentTurn(Observation(FRAME, "manual.png", UNKNOWN), Press("B"), None, ""),)
    ChatModel(SETTINGS).call(Context("Find the exit", "", memory, UNKNOWN), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert "## Turn -1 (operator, no task)" in [part.get("text") for part in user]


def test_the_task_progress_follows_the_task(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", **EMPTY, "action": "UP"}))
    progress = Progress("Talk to the five", "incomplete", "Talked to two.",
                        "Lombre: done, its box closed. Mew: nothing shows it.")
    ChatModel(SETTINGS).call(Context("Talk to the five", "", (), UNKNOWN, progress=progress),
                             FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nTalk to the five\n\n# Progress so far\nReview (incomplete): Talked to two.\n"
        "Parts of the task: Lombre: done, its box closed. Mew: nothing shows it.\n\n# Your notes")


def test_guidance_follows_the_task(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "Go.", **EMPTY, "action": "UP"}))
    ChatModel(SETTINGS).call(Context("Buy a berry", "", (), UNKNOWN,
                                     guidance="The shop is west of the plaza."), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert user[0]["text"].startswith(
        "# Task\nBuy a berry\n\n# Guidance\nThe shop is west of the plaza."
        "\n\n# Your notes")


def test_an_action_the_session_did_not_send_says_so(monkeypatch):
    sent = answering(monkeypatch, reply({"reasoning": "A menu.", **EMPTY, "action": "B"}))
    memory = (RecentTurn(Observation(FRAME, "before.png", UNKNOWN), Press("UP"), "Step up.",
                          "Find the exit", sent=False),)
    ChatModel(SETTINGS).call(Context("Find the exit", "", memory, UNKNOWN), FRAME)
    user = json.loads(sent[0].data)["messages"][1]["content"]
    assert ("Action: UP (not sent: the screen changed before it arrived)"
            in user[3]["text"])


def test_the_actor_stops_instead_of_getting_what_the_task_lacks():
    assert ("When the task needs something you lack, such as money or an item, stop with "
            "STOP_STUCK and say what is missing: don't sell, buy or otherwise get it"
            in INSTRUCTIONS)
