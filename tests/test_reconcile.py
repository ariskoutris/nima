"""Check the reconcile request and its handling of chat answers."""

import io
import json
from urllib.request import Request

import pytest

from nima import chat
from nima.reconcile import RECONCILE_INSTRUCTIONS, ChatReconciler, ReconcileInput

SETTINGS = chat.ChatSettings("https://example.invalid", "test")
INPUT = ReconcileInput("# Game facts", "# Rules", "## Gate", ("Locked", "Needs key"), 7)


def test_the_reconciler_sends_what_it_knows_with_the_lines_learned_and_returns_the_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []
    response = {"choices": [{"message": {"content": '{"knowledge":"  ## Keys  "}'}}]}

    def urlopen(request: Request, timeout: int) -> io.BytesIO:
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(chat, "urlopen", urlopen)
    reconciler = ChatReconciler(SETTINGS)
    assert reconciler.reconcile(INPUT) == "## Keys"
    assert reconciler.last_response == response
    [payload] = requests
    assert payload["max_tokens"] == 8192
    assert "tools" not in payload
    assert payload["messages"] == [
        {"role": "system", "content": RECONCILE_INSTRUCTIONS},
        {"role": "user", "content": [{"type": "text", "text": (
            "# Game facts\n\n# Rules\n\n# Knowledge base\n## Gate\n\n"
            "# Learned in attempt 7\n- Locked\n- Needs key")}]},
    ]
    assert RECONCILE_INSTRUCTIONS.endswith(
        "Then answer with a JSON object of these fields:\n- knowledge: the whole knowledge base.")
    schema = payload["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"] == {
        "type": "object", "additionalProperties": False, "required": ["knowledge"],
        "properties": {"knowledge": {"type": "string"}},
    }
    reconciler.reconcile(ReconcileInput("", "", "", ("Open",), None))
    assert requests[1]["messages"][1]["content"][0]["text"] == (
        "# Knowledge base\n(empty)\n\n# Learned\n- Open")


@pytest.mark.parametrize(("choice", "message"), [
    ({"finish_reason": "length"}, "max_tokens"),
    ({"message": {"content": "{"}}, "invalid answer"),
    ({"message": {"content": "[]"}}, "object"),
    ({"message": {"content": "{}"}}, "knowledge"),
    ({"message": {"content": '{"knowledge":"text","extra":0}'}}, "knowledge"),
    ({"message": {"content": '{"knowledge":null}'}}, "non-empty string"),
    ({"message": {"content": '{"knowledge":""}'}}, "non-empty string"),
    ({"message": {"content": '{"knowledge":"  "}'}}, "non-empty string"),
])
def test_an_invalid_answer_raises_after_one_request(monkeypatch: pytest.MonkeyPatch, choice: dict,
                                                    message: str) -> None:
    response = {"choices": [choice]}
    calls = []

    def post(*args: object) -> dict:
        calls.append(args)
        return response

    monkeypatch.setattr(chat, "post", post)
    reconciler = ChatReconciler(SETTINGS)
    with pytest.raises(chat.InvalidAnswer, match=message):
        reconciler.reconcile(INPUT)
    assert len(calls) == 1
    assert reconciler.last_response == response


def test_endpoint_errors_raise_and_keep_the_response(monkeypatch: pytest.MonkeyPatch) -> None:
    reconciler = ChatReconciler(SETTINGS)
    response = {"error": "busy"}
    monkeypatch.setattr(chat, "post", lambda *args: response)
    with pytest.raises(ValueError, match="busy"):
        reconciler.reconcile(INPUT)
    assert reconciler.last_response == response

    def offline(*args: object) -> dict:
        raise OSError("offline")

    monkeypatch.setattr(chat, "post", offline)
    with pytest.raises(OSError, match="offline"):
        reconciler.reconcile(INPUT)
    assert reconciler.last_response is None
