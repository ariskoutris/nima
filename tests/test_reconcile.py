"""Check the reconcile request and its handling of chat answers."""

import io
import json
from urllib.request import Request

import pytest

from nima import chat
from nima.reconcile import RECONCILE_PROMPT, ChatReconciler, ReconcileInput

SETTINGS = chat.ChatSettings("https://example.invalid", "test")
INPUT = ReconcileInput("# Game instructions", "## Gate", ("Locked", "Needs key"), 7)


def test_the_reconciler_sends_what_it_knows_with_the_lines_learned_and_returns_the_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []
    response = {"choices": [{"message": {"content": '{"memory":"  ## Keys  "}'}}]}

    def urlopen(request: Request, timeout: int) -> io.BytesIO:
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(chat, "urlopen", urlopen)
    reconciler = ChatReconciler(SETTINGS)
    assert reconciler.reconcile(INPUT) == "## Keys"
    assert reconciler.last_response == response
    [payload] = requests
    assert payload["max_tokens"] == 16384
    assert "tools" not in payload
    assert payload["messages"] == [
        {"role": "system", "content": RECONCILE_PROMPT},
        {"role": "user", "content": [{"type": "text", "text": (
            "# Game instructions\n\n# Memory\n## Gate\n\n"
            "# Learned in attempt 7\n- Locked\n- Needs key")}]},
    ]
    assert RECONCILE_PROMPT.endswith(
        "Then answer with a JSON object of these fields:\n- memory: the whole memory.")
    schema = payload["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"] == {
        "type": "object", "additionalProperties": False, "required": ["memory"],
        "properties": {"memory": {"type": "string"}},
    }
    reconciler.reconcile(ReconcileInput("", "", ("Open",), None))
    assert requests[1]["messages"][1]["content"][0]["text"] == (
        "# Memory\n(empty)\n\n# Learned\n- Open")
    reconciler.reconcile(ReconcileInput("", "", ("Open",), None, rejected="cut off"))
    assert requests[2]["messages"][1]["content"][0]["text"] == (
        "# Memory\n(empty)\n\n# Learned\n- Open\n\n"
        "Your last answer was rejected. cut off\nAnswer again.")


@pytest.mark.parametrize(("choice", "message"), [
    ({"finish_reason": "length"}, "max_tokens"),
    ({"message": {"content": "{"}}, "invalid answer"),
    ({"message": {"content": "[]"}}, "object"),
    ({"message": {"content": "{}"}}, "memory"),
    ({"message": {"content": '{"memory":"text","extra":0}'}}, "memory"),
    ({"message": {"content": '{"memory":null}'}}, "non-empty string"),
    ({"message": {"content": '{"memory":""}'}}, "non-empty string"),
    ({"message": {"content": '{"memory":"  "}'}}, "non-empty string"),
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


def answer(memory: str) -> dict:
    return {"choices": [{"message": {"content": json.dumps({"memory": memory})}}]}


def test_a_rewrite_that_drops_most_of_a_long_memory_raises(
        monkeypatch: pytest.MonkeyPatch) -> None:
    memory = "## Gate\n" + "- Locked until the key is found (attempt 3).\n" * 60
    reconciler = ChatReconciler(SETTINGS)
    monkeypatch.setattr(chat, "post", lambda *args: answer("## Gate"))
    with pytest.raises(chat.InvalidAnswer, match=f"kept 7 of {len(memory.strip())} characters"):
        reconciler.reconcile(ReconcileInput("", memory, ("Open",), 8))
    most = memory.strip()[:len(memory.strip()) * 3 // 5]
    monkeypatch.setattr(chat, "post", lambda *args: answer(most))
    assert reconciler.reconcile(ReconcileInput("", memory, ("Open",), 8)) == most.strip()


def test_unreconciled_lines_may_shrink_to_little(monkeypatch: pytest.MonkeyPatch) -> None:
    subjects = "## Gate\n" + "- Locked until the key is found (attempt 3).\n" * 50
    repeats = "## Unreconciled lines\n" + "- (attempt 5) The key is in the shed.\n" * 80
    merged = subjects + "## Key\n- The key is in the shed (attempt 5)."
    monkeypatch.setattr(chat, "post", lambda *args: answer(merged))
    reconciler = ChatReconciler(SETTINGS)
    assert reconciler.reconcile(ReconcileInput("", subjects + repeats, ("Open",), 8)) == merged
    monkeypatch.setattr(chat, "post", lambda *args: answer("## Key\n- In the shed."))
    with pytest.raises(chat.InvalidAnswer, match=f"of {len(subjects.strip())} characters"):
        reconciler.reconcile(ReconcileInput("", subjects + repeats, ("Open",), 8))


def test_a_short_memory_may_shrink_further(monkeypatch: pytest.MonkeyPatch) -> None:
    memory = "## Unreconciled lines\n- (attempt 3) Locked.\n- (attempt 4) Locked."
    monkeypatch.setattr(chat, "post", lambda *args: answer("## Gate\n- Locked."))
    assert ChatReconciler(SETTINGS).reconcile(ReconcileInput("", memory, ("Open",), 8)) == (
        "## Gate\n- Locked.")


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
