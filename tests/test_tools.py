"""A request lets the model call tools, sends their results back, and returns its answer."""

import io
import json

import pytest
from fakes import FRAME

from nima import chat
from nima.chat import ChatSettings, image
from nima.tools import MAX_TOOL_ROUNDS, Tool, ToolAnswer, ToolCall, ToolResult, ask

SETTINGS = ChatSettings("http://endpoint/v1/chat/completions", "vendor/model", "TEST_KEY", 512,
                        {"reasoning": {"effort": "low"}})
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
          "required": ["answer"], "additionalProperties": False}
CONTENT = [{"type": "text", "text": "# Task\nFind the exit"}]


def endpoint(monkeypatch, *responses):
    """Answer requests with ``responses`` in order; return the payloads sent."""
    sent = []
    replies = iter(responses)

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps(next(replies)).encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)
    return sent


def answer(text="The exit is north.", finish_reason="stop"):
    return {"choices": [{"finish_reason": finish_reason, "message": {
        "role": "assistant", "content": json.dumps({"answer": text})}}]}


def tools(ran):
    """A text tool and an image tool; each records the arguments it ran with in ``ran``."""
    def lookup(arguments):
        ran.append(("lookup", arguments))
        return ToolResult(f"Found {arguments['query']}.")

    def screenshots(arguments):
        ran.append(("screenshots", arguments))
        return ToolResult(f"Screenshots of turns {arguments['turns']}.",
                          tuple((f"## Turn {number}", FRAME) for number in arguments["turns"]))

    return [Tool("lookup", "Look a fact up.", {"type": "object", "properties": {
                "query": {"type": "string"}}, "required": ["query"]}, lookup),
            Tool("screenshots", "Show the screenshots of turns.", {"type": "object", "properties": {
                "turns": {"type": "array", "items": {"type": "integer"}}},
                "required": ["turns"]}, screenshots)]


def test_an_answer_without_tool_calls_is_returned_after_one_request(monkeypatch):
    sent = endpoint(monkeypatch, answer())
    responses = []
    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools([]), responses)
    assert result == ToolAnswer({"answer": "The exit is north."}, ())
    assert responses == [answer()]
    [payload] = sent
    assert payload["messages"] == [{"role": "system", "content": "Find exits."},
                                   {"role": "user", "content": CONTENT}]
    assert set(payload) == {"reasoning", "model", "messages", "response_format", "max_tokens",
                            "tools", "tool_choice"}
    assert payload["response_format"]["json_schema"]["schema"] == SCHEMA
    assert payload["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in payload["tools"]] == ["lookup", "screenshots"]
    assert payload["tools"][0] == {"type": "function", "function": {
        "name": "lookup", "description": "Look a fact up.", "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}},
            "required": ["query"]}}}
    assert payload["reasoning"] == {"effort": "low"} and payload["max_tokens"] == 512


def calling(*calls, finish_reason="tool_calls"):
    """A response calling tools, each given as (id, name, arguments)."""
    return {"choices": [{"finish_reason": finish_reason, "message": {
        "role": "assistant", "content": None,
        "reasoning_details": [{"type": "reasoning.text", "text": "Turn 2 hides the box."}],
        "tool_calls": [{"id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments)}}
            for call_id, name, arguments in calls]}}]}


def test_tool_results_go_back_before_the_model_answers(monkeypatch):
    first = calling(("call-a", "lookup", {"query": "the exit"}),
                    ("call-b", "screenshots", {"turns": [2, 3]}))
    sent = endpoint(monkeypatch, first, answer())
    ran, responses = [], []
    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools(ran), responses)
    assert result == ToolAnswer({"answer": "The exit is north."}, (
        ToolCall("lookup", {"query": "the exit"}, None),
        ToolCall("screenshots", {"turns": [2, 3]}, None)))
    assert ran == [(call.name, call.arguments) for call in result.calls]
    assert responses == [first, answer()]
    assert [payload["tool_choice"] for payload in sent] == ["auto", "auto"]
    opening, call, tool_a, tool_b, shown = sent[1]["messages"][1:]
    assert opening == {"role": "user", "content": CONTENT}
    # The assistant message goes back unmodified, so a reasoning model continues from it.
    assert call == first["choices"][0]["message"]
    assert tool_a == {"role": "tool", "tool_call_id": "call-a", "content": "Found the exit."}
    assert tool_b == {"role": "tool", "tool_call_id": "call-b",
                      "content": "Screenshots of turns [2, 3]."}
    # Tool messages carry text only; their frames follow in one user message, labelled.
    assert shown == {"role": "user", "content": [
        {"type": "text", "text": "## Turn 2"}, image(FRAME),
        {"type": "text", "text": "## Turn 3"}, image(FRAME)]}


def test_a_round_without_frames_sends_no_user_message(monkeypatch):
    sent = endpoint(monkeypatch, calling(("call-a", "lookup", {"query": "the exit"})), answer())
    ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools([]), [])
    assert [message["role"] for message in sent[1]["messages"]] == [
        "system", "user", "assistant", "tool"]


def test_after_the_round_cap_the_model_must_answer(monkeypatch):
    rounds = [calling((f"call-{n}", "lookup", {"query": f"q{n}"}))
              for n in range(MAX_TOOL_ROUNDS)]
    sent = endpoint(monkeypatch, *rounds, answer())
    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools([]), [])
    assert len(result.calls) == MAX_TOOL_ROUNDS
    assert [payload["tool_choice"] for payload in sent] == ["auto"] * MAX_TOOL_ROUNDS + ["none"]
    assert sent[-1]["tools"] == sent[0]["tools"]  # still sent: the history refers to them


def test_a_tool_call_after_tools_are_turned_off_raises_without_running(monkeypatch):
    rounds = [calling((f"call-{n}", "lookup", {"query": f"q{n}"}))
              for n in range(MAX_TOOL_ROUNDS + 1)]
    endpoint(monkeypatch, *rounds)
    ran, responses = [], []
    with pytest.raises(ValueError, match="called a tool after tools were turned off"):
        ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools(ran), responses)
    assert len(ran) == MAX_TOOL_ROUNDS and responses == rounds


def raw_call(call_id="call-b", name="lookup", arguments='{"query": "the door"}'):
    call = {"type": "function", "function": {"name": name, "arguments": arguments}}
    return call if call_id is None else {"id": call_id, **call}


def raw_response(*calls, finish_reason="tool_calls", **message):
    return {"choices": [{"finish_reason": finish_reason, "message": {
        "role": "assistant", "content": None, "tool_calls": list(calls), **message}}]}


VALID = raw_call("call-a", "lookup", '{"query": "the exit"}')


@pytest.mark.parametrize("response,error", [
    (raw_response(VALID, raw_call(name="teleport")), "unknown tool 'teleport'"),
    (raw_response(VALID, raw_call(arguments="{query")), "invalid arguments"),
    (raw_response(VALID, raw_call(arguments="[1]")), "invalid arguments"),
    (raw_response(VALID, raw_call(call_id=None)), "without a unique id"),
    (raw_response(VALID, None), "malformed tool call"),
    (raw_response(VALID, raw_call(arguments=None)), "invalid arguments"),
    ({"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "tool_calls": {"id": "call-a"}}}]}, "malformed tool calls"),
    (raw_response(VALID, raw_call(call_id="call-a")), "without a unique id"),
    (raw_response(), "finished for tool calls but made none"),
    (raw_response(VALID, finish_reason="length"), "exhausted max_tokens"),
    (raw_response(refusal="I can't help with that."), "refused"),
    ({"error": {"message": "No endpoints found."}}, "returned no choices"),
    ({"choices": [{"finish_reason": "stop"}]}, "a choice without a message"),
])
def test_malformed_responses_raise_before_any_tool_runs(monkeypatch, response, error):
    endpoint(monkeypatch, response)
    ran, responses = [], []
    with pytest.raises(ValueError, match=error):
        ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools(ran), responses)
    assert ran == [] and responses == [response]


def test_an_answer_that_is_not_json_raises(monkeypatch):
    prose = {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": "The exit is north."}}]}
    endpoint(monkeypatch, prose)
    with pytest.raises(ValueError, match="invalid answer"):
        ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools([]), [])


def test_a_rejected_call_is_shown_to_the_model_which_may_call_again(monkeypatch):
    sent = endpoint(monkeypatch, calling(("call-a", "lookup", {"query": 7})),
                    calling(("call-b", "lookup", {"query": "the exit"})), answer())

    def lookup(arguments):
        if not isinstance(arguments["query"], str):
            raise ValueError("query must be text")
        return ToolResult(f"Found {arguments['query']}.")

    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA,
                 [Tool("lookup", "Look a fact up.", {"type": "object"}, lookup)], [])
    assert result.answer == {"answer": "The exit is north."}
    assert sent[1]["messages"][-1] == {
        "role": "tool", "tool_call_id": "call-a",
        "content": "Error: query must be text. Call lookup again with valid arguments."}
    assert sent[2]["messages"][-1]["content"] == "Found the exit."


def refuse(arguments):
    raise ValueError("no such fact")


LOOKUP = Tool("lookup", "Look a fact up.", {"type": "object"}, refuse)


def test_a_second_rejected_call_turns_tools_off_and_the_model_answers(monkeypatch):
    first = calling(("call-a", "lookup", {"query": "the exit"}))
    second = calling(("call-b", "lookup", {"query": "the door"}))
    sent = endpoint(monkeypatch, first, second, answer())
    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, [LOOKUP], [])
    assert result.answer == {"answer": "The exit is north."}
    assert [message["content"] for message in sent[2]["messages"]
            if message["role"] == "tool"] == [
        "Error: no such fact. Call lookup again with valid arguments.",
        "Error: no such fact. Answer now without calling tools."]
    assert [request["tool_choice"] for request in sent] == ["auto", "auto", "none"]
    assert result.calls == (ToolCall("lookup", {"query": "the exit"}, "no such fact"),
                            ToolCall("lookup", {"query": "the door"}, "no such fact"))


def test_rejections_in_one_round_all_say_the_same(monkeypatch):
    both = calling(("call-a", "lookup", {"query": "the exit"}),
                   ("call-b", "lookup", {"query": "the door"}))
    sent = endpoint(monkeypatch, both, answer())
    ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, [LOOKUP], [])
    assert [message["content"] for message in sent[1]["messages"]
            if message["role"] == "tool"] == [
        "Error: no such fact. Answer now without calling tools."] * 2
    assert sent[1]["tool_choice"] == "none"


def test_a_rejection_in_the_last_round_with_tools_says_to_answer_without_them(monkeypatch):
    rounds = [calling((f"call-{n}", "lookup", {"query": "x"})) for n in range(MAX_TOOL_ROUNDS)]
    sent = endpoint(monkeypatch, *rounds, answer())
    calls = iter([None] * (MAX_TOOL_ROUNDS - 1) + ["no such fact"])

    def sometimes(arguments):
        error = next(calls)
        if error:
            raise ValueError(error)
        return ToolResult("Found x.")

    tools = [Tool("lookup", "Look a fact up.", {"type": "object"}, sometimes)]
    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, tools, [])
    assert result.answer == {"answer": "The exit is north."}
    assert sent[-1]["messages"][-1]["content"] == (
        "Error: no such fact. Answer now without calling tools.")
    assert [call.error for call in result.calls] == [None] * (MAX_TOOL_ROUNDS - 1) + [
        "no such fact"]


def test_an_empty_arguments_string_is_a_call_without_arguments(monkeypatch):
    endpoint(monkeypatch, raw_response(raw_call(name="status", arguments="")), answer())
    ran = []
    status = Tool("status", "Show the status.", {"type": "object", "properties": {}},
                  lambda arguments: ran.append(arguments) or ToolResult("All clear."))
    result = ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, [status], [])
    assert ran == [{}] and result.calls == (ToolCall("status", {}, None),)


def test_tools_with_the_same_name_raise_before_any_request(monkeypatch):
    sent = endpoint(monkeypatch)
    lookup = tools([])[0]
    with pytest.raises(ValueError, match="tools share a name"):
        ask(SETTINGS, "secret", "Find exits.", CONTENT, SCHEMA, [lookup, lookup], [])
    assert sent == []
