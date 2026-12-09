"""A chat request in which the model may call tools to see more before it answers."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nima.chat import ChatSettings, conversation, decode, first_choice, image, post

if TYPE_CHECKING:
    from emulator import Frame

# Responses with tool calls before the model must answer, so a request makes at most
# MAX_TOOL_ROUNDS + 1 responses.
MAX_TOOL_ROUNDS = 3
# Rejected tool calls a request may follow with another call; after more, the model is told to
# answer without tools. glm-5.3-flash sometimes sent the screenshots tool's turn numbers as one
# string, such as "2, 12, 16", against the schema (seen in 2 reviews on 2026-12-09); the error
# lets it call again.
MAX_REJECTED_CALLS = 1


@dataclass(frozen=True)
class ToolResult:
    """What a tool call returns: text for the model, and labelled frames for it to see."""

    text: str
    images: tuple[tuple[str, Frame], ...] = ()


@dataclass(frozen=True)
class Tool:
    """A function the model may call. ``parameters`` only describes the arguments to the model:
    ``run`` checks the arguments it gets and raises ValueError, whose message the model is
    shown, when they are invalid."""

    name: str
    description: str
    parameters: dict  # JSON schema of the arguments
    run: Callable[[dict], ToolResult]


@dataclass(frozen=True)
class ToolCall:
    """A call the model made: the tool's name, its arguments and, when the tool rejected
    them, why."""

    name: str
    arguments: dict
    error: str | None


@dataclass(frozen=True)
class ToolAnswer:
    """The model's answer, decoded but not checked for meaning, and the tool calls it made,
    in order."""

    answer: object
    calls: tuple[ToolCall, ...]


def ask(settings: ChatSettings, key: str | None, system: str, content: list[dict],
        schema: dict, tools: Sequence[Tool], responses: list[dict]) -> ToolAnswer:
    """Send a request in which the model may call ``tools`` before it answers in ``schema``.

    ``system`` or ``content`` must say how to answer: without that, glm-5.3-flash kept calling
    tools until it had to answer (measured on 2026-12-04, 2 of 2 requests on Crusoe).

    Each raw response is appended to ``responses`` as it arrives, so the rounds before a
    failure are kept. After MAX_TOOL_ROUNDS responses with tool calls, the model must answer.
    A tool's rejection of its arguments goes back to the model as the call's result. The
    model may call again after MAX_REJECTED_CALLS rejections; after more, or in the last round
    with tools, it is told to answer without them and tools are turned off.

    Raises:
        ValueError: when two tools share a name, a response is malformed or the model calls a
            tool after tools were turned off.
    """
    by_name = {tool.name: tool for tool in tools}
    if len(by_name) < len(tools):
        raise ValueError(f"tools share a name: {[tool.name for tool in tools]}")
    definitions = [{"type": "function", "function": {
        "name": tool.name, "description": tool.description, "parameters": tool.parameters}}
        for tool in tools]
    messages = conversation(system, content)
    calls: list[ToolCall] = []
    rejected = 0
    tools_off = False
    for round_ in range(MAX_TOOL_ROUNDS + 1):
        choice = "none" if tools_off or round_ == MAX_TOOL_ROUNDS else "auto"
        response = post(settings, key, messages, schema, definitions, choice)
        responses.append(response)
        message, requested = _read(response, by_name, settings.name)
        if not requested:
            return ToolAnswer(decode(response, settings.name), tuple(calls))
        if choice == "none":
            raise ValueError(f"{settings.name} called a tool after tools were turned off")
        # The assistant message goes back unmodified, so a reasoning model continues from it.
        messages.append(message)
        shown: list[dict] = []
        results: list[tuple[str, ToolCall, ToolResult | None]] = []
        for call_id, name, arguments in requested:
            try:
                result = by_name[name].run(arguments)
            except ValueError as error:
                results.append((call_id, ToolCall(name, arguments, str(error)), None))
            else:
                results.append((call_id, ToolCall(name, arguments, None), result))
        rejected += sum(result is None for _, _, result in results)
        # Decided for the whole round, so every rejection in it says the same.
        tools_off = rejected > MAX_REJECTED_CALLS or (
            rejected > 0 and round_ == MAX_TOOL_ROUNDS - 1)
        for call_id, call, result in results:
            calls.append(call)
            if result is None:
                advice = ("Answer now without calling tools." if tools_off
                          else f"Call {call.name} again with valid arguments.")
                result = ToolResult(f"Error: {call.error}. {advice}")
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result.text})
            for label, frame in result.images:
                shown += [{"type": "text", "text": label}, image(frame)]
        if shown:  # tool messages carry text only; images may appear only in user messages
            messages.append({"role": "user", "content": shown})
    raise AssertionError("unreachable: the last round sends tool_choice none")


def _read(response: dict, tools: Mapping[str, Tool],
          model: str) -> tuple[dict, list[tuple[str, str, dict]]]:
    """A response's message and its tool calls as (id, name, arguments), every call checked
    before any runs.

    Raises:
        ValueError: when the response has no message, was cut off or refused, or a tool call
            is malformed.
    """
    choice = first_choice(response, model)
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError(f"{model} returned a choice without a message: {choice!r}")
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise ValueError(f"{model} exhausted max_tokens before answering")
    if message.get("refusal"):
        raise ValueError(f"{model} refused: {message['refusal']}")
    raw = message.get("tool_calls") or []
    if not isinstance(raw, list):
        raise ValueError(f"{model} returned malformed tool calls: {raw!r}")
    if finish_reason == "tool_calls" and not raw:
        raise ValueError(f"{model} finished for tool calls but made none")
    calls: list[tuple[str, str, dict]] = []
    for call in raw:
        if not isinstance(call, dict):
            raise ValueError(f"{model} returned a malformed tool call: {call!r}")
        call_id = call.get("id")
        if not call_id or call_id in (known for known, _, _ in calls):
            raise ValueError(f"{model} made a tool call without a unique id: {call!r}")
        function = call.get("function") or {}
        name = function.get("name")
        if name not in tools:
            raise ValueError(f"{model} called an unknown tool {name!r}")
        text = function.get("arguments")
        try:
            # An empty string is how some endpoints send a call without arguments.
            arguments = {} if text == "" else json.loads(text)
        except (json.JSONDecodeError, TypeError):
            arguments = None
        if not isinstance(arguments, dict):
            raise ValueError(f"{model} called {name} with invalid arguments: "
                             f"{function.get('arguments')!r}")
        calls.append((call_id, name, arguments))
    return message, calls
