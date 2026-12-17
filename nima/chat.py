"""Send chat-completions requests and handle their settings, images and responses."""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from emulator import Frame
from nima import CONFIG

TIMEOUT_SECONDS = 120
# Frames go to the model enlarged; at native 240x160 it misread the shop menu cursor.
IMAGE_SCALE = 2


@dataclass(frozen=True)
class ChatSettings:
    """A role's model table of config.toml: [actor], [review], [orchestrator] or [reconcile]."""

    url: str
    name: str
    api_key_env: str = ""
    max_tokens: int = 4096
    request: dict = field(default_factory=dict)  # extra fields sent with every request


def read_settings(role: str, path: Path = CONFIG) -> ChatSettings:
    """Read a role's model table of a TOML config."""
    return ChatSettings(**tomllib.loads(path.read_text())[role])


def api_key(settings: ChatSettings) -> str | None:
    """The key named by settings.api_key_env, or None when the endpoint needs none.

    Raises:
        ValueError: when the named variable is unset.
    """
    if not settings.api_key_env:
        return None
    key = os.getenv(settings.api_key_env)
    if not key:
        raise ValueError(f"{settings.api_key_env} is required for {settings.name}")
    return key


def conversation(system: str, content: list[dict]) -> list[dict]:
    """The messages that open a request: the system prompt, then the first user message."""
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def post(settings: ChatSettings, key: str | None, messages: list[dict], schema: dict,
         tools: Sequence[dict] = (), tool_choice: str = "auto") -> dict:
    """Send one chat request whose answer must match a strict JSON schema; return the raw
    response.

    With ``tools`` (function definitions), the model may call them instead of answering, as
    ``tool_choice`` allows.
    """
    payload = {
        **settings.request,
        "model": settings.name,
        "messages": messages,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "answer", "strict": True, "schema": schema}},
        "max_tokens": settings.max_tokens,
    }
    if tools:
        payload |= {"tools": list(tools), "tool_choice": tool_choice}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(settings.url, data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)


class InvalidAnswer(ValueError):
    """A model's answer that was cut off or isn't in its answer format, as opposed to an
    endpoint failure: asking again may get a valid one."""


class NoChoices(ValueError):
    """A response without an answer, as when the endpoint reports a provider error in it."""


REJECTION_SHOWN = 300  # characters of why an answer was rejected, as the model is told
# Statuses a second ask can get past; a bad request, key or balance fails the same way again.
PASSING_STATUSES = frozenset({404, 408, 429})


def worth_retrying(exc: Exception) -> bool:
    """Whether asking once more may succeed: an invalid or missing answer, or a connection
    failure, timeout or passing status such as a provider's 404 (measured on 2026-12-16, 1 in
    about 200 reviews)."""
    if isinstance(exc, HTTPError):
        return exc.code in PASSING_STATUSES or exc.code >= 500
    return isinstance(exc, (InvalidAnswer, NoChoices, URLError, TimeoutError, ConnectionError,
                            HTTPException, json.JSONDecodeError))


def first_choice(response: dict, model: str) -> dict:
    """Return a chat response's first choice.

    Raises:
        NoChoices: when it has none, as with an endpoint error, which the message quotes.
    """
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise NoChoices(f"{model} returned no choices: {response.get('error')!r}")
    return choices[0]


def decode(response: dict, model: str) -> object:
    """Return a chat response's answer as decoded JSON.

    Raises:
        ValueError: when the response has no answer, as with an endpoint error.
        InvalidAnswer: when the answer was cut off or isn't JSON.
    """
    choice = first_choice(response, model)
    if choice.get("finish_reason") == "length":
        raise InvalidAnswer(f"{model} exhausted max_tokens before answering")
    try:
        return json.loads(choice["message"]["content"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidAnswer(f"{model} returned an invalid answer") from exc


def internal_reasoning(response: dict | None) -> str | None:
    """Return the reasoning a chat response carries besides its answer, if any."""
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    # OpenRouter names the field "reasoning"; vLLM and others name it "reasoning_content".
    return message.get("reasoning") or message.get("reasoning_content")


def token_usage(response: dict | None) -> dict | None:
    """Return a response's tokens as prompt, output and reasoning with its cost in USD, or None
    if unreported.

    Output excludes reasoning, so the three sum to the total. Reasoning and cost are None when
    the endpoint doesn't report them; OpenRouter reports the cost it charged.
    """
    usage = (response or {}).get("usage")
    if not usage:
        return None
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return {"prompt": usage["prompt_tokens"],
            "output": usage["completion_tokens"] - (reasoning or 0),
            "reasoning": reasoning, "cost": usage.get("cost")}


def image(frame: Frame) -> dict:
    """A frame as an image part of a chat message, enlarged by IMAGE_SCALE."""
    return {"type": "image_url", "image_url": {"url": scaled(frame, IMAGE_SCALE).data_url}}


def scaled(frame: Frame, factor: int) -> Frame:
    """Enlarge a frame by a whole factor with nearest-neighbour sampling."""
    row_bytes = frame.width * 4
    rows = []
    for top in range(0, len(frame.rgba), row_bytes):
        row = frame.rgba[top:top + row_bytes]
        wide = b"".join(row[left:left + 4] * factor for left in range(0, row_bytes, 4))
        rows.append(wide * factor)
    return Frame(frame.width * factor, frame.height * factor, b"".join(rows))
