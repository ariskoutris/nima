"""The model the actor asks for each action, and its chat-completions implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from nima import chat, prompts
from nima.actions import ACTION_NAMES, ACTIONS, Action, name

if TYPE_CHECKING:
    from emulator import Frame
    from nima.memory import Context

# The model judges the screen before it commits to an action.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "note": {"type": "string"},
        "action": {"type": "string", "enum": list(ACTION_NAMES)},
    },
    "required": ["reasoning", "note", "action"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Reply:
    """The model's action, its reasoning, and the note it keeps for later turns ("" for
    none)."""

    action: Action
    reasoning: str
    note: str = ""


class Model(Protocol):
    """Choose the next action from the context and current frame."""

    name: str
    last_response: dict | None  # raw response to the latest call, for the run log

    def call(self, context: Context, frame: Frame) -> Reply:
        """Return the next action, or Stop with how the task ended.

        Raises:
            Exception: when no valid action comes back.
        """
        ...


class ChatModel:
    """A model behind an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, settings: chat.ChatSettings) -> None:
        self._settings = settings
        self._api_key = chat.api_key(settings)
        self.name = settings.name
        self.last_response: dict | None = None

    def call(self, context: Context, frame: Frame) -> Reply:
        self.last_response = None
        self.last_response = chat.post(
            self._settings, self._api_key,
            chat.conversation(prompts.ACTOR_PROMPT, _content(context, frame)), ANSWER_SCHEMA)
        answer = chat.decode(self.last_response, self.name)
        if not isinstance(answer, dict) or answer.keys() != ANSWER_SCHEMA["properties"].keys():
            raise chat.InvalidAnswer(f"{self.name} returned an invalid answer: {answer!r}")
        if not isinstance(answer["action"], str) or answer["action"] not in ACTION_NAMES:
            raise chat.InvalidAnswer(
                f"{self.name} returned an unknown action: {answer['action']!r}")
        if not isinstance(answer["reasoning"], str) or not answer["reasoning"].strip():
            raise chat.InvalidAnswer(
                f"{self.name} returned no reasoning: {answer['reasoning']!r}")
        if not isinstance(answer["note"], str):
            raise chat.InvalidAnswer(
                f"{self.name} returned an invalid note: {answer['note']!r}")
        return Reply(ACTIONS[answer["action"]], answer["reasoning"].strip(),
                     prompts.one_line(answer["note"]))


def _content(context: Context, frame: Frame) -> list[dict]:
    """Build the user message: task, its guidance, progress and notes, previous task, game
    instructions and actions, earlier turns, current frame, and why the last answer this turn
    was rejected."""
    text = [f"# Task\n{context.task}"]
    if context.guidance:
        text.append(f"# Guidance\n{context.guidance}")
    if context.progress is not None:
        text.append(f"# Progress so far\n{context.progress.text}")
    if context.notes:
        text.append("# Your notes (oldest first)\n"
                    + "\n".join(f"- {note}" for note in context.notes))
    if context.previous_task is not None:
        previous = context.previous_task
        text.append(f"# Previous task\n{previous.task}\nProgress: {previous.text}")
    if context.game_instructions:
        text.append(context.game_instructions.strip())
    text.append("# Actions\n" + "\n".join(
        f"- {action}: {description}"
        for action, description in prompts.ACTION_DESCRIPTIONS.items()))
    if context.recent_turns:
        text.append("# Earlier turns (oldest first)")
    content = [{"type": "text", "text": "\n\n".join(text)}]
    turns = context.recent_turns
    for age, recent in zip(range(len(turns), 0, -1), turns, strict=True):
        after = [f"Game state: {prompts.describe(recent.observation.game_state)}"]
        labels = []
        if recent.reasoning is None:
            labels.append("operator")
        else:
            after.append(f"Reasoning: {recent.reasoning}")
        if not recent.task:
            labels.append("no task")
        elif recent.task != context.task:
            labels.append(f"earlier task: {recent.task}")
        heading = f"## Turn -{age}" + (f" ({', '.join(labels)})" if labels else "")
        after.append(f"Action: {name(recent.action)}"
                     + ("" if recent.sent else f" ({prompts.NOT_SENT})"))
        content += [{"type": "text", "text": heading}, chat.image(recent.observation.frame),
                    {"type": "text", "text": "\n".join(after)}]
    current = [{"type": "text", "text": "# Current screenshot"}, chat.image(frame)]
    state = context.game_state
    you = [] if state.species is None else [f"You play as {state.species}."]
    current.append({"type": "text", "text": "# Game state\n" + "\n".join(
        [*you, prompts.describe(state), *prompts.nearby(state)])})
    if context.rejected:
        current.append({"type": "text", "text": (
            f"Your last answer was rejected. {context.rejected}\n"
            "Answer again with only the JSON object.")})
    return content + current
