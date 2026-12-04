"""The review of a task's turns: what happened, whether the task is done, and facts about the
game for long-term memory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, get_args

from nima.actions import name
from nima.model import (
    ChatSettings,
    api_key,
    conversation,
    decode,
    describe,
    image,
    nearby,
    one_line,
    post,
)

if TYPE_CHECKING:
    from nima.agent import Turn
    from nima.session import Observation

# The answer holds a whole task's summary, evidence and findings, with dialogue quoted in full;
# not yet tuned for one request per task.
REVIEW_MAX_TOKENS = 8192
FindingKind = Literal["dialogue", "location", "mechanic", "other"]
FINDING_KINDS: tuple[str, ...] = get_args(FindingKind)
Verdict = Literal["complete", "incomplete"]
VERDICTS: tuple[str, ...] = get_args(Verdict)
# Key order makes the model summarise and cite evidence before it gives the verdict.
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "evidence": {"type": "string"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "findings": {"type": "array", "items": {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": list(FINDING_KINDS)},
                           "text": {"type": "string"}},
            "required": ["kind", "text"],
            "additionalProperties": False}}},
    "required": ["summary", "evidence", "verdict", "findings"],
    "additionalProperties": False,
}
# The game state's names keep the review from inventing characters it misreads on screen.
REVIEW_INSTRUCTIONS = """\
You review one attempt at a task in Pokémon Mystery Dungeon: Red Rescue Team. You get the \
task and every turn as text: the game state read from the game (the names and positions of the \
characters on screen are exact), the player's reasoning, which reports what it read on screen, \
its action and any note it wrote. Screenshots come with a few key turns, and the final screen \
shows the game after the last action.
- summary: what the player did, where it ended and, if the task isn't done, what stands in the \
way.
- evidence: for each part of the task, the turn or the final screen that shows it done, or that \
nothing shows it. What the screenshots and game state show counts, and so does what the \
reasoning reports reading on screen; the player's conclusions and its claim that the task is \
done are not evidence.
- verdict: "complete" only when the evidence shows every part of the task done, otherwise \
"incomplete".
- findings: facts about the game a later player could use, each standing alone. dialogue: who \
said what, as quoted; location: where a named character or place is, relative to named \
landmarks; mechanic: how the game responded to an action, only when the turns show it clearly; \
other: other on-screen text, such as menu choices or prices. Name characters only as the game \
state names them. Leave out the player's progress, plans and guesses."""


@dataclass(frozen=True)
class Finding:
    """A fact about the game, written to stand alone."""

    kind: FindingKind
    text: str


@dataclass(frozen=True)
class Review:
    """What a task's turns show. The verdict judges the task from evidence, independently of
    the agent's claim."""

    summary: str
    verdict: Verdict
    evidence: str
    findings: tuple[Finding, ...]


@dataclass(frozen=True)
class ReviewError:
    """A review that failed."""

    message: str


class Reviewer(Protocol):
    """Judge a task's turns and find facts about the game in them."""

    def review(self, task: str, turns: Sequence[Turn], final: Observation) -> Review:
        """Review the turns; ``final`` is the game after the last of them.

        Raises:
            Exception: when there are no turns, or the answer is missing or invalid.
        """
        ...


def review(reviewer: Reviewer, task: str, turns: Sequence[Turn],
           final: Observation) -> Review | ReviewError:
    """Review the turns, converting a failure into a ReviewError."""
    try:
        return reviewer.review(task, turns, final)
    except Exception as exc:
        return ReviewError(f"{type(exc).__name__}: {exc}")


def _key_turns(turns: Sequence[Turn]) -> list[int]:
    """The indices of the turns whose screenshots the review sees: the first, each with a note,
    and the last."""
    return sorted({0, len(turns) - 1, *(index for index, turn in enumerate(turns) if turn.note)})


class ChatReviewer:
    """A reviewer behind the same chat-completions endpoint as the model."""

    def __init__(self, settings: ChatSettings) -> None:
        self._settings = replace(settings, max_tokens=REVIEW_MAX_TOKENS)
        self._api_key = api_key(settings)
        # The raw responses of the latest review, kept when it fails, for runners to measure.
        self.last_responses: list[dict] = []

    def review(self, task: str, turns: Sequence[Turn], final: Observation) -> Review:
        self.last_responses = []
        if not turns:
            raise ValueError("no turns to review")
        response = post(self._settings, self._api_key,
                        conversation(REVIEW_INSTRUCTIONS, _content(task, turns, final)),
                        REVIEW_SCHEMA)
        self.last_responses.append(response)
        answer = decode(response, self._settings.name)
        model = self._settings.name
        if not isinstance(answer, dict) or answer.keys() != REVIEW_SCHEMA["properties"].keys():
            raise ValueError(f"{model} returned an invalid review: {answer!r}")
        summary, evidence = (_text(answer[key], key, model) for key in ("summary", "evidence"))
        if answer["verdict"] not in VERDICTS:
            raise ValueError(f"{model} returned an invalid verdict: {answer['verdict']!r}")
        if not isinstance(answer["findings"], list):
            raise ValueError(f"{model} returned invalid findings: {answer['findings']!r}")
        return Review(summary, answer["verdict"], evidence,
                      tuple(_finding(item, model) for item in answer["findings"]))


def _text(value: object, field: str, model: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{model} returned an invalid {field}: {value!r}")
    return value.strip()


def _finding(item: object, model: str) -> Finding:
    if (not isinstance(item, dict) or item.keys() != {"kind", "text"}
            or item["kind"] not in FINDING_KINDS or not isinstance(item["text"], str)
            or not item["text"].strip()):
        raise ValueError(f"{model} returned an invalid finding: {item!r}")
    return Finding(item["kind"], one_line(item["text"]))


def _content(task: str, turns: Sequence[Turn], final: Observation) -> list[dict]:
    content = [{"type": "text", "text": f"# Task\n{task}"}]
    shown = _key_turns(turns)
    for index, turn in enumerate(turns):
        content.append({"type": "text", "text": f"## Turn {index + 1}"})
        if index in shown:
            content.append(image(turn.observation.frame))
        lines = [*_state(turn.observation), f"Reasoning: {turn.reasoning}",
                 f"Action: {name(turn.action)}"]
        if turn.note:
            lines.append(f"Note: {turn.note}")
        content.append({"type": "text", "text": "\n".join(lines)})
    content += [{"type": "text", "text": "# Final screen"}, image(final.frame),
                {"type": "text", "text": "\n".join(_state(final))}]
    return content


def _state(observation: Observation) -> list[str]:
    state = observation.game_state
    return [f"Game state: {describe(state)}", *nearby(state)]
