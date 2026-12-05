"""The review of a task's turns: what happened, whether the task is done, and facts about the
game for long-term memory."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, get_args

from nima.actions import name
from nima.model import (
    ChatSettings,
    api_key,
    describe,
    image,
    nearby,
    one_line,
)
from nima.tools import Tool, ToolResult, ask

if TYPE_CHECKING:
    from nima.agent import Turn
    from nima.session import Observation

# The answer holds a whole task's summary, evidence and findings, with dialogue quoted in full;
# not yet tuned.
REVIEW_MAX_TOKENS = 8192
# The screenshots of other turns a review may load: in one call, and in all, which also bounds
# several calls in one response.
MAX_SCREENSHOTS_PER_CALL = 10
MAX_SCREENSHOTS_PER_REVIEW = 30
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
You review a player's turns on a task in Pokémon Mystery Dungeon: Red Rescue Team. You get the \
task and every turn as text: the game state read from the game (the names and positions of the \
characters on screen are exact), the player's reasoning, which reports what it read on screen, \
its action and any note it wrote. Screenshots come with a few key turns, and the final screen \
shows the game after the last action. Before answering, call screenshots for the other turns \
whose screens you need, such as text the reasoning only mentions or evidence for a part of the \
task. Then answer with a JSON object of these fields:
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
    # The turns whose screenshots the review saw, numbered from 1; it always sees the final
    # screen.
    shown_turns: tuple[int, ...]


@dataclass(frozen=True)
class ReviewError:
    """A review that failed."""

    message: str


class Reviewer(Protocol):
    """Judge a task's turns and find facts about the game in them."""

    def review(self, task: str, turns: Sequence[Turn], final: Observation) -> Review:
        """Review the turns; ``final`` is the game after the last of them.

        Raises:
            Exception: when there are no turns, the answer is missing or invalid, or a tool
                call is invalid or over a budget.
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
    """The numbers of the turns whose screenshots the review is sent: the first, each with a
    note, and the last."""
    return sorted({1, len(turns), *(number for number, turn in enumerate(turns, 1) if turn.note)})


class _Screenshots:
    """The review's screenshots tool: sends the screenshots of turns not yet shown, within its
    budgets."""

    def __init__(self, turns: Sequence[Turn], shown: Iterable[int]) -> None:
        self._turns = turns
        self._shown = set(shown)
        self._loaded = 0

    @property
    def shown(self) -> tuple[int, ...]:
        return tuple(sorted(self._shown))

    def tool(self) -> Tool:
        count = len(self._turns)
        description = (
            f"Show the screenshots of turns 1 to {count}, numbered as in the '## Turn N' "
            f"headings: at most {MAX_SCREENSHOTS_PER_CALL} new turns a call and "
            f"{MAX_SCREENSHOTS_PER_REVIEW} in all. The final screen is not a turn. Turns already "
            "shown are not sent again.")
        parameters = {
            "type": "object",
            "properties": {"turns": {"type": "array", "minItems": 1, "items": {
                "type": "integer", "minimum": 1, "maximum": count}}},
            "required": ["turns"],
            "additionalProperties": False,
        }
        return Tool("screenshots", description, parameters, self._run)

    def _run(self, arguments: dict) -> ToolResult:
        numbers = arguments.get("turns")
        if (arguments.keys() != {"turns"} or not isinstance(numbers, list) or not numbers
                or any(type(number) is not int or not 1 <= number <= len(self._turns)
                       for number in numbers)):
            raise ValueError(f"invalid screenshots arguments: {arguments!r}")
        new = sorted(set(numbers) - self._shown)
        repeated = sorted(set(numbers) & self._shown)
        if len(new) > MAX_SCREENSHOTS_PER_CALL:
            raise ValueError(f"screenshots asked for {len(new)} new turns; at most "
                             f"{MAX_SCREENSHOTS_PER_CALL} new turns a call")
        if self._loaded + len(new) > MAX_SCREENSHOTS_PER_REVIEW:
            raise ValueError(f"screenshots would load {self._loaded + len(new)} turns; at most "
                             f"{MAX_SCREENSHOTS_PER_REVIEW} in all")
        self._loaded += len(new)
        self._shown.update(new)
        parts = []
        if new:
            parts.append(f"The screenshots of {_listed(new)} follow.")
        if repeated:
            parts.append(f"Already shown, so not sent again: {_listed(repeated)}.")
        images = tuple((f"## Turn {number}", self._turns[number - 1].observation.frame)
                       for number in new)
        return ToolResult(" ".join(parts), images)


def _listed(numbers: Sequence[int]) -> str:
    if len(numbers) == 1:
        return f"turn {numbers[0]}"
    return f"turns {', '.join(map(str, numbers))}"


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
        key_turns = _key_turns(turns)
        screenshots = _Screenshots(turns, key_turns)
        # With every turn shown, a call could only waste a round.
        tools = [screenshots.tool()] if len(key_turns) < len(turns) else []
        answer = ask(self._settings, self._api_key, REVIEW_INSTRUCTIONS,
                     _content(task, turns, final, key_turns), REVIEW_SCHEMA, tools,
                     self.last_responses).answer
        model = self._settings.name
        if not isinstance(answer, dict) or answer.keys() != REVIEW_SCHEMA["properties"].keys():
            raise ValueError(f"{model} returned an invalid review: {answer!r}")
        summary, evidence = (_text(answer[key], key, model) for key in ("summary", "evidence"))
        if answer["verdict"] not in VERDICTS:
            raise ValueError(f"{model} returned an invalid verdict: {answer['verdict']!r}")
        if not isinstance(answer["findings"], list):
            raise ValueError(f"{model} returned invalid findings: {answer['findings']!r}")
        return Review(summary, answer["verdict"], evidence,
                      tuple(_finding(item, model) for item in answer["findings"]),
                      screenshots.shown)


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


def _content(task: str, turns: Sequence[Turn], final: Observation,
             key_turns: Sequence[int]) -> list[dict]:
    content = [{"type": "text", "text": f"# Task\n{task}"}]
    for number, turn in enumerate(turns, 1):
        content.append({"type": "text", "text": f"## Turn {number}"})
        if number in key_turns:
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
