"""The review of a task's turns: where the task stands, and what they showed about the game for
memory."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from nima import chat
from nima.actions import name
from nima.chat import ChatSettings, InvalidAnswer, api_key, image
from nima.memory import ReviewInput, Turn
from nima.prompts import NOT_SENT, describe, nearby, one_line
from nima.tools import Tool, ToolCall, ToolResult, ask

if TYPE_CHECKING:
    from nima.session import Observation

# The answer holds a whole task's progress and what it learned, with dialogue quoted in full;
# not yet tuned.
REVIEW_MAX_TOKENS = 8192
# The screenshots of other turns a review may load: in one call, and in all, which also bounds
# several calls in one response.
MAX_SCREENSHOTS_PER_CALL = 10
MAX_SCREENSHOTS_PER_REVIEW = 30
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "progress": {"type": "string"},
        "learned": {"type": "array", "items": {"type": "string"}}},
    "required": ["progress", "learned"],
    "additionalProperties": False,
}
# The game state's names keep the review from inventing characters it misreads on screen.
# Earlier progress keeps the actor from repeating searches it has forgotten. The first
# sentence of progress is what the orchestrator sees of each recent attempt.
# Checking every turn with the same action keeps a response seen in one situation, such as a
# press into a wall, from becoming a rule for all of them.
REVIEW_PROMPT = """\
You review a player's turns on a task in a video game. You get the task; the previous task with \
its progress, when there is one; the game instructions; the memory of what was learned in play; \
guidance the player was given (a claim to check, not evidence); the task's progress so far, when \
there is one; and every turn since: the game state read from the game (the names and positions \
of the characters on screen are exact), the player's reasoning, its note when it kept one, and \
its action. Screenshots come with the first and last turns, and the final screen shows the game \
after the last action; call screenshots for the other turns whose screens you need to check a \
claim. The player's reasoning, its notes and its claim that the task is done are not evidence: \
judge from the screens and the game state. Describe evidence in words, without turn numbers. \
Then answer with a JSON object of these fields:

- progress: open with one sentence on what changed in these turns. Then say where the task \
stands: keep what the observations establish about each part of the task, earlier progress \
included, say whether the task is done, and say what remains uncertain or unfinished. Say if the \
player broke a restriction under "What you may do". End with the run's situation beyond this \
task, carried forward from the earlier progress and updated: an accepted assignment, a place \
newly open, what the team lacks.
- learned: what a later player could use on another visit, one line each that stands alone \
and says what was seen that shows it: what characters say (quoted), where fixed places and \
characters are (relative to named landmarks), how the game responds to an action, what menus \
offer and what things cost. A line may confirm or correct what the memory says; say which. Only \
what these turns and the final screen show. Leave out what holds only for this visit, such as a \
dungeon floor's layout, positions, tiles and which moves were blocked, and the player's plans \
and guesses. Name characters only as the game state names them. [] when there is nothing.

Before you write a learned line on how the game responds to an action, find every turn in which \
that action was taken in that kind of situation and compare the game state before and after it. \
When those turns disagree, say under which conditions each response happened, or leave the line \
out if you can't tell."""


@dataclass(frozen=True)
class Review:
    """What a task's turns show, judged from the screens and the game state, independently of
    the actor's claim."""

    progress: str  # where the task stands, whether it is done, and the run's situation
    learned: tuple[str, ...]  # what the turns showed that holds on another visit
    # The turns whose screenshots the review saw, numbered from 1; it always sees the final
    # screen.
    shown_turns: tuple[int, ...]
    tool_calls: tuple[ToolCall, ...] = ()  # rejected ones included


@dataclass(frozen=True)
class ReviewError:
    """A review that failed."""

    message: str


class Reviewer(Protocol):
    """Judge where a task stands from its turns and what they show about the game."""

    last_responses: list[dict]  # the raw responses of the latest review, kept when it fails

    def review(self, input: ReviewInput) -> Review:
        """Review the turns since the task's progress, with the final screen after the last
        of them and the previous task with its last review.
        The answer covers the whole task.

        Raises:
            Exception: when there are no turns, the answer is missing or invalid, or a tool
                call is malformed or made after tools were turned off.
        """
        ...


def review(reviewer: Reviewer, input: ReviewInput) -> Review | ReviewError:
    """Review the turns since the task's progress, converting a failure into a ReviewError.
    After an invalid answer or an endpoint error the review is asked once more; the responses
    of both asks are kept."""
    try:
        return reviewer.review(input)
    except Exception as exc:
        if not chat.worth_retrying(exc):
            return ReviewError(f"{type(exc).__name__}: {exc}")
    first = list(reviewer.last_responses)
    try:
        return reviewer.review(input)
    except Exception as exc:
        return ReviewError(f"{type(exc).__name__}: {exc}")
    finally:
        reviewer.last_responses = first + reviewer.last_responses


def _key_turns(turns: Sequence[Turn]) -> list[int]:
    """The numbers of the turns whose screenshots the review is sent: the first and the
    last."""
    return sorted({1, len(turns)})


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
        self.last_responses: list[dict] = []

    def review(self, input: ReviewInput) -> Review:
        self.last_responses = []
        turns = input.turns
        if not turns:
            raise ValueError("no turns to review")
        key_turns = _key_turns(turns)
        screenshots = _Screenshots(turns, key_turns)
        # With every turn shown, a call could only waste a round.
        tools = [screenshots.tool()] if len(key_turns) < len(turns) else []
        asked = ask(self._settings, self._api_key, REVIEW_PROMPT,
                    _content(input, key_turns), REVIEW_SCHEMA, tools, self.last_responses)
        answer = asked.answer
        model = self._settings.name
        if not isinstance(answer, dict) or answer.keys() != REVIEW_SCHEMA["properties"].keys():
            raise InvalidAnswer(f"{model} returned an invalid review: {answer!r}")
        progress = _text(answer["progress"], "progress", model)
        learned = answer["learned"]
        if not isinstance(learned, list) or not all(isinstance(line, str) for line in learned):
            raise InvalidAnswer(f"{model} returned invalid learned lines: {learned!r}")
        return Review(progress, tuple(one_line(line) for line in learned if line.strip()),
                      screenshots.shown, asked.calls)


def _text(value: object, field: str, model: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAnswer(f"{model} returned an invalid {field}: {value!r}")
    return value.strip()


def _content(input: ReviewInput, key_turns: Sequence[int]) -> list[dict]:
    previous_task = input.previous_task
    progress = input.progress
    final = input.final
    text = f"# Task\n{input.task}"
    if game_instructions := input.game_instructions.strip():
        text += f"\n\n{game_instructions}"
    if input.memory:
        text += f"\n\n{input.memory}"
    if input.guidance:
        text += f"\n\n# Guidance the player was given\n{input.guidance}"
    if previous_task is not None:
        text += f"\n\n# Previous task\n{previous_task.task}\nProgress: {previous_task.text}"
    if progress is not None:
        text += f"\n\n# Progress so far\n{progress.text}\n\n# Turns since"
    else:
        text += "\n\n# Turns"
    content = [{"type": "text", "text": text}]
    for number, turn in enumerate(input.turns, 1):
        content.append({"type": "text", "text": f"## Turn {number}"})
        if number in key_turns:
            content.append(image(turn.observation.frame))
        lines = [*_state(turn.observation), f"Reasoning: {turn.reasoning}",
                 *([f"Note: {turn.note}"] if turn.note else []),
                 f"Action: {name(turn.action)}"
                 + ("" if turn.sent else f" ({NOT_SENT})")]
        content.append({"type": "text", "text": "\n".join(lines)})
    content += [{"type": "text", "text": "# Final screen"}, image(final.frame),
                {"type": "text", "text": "\n".join(_state(final))}]
    return content


def _state(observation: Observation) -> list[str]:
    state = observation.game_state
    return [f"Game state: {describe(state)}", *nearby(state)]
