"""The review of a task's turns: what happened, whether the task is done, and facts about the
game for long-term memory."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, get_args

from nima.actions import name
from nima.chat import ChatSettings, api_key, image
from nima.memory import Progress, ReviewInput, Turn, Verdict
from nima.prompts import NOT_SENT, describe, nearby, one_line
from nima.tools import Tool, ToolCall, ToolResult, ask

if TYPE_CHECKING:
    from nima.session import Observation

# The answer holds a whole task's summary, evidence and findings, with dialogue quoted in full;
# not yet tuned.
REVIEW_MAX_TOKENS = 8192
# The screenshots of other turns a review may load: in one call, and in all, which also bounds
# several calls in one response.
MAX_SCREENSHOTS_PER_CALL = 10
MAX_SCREENSHOTS_PER_REVIEW = 30
FindingKind = Literal["dialogue", "location", "mechanic", "other"]
# A finding's repeats besides "entry N": a new fact, or one the game facts already state. Every
# entry is named by a label as the knowledge shows it, so the answer has no mixed types.
NEW, FACTS = "new", "game facts"
FINDING_KINDS: tuple[str, ...] = get_args(FindingKind)
VERDICTS: tuple[str, ...] = get_args(Verdict)
# Key order makes the model summarise and cite evidence before it gives the verdict.
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "evidence": {"type": "string"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "contradicted": {"type": "array", "items": {
            "type": "object",
            "properties": {"entry": {"type": "string"}, "evidence": {"type": "string"}},
            "required": ["entry", "evidence"],
            "additionalProperties": False}},
        "findings": {"type": "array", "items": {
            "type": "object",
            # Key order makes the model name the turn and the place before the fact.
            # repeats comes after the text, so the model compares the fact it wrote.
            "properties": {"kind": {"type": "string", "enum": list(FINDING_KINDS)},
                           "turn": {"type": "integer"},
                           "where": {"type": "string"},
                           "text": {"type": "string"},
                           "repeats": {"type": "string", "enum": [NEW, FACTS]}},
            "required": ["kind", "turn", "where", "text", "repeats"],
            "additionalProperties": False}}},
    "required": ["summary", "evidence", "verdict", "contradicted", "findings"],
    "additionalProperties": False,
}
# The game state's names keep the review from inventing characters it misreads on screen.
REVIEW_INSTRUCTIONS = """\
You review a player's turns on a task in a video game. You get the task, the previous task with \
its last review when there is one, game knowledge when there is any, guidance the player was \
given when there was any (a claim to check, not evidence), the task's progress when there is \
one, and every turn since as text: the game state read from the game (the names and \
positions of the characters on screen are exact), the player's reasoning, its action and any note \
it wrote. Screenshots come with a few key turns, and the final screen shows the game after the \
last action. Before answering, call screenshots for the other turns whose screens you need to \
verify a claim. The final screen is already provided. Use the game knowledge to interpret the \
screens. Reasoning and notes can point to evidence to check. Your summary and evidence become the \
task's progress. Keep prior claims supported by their recorded evidence and revise them when new \
observations conflict. Treat any other claim as unconfirmed, but keep what the notes record that \
is still needed, saying when nothing on screen confirms it. Use screenshots and game state to \
support new claims, including what the player found and where. The player's conclusions and its \
claim that the task is done are not evidence. Describe the evidence in words without turn numbers. \
Then answer with a JSON object of these fields:
- summary: what the player has done on the whole task, where it ended and, if the task isn't \
done, what stands in the way.
- evidence: for each part of the task, whether it is done and what on screen or in the game state \
shows it, or that nothing shows it. Keep the parts as the progress names them.
- verdict: "complete" only when the evidence shows every part of the task done, otherwise \
"incomplete".
- contradicted: the game knowledge's learned entries, each as "entry N", that a screen or the game \
state in these turns shows to be wrong, each with what shows it; [] when none. An entry is wrong \
only when something shown contradicts it, not when the turns merely don't confirm it, and not \
because it holds only for another place.
- findings: facts about the game that a later player could use on another visit, each standing \
alone: what things look like and what they are, how the game responds to an action, what \
characters say, and where fixed places and characters are. Leave out what holds only for this \
visit, such as the layout of the area, tiles and positions, where items or exits were, or which \
moves were blocked; the summary and evidence keep those. Leave out what the game facts already \
say. When these turns show a learned entry again, give it as a finding with repeats: that entry \
as "entry N", even when you word it differently or the details differ; repeats is "game facts" \
for a finding the Game facts section already states, and "new" for a new fact. dialogue: who said \
what, as quoted, one finding per conversation with its boxes in order; location: where a named \
character or place is, relative to named landmarks; mechanic: how the game responded to an \
action, only when the turns show it clearly; other: anything else, such as what something looks \
like, menu choices or prices. Name characters only as the game state names them. Leave out the \
player's progress, plans and guesses. Findings come only from the turns and the final screen \
given here, not from the progress or the previous task. Each finding also gives turn: the number \
of the first turn whose screen or game state shows it (a turn's screen is the one before its \
action, so what an action brings up shows on the next turn), 0 for the final screen only when the \
final screen itself shows it; and where: the most specific place you are sure the finding applies \
to, made as general as it needs to be to stay true ("around the harbour town", "north of the \
harbour town"), or "" when you have no place in mind."""


@dataclass(frozen=True)
class Finding:
    """A fact about the game, written to stand alone, with where it applies as far as the review
    is sure and the screen that shows it."""

    kind: FindingKind
    text: str
    where: str  # "" when the review has no place in mind
    # The screenshot of the turn that shows it, or of the final screen. A turn's screenshot finds
    # its row in the run log, which names the task, attempt and turn.
    screenshot: str
    position: tuple[int, int] | None  # the player's, on that screen
    # The shown entry it restates, "facts" when the game facts already say it, None when new.
    repeats: int | Literal["facts"] | None = None


@dataclass(frozen=True)
class Contradiction:
    """A learned entry, by its number, that the turns show to be wrong, and what shows it."""

    entry: int
    evidence: str


@dataclass(frozen=True)
class Review:
    """What a task's turns show. The verdict judges the task from evidence, independently of
    the actor's claim."""

    summary: str
    verdict: Verdict
    evidence: str
    findings: tuple[Finding, ...]
    # The turns whose screenshots the review saw, numbered from 1; it always sees the final
    # screen.
    shown_turns: tuple[int, ...]
    tool_calls: tuple[ToolCall, ...] = ()  # rejected ones included
    contradicted: tuple[Contradiction, ...] = ()

    def progress(self, task: str) -> Progress:
        return Progress(task, self.verdict, self.summary, self.evidence)


@dataclass(frozen=True)
class ReviewError:
    """A review that failed."""

    message: str


class Reviewer(Protocol):
    """Judge a task's turns and find facts about the game in them."""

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
    """Review the turns since the task's progress, converting a failure, or a contradiction of
    an entry the review wasn't shown, into a ReviewError."""
    try:
        result = reviewer.review(input)
        unknown = [item.entry for item in result.contradicted if item.entry not in input.entries]
        if unknown:
            raise ValueError(f"contradicted entries not shown to the review: {unknown}")
        unknown = [finding.repeats for finding in result.findings
                   if isinstance(finding.repeats, int) and finding.repeats not in input.entries]
        if unknown:
            raise ValueError(f"repeated entries not shown to the review: {unknown}")
        return result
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

    def review(self, input: ReviewInput) -> Review:
        self.last_responses = []
        turns = input.turns
        if not turns:
            raise ValueError("no turns to review")
        key_turns = _key_turns(turns)
        screenshots = _Screenshots(turns, key_turns)
        # With every turn shown, a call could only waste a round.
        tools = [screenshots.tool()] if len(key_turns) < len(turns) else []
        asked = ask(self._settings, self._api_key, REVIEW_INSTRUCTIONS,
                    _content(input, key_turns), _schema(input.entries), tools,
                    self.last_responses)
        answer = asked.answer
        model = self._settings.name
        if not isinstance(answer, dict) or answer.keys() != REVIEW_SCHEMA["properties"].keys():
            raise ValueError(f"{model} returned an invalid review: {answer!r}")
        summary, evidence = (_text(answer[key], key, model) for key in ("summary", "evidence"))
        if answer["verdict"] not in VERDICTS:
            raise ValueError(f"{model} returned an invalid verdict: {answer['verdict']!r}")
        if not isinstance(answer["findings"], list):
            raise ValueError(f"{model} returned invalid findings: {answer['findings']!r}")
        findings = tuple(_finding(item, turns, input.final, model) for item in answer["findings"])
        if not isinstance(answer["contradicted"], list):
            raise ValueError(f"{model} returned invalid contradictions: "
                             f"{answer['contradicted']!r}")
        contradicted = tuple(_contradiction(item, input.entries, model)
                             for item in answer["contradicted"])
        return Review(summary, answer["verdict"], evidence, findings, screenshots.shown,
                      asked.calls, contradicted)


def _text(value: object, field: str, model: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{model} returned an invalid {field}: {value!r}")
    return value.strip()


def _schema(entries: tuple[int, ...]) -> dict:
    """REVIEW_SCHEMA with contradictions and repeats limited to the entries the review is
    shown."""
    contradicted = REVIEW_SCHEMA["properties"]["contradicted"]
    findings = REVIEW_SCHEMA["properties"]["findings"]
    labels = [f"entry {number}" for number in entries]
    if entries:
        item = contradicted["items"]
        properties = item["properties"] | {"entry": {"type": "string", "enum": labels}}
        contradicted = contradicted | {"items": item | {"properties": properties}}
        item = findings["items"]
        repeats = {"type": "string", "enum": [NEW, FACTS, *labels]}
        findings = findings | {"items": item | {
            "properties": item["properties"] | {"repeats": repeats}}}
    else:
        contradicted = contradicted | {"maxItems": 0}
    properties = REVIEW_SCHEMA["properties"] | {"contradicted": contradicted,
                                                "findings": findings}
    return REVIEW_SCHEMA | {"properties": properties}


def _contradiction(item: object, entries: tuple[int, ...], model: str) -> Contradiction:
    """A contradiction from the answer, naming one of the entries the review was shown."""
    if (not isinstance(item, dict) or item.keys() != {"entry", "evidence"}
            or (entry := _entry(item["entry"])) not in entries
            or not isinstance(item["evidence"], str) or not item["evidence"].strip()):
        raise ValueError(f"{model} returned an invalid contradiction: {item!r}")
    return Contradiction(entry, one_line(item["evidence"]))


def _entry(label: object) -> int | None:
    """The number of an "entry N" label, None for anything else."""
    prefix, _, number = label.partition(" ") if isinstance(label, str) else ("", "", "")
    return int(number) if prefix == "entry" and number.isdigit() else None


def _finding(item: object, turns: Sequence[Turn], final: Observation, model: str) -> Finding:
    """A finding from the answer, with the screen of the turn it cites; turn 0 is the final
    screen."""
    if (not isinstance(item, dict)
            or item.keys() != {"kind", "turn", "where", "text", "repeats"}
            or not (item["repeats"] in (NEW, FACTS) or _entry(item["repeats"]) is not None)
            or item["kind"] not in FINDING_KINDS or not isinstance(item["text"], str)
            or not item["text"].strip() or not isinstance(item["where"], str)
            or type(item["turn"]) is not int or not 0 <= item["turn"] <= len(turns)):
        raise ValueError(f"{model} returned an invalid finding: {item!r}")
    shown = turns[item["turn"] - 1].observation if item["turn"] else final
    return Finding(item["kind"], one_line(item["text"]), one_line(item["where"]),
                   shown.screenshot, shown.game_state.position,
                   {NEW: None, FACTS: "facts"}.get(item["repeats"], _entry(item["repeats"])))


def _content(input: ReviewInput, key_turns: Sequence[int]) -> list[dict]:
    previous_task = input.previous_task
    progress = input.progress
    final = input.final
    text = f"# Task\n{input.task}"
    if knowledge := input.knowledge:
        text += f"\n\n# Knowledge\n{knowledge}"
    if input.guidance:
        text += f"\n\n# Guidance the player was given\n{input.guidance}"
    if previous_task is not None:
        text += (f"\n\n# Previous task\n{previous_task.task}\n"
                 f"Review ({previous_task.verdict}): {previous_task.summary}")
    if progress is not None:
        text += (f"\n\n# Progress so far\nReview ({progress.verdict}): {progress.summary}\n"
                 f"Parts of the task: {progress.evidence}\n\n# Turns since")
    else:
        text += "\n\n# Turns"
    content = [{"type": "text", "text": text}]
    for number, turn in enumerate(input.turns, 1):
        content.append({"type": "text", "text": f"## Turn {number}"})
        if number in key_turns:
            content.append(image(turn.observation.frame))
        lines = [*_state(turn.observation), f"Reasoning: {turn.reasoning}",
                 f"Action: {name(turn.action)}"
                 + ("" if turn.sent else f" ({NOT_SENT})")]
        if turn.note:
            lines.append(f"Note: {turn.note}")
        content.append({"type": "text", "text": "\n".join(lines)})
    content += [{"type": "text", "text": "# Final screen"}, image(final.frame),
                {"type": "text", "text": "\n".join(_state(final))}]
    return content


def _state(observation: Observation) -> list[str]:
    state = observation.game_state
    return [f"Game state: {describe(state)}", *nearby(state)]
