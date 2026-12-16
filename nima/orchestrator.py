"""Keep the task list and choose what the actor plays next."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

from nima import chat, prompts
from nima.attempt import Attempt
from nima.session import Observation

GUIDANCE_LENGTH = 1200
RECENT_ATTEMPTS = 5
ORCHESTRATOR_MAX_TOKENS = 8192
MAX_REJECTED_CHOICES = 1
REJECTION_SHOWN = 300
NEW_LABEL, END_LABEL = "new task", "end"
# Abbreviations a sentence doesn't end at; the game's place names include Mt. Thunder.
ABBREVIATIONS = frozenset({"mt.", "mr.", "mrs.", "ms.", "dr.", "st.", "e.g.", "i.e.", "vs."})
FIELDS = ("reasoning", "next", "new", "guidance")

ORCHESTRATOR_PROMPT = f"""You keep the task list of an agent that plays a video game and choose what
it plays next. An actor plays one task at a time. Each task is a simple, direct command.
The actor reads the game instructions, its task, the task's progress and your guidance.
Your guidance is its only source of information from the memory of what was learned in play.

A review of each attempt writes the task's progress. It says what is done and what shows it,
what remains and where the run stands now.

You get the game instructions, the memory, the task list with each task's attempts and latest
progress, recent attempts across tasks and the current screen with its game state.
Choose from what the game has shown through requests, dialogue, clues and the progress.
Consider what they imply even when the game hasn't asked for it.

Then answer with a JSON object of these fields:
- reasoning: Say what the progress and recent attempts show, including whether they made new
  progress, then explain your choice.
- next: Choose "task N" to play a listed task. Keep choosing the same task while its attempts
  make progress. When recent attempts repeat a failure or search places already searched,
  change the approach: choose or add a task that tries something different, or keep the task
  and say in the guidance what to stop repeating and what to try instead. Don't choose a
  task whose progress shows it is done. Choose "{NEW_LABEL}" to add and play the task in
  new. Choose "{END_LABEL}" when no task is left to do and nothing the game shows is worth
  adding.
- new: When next is "{NEW_LABEL}", give one direct command for what should be done next
  that no listed task covers. Otherwise write "".
- guidance: Give the actor what it needs from past play for the next task, in at most
  {GUIDANCE_LENGTH} characters. Draw on the memory and attempts to say where things are, what
  failed and why, and what worked. Cite the source attempts for each claim as the memory does,
  for example "(attempt 7)". Leave out guesses and what the game instructions already say.
  Write "" when nothing would help."""


@dataclass(frozen=True)
class Played:
    """An attempt with the progress its review wrote, or None when it has no review."""

    attempt: Attempt
    progress: str | None


@dataclass(frozen=True)
class Task:
    id: int
    text: str
    played: tuple[Played, ...] = ()

    def progress(self) -> str | None:
        """Return the latest progress from an attempt with a review."""
        return next((p.progress for p in reversed(self.played) if p.progress is not None), None)


@dataclass(frozen=True)
class NewTask:
    text: str


Next = int | NewTask | None


@dataclass(frozen=True)
class Choice:
    reasoning: str
    next: Next
    guidance: str


@dataclass(frozen=True)
class OrchestratorError:
    message: str


@dataclass(frozen=True)
class OrchestratorInput:
    tasks: tuple[Task, ...]
    game_instructions: str
    memory: str  # under its heading; "" when empty
    screen: Observation
    rejected: str | None = None


class Orchestrator(Protocol):
    last_response: dict | None

    def choose(self, input: OrchestratorInput) -> Choice: ...


class TaskList:
    """Tasks in the order added, with ids unique across the run.

    Raises:
        ValueError: for empty task text or an unknown task id.
    """

    def __init__(self, texts: tuple[str, ...] = ()) -> None:
        self._tasks: dict[int, Task] = {}
        self._next_id = 1
        for text in texts:
            self.give(text)

    @property
    def tasks(self) -> tuple[Task, ...]:
        return tuple(self._tasks.values())

    def task(self, id: int) -> Task:
        if id not in self._tasks:
            raise ValueError(f"unknown task {id}")
        return self._tasks[id]

    def give(self, text: str) -> Task:
        task = Task(self._next_id, _command(text))
        self._tasks[task.id] = task
        self._next_id += 1
        return task

    def edit(self, id: int, text: str) -> Task:
        """Start a fresh command at the same id with no attempts or progress."""
        task = replace(self.task(id), text=_command(text), played=())
        self._tasks[id] = task
        return task

    def remove(self, id: int) -> Task:
        task = self.task(id)
        del self._tasks[id]
        return task

    def record(self, id: int, played: Played) -> Task:
        task = self.task(id)
        updated = replace(task, played=(*task.played, played))
        self._tasks[id] = updated
        return updated

    def apply(self, choice: Choice) -> int | None:
        """Add a new task if requested and return the id to play, or None to end."""
        match choice.next:
            case NewTask(text):
                return self.give(text).id
            case int() as id:
                return self.task(id).id
            case None:
                return None


def _command(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("task text must not be empty")
    return text


Recorder = Callable[[OrchestratorInput, Choice | OrchestratorError], None]


def orchestrate(orchestrator: Orchestrator, input: OrchestratorInput,
                record: Recorder = lambda _input, _result: None) -> Choice | OrchestratorError:
    """Record every call and ask again once after an invalid answer, saying why, or after an
    endpoint error worth retrying."""
    rejections = 0
    while True:
        result: Choice | OrchestratorError
        try:
            result = orchestrator.choose(input)
        except Exception as exc:
            result = OrchestratorError(f"{type(exc).__name__}: {exc}")
            if chat.worth_retrying(exc) and rejections < MAX_REJECTED_CHOICES:
                record(input, result)
                if isinstance(exc, chat.InvalidAnswer):
                    input = replace(input, rejected=str(exc)[:REJECTION_SHOWN])
                rejections += 1
                continue
        record(input, result)
        return result


def first_sentence(text: str) -> str:
    """Keep the first sentence on one line: up to the first ., ! or ?, with any closing quote,
    before whitespace, unless it ends an abbreviation such as "Mt."."""
    text = prompts.one_line(text)
    for end in re.finditer(r"[.!?][\"'”’)]*(?=\s)", text):
        word = re.search(r"[\w.]*$", text[:end.start() + 1]).group()
        if word.lower() not in ABBREVIATIONS:
            return text[:end.end()]
    return text


def _ending(attempt: Attempt) -> str:
    match attempt.ended:
        case "stop":
            ending = f"stopped as {attempt.outcome}"
        case "limit":
            ending = "reached its limit"
        case "model_error":
            ending = "ended in a model error"
        case "interrupted":
            ending = "was interrupted"
    unit = "action" if attempt.actions == 1 else "actions"
    return f"{ending} after {attempt.actions} {unit}"


def _recent(tasks: tuple[Task, ...]) -> list[str]:
    attempts = sorted((p.attempt.number, task.id, p) for task in tasks for p in task.played)
    if not attempts:
        return ["No attempt has been played yet."]
    lines = []
    for number, id, played in attempts[-RECENT_ATTEMPTS:]:
        summary = "no review" if played.progress is None else first_sentence(played.progress)
        latest = " (latest)" if number == attempts[-1][0] else ""
        if latest and played.progress is not None and summary == prompts.one_line(played.progress):
            summary = f"See progress under task {id}."
        lines.append(f"Attempt {number}{latest}, task {id}: {_ending(played.attempt)}. {summary}")
    return lines


def _through_screen(input: OrchestratorInput) -> str:
    lines = []
    for part in (input.game_instructions.strip(), input.memory):
        if part:
            lines.extend([part, ""])
    lines.extend(["# Task list", ""])
    for task in input.tasks:
        lines.append(f"Task {task.id}: {task.text}")
        for played in task.played:
            lines.append(f"Attempt {played.attempt.number} {_ending(played.attempt)}.")
        progress = task.progress()
        if progress is not None:
            lines.append(progress)
        else:
            lines.append("No review yet." if task.played else "Not attempted yet.")
        lines.append("")
    lines.extend(["# Recent attempts", "", *_recent(input.tasks), "", "# Current screen", ""])
    state = input.screen.game_state
    lines.extend([prompts.describe(state), *prompts.nearby(state)])
    return "\n".join(lines)


def _rejection(input: OrchestratorInput) -> str:
    if input.rejected is None:
        return ""
    return f"\n\nYour last answer was rejected. {input.rejected}\nAnswer again."


def render(input: OrchestratorInput) -> str:
    """Return the text of the request in reading order."""
    return _through_screen(input) + _rejection(input)


def _labels(input: OrchestratorInput) -> dict[str, int]:
    return {f"task {task.id}": task.id for task in input.tasks}


def _schema(input: OrchestratorInput) -> dict:
    properties = {field: {"type": "string"} for field in FIELDS}
    properties["next"]["enum"] = [*_labels(input), NEW_LABEL, END_LABEL]
    properties["guidance"]["maxLength"] = GUIDANCE_LENGTH
    return {"type": "object", "properties": properties, "required": list(FIELDS),
            "additionalProperties": False}


def parse(answer: object, model: str, input: OrchestratorInput) -> Choice:
    """Read a choice for the supplied task list.

    Raises:
        chat.InvalidAnswer: when the answer fails the schema or misuses new.
    """
    if not isinstance(answer, dict) or answer.keys() != set(FIELDS):
        raise chat.InvalidAnswer(f"{model} must return exactly these fields: {', '.join(FIELDS)}")
    for field in FIELDS:
        if not isinstance(answer[field], str):
            raise chat.InvalidAnswer(f"{field} must be a string")
    if len(answer["guidance"]) > GUIDANCE_LENGTH:
        raise chat.InvalidAnswer(f"guidance must be at most {GUIDANCE_LENGTH} characters")
    reasoning, label, new, guidance = (answer[field].strip() for field in FIELDS)
    chosen: Next
    if label == NEW_LABEL:
        if not new:
            raise chat.InvalidAnswer(f'new must contain a command when next is "{NEW_LABEL}"')
        chosen = NewTask(new)
    else:
        labels = _labels(input)
        if label != END_LABEL and label not in labels:
            raise chat.InvalidAnswer(
                f'next must name a listed task, "{NEW_LABEL}" or "{END_LABEL}". Got {label!r}.')
        if new:
            raise chat.InvalidAnswer(f'new must be empty unless next is "{NEW_LABEL}"')
        chosen = None if label == END_LABEL else labels[label]
    return Choice(reasoning, chosen, guidance)


class ChatOrchestrator:
    """Ask the chat model for a choice and keep the raw response for the run log."""

    def __init__(self, settings: chat.ChatSettings) -> None:
        self._settings = replace(settings, max_tokens=ORCHESTRATOR_MAX_TOKENS)
        self._api_key = chat.api_key(settings)
        self.last_response: dict | None = None

    def choose(self, input: OrchestratorInput) -> Choice:
        self.last_response = None
        content = [{"type": "text", "text": _through_screen(input)}, chat.image(input.screen.frame)]
        if rejection := _rejection(input):
            content.append({"type": "text", "text": rejection})
        messages = chat.conversation(ORCHESTRATOR_PROMPT, content)
        self.last_response = chat.post(self._settings, self._api_key, messages, _schema(input))
        model = self._settings.name
        return parse(chat.decode(self.last_response, model), model, input)
