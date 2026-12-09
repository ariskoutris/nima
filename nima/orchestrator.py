"""The orchestrator: keeps the task list and chooses the task the actor plays next."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Protocol

from nima.attempt import HandOff
from nima.chat import ChatSettings, api_key, conversation, decode, post
from nima.memory import Progress
from nima.review import Review

TaskState = Literal["open", "done", "capped", "stalled", "abandoned"]
CiteKind = Literal["attempt", "entry"]
ORCHESTRATOR_MAX_TOKENS = 4096

INSTRUCTIONS = """\
You keep the task list of an agent that plays a video game. An actor plays one task at a time: \
a simple, direct command it carries out without starting other tasks. When a command needs \
something it lacks, the actor stops and says what is missing. After each attempt a review \
judged it. You get the game knowledge, the task list with each task's attempts (how each \
ended, the actor's reasoning when it stopped, and the review's verdict, summary and evidence), \
and which attempt just ended. Code has already marked a task done when a review found it \
complete, and capped when it used all its attempts.

First reconcile the task list with at most one update, then choose the next task.
- reasoning: what the attempts show about each open task, then your update and choice.
- update: null when the list needs no change. Otherwise one of:
  - stall: the task can't progress now. Stall it when the actor stopped because something it \
needs is missing or unavailable, such as money, an item, bag space or what a shop stocks, or \
when there is no lead. reason: what is missing, as the attempts show it. A stalled task waits \
until something changes; don't look for a way to get what is missing.
  - reopen: a stalled or capped task that something learned or done since it was set aside \
may have unblocked. cites must include an attempt or entry newer than the task shows.
  - abandon: the evidence shows the task can never be done.
  - task: the task's id. reason: why, citing what shows it. cites: the attempts or knowledge \
entries that show it, at least one.
- next: the id of the open task to play next, or null when no open task can be attempted. \
Choose the same task again when its last attempt ran out of actions while still making \
progress."""


@dataclass(frozen=True)
class Cite:
    """An attempt, by its number, or a knowledge entry, by its number, that shows something."""

    kind: CiteKind
    number: int


@dataclass(frozen=True)
class Stall:
    """Set an open task aside until something changes."""

    task: int
    reason: str
    cites: tuple[Cite, ...]


@dataclass(frozen=True)
class Reopen:
    """Open a stalled or capped task again, citing what changed since it was set aside."""

    task: int
    reason: str
    cites: tuple[Cite, ...]


@dataclass(frozen=True)
class Abandon:
    """Give up a task the evidence shows can never be done."""

    task: int
    reason: str
    cites: tuple[Cite, ...]


Update = Stall | Reopen | Abandon


UPDATES: dict[str, type[Stall] | type[Reopen] | type[Abandon]] = {
    "stall": Stall, "reopen": Reopen, "abandon": Abandon}


@dataclass(frozen=True)
class Choice:
    """The orchestrator's answer: at most one update to the task list, then the task to play
    next, None when no open task can be attempted."""

    reasoning: str
    update: Update | None
    next: int | None


@dataclass(frozen=True)
class OrchestratorError:
    """An orchestrator call that failed or broke a rule of the task list."""

    message: str


@dataclass(frozen=True)
class Task:
    """A task in the list and its hand-offs, oldest first."""

    id: int
    text: str
    state: TaskState = "open"
    reason: str = ""  # why it was last stalled, reopened or abandoned
    hand_offs: tuple[HandOff, ...] = ()
    opened_at: int = 0  # how many hand-offs it had when it was last opened
    # Its last attempt and the newest entry once that attempt was reviewed.
    last_seen: tuple[int, int] = (0, 0)
    # last_seen when it was last stalled or capped; a reopen must cite something newer.
    set_aside_at: tuple[int, int] = (0, 0)

    def progress(self) -> Progress | None:
        """The task's progress as its latest successful review judged it."""
        for hand_off in reversed(self.hand_offs):
            if isinstance(hand_off.review, Review):
                return hand_off.review.progress(self.text)
        return None


@dataclass(frozen=True)
class OrchestratorInput:
    """What the orchestrator decides from: the task list, the knowledge text with the numbers
    of its learned entries, and the attempt that just ended (None before the first)."""

    tasks: tuple[Task, ...]
    knowledge: str
    entries: tuple[int, ...]
    last: int | None


class Orchestrator(Protocol):
    last_response: dict | None  # the latest call's raw response, None if it has none

    def choose(self, input: OrchestratorInput) -> Choice: ...


class TaskList:
    """The tasks of a run, each top-level for now, with the rules for changing them."""

    def __init__(self, texts: tuple[str, ...]) -> None:
        """Raises:
            ValueError: when there are no tasks.
        """
        if not texts:
            raise ValueError("a task list needs at least one task")
        self._tasks = [Task(number, text.strip()) for number, text in enumerate(texts, 1)]

    @property
    def tasks(self) -> tuple[Task, ...]:
        return tuple(self._tasks)

    def task(self, id: int) -> Task:
        """Raises:
            ValueError: when no task has this id.
        """
        if not 1 <= id <= len(self._tasks):
            raise ValueError(f"no task {id}")
        return self._tasks[id - 1]

    def record(self, id: int, hand_off: HandOff, max_attempts: int, newest_entry: int) -> Task:
        """Add a hand-off to an open task: a complete verdict makes it done, and otherwise its
        max_attempts-th attempt since it was opened caps it. A hand-off without a review, which
        ends the run, leaves its state as it was.

        Raises:
            ValueError: when the task is not open.
        """
        task = self.task(id)
        if task.state != "open":
            raise ValueError(f"task {id} is {task.state}, not open")
        hand_offs = (*task.hand_offs, hand_off)
        task = replace(task, hand_offs=hand_offs,
                       last_seen=(hand_off.attempt.number, newest_entry))
        if not isinstance(hand_off.review, Review):
            self._tasks[id - 1] = task
            return task
        if hand_off.review.verdict == "complete":
            task = replace(task, state="done")
        elif len(hand_offs) - task.opened_at >= max_attempts:
            task = replace(task, state="capped", set_aside_at=task.last_seen)
        self._tasks[id - 1] = task
        return task

    def check(self, choice: Choice, entries: tuple[int, ...]) -> None:
        """Raise ValueError if the choice breaks a rule: an update must name a task in a state
        it applies to and cite at least one attempt of this run or shown entry, a reopen must
        cite one newer than when the task was set aside, and the next task must be open once
        the update is applied."""
        states = {task.id: task.state for task in self._tasks}
        if choice.update is not None:
            states[choice.update.task] = self._check_update(choice.update, entries)
        if choice.next is not None and states.get(choice.next) != "open":
            raise ValueError(f"the next task must be open: task {choice.next} is "
                             f"{states.get(choice.next, 'not in the list')}")

    def apply(self, choice: Choice, entries: tuple[int, ...]) -> None:
        """Apply the choice's update after checking the whole choice.

        Raises:
            ValueError: when the choice breaks a rule (see ``check``).
        """
        self.check(choice, entries)
        match choice.update:
            case None:
                return
            case Stall(task=id, reason=reason):
                task = self.task(id)
                self._tasks[id - 1] = replace(task, state="stalled", reason=reason,
                                              set_aside_at=task.last_seen)
            case Reopen(task=id, reason=reason):
                task = self.task(id)
                self._tasks[id - 1] = replace(task, state="open", reason=reason,
                                              opened_at=len(task.hand_offs))
            case Abandon(task=id, reason=reason):
                self._tasks[id - 1] = replace(self.task(id), state="abandoned", reason=reason)

    def _check_update(self, update: Update, entries: tuple[int, ...]) -> TaskState:
        task = self.task(update.task)
        if not update.cites:
            raise ValueError(f"a {type(update).__name__.lower()} must cite what shows it")
        attempts = {hand_off.attempt.number for each in self._tasks for hand_off in each.hand_offs}
        for cite in update.cites:
            known = attempts if cite.kind == "attempt" else set(entries)
            if cite.number not in known:
                raise ValueError(f"cited {cite.kind} {cite.number} is not in this run")
        match update:
            case Stall() if task.state == "open":
                return "stalled"
            case Reopen() if task.state in ("stalled", "capped"):
                attempt, entry = task.set_aside_at
                if not any(cite.number > (attempt if cite.kind == "attempt" else entry)
                           for cite in update.cites):
                    raise ValueError(f"reopening task {task.id} must cite an attempt after "
                                     f"{attempt} or an entry after {entry}")
                return "open"
            case Abandon() if task.state in ("open", "stalled", "capped"):
                return "abandoned"
        raise ValueError(f"cannot {type(update).__name__.lower()} task {task.id}: it is "
                         f"{task.state}")


def orchestrate(orchestrator: Orchestrator, tasks: TaskList,
                input: OrchestratorInput) -> Choice | OrchestratorError:
    """Ask the orchestrator for a choice and check it against the task list, converting a
    failure or a broken rule into an OrchestratorError."""
    try:
        choice = orchestrator.choose(input)
        tasks.check(choice, input.entries)
        return choice
    except Exception as exc:
        return OrchestratorError(f"{type(exc).__name__}: {exc}")


def render(input: OrchestratorInput) -> str:
    """The orchestrator's view of the run: the knowledge, then each task and its attempts."""
    lines = [input.knowledge, "", "# Task list", ""] if input.knowledge else ["# Task list", ""]
    for task in input.tasks:
        state = f"{task.state}: {task.reason}" if task.reason else task.state
        if task.state in ("stalled", "capped"):
            attempt, entry = task.set_aside_at
            state += (f"; a reopen must cite an attempt after {attempt} or an entry after "
                      f"{entry}")
        lines.append(f"Task {task.id} ({state}): {task.text}")
        for hand_off in task.hand_offs:
            attempt = hand_off.attempt
            if attempt.ended == "stop":
                ended = (f"stopped as {attempt.outcome} after {attempt.actions} actions: "
                         f"{attempt.reasoning}")
            else:
                ended = "ran out of its actions"
            lines.append(f"  Attempt {attempt.number}: {ended}")
            if isinstance(hand_off.review, Review):
                lines += [f"    Review: {hand_off.review.verdict}. {hand_off.review.summary}",
                          f"    Evidence: {hand_off.review.evidence}"]
        if not task.hand_offs:
            lines.append("  Not attempted yet.")
    lines.append("")
    lines.append("No attempt has been played yet." if input.last is None
                 else f"Attempt {input.last} just ended.")
    return "\n".join(lines)


def _schema(input: OrchestratorInput) -> dict:
    ids = [task.id for task in input.tasks]
    cite = {"type": "object", "additionalProperties": False, "required": ["kind", "number"],
            "properties": {"kind": {"type": "string", "enum": ["attempt", "entry"]},
                           "number": {"type": "integer"}}}
    update = {"type": "object", "additionalProperties": False,
              "required": ["kind", "task", "reason", "cites"],
              "properties": {"kind": {"type": "string", "enum": list(UPDATES)},
                             "task": {"type": "integer", "enum": ids},
                             "reason": {"type": "string"},
                             "cites": {"type": "array", "items": cite}}}
    return {"type": "object", "additionalProperties": False,
            "required": ["reasoning", "update", "next"],
            "properties": {"reasoning": {"type": "string"},
                           "update": {"anyOf": [update, {"type": "null"}]},
                           "next": {"anyOf": [{"type": "integer", "enum": ids},
                                              {"type": "null"}]}}}


class ChatOrchestrator:
    """An orchestrator behind the same chat-completions endpoint as the model."""

    def __init__(self, settings: ChatSettings) -> None:
        self._settings = replace(settings, max_tokens=ORCHESTRATOR_MAX_TOKENS)
        self._api_key = api_key(settings)
        # The raw response of the latest call, kept when it fails, for runners to log.
        self.last_response: dict | None = None

    def choose(self, input: OrchestratorInput) -> Choice:
        self.last_response = None
        content = [{"type": "text", "text": render(input)}]
        self.last_response = post(self._settings, self._api_key,
                                  conversation(INSTRUCTIONS, content), _schema(input))
        return parse(decode(self.last_response, self._settings.name), self._settings.name)


def parse(answer: object, model: str) -> Choice:
    """Read a choice from the decoded answer.

    Raises:
        ValueError: when the answer doesn't have the schema's shape.
    """
    if not isinstance(answer, dict) or answer.keys() != {"reasoning", "update", "next"}:
        raise ValueError(f"{model} returned an invalid choice: {answer!r}")
    reasoning, update, next_task = answer["reasoning"], answer["update"], answer["next"]
    if not isinstance(reasoning, str) or not (next_task is None or isinstance(next_task, int)):
        raise ValueError(f"{model} returned an invalid choice: {answer!r}")
    return Choice(reasoning.strip(), None if update is None else _update(update, model),
                  next_task)


def _update(update: object, model: str) -> Update:
    if (not isinstance(update, dict) or update.get("kind") not in UPDATES
            or not isinstance(update.get("task"), int)
            or not isinstance(update.get("reason"), str)
            or not isinstance(update.get("cites"), list)):
        raise ValueError(f"{model} returned an invalid update: {update!r}")
    cites = []
    for cite in update["cites"]:
        if (not isinstance(cite, dict) or cite.get("kind") not in ("attempt", "entry")
                or not isinstance(cite.get("number"), int)):
            raise ValueError(f"{model} returned an invalid citation: {cite!r}")
        cites.append(Cite(cite["kind"], cite["number"]))
    return UPDATES[update["kind"]](update["task"], update["reason"].strip(), tuple(cites))
