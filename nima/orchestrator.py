"""The orchestrator: keeps the task list and chooses the task the actor plays next."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from nima.attempt import HandOff
from nima.chat import ChatSettings, InvalidAnswer, api_key, conversation, decode, post
from nima.memory import Progress
from nima.review import Review

TaskState = Literal["open", "done", "capped", "stalled", "abandoned"]
CiteKind = Literal["attempt", "entry"]
# From the task file, added by the orchestrator, or an exploration code wrote.
Origin = Literal["given", "added", "explore"]
# What stalls a task: something it needs is missing (money, an item, bag space, stock), or
# there is no lead. Only a task with no lead is explored for one.
Blocker = Literal["missing", "no_lead"]
# The answer's next, besides "task N": the task its add creates, an exploration, or none.
NEW_LABEL, EXPLORE_LABEL, END_LABEL = "new task", "explore", "end"
# Guidance lines and their length, bounded so the answer can't run on until its tokens end.
GUIDANCE_LINES, GUIDANCE_LINE_LENGTH = 4, 200
# Explorations in a row with no reopen or add between them; after these, none is offered.
MAX_IDLE_EXPLORATIONS = 2
EXPLORATION = """\
Explore to find leads for tasks that were set aside: {tasks}. Talk to characters you haven't \
talked to and go to places you haven't been. Stop as complete once you find where one of them \
can be carried out, and as stuck when nothing new is within reach. Don't try to get money or \
items."""
# Added tasks still open at once; more would let guesses crowd out the given tasks.
MAX_OPEN_ADDED = 2
# Above this many shown entries the orchestrator picks, for the next task, at most
# RETRIEVE_MAX of them for the actor; below it the actor reads every entry.
RETRIEVE_ABOVE = 30
RETRIEVE_MAX = 15
ORCHESTRATOR_MAX_TOKENS = 8192
# An answer that breaks a rule, or that is cut off or not in the answer format, goes back to
# the orchestrator with why this many times before the run ends in error, as a rejected tool
# call does.
MAX_REJECTED_CHOICES = 1
REJECTION_SHOWN = 300  # characters of why an answer was rejected, which may quote the answer
# The states each update applies to; a task in any other state can't take it.
APPLIES_TO: dict[str, tuple[str, ...]] = {
    "stall": ("open", "capped"), "reopen": ("stalled", "capped"),
    "abandon": ("open", "stalled", "capped")}

INSTRUCTIONS = f"""\
You keep the task list of an agent that plays a video game. An actor plays one task at a time: \
a simple, direct command it carries out without starting other tasks. When a command needs \
something it lacks, the actor stops and says what is missing. After each attempt a review \
judged it. You get the game knowledge, the task list with each task's attempts (how each \
ended, the actor's reasoning when it stopped, and the review's verdict, summary and evidence), \
and which attempt just ended. Code has already marked a task done when a review found it \
complete, and capped when it used all its attempts. A capped or stalled task is set aside: \
only an open task can be chosen.

First reconcile the task list with at most one update, then choose the next task. When two \
changes are due, make the one the next task needs; the other waits for a later answer, and an \
open task you don't choose stays open.
- reasoning: what the attempts show about each open task, then your update and choice.
- update: null when the list needs no change. Otherwise one of:
  - stall: an open or capped task can't progress now. blocker: "missing" when the actor stopped \
because something it needs is missing or unavailable, such as money, an item, bag space or what a \
shop stocks; "no_lead" when the attempts found no way to carry it out, such as where a character \
or place is. reason: what is missing, as the attempts show it. A stalled task waits until \
something changes; don't look for a way to get what is missing, beyond the selling an add allows.
  - reopen: a stalled or capped task that something learned or done since it was set aside \
may have unblocked, such as a capped task's last attempt finding where it can be carried out. \
cites must include an attempt or entry newer than the task shows.
  - abandon: the evidence shows the task can never be done.
  - add: a new task the reviews or entries point to, that the tasks in the list or the game's \
story would need now: a place, character or item they show, or something a character asked for. \
text: one direct command the actor can carry out. Never a way to get something missing (stall \
instead), except selling an item that the reviews or entries show the team holds several of, when \
the money is worth more now than the item may be later; never a step of a task already listed, or \
a guess. At most {MAX_OPEN_ADDED} added tasks are open at once. To play it next, answer next "new \
task".
  - task: the task, as "task N" (not for add). reason: why, citing what shows it. cites: \
the attempts and knowledge entries that show it, at least one, as "attempt N" or "entry N".
- next: the open task to play next, as "task N", the same task your reasoning chose. "explore" \
when no task is open after your update and a task is capped or stalled for no lead: the actor \
then looks for leads for those tasks, in one attempt; after {MAX_IDLE_EXPLORATIONS} explorations \
in a row with no reopen or add, explore is no longer offered. "end" only when no task is open \
after your update; to end with an open task, stall or abandon it first. Choose the same task \
again when its last attempt ran out of actions while still making progress.
- guidance: up to {GUIDANCE_LINES} short lines for the next task, what the reviews and the \
knowledge entries show that the actor playing it should know: where the places and characters it \
needs are, what failed and why, what worked. Facts a review's summary or evidence or an entry \
shows; never the actor's own reasoning when it stopped, which is a claim, and not a plan or \
guesses. Don't repeat the game facts or how the controls work: the actor has them. Places the \
attempts searched without finding what the task needs are worth saying; places they didn't reach \
are not leads. [] when nothing would help or next is "end".
- entries, when the answer format asks for it: the learned entries the actor needs for the \
next task, as "entry N", at most {RETRIEVE_MAX}; the actor reads only these besides the game \
facts."""


@dataclass(frozen=True)
class Cite:
    """An attempt, by its number, or a knowledge entry, by its number, that shows something."""

    kind: CiteKind
    number: int


@dataclass(frozen=True)
class Stall:
    """Set an open task aside until something changes, or say what a capped task waits
    for."""

    task: int
    reason: str
    cites: tuple[Cite, ...]
    blocker: Blocker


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


@dataclass(frozen=True)
class Add:
    """Add a top-level task that the cited attempts or entries point to."""

    text: str
    reason: str
    cites: tuple[Cite, ...]


Update = Stall | Reopen | Abandon | Add


@dataclass(frozen=True)
class Explore:
    """Play an exploration next: one attempt to find leads for the tasks capped or stalled for
    no lead."""


Next = int | Explore | None  # a task's id, an exploration, or nothing left to play


@dataclass(frozen=True)
class Choice:
    """The orchestrator's answer: at most one update to the task list, then the task to play
    next, None when no open task can be attempted."""

    reasoning: str
    update: Update | None
    next: Next
    guidance: str  # for the next task; "" for none
    # The learned entries the actor reads for the next task; None for all of them.
    entries: tuple[int, ...] | None


@dataclass(frozen=True)
class OrchestratorError:
    """An orchestrator call that failed or broke a rule of the task list."""

    message: str


class RuleBreak(ValueError):
    """A choice that breaks a rule of the task list."""


@dataclass(frozen=True)
class Task:
    """A task in the list and its hand-offs, oldest first."""

    id: int
    text: str
    state: TaskState = "open"
    reason: str = ""  # why it was added or last stalled, reopened or abandoned
    blocker: Blocker | None = None  # what stalled it, while it is stalled
    origin: Origin = "given"
    cites: tuple[Cite, ...] = ()  # what an added task was added on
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
    explorations_left: int  # before MAX_IDLE_EXPLORATIONS in a row is reached
    rejected: str | None = None  # the rule the previous answer to this input broke


class Orchestrator(Protocol):
    last_response: dict | None  # the latest call's raw response, None if it has none

    def choose(self, input: OrchestratorInput) -> Choice: ...


class TaskList:
    """The tasks of a run, each top-level for now, with the rules for changing them."""

    def __init__(self, texts: tuple[str, ...] = ()) -> None:
        self._tasks = [Task(number, text.strip()) for number, text in enumerate(texts, 1)]
        self._idle_explorations = 0  # in a row, with no reopen, add or operator change since

    def give(self, text: str) -> Task:
        """Add a task the operator gives, as a given task.

        Raises:
            ValueError: when the text is empty or repeats a task in the list.
        """
        self._check_text(text, None)
        self._tasks.append(Task(len(self._tasks) + 1, text.strip()))
        self._idle_explorations = 0
        return self._tasks[-1]

    def edit(self, id: int, text: str) -> Task:
        """Replace a task's text as the operator wrote it: the task is a new command, open
        with all its attempts ahead of it.

        Raises:
            ValueError: when there is no such task, it is an exploration, or the text is empty
                or repeats another task.
        """
        task = self._operated(id)
        self._check_text(text, id)
        self._tasks[id - 1] = replace(task, text=text.strip(), state="open",
                                      reason="edited by the operator", blocker=None,
                                      opened_at=len(task.hand_offs))
        self._idle_explorations = 0
        return self._tasks[id - 1]

    def remove(self, id: int) -> Task:
        """Abandon a task as the operator asks; it keeps its id and attempts.

        Raises:
            ValueError: when there is no such task or it is already abandoned.
        """
        task = self.task(id)
        if task.state == "abandoned":
            raise ValueError(f"task {id} is already abandoned")
        self._tasks[id - 1] = replace(task, state="abandoned", reason="removed by the operator",
                                      blocker=None)
        return self._tasks[id - 1]

    @property
    def explorations_left(self) -> int:
        return MAX_IDLE_EXPLORATIONS - self._idle_explorations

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
        max_attempts-th attempt since it was opened caps it, an exploration's first, set aside
        as of before that attempt. A hand-off without a review, which ends the run, leaves its
        state as it was.

        Raises:
            ValueError: when the task is not open.
        """
        task = self.task(id)
        if task.state != "open":
            raise ValueError(f"task {id} is {task.state}, not open")
        before = task.last_seen
        hand_offs = (*task.hand_offs, hand_off)
        task = replace(task, hand_offs=hand_offs,
                       last_seen=(hand_off.attempt.number, newest_entry))
        if not isinstance(hand_off.review, Review):
            self._tasks[id - 1] = task
            return task
        if hand_off.review.verdict == "complete":
            task = replace(task, state="done")
        elif len(hand_offs) - task.opened_at >= (1 if task.origin == "explore" else max_attempts):
            # Set aside as of before its last attempt, so what that attempt found can reopen it.
            task = replace(task, state="capped", set_aside_at=before)
        self._tasks[id - 1] = task
        return task

    def check(self, choice: Choice, entries: tuple[int, ...]) -> None:
        """Raise RuleBreak if the choice breaks a rule. An update must cite at least one
        attempt of this run or shown entry; a stall, reopen or abandon must name a task, never
        an exploration, in a state it applies to (a stall: open or capped), and a reopen must
        cite something newer than when the task was set aside; an add needs new text, and
        neither an add nor a reopen of an added task may leave more than MAX_OPEN_ADDED added
        tasks open. Above RETRIEVE_ABOVE shown entries it must choose at most RETRIEVE_MAX of
        them. Once the update is applied, the next task must be open; an exploration or
        nothing is allowed only when no task is open, and an exploration only while one is left
        and a task is capped or stalled for no lead."""
        self._check_entries(choice.entries, entries)
        after = self._after(choice.update, entries)
        opened = [task.id for task in after if task.state == "open"]
        match choice.next:
            case int(id) if id == len(after) + 1:
                raise RuleBreak(f'next "{NEW_LABEL}" plays the task an add creates, and this '
                                "answer has no add: an answer makes one update, so add now "
                                "and make any other change in a later answer")
            case int(id) if id not in opened and self._tasks[id - 1:id] and (
                    self._tasks[id - 1].state == "open"):
                raise RuleBreak(f"task {id} is open and your update makes it "
                                f"{after[id - 1].state}, so next can't choose it: to play it, "
                                "answer update null")
            case int(id) if id not in opened:
                state = after[id - 1].state if 1 <= id <= len(after) else "not in the list"
                play_added = (f'; to play the task your add creates, answer next "{NEW_LABEL}"'
                              if isinstance(choice.update, Add) else "")
                raise RuleBreak(f"the next task must be open: task {id} is {state}{play_added}")
            case None | Explore() if opened:
                raise RuleBreak(f"task {opened[0]} is open: choose it, or stall or abandon it "
                                "first")
            case Explore() if self.explorations_left <= 0:
                raise RuleBreak(f"{MAX_IDLE_EXPLORATIONS} explorations in a row found nothing "
                                "to reopen or add")
            case Explore() if not explorable(tuple(after)):
                raise RuleBreak("explore only for a task capped or stalled for no lead, never "
                                "for missing money or items: choose end instead")

    def apply(self, choice: Choice, entries: tuple[int, ...]) -> int | None:
        """Apply the choice's update after checking the whole choice, and return the id of
        the task to play next: an exploration is added as a task of its own.

        Raises:
            RuleBreak: when the choice breaks a rule (see ``check``).
        """
        self.check(choice, entries)
        self._tasks = self._after(choice.update, entries)
        if isinstance(choice.update, Reopen | Add):
            self._idle_explorations = 0
        match choice.next:
            case Explore():
                self._idle_explorations += 1
                self._tasks.append(Task(len(self._tasks) + 1, exploration(self.tasks),
                                        origin="explore"))
                return len(self._tasks)
            case _:
                return choice.next

    def _operated(self, id: int) -> Task:
        task = self.task(id)
        if task.origin == "explore":
            raise ValueError(f"task {id} is an exploration, which code writes")
        return task

    def _check_text(self, text: str, id: int | None) -> None:
        if not text.strip():
            raise ValueError("a task needs text")
        if _same(text) in {_same(task.text) for task in self._tasks if task.id != id}:
            raise ValueError(f"task {text.strip()!r} is already in the list")

    def _check_entries(self, chosen: tuple[int, ...] | None, shown: tuple[int, ...]) -> None:
        if chosen is None:
            if retrieves(shown):
                raise RuleBreak(f"with more than {RETRIEVE_ABOVE} entries, choose the entries "
                                "the actor reads")
            return
        if not retrieves(shown):
            raise RuleBreak(f"entries are chosen only above {RETRIEVE_ABOVE} shown entries")
        if len(chosen) > RETRIEVE_MAX:
            raise RuleBreak(f"choose at most {RETRIEVE_MAX} entries, not {len(chosen)}")
        if unknown := sorted(set(chosen) - set(shown)):
            raise RuleBreak(f"entries {unknown} are not shown")

    def _after(self, update: Update | None, entries: tuple[int, ...]) -> list[Task]:
        """The tasks once the update is applied.

        Raises:
            RuleBreak: when the update breaks a rule.
        """
        tasks = list(self._tasks)
        if update is None:
            return tasks
        self._check_cites(update, entries)
        if isinstance(update, Add):
            self._check_add(update)
            return [*tasks, Task(len(tasks) + 1, update.text.strip(), reason=update.reason,
                                 origin="added", cites=update.cites)]
        task = self._target(update)
        match update:
            case Stall(reason=reason, blocker=blocker):
                tasks[task.id - 1] = replace(task, state="stalled", reason=reason,
                                             blocker=blocker, set_aside_at=task.last_seen)
            case Reopen(reason=reason):
                self._check_reopen(task, update)
                tasks[task.id - 1] = replace(task, state="open", reason=reason, blocker=None,
                                             opened_at=len(task.hand_offs))
            case Abandon(reason=reason):
                tasks[task.id - 1] = replace(task, state="abandoned", reason=reason,
                                             blocker=None)
        return tasks

    def _check_cites(self, update: Update, entries: tuple[int, ...]) -> None:
        if not update.cites:
            raise RuleBreak(f"{type(update).__name__.lower()} must cite what shows it")
        attempts = {hand_off.attempt.number for each in self._tasks for hand_off in each.hand_offs}
        for cite in update.cites:
            known = attempts if cite.kind == "attempt" else set(entries)
            if cite.number not in known:
                raise RuleBreak(f"cited {cite.kind} {cite.number} is not in this run")

    def _target(self, update: Stall | Reopen | Abandon) -> Task:
        kind = type(update).__name__.lower()
        try:
            task = self.task(update.task)
        except ValueError as exc:
            raise RuleBreak(str(exc)) from exc
        if task.origin == "explore":
            raise RuleBreak(f"task {task.id} is an exploration, which no update changes")
        if task.state not in APPLIES_TO[kind]:
            raise RuleBreak(f"cannot {kind} task {task.id}: it is {task.state}")
        return task

    def _check_reopen(self, task: Task, update: Reopen) -> None:
        if task.origin == "added" and not can_add(self.tasks):
            raise RuleBreak(f"reopening task {task.id} would leave more than "
                            f"{MAX_OPEN_ADDED} added tasks open")
        attempt, entry = task.set_aside_at
        if not any(cite.number > (attempt if cite.kind == "attempt" else entry)
                   for cite in update.cites):
            raise RuleBreak(f"reopening task {task.id} must cite an attempt after "
                            f"{attempt} or an entry after {entry}")

    def _check_add(self, update: Add) -> None:
        if not update.text.strip():
            raise RuleBreak("an added task needs text")
        if not can_add(self.tasks):
            raise RuleBreak(f"{MAX_OPEN_ADDED} added tasks are already open")
        if _same(update.text) in {_same(task.text) for task in self._tasks}:
            raise RuleBreak(f"task {update.text.strip()!r} is already in the list")


def explorable(tasks: tuple[Task, ...]) -> tuple[Task, ...]:
    """The tasks an exploration looks for leads for: those capped, and those stalled for no
    lead, explorations excepted."""
    return tuple(task for task in tasks if task.origin != "explore" and (
        task.state == "capped" or (task.state == "stalled" and task.blocker == "no_lead")))


def exploration(tasks: tuple[Task, ...]) -> str:
    """The exploration's text, naming each task it looks for leads for and why it is set
    aside."""
    return EXPLORATION.format(tasks="; ".join(
        f"{task.text!r} ({task.reason if task.state == 'stalled' else 'capped after '
                           + str(len(task.hand_offs)) + ' attempts'})"
        for task in explorable(tasks)))


Recorder = Callable[["OrchestratorInput", "Choice | OrchestratorError"], object]


def orchestrate(orchestrator: Orchestrator, tasks: TaskList, input: OrchestratorInput,
                record: Recorder = lambda _input, _result: None) -> Choice | OrchestratorError:
    """Ask the orchestrator for a choice and check it against the task list. An answer that
    breaks a rule or is invalid is asked again with why, up to MAX_REJECTED_CHOICES times;
    ``record`` gets each call's input and result. Any other failure, or an answer still
    rejected, becomes an OrchestratorError."""
    rejections = 0
    while True:
        result: Choice | OrchestratorError
        try:
            result = orchestrator.choose(input)
            tasks.check(result, input.entries)
        except (RuleBreak, InvalidAnswer) as exc:
            result = OrchestratorError(f"{type(exc).__name__}: {exc}")
            record(input, result)
            if rejections == MAX_REJECTED_CHOICES:
                return result
            rejections += 1
            input = replace(input, rejected=str(exc)[:REJECTION_SHOWN])
            continue
        except Exception as exc:
            result = OrchestratorError(f"{type(exc).__name__}: {exc}")
        record(input, result)
        return result


def render(input: OrchestratorInput) -> str:
    """The orchestrator's view of the run: the knowledge, then each task and its attempts."""
    lines = [input.knowledge, "", "# Task list", ""] if input.knowledge else ["# Task list", ""]
    for task in input.tasks:
        state = f"{task.state}: {task.reason}" if task.reason else task.state
        if task.blocker == "no_lead":
            state += " (no lead)"
        if task.origin == "explore":
            state = f"exploration, {task.state}"
        elif task.state in ("stalled", "capped"):
            attempt, entry = task.set_aside_at
            state += (f"; a reopen must cite an attempt after {attempt} or an entry after "
                      f"{entry}")
        if task.origin == "added":
            state += "; added on " + ", ".join(f"{cite.kind} {cite.number}"
                                               for cite in task.cites)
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
    if input.rejected:
        lines.append(f"Your last answer was rejected: {input.rejected}. Answer again within "
                     "the rules.")
    return "\n".join(lines)


def _schema(input: OrchestratorInput) -> dict:
    """The answer's shape, narrowed to this task list. Every task, attempt and entry is named
    by a flat string label as the input shows it ("task 3", "attempt 2", "entry 5"), so the
    answer repeats the names its reasoning uses. Each update names only a task in a state it
    applies to (an added task can be reopened only while another fits), add is offered only
    while another added task fits, every update cites at least one attempt or shown entry,
    and next is a task that is open, that a reopen can open or that an add would create,
    "explore" while an exploration can be legal, or "end"."""
    attempts = sorted({hand_off.attempt.number for task in input.tasks
                       for hand_off in task.hand_offs})
    labels = [f"attempt {number}" for number in attempts] + [
        f"entry {number}" for number in input.entries]
    cites = {"type": "array", "minItems": 1, "items": {"type": "string", "enum": labels}}
    updates: list[dict] = [{"type": "null"}]
    for kind, states in APPLIES_TO.items():
        ids = [f"task {task.id}" for task in input.tasks if task.state in states
               and task.origin != "explore"
               and not (kind == "reopen" and task.origin == "added" and not can_add(input.tasks))]
        if ids and labels:
            variant = {"type": "object", "additionalProperties": False,
                       "required": ["kind", "task", "reason", "cites"],
                       "properties": {"kind": {"type": "string", "enum": [kind]},
                                      "task": {"type": "string", "enum": ids},
                                      "reason": {"type": "string"},
                                      "cites": cites}}
            if kind == "stall":
                variant["required"].append("blocker")
                variant["properties"]["blocker"] = {"type": "string",
                                                    "enum": ["missing", "no_lead"]}
            updates.append(variant)
    if can_add(input.tasks) and labels:
        updates.append({"type": "object", "additionalProperties": False,
                        "required": ["kind", "text", "reason", "cites"],
                        "properties": {"kind": {"type": "string", "enum": ["add"]},
                                       "text": {"type": "string"},
                                       "reason": {"type": "string"},
                                       "cites": cites}})
    choosable = [f"task {task.id}" for task in input.tasks if task.state == "open" or (
        task.state in APPLIES_TO["reopen"] and task.origin != "explore")]
    if can_add(input.tasks) and labels:
        choosable.append(NEW_LABEL)
    # An exploration needs a task capped or stalled for no lead, or an open one this answer
    # can stall for no lead.
    if input.explorations_left > 0 and (explorable(input.tasks) or labels and any(
            task.state == "open" and task.origin != "explore" for task in input.tasks)):
        choosable.append(EXPLORE_LABEL)
    schema = {"type": "object", "additionalProperties": False,
              "required": ["reasoning", "update", "next", "guidance"],
              "properties": {"reasoning": {"type": "string"},
                             "update": {"anyOf": updates},
                             "next": {"type": "string", "enum": [*choosable, END_LABEL]},
                             "guidance": {"type": "array", "maxItems": GUIDANCE_LINES,
                                          "items": {"type": "string",
                                                    "maxLength": GUIDANCE_LINE_LENGTH}}}}
    if retrieves(input.entries):
        schema["required"].append("entries")
        schema["properties"]["entries"] = {
            "type": "array", "maxItems": RETRIEVE_MAX,
            "items": {"type": "string", "enum": [f"entry {n}" for n in input.entries]}}
    return schema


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
        return parse(decode(self.last_response, self._settings.name), self._settings.name,
                     input)


def parse(answer: object, model: str, input: OrchestratorInput) -> Choice:
    """Read a choice from the decoded answer to ``input``, which chooses entries when its
    shown entries are more than RETRIEVE_ABOVE; "new task" is the id an add would get.

    Raises:
        InvalidAnswer: when the answer doesn't have the schema's shape, naming what is wrong
            first.
    """
    retrieving = retrieves(input.entries)
    keys = {"reasoning", "update", "next", "guidance"} | ({"entries"} if retrieving else set())
    if not isinstance(answer, dict) or answer.keys() != keys:
        raise InvalidAnswer(f"the answer must have the fields {sorted(keys)}; {model} "
                            f"returned {answer!r}")
    chosen = None
    if retrieving:
        if not isinstance(answer["entries"], list):
            raise InvalidAnswer(f"entries must be a list; {model} returned "
                                f"{answer['entries']!r}")
        chosen = tuple(dict.fromkeys(_number(label, "entry", model)
                                     for label in answer["entries"]))
    reasoning, update, next_task = answer["reasoning"], answer["update"], answer["next"]
    guidance = answer["guidance"]
    if not isinstance(reasoning, str):
        raise InvalidAnswer(f"reasoning must be a string; {model} returned {reasoning!r}")
    if (not isinstance(guidance, list) or len(guidance) > GUIDANCE_LINES
            or not all(isinstance(line, str) and len(line) <= GUIDANCE_LINE_LENGTH
                       for line in guidance)):
        raise InvalidAnswer(f"guidance must be at most {GUIDANCE_LINES} lines of at most "
                            f"{GUIDANCE_LINE_LENGTH} characters; {model} returned "
                            f"{guidance!r}")
    if next_task == NEW_LABEL:
        next_choice: Next = len(input.tasks) + 1
    elif next_task == EXPLORE_LABEL:
        next_choice = Explore()
    elif next_task == END_LABEL:
        next_choice = None
    else:
        next_choice = _number(next_task, "task", model)
    return Choice(reasoning.strip(), None if update is None else _update(update, model),
                  next_choice, "\n".join(line.strip() for line in guidance if line.strip()),
                  chosen)


def _number(label: object, kind: str, model: str) -> int:
    """The number in a label such as "task 3"."""
    prefix, _, number = label.partition(" ") if isinstance(label, str) else ("", "", "")
    if prefix != kind or not number.isdigit():
        raise InvalidAnswer(f"{kind} must be named as \"{kind} N\"; {model} returned {label!r}")
    return int(number)


def _update(update: object, model: str) -> Update:
    if not isinstance(update, dict) or update.get("kind") not in (*APPLIES_TO, "add"):
        raise InvalidAnswer(f"update must be null or a stall, reopen, abandon or add with its "
                            f"fields; {model} returned {update!r}")
    if (not isinstance(update.get("reason"), str) or not isinstance(update.get("cites"), list)
            or (update["kind"] == "add" and not isinstance(update.get("text"), str))):
        raise InvalidAnswer(f"update must be null or a stall, reopen, abandon or add with its "
                            f"fields; {model} returned {update!r}")
    cites = []
    for label in update["cites"]:
        kind = label.partition(" ")[0] if isinstance(label, str) else ""
        if kind not in ("attempt", "entry"):
            raise InvalidAnswer(f"cites must be \"attempt N\" or \"entry N\"; {model} "
                                f"returned {label!r}")
        cites.append(Cite(kind, _number(label, kind, model)))
    reason = update["reason"].strip()
    if update["kind"] == "add":
        return Add(update["text"].strip(), reason, tuple(cites))
    task = _number(update.get("task"), "task", model)
    match update["kind"]:
        case "stall":
            if update.get("blocker") not in ("missing", "no_lead"):
                raise InvalidAnswer(f"a stall's blocker must be missing or no_lead; {model} "
                                    f"returned {update.get('blocker')!r}")
            return Stall(task, reason, tuple(cites), update["blocker"])
        case "reopen":
            return Reopen(task, reason, tuple(cites))
        case _:
            return Abandon(task, reason, tuple(cites))


def retrieves(entries: tuple[int, ...]) -> bool:
    """Whether the orchestrator chooses the entries the actor reads, given those shown."""
    return len(entries) > RETRIEVE_ABOVE


def can_add(tasks: tuple[Task, ...]) -> bool:
    """Whether fewer than MAX_OPEN_ADDED added tasks are open."""
    return sum(task.origin == "added" and task.state == "open" for task in tasks) < MAX_OPEN_ADDED


def _same(text: str) -> str:
    """A task's text for spotting repeats: case and final punctuation ignored."""
    return text.casefold().strip().rstrip(" .!")
