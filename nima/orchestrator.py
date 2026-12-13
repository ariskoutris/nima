"""The orchestrator: keeps the task list and chooses the task the actor plays next."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol, get_args

from nima.attempt import MAX_ATTEMPTS, HandOff
from nima.chat import ChatSettings, InvalidAnswer, api_key, conversation, decode, post
from nima.memory import Progress
from nima.review import Review

TaskState = Literal["open", "done", "set_aside"]
# Given in the task file or by the operator, added by the orchestrator, or an exploration code
# wrote.
Origin = Literal["given", "added", "explore"]
# Why a task is set aside: something it needs is missing, or no attempt found where or how to
# carry it out. Only the second is explored for.
Blocker = Literal["missing", "no_lead"]
# The answer's next, besides "task N": the task new describes, an exploration, or none.
NEW_LABEL, EXPLORE_LABEL, END_LABEL = "new task", "explore", "end"
# Bounded so the answer can't run on until its tokens end.
GUIDANCE_LENGTH = 400
# Explorations in a row with no task reopened or added between them; after these, none is
# offered.
MAX_IDLE_EXPLORATIONS = 2
EXPLORATION = """\
Explore to find leads for tasks that were set aside: {tasks}. Talk to characters you haven't \
talked to and go to places you haven't been. Stop as complete once you find where one of them \
can be carried out, and as stuck when nothing new is within reach. Don't try to get money or \
items."""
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

INSTRUCTIONS = f"""\
You keep the task list of an agent that plays a video game, and choose what it plays next. An \
actor plays one task at a time: a simple, direct command. When a task needs something the team \
lacks, such as money or an item, the actor stops and says what is missing; it doesn't get it. \
A review judges each attempt. Code marks a task done when a review finds it complete, and sets \
it aside after {MAX_ATTEMPTS} attempts since it was opened. You get the game knowledge and the \
task list: each task's state, its attempts and its latest review.

- reasoning: what the attempts show about the open tasks, then your choice.
- next: the task to play, as "task N". Choose the same task again while its attempts are making \
progress. Choose a set-aside task only when something learned since it was set aside, in an \
attempt or a knowledge entry, shows a way forward, and say what in your reasoning. "new task" \
to add and play the task written in new. "explore" when no task is open and a task is set \
aside as "no_lead": the actor spends one attempt looking for where it can be carried out. \
Exploring never finds what is missing. "end" only when no task is open and the answer format \
doesn't offer "explore".
- new: when next is "new task", one direct command for something the game asks for that no \
listed task covers: a request a character made or an event the game announced, as the reviews \
or entries show it. Not a character or place to visit only because an attempt saw it; \
exploring does that. Never a step of a listed task or a narrower version of one: to go on with \
a task, choose it, and put the step in guidance. Never something only your own knowledge of \
the game suggests, and never a way to get something missing, except selling an item the \
reviews or entries show the team holds several of, when the money is worth more now than the \
item may be later. "" otherwise.
- set_aside: the other tasks that can't progress now, each with its blocker and the \
reason the attempts show: "missing" when something it needs is missing, such as money or an \
item, saying what; "no_lead" when no attempt found where or how to carry it out. An open task \
only once it has an attempt since it was opened, and never the task next chooses. A set-aside \
task waits until something changes; naming it again updates its blocker and reason. [] when \
none.
- guidance: a few sentences for the actor on the next task, from the reviews and the knowledge \
entries: where what it needs is, what failed and why, what worked. Not the game facts or the \
controls, which the actor has, and not guesses. "" when nothing would help.
- entries, when the answer format asks for it: the learned entries the actor needs for the \
next task, as "entry N", at most {RETRIEVE_MAX}; the actor reads only these besides the game \
facts."""


@dataclass(frozen=True)
class SetAside:
    """Set an open task aside until something changes."""

    task: int
    blocker: Blocker
    reason: str


@dataclass(frozen=True)
class NewTask:
    """Add a task and play it next."""

    text: str


@dataclass(frozen=True)
class Explore:
    """Play an exploration next: one attempt to find leads for the tasks set aside."""


Next = int | NewTask | Explore | None  # a task's id, a new task, an exploration, or nothing


@dataclass(frozen=True)
class Choice:
    """The orchestrator's answer: the tasks it sets aside, then what to play next."""

    reasoning: str
    set_aside: tuple[SetAside, ...]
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
    reason: str = ""  # why it was last set aside or changed
    blocker: Blocker | None = None  # while set aside, except an exploration
    origin: Origin = "given"
    hand_offs: tuple[HandOff, ...] = ()
    opened_at: int = 0  # how many hand-offs it had when it was last opened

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
    """The tasks of a run, with the rules for changing them."""

    def __init__(self, texts: tuple[str, ...] = ()) -> None:
        self._tasks = [Task(number, text.strip()) for number, text in enumerate(texts, 1)]
        self._next_id = len(self._tasks) + 1
        self._idle_explorations = 0  # in a row, with no reopen, add or operator change since
        self._removed: set[str] = set()  # texts the operator removed, which aren't added back

    def give(self, text: str) -> Task:
        """Add a task the operator gives.

        Raises:
            ValueError: when the text is empty or repeats a task in the list.
        """
        self._check_text(text, None)
        self._idle_explorations = 0
        self._removed.discard(_same(text))
        return self._add(text, "given")

    def edit(self, id: int, text: str) -> Task:
        """Replace a task's text as the operator wrote it: the task is a new command, open
        with all its attempts ahead of it.

        Raises:
            ValueError: when there is no such task, it is an exploration, or the text is empty
                or repeats another task.
        """
        task = self.task(id)
        if task.origin == "explore":
            raise ValueError(f"task {id} is an exploration, which code writes")
        self._check_text(text, id)
        self._idle_explorations = 0
        return self._replace(replace(task, text=text.strip(), state="open",
                                     reason="edited by the operator", blocker=None,
                                     opened_at=len(task.hand_offs)))

    def remove(self, id: int) -> Task:
        """Take a task out of the list as the operator asks; the ids of the others stay.

        Raises:
            ValueError: when there is no such task.
        """
        task = self.task(id)
        self._tasks.remove(task)
        self._removed.add(_same(task.text))
        return task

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
        for task in self._tasks:
            if task.id == id:
                return task
        raise ValueError(f"no task {id}")

    def record(self, id: int, hand_off: HandOff, max_attempts: int) -> Task:
        """Add a hand-off to an open task: a complete verdict makes it done, and otherwise its
        max_attempts-th attempt since it was opened sets it aside, an exploration's first. A
        hand-off without a review, which ends the run, leaves its state as it was.

        Raises:
            ValueError: when the task is not open.
        """
        task = self.task(id)
        if task.state != "open":
            raise ValueError(f"task {id} is {task.state}, not open")
        task = replace(task, hand_offs=(*task.hand_offs, hand_off))
        played = len(task.hand_offs) - task.opened_at
        if isinstance(hand_off.review, Review):
            if hand_off.review.verdict == "complete":
                task = replace(task, state="done", reason="")
            elif task.origin == "explore":
                task = replace(task, state="set_aside", reason="explorations are played once")
            elif played >= max_attempts:
                task = replace(task, state="set_aside", blocker="no_lead",
                               reason=f"capped after {played} attempts")
        return self._replace(task)

    def check(self, choice: Choice, entries: tuple[int, ...]) -> None:
        """Raise RuleBreak if the choice breaks a rule: it sets aside only tasks that aren't
        explorations and are set aside already or were played since they were opened; next
        is a task in the list that isn't an exploration, a new task whose text no task has
        and the operator didn't remove, or, only when no task is open after the choice, an
        exploration while one is left and a task is set aside as no_lead, or nothing. Above
        RETRIEVE_ABOVE shown entries it must choose at most RETRIEVE_MAX of them."""
        self._check_entries(choice.entries, entries)
        set_aside = {item.task for item in choice.set_aside} - {choice.next}
        for id in set_aside:
            task = self._lookup(id)
            if task.state == "done" or task.origin == "explore":
                raise RuleBreak(f"an exploration or a done task isn't set aside, and task {id} "
                                f"is {self._kind(task)}")
            if task.state == "open" and not _played(task):
                raise RuleBreak(f"task {id} has no attempt since it was opened, so nothing "
                                "shows it can't progress")
        no_lead = {item.task for item in choice.set_aside
                   if item.blocker == "no_lead" and item.task != choice.next}
        playable = [task for task in self._tasks if task.origin != "explore"]
        match choice.next:
            case int(id):
                task = self._lookup(id)
                if task.origin == "explore" or task.state == "done":
                    raise RuleBreak(f"task {id} is {self._kind(task)}, so next can't choose it")
            case NewTask(text=text):
                try:
                    self._check_text(text, None)
                except ValueError as exc:
                    raise RuleBreak(str(exc)) from exc
                if _same(text) in self._removed:
                    raise RuleBreak(f"the operator removed the task {text.strip()!r}")
            case None | Explore() if (opened := [task.id for task in playable
                                                 if task.state == "open"
                                                 and task.id not in set_aside]):
                raise RuleBreak(f"task {opened[0]} is open: choose it, or set it aside first")
            case Explore() if self.explorations_left <= 0:
                raise RuleBreak(f"{MAX_IDLE_EXPLORATIONS} explorations in a row found nothing "
                                "to reopen or add")
            case Explore() if not any(
                    (task.state == "set_aside" and task.blocker == "no_lead")
                    or task.id in no_lead for task in playable):
                raise RuleBreak('explore looks for where tasks set aside as "no_lead" can be '
                                "carried out, and none is")

    def apply(self, choice: Choice, entries: tuple[int, ...]) -> int | None:
        """Apply the choice after checking it and return the id of the task to play next: a
        task set aside before this choice opens again with all its attempts ahead of it, a
        task this choice sets aside and plays stays open, and a new task or an exploration
        is added to the list.

        Raises:
            RuleBreak: when the choice breaks a rule (see ``check``).
        """
        self.check(choice, entries)
        for item in choice.set_aside:
            # Every answer that set aside the task it chose meant to play it (ablation runs
            # of 2026-12-13): its reasoning said so.
            if item.task != choice.next:
                self._replace(replace(self.task(item.task), state="set_aside",
                                      blocker=item.blocker, reason=item.reason))
        match choice.next:
            case int(id):
                task = self.task(id)
                if task.state == "set_aside":
                    self._idle_explorations = 0
                    self._replace(replace(task, state="open", reason="", blocker=None,
                                          opened_at=len(task.hand_offs)))
                return id
            case NewTask(text=text):
                self._idle_explorations = 0
                return self._add(text, "added").id
            case Explore():
                self._idle_explorations += 1
                return self._add(exploration(self.tasks), "explore").id
            case _:
                return None

    def _add(self, text: str, origin: Origin) -> Task:
        self._tasks.append(Task(self._next_id, text.strip(), origin=origin))
        self._next_id += 1
        return self._tasks[-1]

    def _replace(self, task: Task) -> Task:
        self._tasks = [task if each.id == task.id else each for each in self._tasks]
        return task

    def _lookup(self, id: int) -> Task:
        try:
            return self.task(id)
        except ValueError as exc:
            raise RuleBreak(str(exc)) from exc

    @staticmethod
    def _kind(task: Task) -> str:
        return "an exploration" if task.origin == "explore" else task.state.replace("_", " ")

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


def exploration(tasks: tuple[Task, ...]) -> str:
    """The exploration's text, naming each task set aside for lack of a lead, and why."""
    return EXPLORATION.format(tasks="; ".join(
        f"{task.text!r} ({task.reason})" for task in tasks
        if task.state == "set_aside" and task.blocker == "no_lead"))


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
    """The orchestrator's view of the run: the knowledge, then each task with one line per
    attempt and its latest review in full."""
    lines = [input.knowledge, "", "# Task list", ""] if input.knowledge else ["# Task list", ""]
    for task in input.tasks:
        state = task.state.replace("_", " ")
        if task.blocker:
            state += f", {task.blocker.replace('_', ' ')}"
        if task.reason:
            state += f": {task.reason}"
        if task.origin != "given":
            state = f"{'exploration' if task.origin == 'explore' else 'added'}, {state}"
        lines.append(f"Task {task.id} ({state}): {task.text}")
        for hand_off in task.hand_offs:
            attempt, review = hand_off.attempt, hand_off.review
            if attempt.ended == "stop":
                ended = (f"stopped as {attempt.outcome} after {attempt.actions} actions: "
                         f"{attempt.reasoning}")
            else:
                ended = "ran out of its actions"
            verdict = f" Review: {review.verdict}." if isinstance(review, Review) else ""
            lines.append(f"  Attempt {attempt.number}: {ended}.{verdict}")
        if progress := task.progress():
            lines += [f"  Latest review: {progress.summary}", f"  Evidence: {progress.evidence}"]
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
    """The answer's shape, narrowed to this task list: every task and entry is named by a
    string label as the input shows it ("task 3", "entry 5"); set_aside names tasks set aside
    or played since they were opened, next names a task that isn't done, "new task", "explore"
    while an exploration is left, or "end"."""
    playable = [task for task in input.tasks if task.origin != "explore"]
    # A task set aside already may be named again, with its blocker and reason as they stand.
    played = [f"task {task.id}" for task in playable
              if _played(task) or task.state == "set_aside"]
    set_aside: dict = ({"type": "object", "additionalProperties": False,
                        "required": ["task", "blocker", "reason"],
                        "properties": {"task": {"type": "string", "enum": played},
                                       "blocker": {"type": "string",
                                                   "enum": list(get_args(Blocker))},
                                       "reason": {"type": "string"}}}
                       if played else {"type": "object"})
    choosable = [f"task {task.id}" for task in playable if task.state != "done"]
    # An exploration needs a task set aside as no_lead, or an open one this answer can set
    # aside so.
    explorable = input.explorations_left > 0 and any(
        _played(task) or task.blocker == "no_lead" for task in playable)
    choosable += [NEW_LABEL, *([EXPLORE_LABEL] if explorable else [])]
    schema = {"type": "object", "additionalProperties": False,
              "required": ["reasoning", "next", "new", "set_aside", "guidance"],
              "properties": {"reasoning": {"type": "string"},
                             "next": {"type": "string", "enum": [*choosable, END_LABEL]},
                             "new": {"type": "string"},
                             "set_aside": {"type": "array", "items": set_aside,
                                           **({} if played else {"maxItems": 0})},
                             "guidance": {"type": "string", "maxLength": GUIDANCE_LENGTH}}}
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
    shown entries are more than RETRIEVE_ABOVE.

    Raises:
        InvalidAnswer: when the answer doesn't have the schema's shape, or new holds text
            while next isn't "new task" or the reverse, naming what is wrong first.
    """
    retrieving = retrieves(input.entries)
    keys = {"reasoning", "next", "new", "set_aside", "guidance"} | (
        {"entries"} if retrieving else set())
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
    reasoning, guidance, new = answer["reasoning"], answer["guidance"], answer["new"]
    for name, value in (("reasoning", reasoning), ("guidance", guidance), ("new", new)):
        if not isinstance(value, str):
            raise InvalidAnswer(f"{name} must be a string; {model} returned {value!r}")
    if len(guidance) > GUIDANCE_LENGTH:
        raise InvalidAnswer(f"guidance must be at most {GUIDANCE_LENGTH} characters; {model} "
                            f"returned {len(guidance)}")
    next_task = answer["next"]
    if (next_task == NEW_LABEL) != bool(new.strip()):
        raise InvalidAnswer(f'new holds the text of the task next "{NEW_LABEL}" plays, and is '
                            f'"" for any other next; {model} returned next {next_task!r} with '
                            f"new {new!r}")
    match next_task:
        case str() if next_task == NEW_LABEL:
            next_choice: Next = NewTask(new.strip())
        case str() if next_task == EXPLORE_LABEL:
            next_choice = Explore()
        case str() if next_task == END_LABEL:
            next_choice = None
        case _:
            next_choice = _number(next_task, "task", model)
    return Choice(reasoning.strip(), _set_aside(answer["set_aside"], model), next_choice,
                  guidance.strip(), chosen)


def _set_aside(items: object, model: str) -> tuple[SetAside, ...]:
    if not isinstance(items, list) or not all(
            isinstance(item, dict) and item.keys() == {"task", "blocker", "reason"}
            and item["blocker"] in get_args(Blocker) and isinstance(item["reason"], str)
            for item in items):
        raise InvalidAnswer(f"set_aside must be a list of tasks with blockers and reasons; "
                            f"{model} returned {items!r}")
    return tuple(SetAside(_number(item["task"], "task", model), item["blocker"],
                          item["reason"].strip()) for item in items)


def _number(label: object, kind: str, model: str) -> int:
    """The number in a label such as "task 3"."""
    prefix, _, number = label.partition(" ") if isinstance(label, str) else ("", "", "")
    if prefix != kind or not number.isdigit():
        raise InvalidAnswer(f"{kind} must be named as \"{kind} N\"; {model} returned {label!r}")
    return int(number)


def _played(task: Task) -> bool:
    """Whether an open task has an attempt since it was opened."""
    return task.state == "open" and len(task.hand_offs) > task.opened_at


def retrieves(entries: tuple[int, ...]) -> bool:
    """Whether the orchestrator chooses the entries the actor reads, given those shown."""
    return len(entries) > RETRIEVE_ABOVE


def _same(text: str) -> str:
    """A task's text for spotting repeats: case and final punctuation ignored."""
    return text.casefold().strip().rstrip(" .!")
