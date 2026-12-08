"""Agent that interacts with the game to complete the given task."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from nima.actions import Action, GameAction, Stop

if TYPE_CHECKING:
    from nima.model import Model
    from nima.review import Review, Verdict
    from nima.session import GameState, Observation, Transition

MEMORY_TURNS = 5  # not yet tuned


class Session(Protocol):
    """The game as the agent sees it: GameplaySession, or RealtimeSession around one."""

    def observe(self) -> Observation: ...

    def apply(self, action: GameAction) -> Transition: ...


@dataclass(frozen=True)
class MemoryEntry:
    """An earlier turn and the task it served. Reasoning is None when the operator acted."""

    observation: Observation
    action: GameAction
    reasoning: str | None
    task: str


@dataclass(frozen=True)
class Progress:
    """Where a task stands, as its latest review judged it: the summary, and the evidence for
    each part of the task."""

    task: str
    verdict: Verdict
    summary: str
    evidence: str


@dataclass(frozen=True)
class Context:
    """Everything the model gets besides the current frame."""

    task: str
    knowledge: str
    memory: tuple[MemoryEntry, ...]
    game_state: GameState  # with the current frame
    notes: tuple[str, ...] = ()
    progress: Progress | None = None  # of the current task
    previous_task: Progress | None = None


@dataclass(frozen=True)
class Turn:
    observation: Observation
    context: Context
    action: Action
    reasoning: str
    note: str | None  # the note this turn added: None for none, or a repeat of an earlier note


@dataclass(frozen=True)
class ModelError:
    """A turn where the model call failed."""

    observation: Observation
    context: Context
    message: str


class Agent:
    """Agent that interacts with the game to complete the given task.
    Chooses actions with a model and keeps short-term memory, plus the task's turns for its
    review. Recent turns outlast a task change, each labelled with the task it served. Notes and
    the turns kept for the review last until the task's next review, whose progress takes their
    place; progress belongs to one task."""

    def __init__(self, model: Model, knowledge: str = "") -> None:
        self._model = model
        self._knowledge = knowledge.strip()
        self._task = ""
        self._memory: deque[MemoryEntry] = deque(maxlen=MEMORY_TURNS)
        self._notes: list[str] = []
        self._turns: list[Turn] = []
        self._progress: Progress | None = None
        self._progress_is_last = False  # no turn of the task came after its progress
        self._previous: Progress | None = None

    @property
    def memory(self) -> tuple[MemoryEntry, ...]:
        return tuple(self._memory)

    @property
    def notes(self) -> tuple[str, ...]:
        """The task's notes since its last review, oldest first; a note is never changed."""
        return tuple(self._notes)

    @property
    def progress(self) -> Progress | None:
        """The current task's progress, from its latest review."""
        return self._progress

    @property
    def previous_task(self) -> Progress | None:
        """The task before the current one, if a review came after its last turn."""
        return self._previous

    @property
    def turns(self) -> tuple[Turn, ...]:
        """The task's turns since its last review, oldest first, for the next review."""
        return tuple(self._turns)

    def set_task(self, task: str) -> None:
        """Start ``task`` unless it is already the current task."""
        if task.strip() != self._task:
            self.start_task(task)

    def start_task(self, task: str) -> None:
        """Start ``task`` afresh, forgetting the notes, progress and turns of the task before it.

        Memory is kept. The previous task is the one before, if a review came after its last
        turn.
        """
        self._previous = self._progress if self._progress_is_last else None
        self._task = task.strip()
        self._notes.clear()
        self._turns.clear()
        self._progress = None
        self._progress_is_last = False

    def record_review(self, task: str, review: Review) -> None:
        """Keep a review of the current task as its progress, which takes the place of the notes
        and turns it covered.

        Raises:
            ValueError: when ``task`` is not the current task.
        """
        if task.strip() != self._task:
            raise ValueError(f"a review of {task!r} is not of the current task {self._task!r}")
        self._progress = Progress(self._task, review.verdict, review.summary, review.evidence)
        self._progress_is_last = True
        self._notes.clear()
        self._turns.clear()

    def clear_memory(self) -> None:
        """Forget everything from before: memory, notes, progress, turns and reviews."""
        self._memory.clear()
        self._notes.clear()
        self._turns.clear()
        self._progress = self._previous = None
        self._progress_is_last = False

    def act(self, session: Session) -> tuple[Turn | ModelError, Transition | None]:
        """Take one turn: observe, ask the model and apply its action and note."""
        if not self._task:
            raise ValueError("give the agent a task before it acts")
        observation = session.observe()
        context = Context(self._task, self._knowledge, self.memory, observation.game_state,
                          self.notes, self._progress, self._previous)
        try:
            reply = self._model.call(context, observation.frame)
        except Exception as exc:
            return ModelError(observation, context, f"{type(exc).__name__}: {exc}"), None
        # The model repeats a note when it forgets it already wrote it, sometimes changing only
        # the case or the final period (seen in the guided notes runs).
        note = reply.note
        if note and _same(note) in map(_same, self._notes):
            note = None
        turn = Turn(observation, context, reply.action, reply.reasoning, note)
        match reply.action:
            case Stop():
                transition = None
            case action:
                transition = self._apply(session, action, reply.reasoning)
        if note:
            self._notes.append(note)
        self._turns.append(turn)
        self._progress_is_last = False
        return turn, transition

    def manual(self, session: Session, action: GameAction) -> Transition:
        """Apply an operator's action."""
        self._progress_is_last = False
        return self._apply(session, action, None)

    def _apply(self, session: Session, action: GameAction,
               reasoning: str | None) -> Transition:
        transition = session.apply(action)
        self._memory.append(MemoryEntry(transition.before, action, reasoning, self._task))
        return transition


def _same(note: str) -> str:
    """A note's text for spotting repeats: case and final punctuation ignored."""
    return note.casefold().rstrip(" .!")
