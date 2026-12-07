"""Agent that interacts with the game to complete the given task."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from nima.actions import Action, GameAction, Stop

if TYPE_CHECKING:
    from nima.model import Model
    from nima.review import Verdict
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
class PreviousTask:
    """The task before the current one, as its last review judged it."""

    task: str
    verdict: Verdict
    summary: str


@dataclass(frozen=True)
class Context:
    """Everything the model gets besides the current frame."""

    task: str
    knowledge: str
    memory: tuple[MemoryEntry, ...]
    game_state: GameState  # with the current frame
    notes: tuple[str, ...] = ()
    previous_task: PreviousTask | None = None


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
    review. Recent turns outlast a task change, each labelled with the task it served; notes
    and the turns kept for the review belong to one task."""

    def __init__(self, model: Model, knowledge: str = "") -> None:
        self._model = model
        self._knowledge = knowledge.strip()
        self._task = ""
        self._memory: deque[MemoryEntry] = deque(maxlen=MEMORY_TURNS)
        self._notes: list[str] = []
        self._turns: list[Turn] = []
        self._reviewed: PreviousTask | None = None  # the latest review, until its task acts again
        self._previous: PreviousTask | None = None

    @property
    def memory(self) -> tuple[MemoryEntry, ...]:
        return tuple(self._memory)

    @property
    def notes(self) -> tuple[str, ...]:
        """The task's notes, oldest first; a note is never changed or removed."""
        return tuple(self._notes)

    @property
    def turns(self) -> tuple[Turn, ...]:
        """The task's turns since the last clear_turns, oldest first, for its review."""
        return tuple(self._turns)

    def clear_turns(self) -> None:
        """Forget the turns kept for the review, once they are reviewed."""
        self._turns.clear()

    def set_task(self, task: str) -> None:
        """Start ``task`` unless it is already the current task."""
        if task.strip() != self._task:
            self.start_task(task)

    def start_task(self, task: str) -> None:
        """Start ``task`` afresh, forgetting the notes and turns of the task before it.

        Memory is kept. The previous task is the one before, if a review came after its last
        turn.
        """
        reviewed = self._reviewed
        self._previous = reviewed if reviewed and reviewed.task == self._task else None
        self._task = task.strip()
        self._notes.clear()
        self._turns.clear()

    def record_review(self, task: str, verdict: Verdict, summary: str) -> None:
        """Keep a review of ``task`` to show as the previous task once another task starts."""
        self._reviewed = PreviousTask(task.strip(), verdict, summary)

    def clear_memory(self) -> None:
        """Forget everything from before: memory, notes, turns and reviews."""
        self._memory.clear()
        self._notes.clear()
        self._turns.clear()
        self._reviewed = self._previous = None

    def act(self, session: Session) -> tuple[Turn | ModelError, Transition | None]:
        """Take one turn: observe, ask the model and apply its action and note."""
        if not self._task:
            raise ValueError("give the agent a task before it acts")
        observation = session.observe()
        context = Context(self._task, self._knowledge, self.memory, observation.game_state,
                          self.notes, self._previous)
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
        self._outdate_review()
        return turn, transition

    def manual(self, session: Session, action: GameAction) -> Transition:
        """Apply an operator's action."""
        self._outdate_review()
        return self._apply(session, action, None)

    def _apply(self, session: Session, action: GameAction,
               reasoning: str | None) -> Transition:
        transition = session.apply(action)
        self._memory.append(MemoryEntry(transition.before, action, reasoning, self._task))
        return transition

    def _outdate_review(self) -> None:
        """Forget the current task's review once the task acts again: it no longer covers it."""
        if self._reviewed and self._reviewed.task == self._task:
            self._reviewed = None


def _same(note: str) -> str:
    """A note's text for spotting repeats: case and final punctuation ignored."""
    return note.casefold().rstrip(" .!")
