"""Short-term memory of the actor's current task and recent turns."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from nima.actions import Action, GameAction
    from nima.session import GameState, Observation, Transition

MEMORY_TURNS = 5  # not yet tuned
Verdict = Literal["complete", "incomplete"]


@dataclass(frozen=True)
class RecentTurn:
    """An earlier turn and the task it served. Reasoning is None when the operator acted."""

    observation: Observation
    action: GameAction
    reasoning: str | None
    task: str
    sent: bool = True  # False when the session did not send the press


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
    memory: tuple[RecentTurn, ...]
    game_state: GameState  # with the current frame
    notes: tuple[str, ...] = ()
    progress: Progress | None = None  # of the current task
    previous_task: Progress | None = None
    guidance: str = ""  # what the orchestrator drew for the task from its attempts and knowledge


@dataclass(frozen=True)
class Turn:
    observation: Observation
    context: Context
    action: Action
    reasoning: str
    note: str | None  # the note this turn added: None for none, or a repeat of an earlier note
    sent: bool = True  # False when the session did not send the press


@dataclass(frozen=True)
class ModelError:
    """A turn where the model call failed."""

    observation: Observation
    context: Context
    message: str


@dataclass(frozen=True)
class ReviewInput:
    """What a review of the current task reads: the turns since its progress."""

    task_id: int
    task: str
    turns: tuple[Turn, ...]
    progress: Progress | None
    previous_task: Progress | None
    final: Observation
    knowledge: str  # what the turns were played with
    entries: tuple[int, ...]  # the numbers of the learned entries the knowledge shows
    guidance: str  # what the turns were played with; "" for none


class ShortTermMemory:
    """Short-term memory: recent turns, and the current task's turns, notes, progress and
    guidance. Guidance is replaced by each new guidance and cleared when a task starts.

    Recent turns outlast a task change, each labelled with the task it served. The turns
    since the task's last review, with their notes, stay pending until a review of exactly
    those turns is accepted; its progress then takes their place. Progress belongs to one
    task; the next task sees it as the previous task if no turn came after the review.
    """

    def __init__(self) -> None:
        self._task_id = 0
        self._task = ""
        self._recent: deque[RecentTurn] = deque(maxlen=MEMORY_TURNS)
        self._pending: list[Turn] = []
        self._progress: Progress | None = None
        self._previous_task: Progress | None = None
        self._last_was_review = False
        self._turn_number = 0
        self._guidance = ""

    @property
    def task(self) -> str:
        return self._task

    @property
    def recent(self) -> tuple[RecentTurn, ...]:
        return tuple(self._recent)

    @property
    def notes(self) -> tuple[str, ...]:
        """The notes of the pending turns, oldest first."""
        return tuple(turn.note for turn in self._pending if turn.note is not None)

    @property
    def progress(self) -> Progress | None:
        return self._progress

    @property
    def previous_task(self) -> Progress | None:
        return self._previous_task

    @property
    def turns(self) -> tuple[Turn, ...]:
        """The turns since the last accepted review, oldest first."""
        return tuple(self._pending)

    @property
    def turn_number(self) -> int:
        """The turns recorded since the task last started or memory was reset."""
        return self._turn_number

    def start_task(self, task: str, progress: Progress | None = None) -> None:
        """Start ``task`` afresh, keeping recent turns and any review recorded last.
        ``progress`` is where a task played before stands, as its latest review judged it.

        Raises:
            ValueError: when the progress names a different task.
        """
        task = task.strip()
        if progress is not None and progress.task != task:
            raise ValueError(f"progress of {progress.task!r} is not of the task {task!r}")
        self._previous_task = self._progress if self._last_was_review else None
        self._task = task
        self._clear_task()
        self._progress = progress

    def set_task(self, task: str) -> None:
        """Start the task if its stripped text differs from the current task."""
        if task.strip() != self._task:
            self.start_task(task)

    def reset(self) -> None:
        """Forget recent turns, the task's turns and reviews; the task text is kept."""
        self._recent.clear()
        self._previous_task = None
        self._clear_task()

    def set_guidance(self, guidance: str) -> None:
        """Give the current task the orchestrator's guidance, replacing any before."""
        self._guidance = guidance.strip()

    def _clear_task(self) -> None:
        self._guidance = ""
        self._task_id += 1
        self._pending.clear()
        self._progress = None
        self._last_was_review = False
        self._turn_number = 0

    def context(self, knowledge: str, game_state: GameState) -> Context:
        return Context(self._task, knowledge, self.recent, game_state, self.notes,
                       self._progress, self._previous_task, self._guidance)

    def accept_note(self, note: str | None) -> str | None:
        """Return a nonempty note if its text is new among the pending turns."""
        # The model sometimes repeats notes with only the case or punctuation changed.
        if not note or _same(note) in map(_same, self.notes):
            return None
        return note

    def record_turn(self, turn: Turn, transition: Transition | None) -> None:
        self._pending.append(turn)
        if transition is not None:
            action = cast("GameAction", turn.action)  # Only a game action has a transition.
            self._recent.append(RecentTurn(transition.before, action, turn.reasoning,
                                             self._task, transition.sent))
        self._last_was_review = False
        self._turn_number += 1

    def record_manual(self, action: GameAction, transition: Transition) -> None:
        self._recent.append(RecentTurn(transition.before, action, None, self._task))
        self._last_was_review = False

    def review_input(self, final: Observation, knowledge: str,
                     entries: tuple[int, ...]) -> ReviewInput:
        """Capture the pending turns and their context for a review.

        Raises:
            ValueError: when there are no pending turns.
        """
        if not self._pending:
            raise ValueError("no turns to review")
        return ReviewInput(self._task_id, self._task, self.turns, self._progress,
                           self._previous_task, final, knowledge, entries,
                           self._guidance)

    def accept_review(self, input: ReviewInput, progress: Progress) -> None:
        """Keep progress for the task and drop the turns it covers.

        Raises:
            ValueError: when the input belongs to another task start, its turns do not
                match the pending prefix, or the progress names a different task.
        """
        if progress.task != self._task:
            raise ValueError(f"a review of {progress.task!r} is not of the current task "
                             f"{self._task!r}")
        count = len(input.turns)
        if input.task_id != self._task_id or input.turns != tuple(self._pending[:count]):
            raise ValueError("review input does not match the current pending turns")
        del self._pending[:count]
        self._progress = progress
        self._last_was_review = not self._pending  # turns recorded meanwhile came after it


def _same(note: str) -> str:
    """A note's text for spotting repeats: case and final punctuation ignored."""
    return note.casefold().rstrip(" .!")
