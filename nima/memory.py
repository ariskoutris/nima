"""Short-term memory of the actor's current task and recent turns, and the memory of what the
agent learned in play."""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, cast

from nima import chat
from nima.reconcile import UNRECONCILED_HEADING, ReconcileInput, Reconciler

if TYPE_CHECKING:
    from nima.actions import Action, GameAction
    from nima.session import GameState, Observation, Transition

RECENT_TURNS = 5  # not yet tuned
MEMORY_FILE = "memory.md"  # in its run directory
MEMORY_HEADING = """\
# Memory
Learned in play, with attempts cited. It can be wrong. Trust the screen when it disagrees."""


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
    """Where a task stands, as its latest review wrote it: what is done and what shows it, what
    remains, and the run's current situation."""

    task: str
    text: str


@dataclass(frozen=True)
class Context:
    """Everything the model gets besides the current frame."""

    task: str
    game_instructions: str
    recent_turns: tuple[RecentTurn, ...]
    game_state: GameState  # with the current frame
    progress: Progress | None = None  # of the current task
    previous_task: Progress | None = None
    guidance: str = ""  # what the orchestrator drew for the task from its attempts and memory
    notes: tuple[str, ...] = ()  # the actor's notes from the turns its progress doesn't cover
    rejected: str = ""  # why the model's last answer this turn was rejected; "" for none


@dataclass(frozen=True)
class Turn:
    observation: Observation
    context: Context
    action: Action
    reasoning: str
    sent: bool = True  # False when the session did not send the press
    note: str = ""  # what the actor kept for later turns; "" for nothing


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
    game_instructions: str
    memory: str  # under its heading; "" when empty
    guidance: str  # what the turns were played with; "" for none


class ShortTermMemory:
    """Short-term memory: recent turns, and the current task's turns, notes, progress and
    guidance. Guidance is replaced by each new guidance and cleared when a task starts.

    Recent turns outlast a task change, each labelled with the task it served. The turns
    since the task's last review stay pending, with their notes, until a review of exactly
    those turns is accepted; its progress then takes their place. Progress belongs to one
    task; the next task sees it as the previous task if no turn came after the review.
    """

    def __init__(self) -> None:
        self._task_id = 0
        self._task = ""
        self._recent_turns: deque[RecentTurn] = deque(maxlen=RECENT_TURNS)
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
    def recent_turns(self) -> tuple[RecentTurn, ...]:
        return tuple(self._recent_turns)

    @property
    def progress(self) -> Progress | None:
        return self._progress

    @property
    def previous_task(self) -> Progress | None:
        return self._previous_task

    @property
    def guidance(self) -> str:
        return self._guidance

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
        self._recent_turns.clear()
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

    def context(self, game_instructions: str, game_state: GameState) -> Context:
        notes = tuple(turn.note for turn in self._pending if turn.note)
        return Context(self._task, game_instructions, self.recent_turns, game_state, self._progress,
                       self._previous_task, self._guidance, notes)

    def record_turn(self, turn: Turn, transition: Transition | None) -> None:
        self._pending.append(turn)
        if transition is not None:
            action = cast("GameAction", turn.action)  # Only a game action has a transition.
            self._recent_turns.append(RecentTurn(transition.before, action, turn.reasoning,
                                             self._task, transition.sent))
        self._last_was_review = False
        self._turn_number += 1

    def record_manual(self, action: GameAction, transition: Transition) -> None:
        self._recent_turns.append(RecentTurn(transition.before, action, None, self._task))
        self._last_was_review = False

    def review_input(self, final: Observation, game_instructions: str,
                     memory: str) -> ReviewInput:
        """Capture the pending turns and their context for a review.

        Raises:
            ValueError: when there are no pending turns.
        """
        if not self._pending:
            raise ValueError("no turns to review")
        return ReviewInput(self._task_id, self._task, self.turns, self._progress,
                           self._previous_task, final, game_instructions, memory,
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


@dataclass(frozen=True)
class Reconciled:
    """One review's learned lines and attempt, with the error when reconcile failed and the
    lines were appended unreconciled, and the first failure when reconcile was asked again."""

    learned: tuple[str, ...]
    attempt: int | None
    error: str | None
    retried: str | None = None


class Memory:
    """What the agent learned in play, kept in one Markdown file that only this object writes.
    Reconcile rewrites it with ``game_instructions`` in view."""

    def __init__(self, path: Path, reconciler: Reconciler, game_instructions: str = "",
                 text: str = "") -> None:
        self._path = path
        self._reconciler = reconciler
        self._game_instructions = game_instructions
        self._last_responses: tuple[dict | None, ...] = ()
        self._write(text)

    @property
    def text(self) -> str:
        return self._text

    @property
    def last_responses(self) -> tuple[dict | None, ...]:
        """The raw response to each reconcile request of the latest ``learn``, for the run
        log; None for a request that got none."""
        return self._last_responses

    def read(self) -> str:
        """Return the text under its heading for the review and orchestrator, or "" when
        empty."""
        return f"{MEMORY_HEADING}\n\n{self.text}" if self.text.strip() else ""

    def learn(self, learned: tuple[str, ...], attempt: int | None) -> Reconciled | None:
        """Reconcile nonblank lines, keeping them with their source if the request fails.
        After an invalid answer or an endpoint error, ask once more, saying why an answer was
        rejected."""
        lines = tuple(line.strip() for line in learned if line.strip())
        if not lines:
            return None
        input = ReconcileInput(self._game_instructions, self.text, lines, attempt)
        self._last_responses = ()
        retried = None
        try:
            text = self._ask(input)
        except Exception as exc:
            if not chat.worth_retrying(exc):
                return self._keep_unreconciled(lines, attempt, _failure(exc), None)
            retried = _failure(exc)
            if isinstance(exc, chat.InvalidAnswer):
                input = replace(input, rejected=str(exc)[:chat.REJECTION_SHOWN])
            try:
                text = self._ask(input)
            except Exception as again:
                return self._keep_unreconciled(lines, attempt, _failure(again), retried)
        self._write(text)
        return Reconciled(lines, attempt, None, retried)

    def _ask(self, input: ReconcileInput) -> str:
        try:
            return self._reconciler.reconcile(input)
        finally:
            self._last_responses += (self._reconciler.last_response,)

    def _keep_unreconciled(self, lines: tuple[str, ...], attempt: int | None, error: str,
                           retried: str | None) -> Reconciled:
        self._write(self._append(lines, attempt))
        return Reconciled(lines, attempt, error, retried)

    def _append(self, lines: tuple[str, ...], attempt: int | None) -> str:
        source = "" if attempt is None else f"(attempt {attempt}) "
        bullets = "\n".join(f"- {source}{line}" for line in lines)
        sections = self.text.rstrip().splitlines()
        if UNRECONCILED_HEADING not in sections:
            prefix = f"{self.text.rstrip()}\n\n" if self.text.strip() else ""
            return f"{prefix}{UNRECONCILED_HEADING}\n{bullets}"
        end = sections.index(UNRECONCILED_HEADING) + 1
        while end < len(sections) and not sections[end].startswith(("## ", "# ")):
            end += 1
        while not sections[end - 1].strip():
            end -= 1
        sections.insert(end, bullets)
        return "\n".join(sections)

    def _write(self, text: str) -> None:
        with NamedTemporaryFile("w", dir=self._path.parent, encoding="utf-8",
                                delete_on_close=False) as temporary:
            temporary.write(text)
            temporary.close()
            os.replace(temporary.name, self._path)
        self._text = text


def _failure(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"
