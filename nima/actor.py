"""Actor that interacts with the game to complete the given task."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from nima.actions import Stop
from nima.knowledge import Knowledge
from nima.memory import ModelError, ShortTermMemory, Turn

if TYPE_CHECKING:
    from nima.actions import GameAction
    from nima.knowledge import Confirmation, Entry, Retraction
    from nima.memory import Progress, RecentTurn, ReviewInput
    from nima.model import Model
    from nima.review import Contradiction, Finding
    from nima.session import Observation, Transition


class Session(Protocol):
    """The game as the actor sees it: GameplaySession, or RealtimeSession around one."""

    def observe(self) -> Observation: ...

    def apply(self, action: GameAction) -> Transition: ...


class Actor:
    """Choose and apply game actions with a model, short-term memory and knowledge."""

    def __init__(self, model: Model, knowledge: Knowledge | None = None) -> None:
        self._model = model
        self._knowledge = knowledge if knowledge is not None else Knowledge()
        self._retrieved: tuple[int, ...] | None = None  # the entries it reads; None for all
        self._memory = ShortTermMemory()

    @property
    def memory(self) -> tuple[RecentTurn, ...]:
        return self._memory.recent

    @property
    def notes(self) -> tuple[str, ...]:
        return self._memory.notes

    @property
    def progress(self) -> Progress | None:
        return self._memory.progress

    @property
    def previous_task(self) -> Progress | None:
        return self._memory.previous_task

    @property
    def turns(self) -> tuple[Turn, ...]:
        return self._memory.turns

    @property
    def turn_number(self) -> int:
        return self._memory.turn_number

    def set_task(self, task: str) -> None:
        """Start ``task`` unless it is already the current task."""
        self._memory.set_task(task)

    def start_task(self, task: str, progress: Progress | None = None) -> None:
        """Start ``task`` afresh, keeping recent turns and any review recorded last, with the
        progress of a task played before."""
        self._memory.start_task(task, progress)

    def retrieve(self, entries: tuple[int, ...] | None) -> None:
        """Read only these learned entries from now on, besides the game facts; None for all.
        Reviews still read every entry, so they don't record again what the actor wasn't
        shown."""
        self._retrieved = entries

    def set_guidance(self, guidance: str) -> None:
        """Give the current task the orchestrator's guidance, replacing any before."""
        self._memory.set_guidance(guidance)

    def reset(self) -> None:
        """Forget recent turns, the task's turns and reviews; the task text is kept."""
        self._memory.reset()

    def review_input(self, final: Observation) -> ReviewInput:
        """The current task's turns since its last review, for a review of them.

        Raises:
            ValueError: when there are no such turns.
        """
        knowledge = self._knowledge
        return self._memory.review_input(final, knowledge.text(), knowledge.shown())

    def accept_review(self, input: ReviewInput, progress: Progress) -> None:
        """Keep ``progress`` in place of the turns ``input`` covered.

        Raises:
            ValueError: when ``input`` is not of the current task's first pending turns.
        """
        self._memory.accept_review(input, progress)

    def learn(self, findings: tuple[Finding, ...], *, run: str, task: str,
              attempt: int | None) -> tuple[Entry | Confirmation, ...]:
        """Keep a review's findings as knowledge entries, or as confirmations of the entries
        they repeat, which later turns and reviews see, and return what was added."""
        return self._knowledge.learn(findings, run=run, task=task, attempt=attempt)

    def retract(self, contradicted: tuple[Contradiction, ...], *, run: str, task: str,
                attempt: int | None) -> tuple[Retraction, ...]:
        """Retract the entries a review found wrong, so later turns and reviews no longer see
        them, and return the new retractions."""
        return self._knowledge.retract(contradicted, run=run, task=task, attempt=attempt)

    def act(self, session: Session) -> tuple[Turn | ModelError, Transition | None]:
        """Take one turn: observe, ask the model and apply its action and note."""
        if not self._memory.task:
            raise ValueError("give the actor a task before it acts")
        observation = session.observe()
        context = self._memory.context(self._knowledge.text(self._retrieved),
                                       observation.game_state)
        try:
            reply = self._model.call(context, observation.frame)
        except Exception as exc:
            return ModelError(observation, context, f"{type(exc).__name__}: {exc}"), None
        note = self._memory.accept_note(reply.note)
        match reply.action:
            case Stop():
                transition = None
            case action:
                transition = session.apply(action)
        sent = transition is None or transition.sent
        turn = Turn(observation, context, reply.action, reply.reasoning, note, sent)
        self._memory.record_turn(turn, transition)
        return turn, transition

    def manual(self, session: Session, action: GameAction) -> Transition:
        """Apply an operator's action."""
        transition = session.apply(action)
        self._memory.record_manual(action, transition)
        return transition
