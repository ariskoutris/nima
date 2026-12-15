"""Actor that interacts with the game to complete the given task."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from nima.actions import Stop
from nima.memory import ModelError, ShortTermMemory, Turn

if TYPE_CHECKING:
    from nima.actions import GameAction
    from nima.memory import Progress, RecentTurn, ReviewInput
    from nima.model import Model
    from nima.session import Observation, Transition


class Session(Protocol):
    """The game as the actor sees it: GameplaySession, or RealtimeSession around one."""

    def observe(self) -> Observation: ...

    def apply(self, action: GameAction) -> Transition: ...


class Actor:
    """Choose and apply game actions with a model, short-term memory and the game
    instructions."""

    def __init__(self, model: Model, game_instructions: str = "") -> None:
        self._model = model
        self._game_instructions = game_instructions
        self._memory = ShortTermMemory()

    @property
    def recent_turns(self) -> tuple[RecentTurn, ...]:
        return self._memory.recent_turns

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

    def set_guidance(self, guidance: str) -> None:
        """Give the current task the orchestrator's guidance, replacing any before."""
        self._memory.set_guidance(guidance)

    def reset(self) -> None:
        """Forget recent turns, the task's turns and reviews; the task text is kept."""
        self._memory.reset()

    def review_input(self, final: Observation, knowledge: str) -> ReviewInput:
        """The current task's turns since its last review, for a review of them that reads
        the actor's game instructions and ``knowledge``, the knowledge base.

        Raises:
            ValueError: when there are no such turns.
        """
        return self._memory.review_input(final, self._game_instructions, knowledge)

    def accept_review(self, input: ReviewInput, progress: Progress) -> None:
        """Keep ``progress`` in place of the turns ``input`` covered.

        Raises:
            ValueError: when ``input`` is not of the current task's first pending turns.
        """
        self._memory.accept_review(input, progress)

    def act(self, session: Session) -> tuple[Turn | ModelError, Transition | None]:
        """Take one turn: observe, ask the model and apply its action."""
        if not self._memory.task:
            raise ValueError("give the actor a task before it acts")
        observation = session.observe()
        context = self._memory.context(self._game_instructions, observation.game_state)
        try:
            reply = self._model.call(context, observation.frame)
        except Exception as exc:
            return ModelError(observation, context, f"{type(exc).__name__}: {exc}"), None
        match reply.action:
            case Stop():
                transition = None
            case action:
                transition = session.apply(action)
        sent = transition is None or transition.sent
        turn = Turn(observation, context, reply.action, reply.reasoning, sent, reply.note)
        self._memory.record_turn(turn, transition)
        return turn, transition

    def manual(self, session: Session, action: GameAction) -> Transition:
        """Apply an operator's action."""
        transition = session.apply(action)
        self._memory.record_manual(action, transition)
        return transition
