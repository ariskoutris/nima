"""Actor that interacts with the game to complete the given task."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from nima import chat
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
        self._short_term = ShortTermMemory()

    @property
    def recent_turns(self) -> tuple[RecentTurn, ...]:
        return self._short_term.recent_turns

    @property
    def progress(self) -> Progress | None:
        return self._short_term.progress

    @property
    def previous_task(self) -> Progress | None:
        return self._short_term.previous_task

    @property
    def guidance(self) -> str:
        return self._short_term.guidance

    @property
    def turns(self) -> tuple[Turn, ...]:
        return self._short_term.turns

    @property
    def turn_number(self) -> int:
        return self._short_term.turn_number

    def set_task(self, task: str) -> None:
        """Start ``task`` unless it is already the current task."""
        self._short_term.set_task(task)

    def start_task(self, task: str, progress: Progress | None = None) -> None:
        """Start ``task`` afresh, keeping recent turns and any review recorded last, with the
        progress of a task played before."""
        self._short_term.start_task(task, progress)

    def set_guidance(self, guidance: str) -> None:
        """Give the current task the orchestrator's guidance, replacing any before."""
        self._short_term.set_guidance(guidance)

    def reset(self) -> None:
        """Forget recent turns, the task's turns and reviews; the task text is kept."""
        self._short_term.reset()

    def review_input(self, final: Observation, memory: str) -> ReviewInput:
        """The current task's turns since its last review, for a review of them that reads
        the actor's game instructions and ``memory``.

        Raises:
            ValueError: when there are no such turns.
        """
        return self._short_term.review_input(final, self._game_instructions, memory)

    def accept_review(self, input: ReviewInput, progress: Progress) -> None:
        """Keep ``progress`` in place of the turns ``input`` covered.

        Raises:
            ValueError: when ``input`` is not of the current task's first pending turns.
        """
        self._short_term.accept_review(input, progress)

    def act(self, session: Session) -> tuple[Turn | ModelError, Transition | None]:
        """Take one turn: observe, ask the model and apply its action. After an invalid answer
        or an endpoint error, observe again and ask once more, saying why an answer was
        rejected."""
        if not self._short_term.task:
            raise ValueError("give the actor a task before it acts")
        observation = session.observe()
        context = self._short_term.context(self._game_instructions, observation.game_state)
        try:
            reply = self._model.call(context, observation.frame)
        except Exception as exc:
            if not chat.worth_retrying(exc):
                return ModelError(observation, context, f"{type(exc).__name__}: {exc}"), None
            # The game ran on while the model answered, so the second ask sees the screen now.
            observation = session.observe()
            context = self._short_term.context(self._game_instructions, observation.game_state)
            if isinstance(exc, chat.InvalidAnswer):
                context = replace(context, rejected=str(exc)[:chat.REJECTION_SHOWN])
            try:
                reply = self._model.call(context, observation.frame)
            except Exception as again:
                return ModelError(observation, context, f"{type(exc).__name__}: {exc}; asked "
                                  f"again: {type(again).__name__}: {again}"), None
        match reply.action:
            case Stop():
                transition = None
            case action:
                transition = session.apply(action)
        sent = transition is None or transition.sent
        turn = Turn(observation, context, reply.action, reply.reasoning, sent, reply.note)
        self._short_term.record_turn(turn, transition)
        return turn, transition

    def manual(self, session: Session, action: GameAction) -> Transition:
        """Apply an operator's action."""
        transition = session.apply(action)
        self._short_term.record_manual(action, transition)
        return transition
