"""Record a run's configuration, turns and model calls."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

from nima.actions import GameAction, Stop, to_json
from nima.chat import internal_reasoning, token_usage
from nima.orchestrator import Choice, NewTask, OrchestratorError, OrchestratorInput, render
from nima.review import Review, ReviewError

if TYPE_CHECKING:
    from emulator import Frame
    from nima.actions import Outcome
    from nima.attempt import Ending, TaskStatus
    from nima.memory import Context, ModelError, Reconciled, Turn
    from nima.model import Model, Reply
    from nima.ram_state import RamState
    from nima.session import Observation, Transition

FORMAT_VERSION = 54  # of run and benchmark output; bump when a field changes
RECENT_ROWS = 50  # turn messages retained in the live feed


class LoggedModel:
    """Delegate to a model while timing each call and keeping its raw response for the log."""

    def __init__(self, model: Model, calls: list[dict]) -> None:
        self._model = model
        self._calls = calls
        self.name = model.name

    @property
    def last_response(self) -> dict | None:
        return self._model.last_response

    def call(self, context: Context, frame: Frame) -> Reply:
        started = time.perf_counter()
        try:
            return self._model.call(context, frame)
        finally:
            self._calls.append({"ms": round((time.perf_counter() - started) * 1000),
                                "response": self._model.last_response})


class RunLog:
    """Write config.json once, with a copy of the game instructions it names, then append
    rows to turns.jsonl, model_calls.jsonl, orchestrator_calls.jsonl and ram.jsonl.

    turns.jsonl holds what happened in the game, with each review and the memory each reconcile
    wrote; model_calls.jsonl holds what the model saw and answered, linked to its turn row by
    ``turn``; ram.jsonl holds the full RAM state between turns, for grading after the run.
    """

    def __init__(self, output: Path, model: Model, run: Mapping[str, object],
                 game_instructions: str = "") -> None:
        output.mkdir(parents=True, exist_ok=True)
        self._output = output
        self._calls: list[dict] = []
        self.model = LoggedModel(model, self._calls)
        self._turns = 0
        self._orchestrations = 0
        self._attempt: int | None = None  # the attempt rows belong to; None outside attempts
        self._attempts: set[int] = set()  # numbers already used in this run directory
        self._recent: deque[dict] = deque(maxlen=RECENT_ROWS)
        self._recent_id = 0
        (output / "config.json").write_text(json.dumps({
            "format_version": FORMAT_VERSION, "model": model.name,
            "game_instructions": _snapshot(output / "game-instructions.md", game_instructions),
            "run": dict(run),
        }, indent=2) + "\n")

    @property
    def directory(self) -> Path:
        return self._output

    def recent(self) -> list[dict]:
        """Return turns and manual actions since the last reset, newest first, with feed IDs."""
        return list(reversed(self._recent))

    def record_turn(self, turn: Turn, transition: Transition | None) -> None:
        """Record an actor turn; transition is what its game action did, None for Stop.

        Raises:
            ValueError: when a game action comes without its transition.
        """
        match turn.action:
            case Stop(outcome):
                row = self._write_turn("stop", turn.observation, turn.context, {
                    **_reply_fields(turn), "outcome": outcome})
                self._remember(row)
            case action if transition is not None:
                row = self._write_turn("action", turn.observation, turn.context, {
                    **_reply_fields(turn), "action": to_json(action),
                    **_transition_fields(transition)})
                self._remember(row)
            case _:
                raise ValueError("a game action needs the transition it caused")

    def record_model_error(self, error: ModelError) -> None:
        self._write_turn("model_error", error.observation, error.context,
                         {"error": error.message})

    def record_manual(self, action: GameAction, transition: Transition) -> None:
        self._remember(self._write("action", {
            "source": "manual", "action": to_json(action), "model_ms": 0,
            **_transition_fields(transition)}))

    def record_reset(self, screenshot: str) -> None:
        self._recent.clear()
        self._recent_id = 0
        self._write("reset", {"screenshot": screenshot})

    def record_attempt_start(self, number: int, task: str) -> None:
        """Start an attempt: this row and the rows until its end carry its number.

        Raises:
            ValueError: if an attempt is open or the number was used in this run directory.
        """
        if self._attempt is not None or number in self._attempts:
            raise ValueError(f"attempt {number} can't start: attempt {self._attempt} is open "
                             f"or {number} was used")
        self._attempts.add(number)
        self._attempt = number
        self._write("attempt_start", {"task": task})

    def record_attempt_end(self, ended: Ending, outcome: Outcome | None, actions: int,
                           limit: int, screenshot: str) -> None:
        """Record how the attempt ended; outcome is the Stop's, None for any other ending."""
        self._write("attempt_end", {"ended": ended, "outcome": outcome, "actions": actions,
                                    "limit": limit, "screenshot": screenshot})
        self._attempt = None

    def record_task_end(self, task: str, status: TaskStatus) -> None:
        """Record how a task played in attempts ended: stopped, capped or error."""
        self._write("task_end", {"task": task, "status": status})

    def record_orchestration(self, input: OrchestratorInput, result: Choice | OrchestratorError,
                             response: dict | None) -> None:
        """Record the orchestrator's choice, or why it failed, in turns.jsonl, and what it was
        shown and answered in orchestrator_calls.jsonl. ``next`` is the chosen task's id,
        "new" for a new task or None for the end."""
        match result:
            case OrchestratorError(message):
                fields = {"error": message, "choice": None}
            case Choice(next=chosen):
                fields = {"error": None, "choice": {
                    "reasoning": result.reasoning,
                    "next": "new" if isinstance(chosen, NewTask) else chosen,
                    "new": chosen.text if isinstance(chosen, NewTask) else None,
                    "guidance": result.guidance}}
            case _:
                raise TypeError(f"not an orchestrator result: {result!r}")
        self._orchestrations += 1
        self._write("orchestrator", {"call": self._orchestrations, **fields})
        _append(self._output / "orchestrator_calls.jsonl",
                {"call": self._orchestrations, "input": render(input),
                 "screenshot": input.screen.screenshot, "response": response})

    def record_review(self, task: str, result: Review | ReviewError, attempt: int | None,
                      responses: Sequence[dict]) -> None:
        """Record the review of a task's turns, or why it failed, with the attempt it follows
        (None in live, which has no attempts) and the tokens of each of its ``responses``."""
        tokens = [token_usage(response) for response in responses]
        match result:
            case ReviewError(message):
                self._write("review", {"task": task, "attempt": attempt, "error": message,
                                       "progress": None, "learned": None, "shown_turns": None,
                                       "tool_calls": None, "tokens": tokens})
            case Review():
                self._write("review", {"task": task, "attempt": attempt, "error": None,
                                       **dataclasses.asdict(result), "tokens": tokens})
            case _:
                raise TypeError(f"not a review: {result!r}")

    def record_reconcile(self, reconciled: Reconciled, memory: str,
                         responses: Sequence[dict | None]) -> None:
        """Record a reconcile of a review's learned lines with the memory after it:
        the one reconcile wrote or, when it failed, the one the lines were appended to, and the
        tokens of each of its ``responses``. The model, provider and finish reason are the last
        request's, None when it got no answer."""
        response = responses[-1] if responses else None
        choices = (response or {}).get("choices") or [{}]
        self._write("reconcile", {**dataclasses.asdict(reconciled),
                                  "tokens": [token_usage(each) for each in responses],
                                  "model": (response or {}).get("model"),
                                  "provider": (response or {}).get("provider"),
                                  "finish_reason": choices[0].get("finish_reason"),
                                  "memory": memory})

    def record_ram(self, state: RamState, ended: Ending | None) -> None:
        """Record the full RAM state as it is now: ``after_turn`` is the ``turn`` of the run's
        last turn row, 0 before any, and ``ended`` says how the attempt ended when this is its
        final state."""
        _append(self._output / "ram.jsonl", {
            "attempt": self._attempt, "after_turn": self._turns, "ended": ended,
            "state": dataclasses.asdict(state)})

    def _remember(self, row: dict) -> None:
        self._recent_id += 1
        self._recent.append({**row, "id": self._recent_id})

    def _write_turn(self, event: str, observation: Observation, context: Context,
                    fields: dict) -> dict:
        """Write the model calls made since the last turn, then the turn row."""
        self._turns += 1
        calls, self._calls[:] = self._calls.copy(), []
        model_input = {"task": context.task, "guidance": context.guidance,
                       "screenshot": observation.screenshot,
                       "game_state": dataclasses.asdict(context.game_state),
                       "recent_turns": [{"screenshot": recent.observation.screenshot,
                                   "game_state": dataclasses.asdict(recent.observation.game_state),
                                   "action": to_json(recent.action),
                                   "reasoning": recent.reasoning,
                                   "task": recent.task, "sent": recent.sent}
                                  for recent in context.recent_turns],
                       "progress": (dataclasses.asdict(context.progress)
                                    if context.progress else None),
                       "previous_task": (dataclasses.asdict(context.previous_task)
                                         if context.previous_task else None),
                       "notes": list(context.notes), "rejected": context.rejected}
        for call in calls:
            _append(self._output / "model_calls.jsonl", {
                "turn": self._turns, "ms": call["ms"], "tokens": token_usage(call["response"]),
                "input": model_input,
                "internal_reasoning": internal_reasoning(call["response"]),
                "response": call["response"]})
        return self._write(event, {"source": "actor", "turn": self._turns,
                                   "task": context.task, "screenshot": observation.screenshot,
                                   "model_ms": sum(call["ms"] for call in calls), **fields})

    def _write(self, event: str, fields: dict) -> dict:
        return _append(self._output / "turns.jsonl", {
            "event": event, "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "attempt": self._attempt, **fields})


def _snapshot(path: Path, text: str) -> dict | None:
    """Write ``text`` to ``path`` and name it with its hash, or None when there is none."""
    if not text:
        return None
    data = text.encode("utf-8")
    path.write_bytes(data)
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def _reply_fields(turn: Turn) -> dict:
    return {"reasoning": turn.reasoning, "note": turn.note}


def _append(path: Path, row: dict) -> dict:
    with path.open("a") as log:
        log.write(json.dumps(row) + "\n")
    return row


def _transition_fields(transition: Transition) -> dict:
    return {"screenshot": transition.before.screenshot, "after": transition.after.screenshot,
            "index": transition.index, "action_number": transition.action_number,
            "tick_before": transition.tick_before, "tick_after": transition.tick_after,
            "sent": transition.sent}
