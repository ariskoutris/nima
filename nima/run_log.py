"""Record a run's configuration, turns and model calls."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from nima.actions import GameAction, Stop, to_json
from nima.chat import internal_reasoning, token_usage
from nima.knowledge import Entry, Knowledge, to_row
from nima.orchestrator import (
    Choice,
    Explore,
    NewTask,
    OrchestratorError,
    OrchestratorInput,
    render,
)
from nima.review import Review, ReviewError

if TYPE_CHECKING:
    from emulator import Frame
    from nima.actions import Outcome
    from nima.attempt import Ending, TaskStatus
    from nima.memory import Context, ModelError, Turn
    from nima.model import Model, Reply
    from nima.ram_state import RamState
    from nima.session import Observation, Transition

FORMAT_VERSION = 48  # of run and benchmark output; bump when a field changes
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
    """Write config.json once, then append rows to turns.jsonl, model_calls.jsonl,
    orchestrator_calls.jsonl, ram.jsonl and knowledge.jsonl.

    turns.jsonl holds what happened in the game; model_calls.jsonl holds what the model
    saw and answered, linked to its turn row by ``turn``; ram.jsonl holds the full RAM state
    between turns, for grading after the run; knowledge.jsonl holds the knowledge entries the
    run started with, then each one it learned.
    """

    def __init__(self, output: Path, model: Model, run: Mapping[str, object],
                 knowledge: Knowledge | None = None) -> None:
        knowledge = knowledge if knowledge is not None else Knowledge()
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
        snapshot = None
        if knowledge.facts:
            data = knowledge.facts.encode("utf-8")
            (output / "knowledge.txt").write_bytes(data)
            snapshot = {"file": "knowledge.txt", "sha256": hashlib.sha256(data).hexdigest()}
        self.record_learned(knowledge.entries)
        (output / "config.json").write_text(json.dumps({
            "format_version": FORMAT_VERSION, "model": model.name,
            "knowledge": snapshot, "entries_loaded": len(knowledge.entries), "run": dict(run),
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
        shown and answered in orchestrator_calls.jsonl; reopened says whether next chose a
        task set aside before."""
        match result:
            case OrchestratorError(message):
                fields = {"error": message, "choice": None}
            case Choice(next=chosen):
                reopened = isinstance(chosen, int) and any(
                    task.id == chosen and task.state == "set_aside" for task in input.tasks)
                fields = {"error": None, "choice": {
                    "reasoning": result.reasoning,
                    "set_aside": [dataclasses.asdict(item) for item in result.set_aside],
                    "next": ("explore" if isinstance(chosen, Explore) else
                             "new" if isinstance(chosen, NewTask) else chosen),
                    "new": chosen.text if isinstance(chosen, NewTask) else None,
                    "reopened": reopened,
                    "guidance": result.guidance,
                    "entries": None if result.entries is None else list(result.entries)}}
            case _:
                raise TypeError(f"not an orchestrator result: {result!r}")
        self._orchestrations += 1
        self._write("orchestrator", {"call": self._orchestrations, **fields})
        _append(self._output / "orchestrator_calls.jsonl",
                {"call": self._orchestrations, "input": render(input), "response": response})

    def record_review(self, task: str, result: Review | ReviewError, attempt: int | None) -> None:
        """Record the review of a task's turns, or why it failed, with the attempt it follows
        (None in live, which has no attempts)."""
        match result:
            case ReviewError(message):
                self._write("review", {"task": task, "attempt": attempt, "error": message,
                                       "summary": None, "verdict": None, "evidence": None,
                                       "findings": None, "shown_turns": None,
                                       "tool_calls": None})
            case Review():
                self._write("review", {"task": task, "attempt": attempt, "error": None,
                                       **dataclasses.asdict(result)})
            case _:
                raise TypeError(f"not a review: {result!r}")

    def record_ram(self, state: RamState, ended: Ending | None) -> None:
        """Record the full RAM state as it is now: ``after_turn`` is the ``turn`` of the run's
        last turn row, 0 before any, and ``ended`` says how the attempt ended when this is its
        final state."""
        _append(self._output / "ram.jsonl", {
            "attempt": self._attempt, "after_turn": self._turns, "ended": ended,
            "state": dataclasses.asdict(state)})

    def record_learned(self, entries: tuple[Entry, ...]) -> None:
        """Append entries to knowledge.jsonl, creating it even when there are none."""
        with (self._output / "knowledge.jsonl").open("a") as log:
            for entry in entries:
                log.write(json.dumps(to_row(entry)) + "\n")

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
                       "memory": [{"screenshot": recent.observation.screenshot,
                                   "game_state": dataclasses.asdict(recent.observation.game_state),
                                   "action": to_json(recent.action),
                                   "reasoning": recent.reasoning,
                                   "task": recent.task, "sent": recent.sent}
                                  for recent in context.memory],
                       "progress": (dataclasses.asdict(context.progress)
                                    if context.progress else None),
                       "previous_task": (dataclasses.asdict(context.previous_task)
                                         if context.previous_task else None),
                       "notes": list(context.notes)}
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
