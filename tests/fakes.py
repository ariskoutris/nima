"""Test doubles: a scripted model, a fake emulator, and helpers to drive them."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, Sequence

from emulator import Frame
from nima.actions import GAME_ACTIONS, Outcome, Stop
from nima.memory import ReviewInput, Verdict
from nima.model import Reply
from nima.orchestrator import RETRIEVE_MAX, Choice, OrchestratorInput, retrieves
from nima.ram_state import (
    DUNGEON,
    DUNGEON_MENU_WINDOWS,
    DUNGEON_WINDOW_KIND,
    ENTITY_INFO,
    ENTITY_MONSTER,
    INFO_ACTION,
    INFO_IS_LEADER,
    MAIN_LOOP,
    TEAM_POKEMON,
)
from nima.review import Contradiction, Finding, Review
from nima.session import HOLD_TICKS, RELEASE_TICKS, GameplaySession, perform

FRAME = Frame(16, 16, bytes(16 * 16 * 4))


class ScriptedModel:
    """Answer from fixed scripts and record every call.

    Actions are model-facing names, and the last one repeats. Notes go with the calls in
    order and run out, then there is no note. Each call replies
    Stop with ``outcome`` instead when ``stop()`` returns True, and raises ``error`` when one is
    given.
    With a ``gate``, each call sets ``entered`` and then waits for the gate.
    """

    def __init__(self, actions: Sequence[str] = ("A",),
                 stop: Callable[[], bool] = lambda: False, *,
                 gate: threading.Event | None = None, error: Exception | None = None,
                 reasoning: str = "Scripted.",
                 notes: Sequence[str | None] = (),
                 outcome: Outcome = "complete") -> None:
        self.actions = list(actions)
        self.notes = list(notes)
        self.reasoning = reasoning
        self.stop = stop
        self.outcome = outcome
        self.gate = gate
        self.error = error
        self.entered = threading.Event()
        self.calls: list[tuple] = []
        self.name = "scripted"
        self.last_response: dict | None = None
        self._chosen = 0

    def call(self, context, frame) -> Reply:
        self._called("call", context, frame)
        index = len(self.calls) - 1
        note = self.notes[index] if index < len(self.notes) else None
        if self.stop():
            return Reply(Stop(self.outcome), self.reasoning, note)
        action = self.actions[min(self._chosen, len(self.actions) - 1)]
        self._chosen += 1
        return Reply(GAME_ACTIONS[action], self.reasoning, note)

    def _called(self, *call) -> None:
        self.calls.append(call)
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(2), "test gate was never released"
        if self.error is not None:
            raise self.error


class ScriptedOrchestrator:
    """Answer with scripted choices in order, then choose the first open task and set
    nothing aside; raise ``error`` instead when given."""

    def __init__(self, choices: Sequence[Choice] = (), error: Exception | None = None) -> None:
        self.choices = list(choices)
        self.error = error
        self.inputs: list[OrchestratorInput] = []
        self.last_response: dict | None = None

    def choose(self, input: OrchestratorInput) -> Choice:
        self.inputs.append(input)
        self.last_response = {"scripted": len(self.inputs)}
        if self.error is not None:
            raise self.error
        if self.choices:
            return self.choices.pop(0)
        opened = [task.id for task in input.tasks if task.state == "open"]
        entries = input.entries[:RETRIEVE_MAX] if retrieves(input.entries) else None
        return Choice("Scripted.", (), opened[0] if opened else None, "", entries)


class ScriptedReviewer:
    """Return a review with the next of ``verdicts`` (the last repeats), ``findings`` and
    ``contradicted``, or raise ``error``, and record each review input. With a ``gate``, each
    review sets ``entered`` and then waits for the gate."""

    def __init__(self, findings: Sequence[Finding] = (),
                 verdicts: Sequence[Verdict] = ("complete",),
                 error: Exception | None = None, *,
                 gate: threading.Event | None = None,
                 contradicted: Sequence[Contradiction] = ()) -> None:
        if not verdicts:
            raise ValueError("give the scripted reviewer at least one verdict")
        self.findings = tuple(findings)
        self.contradicted = tuple(contradicted)
        self.verdicts = tuple(verdicts)
        self.error = error
        self.gate = gate
        self.entered = threading.Event()
        self.reviews: list[ReviewInput] = []

    def review(self, input: ReviewInput) -> Review:
        self.reviews.append(input)
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(2), "test gate was never released"
        if not input.turns:
            raise ValueError("no turns to review")
        if self.error is not None:
            raise self.error
        verdict = self.verdicts[min(len(self.reviews), len(self.verdicts)) - 1]
        return Review("Scripted summary.", verdict, "Scripted evidence.", self.findings,
                      tuple(range(1, len(input.turns) + 1)), (), self.contradicted)


def votes(*answers: bool) -> Callable[[], bool]:
    """Stop on the given calls in order, then keep acting."""
    remaining = iter(answers)
    return lambda: next(remaining, False)


class Game:
    """An emulator stand-in that records inputs and keeps state and save RAM as bytes.

    Its memory reads as zeros: no textbox, no menu cursor and no player position.
    """

    def __init__(self) -> None:
        self.frame = FRAME
        self.steps: list[tuple[int, tuple[str, ...]]] = []
        self.state = b"current"
        self.ram = b"current-ram"
        self.on_frame = None

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def screenshot(self) -> Frame:
        return self.frame

    def step(self, ticks: int = 1, buttons: tuple[str, ...] = ()) -> None:
        self.steps.append((ticks, tuple(buttons)))
        for _ in range(ticks if self.on_frame else 0):
            self.on_frame(self.frame)

    def save_state(self) -> bytes:
        return self.state

    def load_state(self, data: bytes) -> None:
        if data == b"bad":
            raise RuntimeError("invalid core state")
        self.state = data

    def save_ram(self) -> bytes:
        return self.ram

    def load_save_ram(self, data: bytes) -> None:
        self.ram = data

    def read_memory(self, address: int, size: int) -> bytes:
        return bytes(size)


def start(tmp_path, game=None) -> GameplaySession:
    """Return a session over ``game`` (a fresh Game by default) that has observed once."""
    session = GameplaySession(game or Game(), tmp_path)
    session.observe()
    return session


def rows(path: Path) -> list[dict]:
    """Return the rows of a JSON Lines log, or none before the first row."""
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def press(game, action: str) -> None:
    """Perform a named action on a real emulator with the benchmark's timing."""
    perform(game, GAME_ACTIONS[action], HOLD_TICKS, RELEASE_TICKS)


class Dungeon:
    """A fake dungeon over a Game: the leader is on the floor from tick ``placed``, acts in
    ticks ``acting`` and a menu is open from ``menu_from`` until ``menu_until``, counted from
    the start."""

    DUNGEON, LEADER, INFO = 0x02000000, 0x02020000, 0x02020100

    def __init__(self, placed: int = 0, acting: range = range(0),
                 menu_until: int = 0, menu_from: int = 0) -> None:
        self.game = Game()
        self.placed, self.acting = placed, acting
        self.menu_from, self.menu_until = menu_from, menu_until

    def __getattr__(self, name: str):
        return getattr(self.game, name)

    def read_memory(self, address: int, size: int) -> bytes:
        ticks = sum(count for count, _ in self.game.steps)
        values = {
            MAIN_LOOP: 1,
            DUNGEON: self.DUNGEON,
            self.DUNGEON + TEAM_POKEMON: self.LEADER if ticks >= self.placed else 0,
            self.LEADER: ENTITY_MONSTER,
            self.LEADER + ENTITY_INFO: self.INFO,
            self.INFO + INFO_IS_LEADER: 1,
            self.INFO + INFO_ACTION: 2 if ticks in self.acting else 0,
            DUNGEON_WINDOW_KIND: (min(DUNGEON_MENU_WINDOWS)
                                  if self.menu_from <= ticks < self.menu_until else 0),
        }
        return values.get(address, 0).to_bytes(size, "little")
