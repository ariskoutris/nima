"""Long-term memory: the game facts the agent starts with and the entries learned from reviews."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

LEARNED_HEADING = """\
# Learned in play
What reviews of earlier play recorded, each as "entry N". It can be wrong: when the screen \
disagrees, trust the screen."""


@dataclass(frozen=True)
class Entry:
    """A review's finding kept as knowledge, tagged with the run, task and attempt whose review
    made it."""

    text: str
    run: str  # the run directory the review was logged in
    task: str
    attempt: int | None  # None for a review in the live view, which has no attempts


class Knowledge:
    """The game facts and the entries learned so far, numbered from 1 in the order they were
    learned."""

    def __init__(self, facts: str = "", learned: Iterable[Entry] = ()) -> None:
        self._facts = facts.strip()
        self._entries: list[Entry] = list(learned)

    @property
    def facts(self) -> str:
        return self._facts

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self._entries)

    def shown(self, among: tuple[int, ...] | None = None) -> tuple[int, ...]:
        """The numbers of the entries the model reads: every one, or only those ``among``
        when given."""
        return tuple(number for number in range(1, len(self._entries) + 1)
                     if among is None or number in among)

    def learn(self, findings: Iterable[str], *, run: str, task: str,
              attempt: int | None) -> tuple[Entry, ...]:
        """Add each finding whose text no entry has as an entry tagged with where it came
        from, and return the new entries."""
        # Reviews after a resume restate findings, sometimes with only case or punctuation
        # changed.
        known = {_same(entry.text) for entry in self._entries}
        new = []
        for text in findings:
            if _same(text) in known:
                continue
            known.add(_same(text))
            new.append(Entry(text, run, task, attempt))
        self._entries.extend(new)
        return tuple(new)

    def text(self, among: tuple[int, ...] | None = None) -> str:
        """What the model reads: the facts, then the entries, only those ``among`` when
        given."""
        parts = [self._facts] if self._facts else []
        if shown := self.shown(among):
            lines = [f"- (entry {number}) {self._entries[number - 1].text}" for number in shown]
            parts.append("\n".join([LEARNED_HEADING, *lines]))
        return "\n\n".join(parts)


def _same(text: str) -> str:
    """An entry's text for spotting repeats: case and final punctuation ignored."""
    return text.casefold().rstrip(" .!")


def to_row(entry: Entry) -> dict:
    return asdict(entry)


def read_learned(text: str) -> tuple[Entry, ...]:
    """Read entries from JSON Lines, as a run's knowledge.jsonl holds them.

    Raises:
        ValueError: when a line is not an entry.
    """
    learned: list[Entry] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number} is not a knowledge entry: {exc}") from exc
        if not _is_entry(row):
            raise ValueError(f"line {number} is not a knowledge entry: {line}")
        learned.append(Entry(**row))
    return tuple(learned)


def _is_entry(row: object) -> bool:
    return (isinstance(row, dict) and row.keys() == Entry.__dataclass_fields__.keys()
            and all(isinstance(row[key], str) for key in ("text", "run", "task"))
            and bool(row["text"].strip())
            and (row["attempt"] is None or type(row["attempt"]) is int))
