"""Long-term memory: the game facts the agent starts with and the entries learned from reviews."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from nima.reconcile import ReconcileInput, Reconciler

UNRECONCILED_HEADING = "## Unreconciled observations"
KNOWLEDGE_HEADING = """\
# Knowledge base
Learned in play, with attempts cited. It can be wrong. Trust the screen when it disagrees."""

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


@dataclass(frozen=True)
class Reconciled:
    """One review's learned lines and attempt, with the error if appended as observed."""

    learned: tuple[str, ...]
    attempt: int | None
    error: str | None


class KnowledgeBase:
    """Long-term memory with read-only game facts and rules and a knowledge base learned
    in play, kept in one Markdown file that only this object writes.
    """

    def __init__(self, path: Path, reconciler: Reconciler, facts: str = "", rules: str = "",
                 text: str = "") -> None:
        self._path = path
        self._reconciler = reconciler
        self._facts = facts.strip()
        self._rules = rules.strip()
        self._write(text)

    @property
    def facts(self) -> str:
        return self._facts

    @property
    def rules(self) -> str:
        return self._rules

    @property
    def text(self) -> str:
        return self._text

    def read(self) -> str:
        """Return the facts, rules and knowledge for the review and orchestrator."""
        parts = [self.facts, self.rules]
        if self.text.strip():
            parts.append(f"{KNOWLEDGE_HEADING}\n\n{self.text}")
        return "\n\n".join(part for part in parts if part)

    def learn(self, learned: tuple[str, ...], attempt: int | None) -> Reconciled | None:
        """Reconcile nonblank lines, keeping them with their source if the request fails."""
        lines = tuple(line.strip() for line in learned if line.strip())
        if not lines:
            return None
        input = ReconcileInput(self.facts, self.rules, self.text, lines, attempt)
        error = None
        try:
            text = self._reconciler.reconcile(input)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            text = self._append(lines, attempt)
        self._write(text)
        return Reconciled(lines, attempt, error)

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
