"""Long-term memory: the game facts the agent starts with and the entries learned from reviews."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from nima.review import FINDING_KINDS, Finding, FindingKind

LEARNED_HEADING = """\
# Learned in play
Facts that reviews of earlier play recorded. They can be wrong: when the screen disagrees, \
trust the screen."""


@dataclass(frozen=True)
class Entry:
    """A finding kept as knowledge, tagged with the run, task and attempt whose review made it."""

    kind: FindingKind
    text: str
    where: str  # "" when the review had no place in mind
    run: str  # the run directory the review was logged in
    task: str
    attempt: int | None  # None for a review in the live view, which has no attempts
    screenshot: str  # the finding's screen, relative to the run directory
    position: tuple[int, int] | None  # the player's, on that screen


class Knowledge:
    """The game facts and the entries learned so far, in the order they were learned."""

    def __init__(self, facts: str = "", entries: Iterable[Entry] = ()) -> None:
        self._facts = facts.strip()
        self._entries = list(entries)

    @property
    def facts(self) -> str:
        return self._facts

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self._entries)

    def learn(self, findings: Iterable[Finding], *, run: str, task: str,
              attempt: int | None) -> tuple[Entry, ...]:
        """Add each finding as an entry tagged with where it came from, unless its text repeats
        an entry's, and return the new entries."""
        # Reviews after a resume restate findings, sometimes with only case or punctuation
        # changed.
        known = {_same(entry.text) for entry in self._entries}
        new = []
        for finding in findings:
            if _same(finding.text) in known:
                continue
            known.add(_same(finding.text))
            new.append(Entry(finding.kind, finding.text, finding.where, run, task, attempt,
                             finding.screenshot, finding.position))
        self._entries.extend(new)
        return tuple(new)

    def text(self) -> str:
        """What the model reads: the facts, then the learned entries."""
        parts = [self._facts] if self._facts else []
        if self._entries:
            parts.append("\n".join([LEARNED_HEADING, *map(_line, self._entries)]))
        return "\n\n".join(parts)


def _same(text: str) -> str:
    """An entry's text for spotting repeats: case and final punctuation ignored."""
    return text.casefold().rstrip(" .!")


def _line(entry: Entry) -> str:
    return f"- {entry.where}: {entry.text}" if entry.where else f"- {entry.text}"


def to_row(entry: Entry) -> dict:
    return asdict(entry)


def read_entries(text: str) -> tuple[Entry, ...]:
    """Read entries from JSON Lines, as a run's knowledge.jsonl holds them.

    Raises:
        ValueError: when a line is not an entry.
    """
    entries = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number} is not a knowledge entry: {exc}") from exc
        fields = Entry.__dataclass_fields__.keys()
        if (not isinstance(row, dict) or row.keys() != fields
                or row["kind"] not in FINDING_KINDS
                or not all(isinstance(row[key], str)
                           for key in ("text", "where", "run", "task", "screenshot"))
                or not row["text"].strip()
                or not (row["attempt"] is None or type(row["attempt"]) is int)
                or not (row["position"] is None or _is_point(row["position"]))):
            raise ValueError(f"line {number} is not a knowledge entry: {line}")
        position = row["position"] and tuple(row["position"])
        entries.append(Entry(**(row | {"position": position})))
    return tuple(entries)


def _is_point(value: object) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(type(coordinate) is int for coordinate in value))
