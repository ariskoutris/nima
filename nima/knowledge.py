"""Long-term memory: the game facts the agent starts with and the entries learned from reviews."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from nima.review import FINDING_KINDS, Contradiction, Finding, FindingKind

LEARNED_HEADING = """\
# Learned in play
Facts that reviews of earlier play recorded, numbered. They can be wrong: when the screen \
disagrees, trust the screen."""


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


@dataclass(frozen=True)
class Retraction:
    """A review's judgement that an entry is wrong, tagged like an entry."""

    entry: int  # the entry's number, counted from 1 in the order entries were learned
    evidence: str  # what the review saw that contradicts it
    run: str
    task: str
    attempt: int | None


Learned = Entry | Retraction


class Knowledge:
    """The game facts and what was learned so far: entries, and retractions of wrong ones.

    Entries are numbered from 1 in the order they were learned. A retracted entry keeps its
    number and leaves the text the model reads.
    """

    def __init__(self, facts: str = "", learned: Iterable[Learned] = ()) -> None:
        self._facts = facts.strip()
        self._entries: list[Entry] = []
        self._retractions: list[Retraction] = []
        for item in learned:
            match item:
                case Entry():
                    self._entries.append(item)
                case Retraction():
                    self._check(item.entry)
                    self._retractions.append(item)

    @property
    def facts(self) -> str:
        return self._facts

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self._entries)

    @property
    def learned(self) -> tuple[Learned, ...]:
        """The entries, then the retractions, in an order that reads back to the same knowledge."""
        return (*self._entries, *self._retractions)

    @property
    def retractions(self) -> tuple[Retraction, ...]:
        return tuple(self._retractions)

    def shown(self, among: tuple[int, ...] | None = None) -> tuple[int, ...]:
        """The numbers of the entries the model reads: those not retracted, and only those
        ``among`` when given."""
        retracted = {retraction.entry for retraction in self._retractions}
        return tuple(number for number in range(1, len(self._entries) + 1)
                     if number not in retracted and (among is None or number in among))

    def retract(self, contradicted: Iterable[Contradiction], *, run: str, task: str,
                attempt: int | None) -> tuple[Retraction, ...]:
        """Retract each contradicted entry not yet retracted and return the new retractions.

        Raises:
            ValueError: when a contradiction names no entry.
        """
        retracted = {retraction.entry for retraction in self._retractions}
        new = []
        for contradiction in contradicted:
            self._check(contradiction.entry)
            if contradiction.entry in retracted:
                continue
            retracted.add(contradiction.entry)
            new.append(Retraction(contradiction.entry, contradiction.evidence, run, task,
                                  attempt))
        self._retractions.extend(new)
        return tuple(new)

    def _check(self, number: int) -> None:
        if not 1 <= number <= len(self._entries):
            raise ValueError(f"no knowledge entry {number}: there are {len(self._entries)}")

    def learn(self, findings: Iterable[Finding], *, run: str, task: str,
              attempt: int | None) -> tuple[Entry, ...]:
        """Add each finding as an entry tagged with where it came from, unless its text repeats
        an entry not retracted, and return the new entries."""
        # Reviews after a resume restate findings, sometimes with only case or punctuation
        # changed.
        # A retracted fact may be learned again: a later review may show it after all.
        known = {_same(self._entries[number - 1].text) for number in self.shown()}
        new = []
        for finding in findings:
            if _same(finding.text) in known:
                continue
            known.add(_same(finding.text))
            new.append(Entry(finding.kind, finding.text, finding.where, run, task, attempt,
                             finding.screenshot, finding.position))
        self._entries.extend(new)
        return tuple(new)

    def text(self, among: tuple[int, ...] | None = None) -> str:
        """What the model reads: the facts, then the entries not retracted, only those
        ``among`` when given."""
        parts = [self._facts] if self._facts else []
        if shown := self.shown(among):
            lines = [_line(number, self._entries[number - 1]) for number in shown]
            parts.append("\n".join([LEARNED_HEADING, *lines]))
        return "\n\n".join(parts)


def _same(text: str) -> str:
    """An entry's text for spotting repeats: case and final punctuation ignored."""
    return text.casefold().rstrip(" .!")


def _line(number: int, entry: Entry) -> str:
    place = f"{entry.where}: " if entry.where else ""
    return f"- [{number}] {place}{entry.text}"


def to_row(item: Learned) -> dict:
    return asdict(item)


def read_learned(text: str) -> tuple[Learned, ...]:
    """Read entries and retractions from JSON Lines, as a run's knowledge.jsonl holds them.

    Raises:
        ValueError: when a line is neither an entry nor a retraction.
    """
    learned: list[Learned] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number} is not a knowledge entry: {exc}") from exc
        if _is_entry(row):
            position = row["position"] and tuple(row["position"])
            learned.append(Entry(**(row | {"position": position})))
        elif _is_retraction(row):
            learned.append(Retraction(**row))
        else:
            raise ValueError(f"line {number} is not a knowledge entry: {line}")
    return tuple(learned)


def _is_entry(row: object) -> bool:
    return (isinstance(row, dict) and row.keys() == Entry.__dataclass_fields__.keys()
            and row["kind"] in FINDING_KINDS
            and all(isinstance(row[key], str)
                    for key in ("text", "where", "run", "task", "screenshot"))
            and bool(row["text"].strip()) and _is_attempt(row["attempt"])
            and (row["position"] is None or _is_point(row["position"])))


def _is_retraction(row: object) -> bool:
    return (isinstance(row, dict) and row.keys() == Retraction.__dataclass_fields__.keys()
            and type(row["entry"]) is int
            and all(isinstance(row[key], str) for key in ("evidence", "run", "task"))
            and _is_attempt(row["attempt"]))


def _is_attempt(value: object) -> bool:
    return value is None or type(value) is int


def _is_point(value: object) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(type(coordinate) is int for coordinate in value))
