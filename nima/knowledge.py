"""Long-term memory: the game facts, the rules and the knowledge base learned in play."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from nima.reconcile import ReconcileInput, Reconciler

KNOWLEDGE_FILE = "knowledge.md"  # the knowledge base, in its run directory
UNRECONCILED_HEADING = "## Unreconciled observations"
KNOWLEDGE_HEADING = """\
# Knowledge base
Learned in play, with attempts cited. It can be wrong. Trust the screen when it disagrees."""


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

    @property
    def last_response(self) -> dict | None:
        """The raw response to the latest reconcile request, for the run log."""
        return self._reconciler.last_response

    def facts_and_rules(self) -> str:
        """Return the game facts and rules: all the actor reads of long-term memory."""
        return "\n\n".join(part for part in (self.facts, self.rules) if part)

    def read(self) -> str:
        """Return the facts, rules and knowledge for the review and orchestrator."""
        knowledge = f"{KNOWLEDGE_HEADING}\n\n{self.text}" if self.text.strip() else ""
        return "\n\n".join(part for part in (self.facts_and_rules(), knowledge) if part)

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
