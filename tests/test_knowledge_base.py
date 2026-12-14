"""Check knowledge reads, rewrites and recovery from failed requests and writes."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from nima.knowledge import KnowledgeBase, Reconciled
from nima.reconcile import ReconcileInput


class ScriptedReconciler:
    def __init__(self, *answers: str | Exception) -> None:
        self.answers: Iterator[str | Exception] = iter(answers)
        self.calls: list[ReconcileInput] = []
        self.last_response: dict | None = None

    def reconcile(self, input: ReconcileInput) -> str:
        self.calls.append(input)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_learning_rewrites_the_file_with_the_reconciled_knowledge(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.md"
    reconciler = ScriptedReconciler("## Doors")
    base = KnowledgeBase(path, reconciler, "# Game facts\n", "# Rules\n", "## Gate")
    assert path.read_text() == "## Gate"
    assert base.learn((" Key ", " ", "Lock"), 2) == Reconciled(("Key", "Lock"), 2, None)
    assert reconciler.calls == [ReconcileInput("# Game facts", "# Rules", "## Gate",
                                               ("Key", "Lock"), 2)]
    assert base.text == path.read_text() == "## Doors"
    assert base.read() == (
        "# Game facts\n\n# Rules\n\n# Knowledge base\n"
        "Learned in play, with attempts cited. It can be wrong. Trust the screen when it disagrees."
        "\n\n## Doors")


def test_nothing_learned_makes_no_request_and_empty_parts_are_left_out(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.md"
    reconciler = ScriptedReconciler()
    base = KnowledgeBase(path, reconciler)
    assert base.learn((), 1) is None
    assert base.learn((" ", "\n"), None) is None
    assert reconciler.calls == []
    assert base.read() == path.read_text() == ""
    assert KnowledgeBase(path, reconciler, rules="# Rules").read() == "# Rules"
    assert KnowledgeBase(path, reconciler, "# Facts", "# Rules").read() == "# Facts\n\n# Rules"
    assert KnowledgeBase(path, reconciler, text="## Keys").read().startswith("# Knowledge base\n")


def test_failed_rewrites_reach_the_next_request(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.md"
    reconciler = ScriptedReconciler(ValueError("bad answer"), TimeoutError("busy"), "## Keys")
    base = KnowledgeBase(path, reconciler, text="## Doors")
    assert base.learn(("Locked", "Key"), 4) == Reconciled(
        ("Locked", "Key"), 4, "ValueError: bad answer")
    first = "## Doors\n\n## Unreconciled observations\n- (attempt 4) Locked\n- (attempt 4) Key"
    assert base.text == path.read_text() == first
    assert base.learn(("Open",), None) == Reconciled(("Open",), None, "TimeoutError: busy")
    assert base.text == path.read_text() == first + "\n- Open"
    assert base.learn(("Closed",), 6) == Reconciled(("Closed",), 6, None)
    assert reconciler.calls[2].knowledge == first + "\n- Open"
    assert base.text == path.read_text() == "## Keys"


def test_failed_write_preserves_file_and_memory(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "knowledge.md"
    base = KnowledgeBase(path, ScriptedReconciler("## Keys"), text="## Doors")

    def fail(source: str, destination: Path) -> None:
        assert Path(source).parent == tmp_path
        assert Path(source).read_text() == "## Keys"
        assert destination == path
        raise OSError("write failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="write failed"):
        base.learn(("Key",), 1)
    assert base.text == path.read_text() == "## Doors"
    assert list(tmp_path.iterdir()) == [path]


def test_append_stays_under_its_heading(tmp_path: Path) -> None:
    text = "## Unreconciled observations\n- Key\n\n## Doors\n- Locked"
    base = KnowledgeBase(tmp_path / "knowledge.md", ScriptedReconciler(OSError()), text=text)
    base.learn(("Open",), None)
    assert base.text == "## Unreconciled observations\n- Key\n- Open\n\n## Doors\n- Locked"
