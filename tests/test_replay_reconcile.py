"""Check replay order, saved rewrites and the command's output safeguards."""

import json
from pathlib import Path

import pytest

from nima import GAME_INSTRUCTIONS
from nima.reconcile import ReconcileInput
from scripts import replay_reconcile
from scripts.replay_reconcile import main, replay


class ScriptedReconciler:
    def __init__(self) -> None:
        self.last_response: dict | None = None
        self.calls: list[ReconcileInput] = []

    def reconcile(self, input: ReconcileInput) -> str:
        self.calls.append(input)
        if len(self.calls) == 2:
            self.last_response = None
            raise ValueError("bad answer")
        self.last_response = {"usage": {"prompt_tokens": 12, "completion_tokens": 4}}
        return "## Café"


def test_replay_reconciles_each_review_in_order_and_saves_every_rewrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        {"event": "turn"},
        {"event": "review", "attempt": 8, "findings": ["Open"]},
        {"event": "review", "attempt": 9, "error": "failed", "findings": ["Ignored"]},
        {"event": "review", "attempt": 10, "findings": []},
        {"event": "review", "attempt": 11, "findings": [" "]},
        {"event": "review", "attempt": 2, "error": None,
         "findings": [{"text": "Closed", "repeats": 1}, {"text": "At night"}]},
        {"event": "review", "attempt": 3, "error": None, "learned": ["Morning"]},
    ]
    (tmp_path / "turns.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "replay"
    reconciler = ScriptedReconciler()
    replay(tmp_path, output, reconciler, "instructions")
    fallback = ("## Café\n\n## Unreconciled lines\n"
                "- (attempt 2) Closed\n- (attempt 2) At night")
    assert reconciler.calls == [
        ReconcileInput("instructions", "", ("Open",), 8),
        ReconcileInput("instructions", "## Café", ("Closed", "At night"), 2),
        ReconcileInput("instructions", fallback, ("Morning",), 3),
    ]
    rewrites = sorted((output / "rewrites").iterdir())
    assert [p.name for p in rewrites] == ["001.md", "002.md", "003.md"]
    assert [p.read_text() for p in rewrites] == ["## Café", fallback, "## Café"]
    assert (output / "memory.md").read_text() == "## Café"
    log = [json.loads(line) for line in (output / "replay.jsonl").read_text().splitlines()]
    for row in log:
        assert row.pop("ms") >= 0
    tokens = {"prompt": 12, "output": 4, "reasoning": None, "cost": None}
    assert log == [
        {"index": 1, "attempt": 8, "learned": ["Open"], "error": None, "retried": None,
         "tokens": [tokens], "chars": 7},
        {"index": 2, "attempt": 2, "learned": ["Closed", "At night"],
         "error": "ValueError: bad answer", "retried": None, "tokens": [None],
         "chars": len(fallback)},
        {"index": 3, "attempt": 3, "learned": ["Morning"], "error": None, "retried": None,
         "tokens": [tokens], "chars": 7},
    ]
    assert len(capsys.readouterr().out.splitlines()) == 3


def test_replay_refuses_an_existing_output(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path), "--output", str(tmp_path)])
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_replay_reads_the_configured_game_instructions_by_default(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replayed = []
    monkeypatch.setattr(replay_reconcile, "ChatReconciler", lambda settings: None)
    monkeypatch.setattr(replay_reconcile, "replay", lambda *args: replayed.append(args))
    main([str(tmp_path), "--output", str(tmp_path / "replay")])
    assert replayed[0][-1] == GAME_INSTRUCTIONS.read_text()
