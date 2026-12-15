"""Probe dispatch and reporting without running model inference."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from fakes import FRAME

from nima import GAME_INSTRUCTIONS, benchmark, chat, model, prompts
from nima.actions import Wait
from nima.memory import Context
from nima.session import GameState
from scripts import probe


def write_result(command: list[str], ended: str = "stop") -> None:
    output = Path(command[command.index("--output") + 1])
    case = command[command.index("--case") + 1]
    folder = output / "cases" / case
    folder.mkdir(parents=True)
    row = {"case": case, "reached": ended == "stop",
           "claimed_reached": ended == "stop", "missed": False,
           "claimed_unreached": False, "ended": ended,
           "outcome": "complete" if ended == "stop" else None,
           "actions": 1, "seconds": 2.0}
    (output / "results.json").write_text(json.dumps([row]))
    (folder / "turns.jsonl").write_text(
        json.dumps({"event": "action", "source": "actor", "model_ms": 100}) + "\n"
        if ended != "model_error"
        else json.dumps({"event": "model_error"}) + "\n")


def test_variants_and_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    game_instructions = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        flag = command.index("--game-instructions")
        game_instructions.append(Path(command[flag + 1]).read_text())
        write_result(command)

    monkeypatch.setattr(probe.subprocess, "run", run)
    output = tmp_path / "probe"
    probe.main(["--case", "square_down", "--variant", "baseline",
                "--variant", "game-instructions", "--variant", "no-notes", "--output", str(output)])
    assert len(calls) == 3
    assert all(command[1:3] == ["-m", "nima.benchmark"] for command, _ in calls[:2])
    assert calls[2][0][1] == "-c" and "benchmark_without_notes()" in calls[2][0][2]
    text = GAME_INSTRUCTIONS.read_text()
    assert game_instructions == ["", text, text]
    assert calls[1][0][calls[1][0].index("--game-instructions") + 1] == str(GAME_INSTRUCTIONS)
    assert all(call[1]["check"] for call in calls)
    summary = json.loads((output / "summary.json").read_text())
    assert [item["variant"] for item in summary["variants"]] == list(probe.VARIANTS)
    assert all(item["reached"] == item["claimed_reached"] == 1 and
               item["median_turn_ms"] == 100 for item in summary["variants"])


def test_probe_stops_after_model_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        write_result(command, "model_error")

    monkeypatch.setattr(probe.subprocess, "run", run)
    output = tmp_path / "probe"
    with pytest.raises(SystemExit, match="model errors"):
        probe.main(["--case", "square_down", "--output", str(output)])
    assert len(calls) == 1
    assert json.loads((output / "summary.json").read_text())["variants"][0]["model_errors"] == 1


def test_no_notes_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    original = prompts.ACTOR_PROMPT
    schema = deepcopy(model.ANSWER_SCHEMA)
    answer = {"reasoning": "Let the scene finish.", "action": "WAIT"}

    def post(settings, key, messages, request_schema):
        prompt = messages[0]["content"]
        assert "note" not in prompt.lower()
        assert "- reasoning:" in prompt and "- action:" in prompt
        assert prompt == benchmark.ACTOR_PROMPT
        assert list(request_schema["properties"]) == request_schema["required"] == [
            "reasoning", "action"]
        assert request_schema["properties"]["action"] == schema["properties"]["action"]
        return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    def play():
        actor = model.ChatModel(chat.ChatSettings("unused", "fake"))
        context = Context("Wait", "", (), GameState(None, None, None))
        assert actor.call(context, FRAME) == model.Reply(Wait(), "Let the scene finish.", "")
        answer["note"] = "unexpected"
        with pytest.raises(ValueError, match="invalid answer"):
            actor.call(context, FRAME)

    monkeypatch.setattr(chat, "post", post)
    monkeypatch.setattr(benchmark, "main", play)
    probe.benchmark_without_notes()
    assert prompts.ACTOR_PROMPT == benchmark.ACTOR_PROMPT == original
    assert model.ANSWER_SCHEMA == schema
    assert model.chat is chat


def test_chain_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chain = benchmark.CHAINS[0]
    cases = [case.id for case in chain.cases]
    output = tmp_path / "probe"
    rows = [
        {"case": cases[0], "status": "done", "error": None, "reached": True,
         "endings": ["limit", "stop"], "actions": 12},
        {"case": cases[1], "status": "error", "error": None, "reached": False,
         "endings": ["model_error"], "actions": 0},
    ]

    def run(command, **kwargs):
        assert "--case" not in command and command[command.index("--chain") + 1] == chain.id
        folder = Path(command[command.index("--output") + 1]) / "chain"
        folder.mkdir(parents=True)
        (folder / "results.json").write_text(json.dumps(rows))
        (folder / "turns.jsonl").write_text("\n".join(map(json.dumps, [
            {"event": "action", "source": "actor", "model_ms": 100},
            {"event": "stop", "source": "actor", "model_ms": 300},
            {"event": "review"}, {"event": "model_error"},
        ])))

    monkeypatch.setattr(probe.subprocess, "run", run)
    with pytest.raises(SystemExit, match="model errors"):
        probe.main(["--chain", chain.id, "--variant", "game-instructions", "--output", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["chain"] == chain.id and summary["selected_cases"] == cases
    assert summary["variants"] == [{"variant": "game-instructions", "cases": rows, "reached": 1,
                                    "model_errors": 1, "median_turn_ms": 200}]
    report = (output / "report.md").read_text()
    assert f"| game-instructions | 2/{len(cases)} | 1 | 1 | 200 |" in report
    assert f"| {cases[0]} | done | True | limit, stop | 12 |" in report


def test_chain_grading_error_before_first_turn(tmp_path: Path) -> None:
    folder = tmp_path / "game-instructions" / "chain"
    folder.mkdir(parents=True)
    row = {"case": "first", "status": "error", "error": "cannot grade"}
    (folder / "results.json").write_text(json.dumps([row]))
    summary, = probe.summarize(tmp_path, "fake", ["game-instructions"], ["first"], chain="square")
    assert summary["median_turn_ms"] is None and summary["model_errors"] == 0
    assert "error: cannot grade" in (tmp_path / "report.md").read_text()


def test_chain_and_case_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit) as exc:
        probe.main(["--chain", "square", "--case", "square_down"])
    assert exc.value.code == 2
