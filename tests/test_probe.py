"""Probe dispatch and reporting without running model inference."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from fakes import FRAME

from nima import GAME_INSTRUCTIONS, benchmark, chat, model, play_tasks, prompts
from nima.actions import Wait
from nima.chat import read_settings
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
    assert [item["variant"] for item in summary["variants"]] == [
        "baseline", "game-instructions", "no-notes"]
    assert all(item["reached"] == item["claimed_reached"] == 1 and
               item["median_turn_ms"] == 100 and item["model"] == read_settings().name
               for item in summary["variants"])


def test_model_variant_plays_its_model_with_the_game_instructions(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        write_result(command)
        folder = Path(command[command.index("--output") + 1]) / "cases" / "square_down"
        tokens = {"prompt": 10, "output": 2, "reasoning": None}
        (folder / "model_calls.jsonl").write_text("\n".join(map(json.dumps, [
            {"tokens": {**tokens, "cost": 0.25}}, {"tokens": None}])))
        with (folder / "turns.jsonl").open("a") as log:
            log.write(json.dumps({"event": "review", "tokens": [{**tokens, "cost": 0.5}]}) + "\n")
            log.write(json.dumps({"event": "reconcile", "tokens": {**tokens, "cost": 0.125}}))

    monkeypatch.setattr(probe.subprocess, "run", run)
    output = tmp_path / "probe"
    probe.main(["--case", "square_down", "--variant", "gpt-6-luna", "--output", str(output)])
    command, = calls
    assert command[1] == "-c" and "benchmark_with_model('gpt-6-luna')" in command[2]
    assert command[command.index("--game-instructions") + 1] == str(GAME_INSTRUCTIONS)
    item, = json.loads((output / "summary.json").read_text())["variants"]
    assert item["model"] == "openai/gpt-6-luna" and item["cost_usd"] == 0.875
    assert "| gpt-6-luna | openai/gpt-6-luna | 1/1 |" in (output / "report.md").read_text()


def test_cost_is_unknown_when_an_endpoint_does_not_report_it(tmp_path: Path) -> None:
    folder = tmp_path / "game-instructions" / "cases" / "square_down"
    folder.mkdir(parents=True)
    row = {"case": "square_down", "reached": True, "claimed_reached": True, "missed": False,
           "claimed_unreached": False, "ended": "stop", "outcome": "complete",
           "actions": 1, "seconds": 2.0}
    (tmp_path / "game-instructions" / "results.json").write_text(json.dumps([row]))
    (folder / "turns.jsonl").write_text(json.dumps(
        {"event": "review", "tokens": [{"prompt": 1, "output": 1, "reasoning": None,
                                        "cost": None}]}))
    summary, = probe.summarize(tmp_path, ["game-instructions"], ["square_down"])
    assert summary["cost_usd"] is None


def test_model_variant_settings_replace_model_and_providers(
        monkeypatch: pytest.MonkeyPatch) -> None:
    config = read_settings()
    played = []
    monkeypatch.setattr(benchmark, "main", lambda: played.append(benchmark.read_settings()))
    probe.benchmark_with_model("muse-ember-1.1")
    settings, = played
    assert settings.name == "meta/muse-ember-1.1"
    assert settings.request["provider"] == {**config.request["provider"],
                                            "only": ["Meta"]}
    assert {key: value for key, value in settings.request.items() if key != "provider"} == {
        key: value for key, value in config.request.items() if key != "provider"}
    assert benchmark.read_settings is chat.read_settings
    assert probe.settings("game-instructions") == config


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
    model_name = read_settings().name
    assert summary["variants"] == [{"variant": "game-instructions", "model": model_name,
                                    "cases": rows, "reached": 1, "model_errors": 1,
                                    "median_turn_ms": 200, "cost_usd": 0}]
    report = (output / "report.md").read_text()
    assert f"| game-instructions | {model_name} | 2/{len(cases)} | 1 | 1 | 200 | 0 |" in report
    assert f"| {cases[0]} | done | True | limit, stop | 12 |" in report


def test_chain_grading_error_before_first_turn(tmp_path: Path) -> None:
    folder = tmp_path / "game-instructions" / "chain"
    folder.mkdir(parents=True)
    row = {"case": "first", "status": "error", "error": "cannot grade"}
    (folder / "results.json").write_text(json.dumps([row]))
    summary, = probe.summarize(tmp_path, ["game-instructions"], ["first"], chain="square")
    assert summary["median_turn_ms"] is None and summary["model_errors"] == 0
    assert "error: cannot grade" in (tmp_path / "report.md").read_text()


def test_chain_and_case_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit) as exc:
        probe.main(["--chain", "square", "--case", "square_down"])
    assert exc.value.code == 2


def test_task_lists_play_each_variant_and_compare_how_far_they_got(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("Explore\n")

    def ram(attempt, ground_map, dungeon):
        return {"attempt": attempt, "state": {"ground_map": ground_map,
                                              "dungeon_location": dungeon}}

    def run(command, **kwargs):
        calls.append(command)
        folder = Path(command[command.index("--output") + 1])
        folder.mkdir(parents=True)
        failed = "deepseek" in command[2]
        (folder / "tasks.json").write_text(json.dumps({
            "ended": "error" if failed else "attempt_cap",
            "error": "model error: 429" if failed else None, "attempts": 3, "tasks": []}))
        (folder / "turns.jsonl").write_text("\n".join(map(json.dumps, [
            {"event": "action", "source": "actor", "model_ms": 100},
            {"event": "stop", "source": "actor", "model_ms": 300}])))
        (folder / "orchestrator_calls.jsonl").write_text(json.dumps(
            {"response": {"usage": {"prompt_tokens": 5, "completion_tokens": 1, "cost": 0.5}}}))
        (folder / "ram.jsonl").write_text("\n".join(map(json.dumps, [
            ram(1, 3, None), ram(1, 4, None), ram(2, None, [1, 1]), ram(3, None, [1, 3]),
            ram(3, None, [1, 2]), ram(3, None, [0, 1])])))

    monkeypatch.setattr(probe.subprocess, "run", run)
    output = tmp_path / "probe"
    probe.main(["--tasks", str(tasks), "--attempts", "3", "--variant", "game-instructions",
                "--variant", "deepseek-v4.1-flash", "--output", str(output)])
    assert len(calls) == 2
    assert "play_tasks_with_model('game-instructions', 3)" in calls[0][2]
    assert calls[0][calls[0].index("--tasks") + 1] == str(tasks)
    assert calls[0][calls[0].index("--state") + 1] == str(probe.STATE)
    first, second = json.loads((output / "summary.json").read_text())["variants"]
    assert first == {"variant": "game-instructions", "model": read_settings().name,
                     "ended": "attempt_cap", "error": None, "attempts": 3, "actions": 2,
                     "first_dungeon_attempt": 2, "deepest_floors": {"1": 3, "0": 1},
                     "ground_maps": 2, "median_turn_ms": 200, "cost_usd": 0.5}
    assert second["ended"] == "error" and second["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert "- deepseek-v4.1-flash: model error: 429" in (output / "report.md").read_text()


def test_task_list_run_plays_the_variant_model_with_its_attempt_cap(
        monkeypatch: pytest.MonkeyPatch) -> None:
    played = []

    def play(*args, **kwargs):
        played.append(kwargs["max_run_attempts"])

    monkeypatch.setattr(play_tasks, "play_tasks", play)
    monkeypatch.setattr(play_tasks, "main", lambda: (
        played.append(play_tasks.read_settings().name), play_tasks.play_tasks()))
    probe.play_tasks_with_model("hy4-flash", 7)
    assert played == ["tencent/hy4-flash", 7]


def test_task_list_run_plays_each_role_with_its_variant_model(
        monkeypatch: pytest.MonkeyPatch) -> None:
    played = {}
    for role, name in (("review", "ChatReviewer"), ("orchestrator", "ChatOrchestrator"),
                       ("reconcile", "ChatReconciler")):
        monkeypatch.setattr(play_tasks, name,
                            lambda settings, role=role: played.update({role: settings.name}))

    def main():
        settings = play_tasks.read_settings()
        played["actor"] = settings.name
        play_tasks.ChatReviewer(settings)
        play_tasks.ChatOrchestrator(settings)
        play_tasks.ChatReconciler(settings)

    monkeypatch.setattr(play_tasks, "main", main)
    glm, ember = read_settings().name, "meta/muse-ember-1.1"
    probe.play_tasks_with_model("ember-glm-reconcile", 7)
    assert played == {"actor": ember, "review": ember, "orchestrator": ember, "reconcile": glm}
    probe.play_tasks_with_model("ember-actor-glm-rest", 7)
    assert played == {"actor": ember, "review": glm, "orchestrator": glm, "reconcile": glm}


def test_without_named_variants_only_the_unpaid_ones_play(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    played = []
    monkeypatch.setattr(probe, "compare_task_lists",
                        lambda tasks, state, attempts, variants, output: played.append(variants))
    probe.main(["--tasks", "tasks.txt", "--output", str(tmp_path / "out")])
    assert played == [["baseline", "game-instructions"]]


def test_a_crashed_task_list_run_does_not_stop_the_next_variant(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        raise probe.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(probe.subprocess, "run", run)
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("Explore\n")
    probe.main(["--tasks", str(tasks), "--variant", "baseline", "--variant",
                "game-instructions", "--output", str(tmp_path / "out")])
    assert len(calls) == 2


@pytest.mark.parametrize("argv", [["--case", "square_down", "--attempts", "3"],
                                  ["--tasks", "tasks.txt", "--variant", "no-notes"],
                                  ["--tasks", "tasks.txt", "--attempts", "0"]])
def test_task_list_options_need_a_task_list(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        probe.main(argv)
    assert exc.value.code == 2
