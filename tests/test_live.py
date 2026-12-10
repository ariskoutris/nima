"""Live operator input waits for the actor turn in progress and runs in order."""

import json
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import Game, ScriptedModel, ScriptedReviewer, rows, votes

from emulator import Frame
from nima import live
from nima.actions import Press, Stop
from nima.memory import Progress
from nima.review import Finding
from nima.session import Checkpoint

ACTOR_PRESS = (8, ("A",))


def wait_until(run, predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = run.snapshot()
        if predicate(state):
            return state
        time.sleep(0.01)
    raise AssertionError(f"timed out; last state: {run.snapshot()}")


def idle(state):
    return state["status"] in ("paused", "error")


@pytest.fixture
def start_run(tmp_path, monkeypatch):
    """Start a LiveRun over a fake game and the given model."""
    threads = []
    monkeypatch.setattr(live, "TICK_SECONDS", 0)

    def start(model, reviewer=None):
        reviewer = reviewer or ScriptedReviewer()
        game = Game()
        state_file = tmp_path / "start.state"
        state_file.write_bytes(b"start")
        monkeypatch.setattr(live, "GbaEmulator", lambda rom, core: game)
        run = live.LiveRun(tmp_path / "game.gba", tmp_path / "core", state_file,
                           tmp_path / "output", model, reviewer, 8, 4)
        thread = threading.Thread(target=run.run)
        threads.append((run, thread))
        thread.start()
        wait_until(run, lambda state: state["status"] != "loading")
        return run, game

    yield start
    for run, thread in threads:
        run.stop()
        thread.join(3)
        assert not thread.is_alive()


def test_default_checkpoint_is_square():
    config = tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text())
    assert config["game"]["state"] == "data/game/checkpoints/square.ss0"


def test_ss0_startup_and_reset_restore_save_ram(start_run, monkeypatch):
    monkeypatch.setattr(live, "read_checkpoint", lambda path: Checkpoint(b"ss0-state", b"new-ram"))
    run, game = start_run(ScriptedModel())
    assert (game.state, game.ram) == (b"ss0-state", b"new-ram")
    game.ram = b"changed-ram"
    run.control({"command": "reset"})
    wait_until(run, lambda state: state["reset_count"] == 1)
    assert (game.state, game.ram) == (b"ss0-state", b"new-ram")


def test_manual_action_enters_memory_and_reset_keeps_the_task(start_run):
    model = ScriptedModel()
    run, game = start_run(model)
    run.control({"task": "Find exit", "command": "manual", "action": "RIGHT"})
    wait_until(run, lambda state: len(state["history"]) == 1)
    run.control({"command": "turn"})
    state = wait_until(run, lambda state: len(state["history"]) == 2 and idle(state))
    assert model.calls[-1][1].memory[0].action.button == "RIGHT"
    assert [row["source"] for row in state["history"]] == ["actor", "manual"]
    assert (run.output / state["history"][1]["screenshot"]).is_file()
    assert (run.output / "states/latest.state").read_bytes() == game.state
    assert json.loads((run.output / "config.json").read_text())["run"]["kind"] == "live"
    run.control({"command": "reset"})
    state = wait_until(run, lambda state: state["reset_count"] == 1)
    assert state["task"] == "Find exit" and state["history"] == []
    assert state["notice"] == "Reset complete."
    run.control({"command": "turn"})
    state = wait_until(run, lambda state: len(state["history"]) == 1 and idle(state))
    assert state["history"][0]["action_number"] == 1
    assert model.calls[-1][1].memory == ()  # reset cleared memory


def test_manual_actions_after_a_task_change_reach_the_model(start_run):
    model = ScriptedModel()
    run, _ = start_run(model)
    run.control({"task": "Find exit", "command": "turn"})
    wait_until(run, lambda state: len(state["history"]) == 1 and idle(state))
    run.control({"task": "Talk to Granbull", "command": "manual", "action": "RIGHT"})
    run.control({"command": "manual", "action": "UP"})
    wait_until(run, lambda state: len(state["history"]) == 3)
    run.control({"command": "turn"})
    wait_until(run, lambda state: len(state["history"]) == 4 and idle(state))
    context = model.calls[-1][1]
    assert context.task == "Talk to Granbull"
    assert [(entry.action.button, entry.task) for entry in context.memory] == [
        ("A", "Find exit"), ("RIGHT", "Talk to Granbull"), ("UP", "Talk to Granbull")]


def test_upload_state_and_ss0(start_run, monkeypatch):
    run, game = start_run(ScriptedModel())
    run.load_state_upload(b"uploaded", "state")
    state = wait_until(run, lambda state: state["reset_count"] == 1)
    assert game.state == b"uploaded" and state["notice"] == "Loaded state."
    run.control({"command": "reset"})
    wait_until(run, lambda state: state["reset_count"] == 2)
    assert game.state == b"uploaded"

    monkeypatch.setattr(live, "read_ss0", lambda data: Checkpoint(b"ss0-state", b"new-ram"))
    run.load_state_upload(b"png-data", "ss0")
    wait_until(run, lambda state: state["reset_count"] == 3)
    assert (game.state, game.ram) == (b"ss0-state", b"new-ram")

    run.load_state_upload(b"bad", "state")
    state = wait_until(run, lambda state: state["status"] == "error")
    assert state["reset_count"] == 3 and game.state == b"ss0-state"
    run.control({"command": "reset"})
    wait_until(run, lambda state: state["reset_count"] == 4)
    with pytest.raises(ValueError, match="choose a"):
        run.load_state_upload(b"uploaded", "unknown")


@pytest.mark.parametrize("operate,took_effect", [
    (lambda run: run.control({"command": "pause"}), lambda state: True),
    (lambda run: run.control({"command": "manual", "action": "B"}),
     lambda state: [row["action"]["button"] for row in state["history"]] == ["B", "A"]),
    (lambda run: run.control({"command": "reset"}), lambda state: state["reset_count"] == 1),
    (lambda run: run.load_state_upload(b"uploaded", "state"),
     lambda state: state["reset_count"] == 1),
    (lambda run: run.control({"task": "Something else"}),
     lambda state: state["task"] == "Something else"),
])
def test_operator_input_waits_for_the_turn_in_progress(start_run, operate, took_effect):
    gate = threading.Event()
    model = ScriptedModel(gate=gate)
    run, game = start_run(model)
    run.control({"task": "Find exit", "command": "start"})
    assert model.entered.wait(2)
    operate(run)
    assert run.snapshot()["status"] == "thinking"
    assert ACTOR_PRESS not in game.steps
    gate.set()
    run.control({"command": "pause"})
    wait_until(run, lambda state: idle(state) and took_effect(state))
    [first, *_] = rows(run.output / "turns.jsonl")
    assert first["event"] == "action" and first["source"] == "actor"
    assert ACTOR_PRESS in game.steps


def test_the_view_shows_the_task_notes(start_run):
    run, _ = start_run(ScriptedModel(notes=["Done: Kecleon sells Oran Berries."]))
    run.control({"task": "Find exit", "command": "turn"})
    state = wait_until(run, lambda state: len(state["history"]) == 1 and idle(state))
    assert state["notes"] == ["Done: Kecleon sells Oran Berries."]
    run.control({"task": "Talk to Granbull"})
    state = wait_until(run, lambda state: state["task"] == "Talk to Granbull")
    run.control({"command": "turn"})
    state = wait_until(run, lambda state: len(state["history"]) == 2 and idle(state))
    assert state["notes"] == []  # the new task starts empty


def test_stop_for_a_replaced_task_does_not_end_the_new_one(start_run):
    gate = threading.Event()
    model = ScriptedModel(stop=votes(True), gate=gate)
    run, game = start_run(model)
    run.control({"task": "Find exit", "command": "start"})
    assert model.entered.wait(2)
    run.control({"task": "Talk to Granbull"})
    gate.set()
    wait_until(run, lambda state: ACTOR_PRESS in game.steps)
    run.control({"command": "pause"})
    state = wait_until(run, idle)
    assert state["notice"] == ""
    assert model.calls[1][1].task == "Talk to Granbull"


def test_stop_for_a_replaced_task_is_logged_without_a_review(
    start_run: Callable[[ScriptedModel, ScriptedReviewer], tuple[live.LiveRun, Game]],
) -> None:
    gate = threading.Event()
    model = ScriptedModel(stop=votes(True), gate=gate)
    reviewer = ScriptedReviewer()
    run, _ = start_run(model, reviewer)
    run.control({"task": "Find exit", "command": "turn"})
    assert model.entered.wait(2)
    run.control({"task": "Talk to Granbull"})
    gate.set()

    wait_until(run, lambda state: state["history"] and idle(state))
    [turn] = rows(run.output / "turns.jsonl")
    assert (turn["event"], turn["task"], turn["turn"]) == ("stop", "Find exit", 1)
    assert reviewer.reviews == []


def test_one_turn_runs_exactly_one_turn(start_run):
    model = ScriptedModel()
    run, game = start_run(model)
    run.control({"task": "Find exit", "command": "turn"})
    state = wait_until(run, lambda state: len(state["history"]) == 1 and idle(state))
    assert state["running"] is False
    time.sleep(0.05)
    assert len(run.snapshot()["history"]) == 1
    assert game.steps.count(ACTOR_PRESS) == 1


def test_stop_pauses_with_its_outcome_without_pressing(start_run):
    run, game = start_run(ScriptedModel(stop=votes(True), outcome="stuck",
                                        reasoning="A wall blocks the exit."),
                          ScriptedReviewer(verdicts=["incomplete"]))
    run.control({"task": "Find exit", "command": "start"})
    state = wait_until(run, lambda state: state["notice"] == (
        "Stopped (stuck): A wall blocks the exit. Review verdict: incomplete."))
    assert state["running"] is False
    [turn] = state["history"]
    assert turn["event"] == "stop" and turn["outcome"] == "stuck"
    assert turn["reasoning"] == "A wall blocks the exit."
    assert turn["id"] == 1
    assert ACTOR_PRESS not in game.steps


def test_a_stop_reviews_the_task_and_shows_its_findings(start_run):
    reviewer = ScriptedReviewer([Finding("dialogue", "Kecleon: 'Welcome!'", "",
                                         "frames/000001.png", None)])
    run, _ = start_run(ScriptedModel(stop=votes(False, True)), reviewer)
    run.control({"task": "Find exit", "command": "start"})
    state = wait_until(run, lambda state: state["findings"] and idle(state))
    assert state["findings"] == [{"kind": "dialogue", "text": "Kecleon: 'Welcome!'", "where": "",
                                  "screenshot": "frames/000001.png", "position": None,
                                  "repeats": None}]
    [input] = reviewer.reviews
    task, turns, final = input.task, input.turns, input.final
    assert task == "Find exit" and [type(turn.action) for turn in turns] == [Press, Stop]
    assert final.screenshot == f"frames/{len(list((run.output / 'frames').iterdir())) - 1:06d}.png"
    review_row = rows(run.output / "turns.jsonl")[-1]
    assert {"event": "review", "error": None, "summary": "Scripted summary.",
            "verdict": "complete", "evidence": "Scripted evidence."}.items() <= review_row.items()
    assert review_row["findings"] == state["findings"]
    assert state["notice"].endswith("Review verdict: complete.")


def test_a_verdict_does_not_join_the_notice_of_a_newer_run(start_run):
    gate = threading.Event()
    reviewer = ScriptedReviewer(gate=gate)
    run, _ = start_run(ScriptedModel(stop=votes(True)), reviewer)
    run.control({"task": "Find exit", "command": "start"})
    assert reviewer.entered.wait(2)
    run.control({"task": "Talk to Granbull", "command": "turn"})  # clears the Stop's notice
    gate.set()
    state = wait_until(run, lambda state: len(state["history"]) == 2 and idle(state))
    assert state["notice"] == ""


def test_running_the_same_task_again_reviews_its_new_turns_with_its_progress(start_run):
    reviewer = ScriptedReviewer()
    model = ScriptedModel(stop=votes(False, True, False, True))
    run, _ = start_run(model, reviewer)
    for count in (1, 2):
        run.control({"task": "Find exit", "command": "start"})
        wait_until(run, lambda state, count=count: len(reviewer.reviews) == count and idle(state))
    progress = Progress("Find exit", "complete", "Scripted summary.", "Scripted evidence.")
    assert [len(input.turns) for input in reviewer.reviews] == [2, 2]
    assert [input.progress for input in reviewer.reviews] == [None, progress]
    assert model.calls[-1][1].progress == progress


def test_turns_a_failed_review_was_given_go_to_the_next_review(start_run):
    reviewer = ScriptedReviewer(error=TimeoutError("timed out"))
    run, _ = start_run(ScriptedModel(stop=votes(False, True, False, True)), reviewer)
    run.control({"task": "Find exit", "command": "start"})
    wait_until(run, lambda state: state["status"] == "error")
    reviewer.error = None
    run.control({"task": "Find exit", "command": "start"})
    wait_until(run, lambda state: len(reviewer.reviews) == 2 and idle(state))
    assert [len(input.turns) for input in reviewer.reviews] == [2, 4]


def test_the_review_of_the_next_task_gets_the_previous_one(start_run):
    reviewer = ScriptedReviewer()
    run, _ = start_run(ScriptedModel(stop=votes(True, True)), reviewer)
    for count, task in enumerate(("Find exit", "Talk to Granbull"), 1):
        run.control({"task": task, "command": "start"})
        wait_until(run, lambda state, count=count: len(reviewer.reviews) == count and idle(state))
    assert [input.previous_task for input in reviewer.reviews] == [
        None, Progress("Find exit", "complete", "Scripted summary.", "Scripted evidence.")]


def test_a_failed_review_shows_its_error(start_run):
    run, _ = start_run(ScriptedModel(stop=votes(True)),
                       ScriptedReviewer(error=TimeoutError("timed out")))
    run.control({"task": "Find exit", "command": "start"})
    state = wait_until(run, lambda state: state["status"] == "error")
    assert state["error"] == "Review failed: TimeoutError: timed out"
    assert state["findings"] == []
    assert rows(run.output / "turns.jsonl")[-1]["error"] == "TimeoutError: timed out"


def test_model_error_pauses_with_the_error(start_run):
    run, _ = start_run(ScriptedModel(error=RuntimeError("model down")))
    run.control({"task": "Find exit", "command": "start"})
    state = wait_until(run, lambda state: state["status"] == "error")
    assert state["error"] == "Model failed: RuntimeError: model down"
    run.control({"command": "pause"})
    assert run.snapshot()["status"] == "error"  # errors clear only on the next run, manual or reset


def test_control_validation(start_run):
    run, _ = start_run(ScriptedModel())
    live.handler_for(run)  # the static page resolves from its package location
    with pytest.raises(ValueError, match="task"):
        run.control({"command": "start"})
    with pytest.raises(ValueError, match="invalid manual action"):
        run.control({"command": "manual", "action": "START"})
    with pytest.raises(ValueError, match="invalid manual action"):
        run.control({"command": "manual", "action": "STOP_COMPLETE"})
    with pytest.raises(ValueError, match="unknown control field"):
        run.control({"goal": "Find exit"})


def test_frames_stream_during_emulator_steps(start_run):
    run, game = start_run(ScriptedModel())
    before = run.wait_for_screen(None)[2]
    run.control({"command": "manual", "action": "WAIT"})
    wait_until(run, lambda state: len(state["history"]) == 1)
    screen, revision, tick = run.wait_for_screen(None)
    assert screen == game.frame.png_bytes() and revision >= 1
    assert tick == before + 12


def test_game_runs_while_the_model_responds(start_run):
    gate = threading.Event()
    model = ScriptedModel(gate=gate)
    run, game = start_run(model)
    run.control({"task": "Find exit", "command": "turn"})
    assert model.entered.wait(2)
    ticks = run.wait_for_screen(None)[2]
    deadline = time.monotonic() + 2
    while run.wait_for_screen(None)[2] == ticks and time.monotonic() < deadline:
        time.sleep(0.01)
    assert run.wait_for_screen(None)[2] > ticks
    gate.set()
    wait_until(run, lambda state: idle(state) and state["history"])
    press = game.steps.index(ACTOR_PRESS)
    assert (1, ()) in game.steps[:press] and (1, ()) not in game.steps[press:]


def test_live_screen_shows_streamed_ticks_not_screenshots(start_run):
    run, game = start_run(ScriptedModel())
    screenshot = Frame(16, 16, bytes([255]) * 16 * 16 * 4)
    game.screenshot = lambda: screenshot
    run.control({"command": "manual", "action": "WAIT"})
    wait_until(run, lambda state: len(state["history"]) == 1)
    assert run.wait_for_screen(None)[0] == game.frame.png_bytes()
