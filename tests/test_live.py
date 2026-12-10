"""The live view plays the operator's task list with the orchestrator choosing each task, and
applies operator input at turn boundaries."""

import json
import threading
import time
import tomllib
from pathlib import Path

import pytest
from fakes import Game, ScriptedModel, ScriptedOrchestrator, ScriptedReviewer, rows, votes

from emulator import Frame
from nima import live
from nima.session import Checkpoint

ACTOR_PRESS = (8, ("A",))


def wait_until(run, predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = run.snapshot()
        if predicate(state):
            return state
        time.sleep(0.01)
    raise AssertionError(f"timed out; last state: {run.snapshot()}")


@pytest.fixture
def start_run(tmp_path, monkeypatch):
    """Start a LiveRun over a fake game and the given model."""
    threads = []
    monkeypatch.setattr(live, "TICK_SECONDS", 0)

    def start(model, reviewer=None, orchestrator=None):
        game = Game()
        state_file = tmp_path / "start.state"
        state_file.write_bytes(b"start")
        monkeypatch.setattr(live, "GbaEmulator", lambda rom, core: game)
        run = live.LiveRun(tmp_path / "game.gba", tmp_path / "core", state_file,
                           tmp_path / "output", model, reviewer or ScriptedReviewer(),
                           orchestrator or ScriptedOrchestrator(), 8, 4)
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


def playing_paused(start_run, **kwargs):
    """A run paused after the first turn of task 1, "Find exit", and its model's stop flag."""
    stop = threading.Event()
    gate = threading.Event()
    model = ScriptedModel(stop=stop.is_set, gate=gate)
    run, game = start_run(model, **kwargs)
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "start"})
    assert model.entered.wait(2)
    run.control({"command": "pause"})
    gate.set()
    wait_until(run, lambda state: state["status"] == "paused" and state["history"])
    return run, game, model, stop


def test_default_checkpoint_is_square():
    config = tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text())
    assert config["game"]["state"] == "data/game/checkpoints/square.ss0"


def test_a_given_task_is_chosen_played_reviewed_and_the_run_idles_until_another(start_run):
    orchestrator = ScriptedOrchestrator()
    run, _ = start_run(ScriptedModel(stop=votes(False, True)), orchestrator=orchestrator)
    run.control({"command": "start"})
    assert wait_until(run, lambda state: state["status"] == "idle")["tasks"] == []
    run.control({"command": "give", "text": "Find exit"})
    state = wait_until(run, lambda state: state["tasks"] and state["status"] == "idle")
    assert state["tasks"] == [{"id": 1, "text": "Find exit", "state": "done", "reason": "",
                               "blocker": None, "origin": "given", "attempts": 1}]
    assert state["notice"] == "No task to play: give or edit a task to go on."
    assert state["orchestrator"]["reasoning"] == "Scripted."
    assert [row["source"] for row in state["history"]] == ["actor", "actor"]
    assert json.loads((run.output / "tasks.json").read_text())["tasks"][0]["state"] == "done"
    assert json.loads((run.output / "config.json").read_text())["run"]["kind"] == "live"
    run.control({"command": "give", "text": "Talk to Granbull"})
    state = wait_until(run, lambda state: len(state["tasks"]) == 2
                       and state["tasks"][1]["state"] == "done")
    assert [input.tasks[-1].text for input in orchestrator.inputs][-2:] == [
        "Talk to Granbull", "Talk to Granbull"]


def test_pause_lands_after_the_turn_and_resume_continues_the_attempt(start_run):
    run, game, model, stop = playing_paused(start_run)
    state = run.snapshot()
    assert state["playing"] == {"id": 1, "text": "Find exit"}
    assert len(model.calls) == 1
    run.control({"command": "manual", "action": "RIGHT"})
    wait_until(run, lambda state: len(state["history"]) == 2)
    stop.set()
    run.control({"command": "start"})
    wait_until(run, lambda state: state["status"] == "idle")
    assert model.calls[1][1].memory[-1].action.button == "RIGHT"
    events = [row["event"] for row in rows(run.output / "turns.jsonl")]
    assert events.count("attempt_start") == 1


def test_one_turn_plays_exactly_one_turn(start_run):
    model = ScriptedModel()
    run, _ = start_run(model)
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "turn"})
    wait_until(run, lambda state: state["status"] == "paused" and state["history"])
    time.sleep(0.05)
    assert len(model.calls) == 1


def test_changes_to_the_task_being_played_wait_for_its_attempt(start_run):
    run, _, _, stop = playing_paused(start_run)
    run.control({"command": "edit", "id": 1, "list": 0, "text": "Find the exit"})
    run.control({"command": "give", "text": "Talk to Granbull"})
    state = wait_until(run, lambda state: len(state["tasks"]) == 2)
    assert state["tasks"][0]["text"] == "Find exit"
    assert state["pending"] == ["edit task 1: Find the exit (after its attempt)"]
    stop.set()
    run.control({"command": "start"})
    state = wait_until(run, lambda state: state["status"] == "idle")
    assert [(task["text"], task["state"]) for task in state["tasks"]] == [
        ("Find the exit", "done"), ("Talk to Granbull", "done")]


def test_the_operator_removes_a_task_and_a_bad_change_leaves_the_list(start_run):
    run, _ = start_run(ScriptedModel())
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "give", "text": "find exit."})
    state = wait_until(run, lambda state: state["notice"])
    assert state["notice"] == "Task list unchanged: task 'find exit.' is already in the list"
    run.control({"command": "remove", "id": 1, "list": 0})
    state = wait_until(run, lambda state: state["tasks"][0]["state"] == "abandoned")
    assert state["tasks"][0]["reason"] == "removed by the operator"


def test_loading_a_state_interrupts_the_attempt_and_starts_a_fresh_list(start_run):
    reviewer = ScriptedReviewer()
    run, game, _, _ = playing_paused(start_run, reviewer=reviewer)
    run.load_state_upload(b"uploaded", "state")
    state = wait_until(run, lambda state: state["reset_count"] == 1)
    assert game.state == b"uploaded" and state["tasks"] == [] and state["playing"] is None
    assert state["notice"] == "Loaded state; the task list starts afresh."
    ended = [row["ended"] for row in rows(run.output / "turns.jsonl")
             if row["event"] == "attempt_end"]
    assert ended == ["interrupted"] and reviewer.reviews == []


def test_ss0_startup_and_reset_restore_save_ram(start_run, monkeypatch):
    monkeypatch.setattr(live, "read_checkpoint", lambda path: Checkpoint(b"ss0-state", b"new-ram"))
    run, game = start_run(ScriptedModel())
    assert (game.state, game.ram) == (b"ss0-state", b"new-ram")
    game.ram = b"changed-ram"
    run.control({"command": "reset"})
    state = wait_until(run, lambda state: state["reset_count"] == 1)
    assert (game.state, game.ram) == (b"ss0-state", b"new-ram")
    assert state["notice"] == "Reset; the task list starts afresh."


def test_upload_state_and_ss0(start_run, monkeypatch):
    run, game = start_run(ScriptedModel())
    run.load_state_upload(b"uploaded", "state")
    wait_until(run, lambda state: state["reset_count"] == 1)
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
    with pytest.raises(ValueError, match="choose a"):
        run.load_state_upload(b"uploaded", "unknown")


def test_an_orchestrator_error_pauses_with_the_error(start_run):
    run, _ = start_run(ScriptedModel(), orchestrator=ScriptedOrchestrator(
        error=RuntimeError("down")))
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "start"})
    state = wait_until(run, lambda state: state["status"] == "error")
    assert state["error"] == "Orchestrator failed: RuntimeError: down"
    assert not state["running"]


def test_a_model_error_pauses_with_the_error(start_run):
    run, _ = start_run(ScriptedModel(error=RuntimeError("model down")))
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "start"})
    state = wait_until(run, lambda state: state["status"] == "error")
    assert state["error"] == "Model failed: RuntimeError: model down"


def test_a_failed_review_shows_its_error(start_run):
    run, _ = start_run(ScriptedModel(stop=votes(True)),
                       reviewer=ScriptedReviewer(error=RuntimeError("review down")))
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "start"})
    state = wait_until(run, lambda state: state["status"] == "error")
    assert state["error"].startswith("Review failed: ")


def test_control_validation(start_run):
    run, _ = start_run(ScriptedModel())
    live.handler_for(run)  # the static page resolves from its package location
    for data, message in [
            ({"command": "manual", "action": "START"}, "valid action"),
            ({"command": "manual", "action": "STOP_COMPLETE"}, "valid action"),
            ({"command": "start", "action": "A"}, "valid action"),
            ({"command": "edit", "text": "x"}, "task id"),
            ({"command": "remove", "id": 1}, "task id"),
            ({"command": "remove", "id": True, "list": 0}, "task id"),
            ({"command": "give", "text": "x", "list": 0}, "task id"),
            ({"command": "give", "text": " "}, "task text"),
            ({"command": "give", "text": "x" * 1001}, "task text"),
            ({"command": "jump"}, "unknown command"),
            ({"task": "Find exit"}, "unknown control field")]:
        with pytest.raises(ValueError, match=message):
            run.control(data)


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
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "turn"})
    assert model.entered.wait(2)
    ticks = run.wait_for_screen(None)[2]
    deadline = time.monotonic() + 2
    while run.wait_for_screen(None)[2] == ticks and time.monotonic() < deadline:
        time.sleep(0.01)
    assert run.wait_for_screen(None)[2] > ticks
    gate.set()
    wait_until(run, lambda state: state["status"] == "paused" and state["history"])
    press = game.steps.index(ACTOR_PRESS)
    assert (1, ()) in game.steps[:press] and (1, ()) not in game.steps[press:]


def test_live_screen_shows_streamed_ticks_not_screenshots(start_run):
    run, game = start_run(ScriptedModel())
    screenshot = Frame(16, 16, bytes([255]) * 16 * 16 * 4)
    game.screenshot = lambda: screenshot
    run.control({"command": "manual", "action": "WAIT"})
    wait_until(run, lambda state: len(state["history"]) == 1)
    assert run.wait_for_screen(None)[0] == game.frame.png_bytes()


def test_a_change_made_on_an_earlier_list_is_refused(start_run):
    run, _ = start_run(ScriptedModel())
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "reset"})
    wait_until(run, lambda state: state["reset_count"] == 1)
    with pytest.raises(ValueError, match="task list was replaced"):
        run.control({"command": "remove", "id": 1, "list": 0})


def test_a_load_keeps_the_report_of_the_list_it_replaces(start_run):
    run, _ = start_run(ScriptedModel())
    run.control({"command": "give", "text": "Find exit"})
    wait_until(run, lambda state: state["tasks"])
    run.control({"command": "reset"})
    wait_until(run, lambda state: state["reset_count"] == 1)
    kept = json.loads((run.output / "tasks-0.json").read_text())
    assert [task["text"] for task in kept["tasks"]] == ["Find exit"]
    assert json.loads((run.output / "tasks.json").read_text())["tasks"] == []


def test_one_turn_after_a_stop_reviews_the_attempt_without_waiting(start_run):
    reviewer = ScriptedReviewer(verdicts=("incomplete",))
    run, _ = start_run(ScriptedModel(stop=votes(True)), reviewer=reviewer)
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "turn"})
    wait_until(run, lambda state: state["status"] == "paused" and reviewer.reviews)
    assert run.snapshot()["tasks"][0]["attempts"] == 1


def test_a_task_changed_while_the_orchestrator_chose_it_is_not_played(start_run):
    gate = threading.Event()

    class Gated(ScriptedOrchestrator):
        def choose(self, input):
            if len(self.inputs) == 0:
                self.entered = True
                assert gate.wait(2)
            return super().choose(input)

    model = ScriptedModel(stop=votes(True))
    orchestrator = Gated()
    run, _ = start_run(model, orchestrator=orchestrator)
    run.control({"command": "give", "text": "Find exit"})
    run.control({"command": "start"})
    wait_until(run, lambda state: state["status"] == "choosing")
    run.control({"command": "remove", "id": 1, "list": 0})
    gate.set()
    state = wait_until(run, lambda state: state["status"] == "idle")
    assert state["tasks"][0]["state"] == "abandoned" and model.calls == []
