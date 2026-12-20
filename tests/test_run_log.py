"""Run configuration, turn rows and model call rows."""

import hashlib
import json

import pytest
from fakes import ScriptedModel, rows, start, votes

from nima.actions import Press
from nima.actor import Actor
from nima.memory import Reconciled
from nima.orchestrator import (
    Choice,
    NewTask,
    OrchestratorError,
    OrchestratorInput,
    TaskList,
    render,
)
from nima.review import Review, ReviewError
from nima.run_log import FORMAT_VERSION, RECENT_ROWS, RunLog
from nima.tools import ToolCall


def turns(tmp_path):
    return rows(tmp_path / "run/turns.jsonl")


def model_calls(tmp_path):
    return rows(tmp_path / "run/model_calls.jsonl")


# A response's usage, and the tokens the log reads from it.
USAGE = {"usage": {"prompt_tokens": 900, "completion_tokens": 60,
                   "completion_tokens_details": {"reasoning_tokens": 20}}}
TOKENS = {"prompt": 900, "output": 40, "reasoning": 20, "cost": None}


def setup(tmp_path, model, game_instructions=""):
    log = RunLog(tmp_path / "run", model, {"kind": "test"}, game_instructions)
    actor = Actor(log.model, game_instructions)
    actor.set_task("Find exit")
    return log, actor, start(tmp_path / "run")


def test_config_snapshots_the_game_instructions(tmp_path):
    RunLog(tmp_path, ScriptedModel(), {"kind": "test"}, "Use the map.")
    config = json.loads((tmp_path / "config.json").read_text())
    assert config == {"format_version": FORMAT_VERSION, "model": "scripted",
                      "game_instructions": {
                          "file": "game-instructions.md",
                          "sha256": hashlib.sha256(b"Use the map.").hexdigest()},
                      "run": {"kind": "test"}}
    assert (tmp_path / "game-instructions.md").read_text() == "Use the map."


def test_config_names_no_snapshot_without_game_instructions(tmp_path):
    RunLog(tmp_path, ScriptedModel(), {"kind": "test"})
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["game_instructions"] is None
    assert not (tmp_path / "game-instructions.md").exists()


def test_turn_rows_carry_the_task_and_action(tmp_path):
    log, actor, session = setup(tmp_path, ScriptedModel(), "Use the map.")
    log.record_turn(*actor.act(session))
    [action] = turns(tmp_path)
    assert action["event"] == "action" and action["source"] == "actor"
    assert action["turn"] == 1 and action["model_ms"] >= 0
    assert action["task"] == "Find exit" and "game_instructions" not in action
    assert action["action"] == {"type": "press", "button": "A"}
    assert {"time", "screenshot", "after", "index",
            "action_number", "tick_before", "tick_after"} <= action.keys()
    assert action["sent"] is True
    assert not {"recent_turns", "response"} & action.keys()


def test_model_call_rows_carry_input_and_response_by_turn(tmp_path):
    model = ScriptedModel(note="The exit is north.")
    response = {"choices": [{"message": {"content": "{}", "reasoning": "Thinking."}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 60,
                          "completion_tokens_details": {"reasoning_tokens": 20}}}
    model.last_response = response
    log, actor, session = setup(tmp_path, model)
    log.record_turn(*actor.act(session))
    log.record_turn(*actor.act(session))
    first, second = model_calls(tmp_path)
    assert [first["turn"], second["turn"]] == [1, 2]
    assert second["ms"] >= 0 and second["response"] == response
    assert second["internal_reasoning"] == "Thinking."
    assert second["tokens"] == {"prompt": 900, "output": 40, "reasoning": 20, "cost": None}
    unknown = {"position": None, "tile": None, "direction": None, "characters": [],
               "species": None, "hp": None, "team": []}
    assert second["input"] == {
        "task": "Find exit", "guidance": "",
        "screenshot": "frames/000001.png", "game_state": unknown,
        "recent_turns": [{"screenshot": "frames/000000.png", "game_state": unknown,
                    "action": {"type": "press", "button": "A"}, "reasoning": "Scripted.",
                    "task": "Find exit", "sent": True}],
        "progress": None, "previous_task": None, "notes": ["The exit is north."], "rejected": ""}


def test_actor_rows_carry_the_model_reasoning_and_note(tmp_path):
    model = ScriptedModel(reasoning="Door ahead.", note="The door leads out.")
    log, actor, session = setup(tmp_path, model)
    log.record_turn(*actor.act(session))
    log.record_manual(Press("B"), actor.manual(session, Press("B")))
    action, manual = turns(tmp_path)
    assert (action["reasoning"], action["note"]) == ("Door ahead.", "The door leads out.")
    assert not {"reasoning", "note"} & manual.keys()
    assert log.recent()[1]["reasoning"] == "Door ahead."  # the live view shows it


def test_stop_and_model_error_rows(tmp_path):
    model = ScriptedModel(stop=votes(True), outcome="stuck", reasoning="Blocked by a wall.")
    log, actor, session = setup(tmp_path, model)
    log.record_turn(*actor.act(session))
    model.error = RuntimeError("down")
    error, _ = actor.act(session)
    log.record_model_error(error)
    stop, error_row = turns(tmp_path)
    assert [stop["event"], error_row["event"]] == ["stop", "model_error"]
    assert "action" not in stop and stop["outcome"] == "stuck"
    assert stop["reasoning"] == "Blocked by a wall."
    assert error_row["error"] == "RuntimeError: down" and error_row["task"] == "Find exit"
    assert [call["turn"] for call in model_calls(tmp_path)] == [1, 2]
    assert log.recent() == [
        {"id": 2, "event": "model_error", "attempt": None, "source": "actor", "turn": 2,
         "task": "Find exit", "screenshot": error_row["screenshot"], "model_ms": 0,
         "error": "RuntimeError: down"},
        {"id": 1, "event": "stop", "attempt": None, "source": "actor", "turn": 1,
         "task": "Find exit", "screenshot": stop["screenshot"], "model_ms": 0,
         "reasoning": "Blocked by a wall.", "note": "", "outcome": "stuck"}]


def test_a_game_action_without_its_transition_is_rejected(tmp_path):
    log, actor, session = setup(tmp_path, ScriptedModel())
    turn, _ = actor.act(session)
    with pytest.raises(ValueError, match="transition"):
        log.record_turn(turn, None)


def test_recent_rows_are_newest_first_capped_and_cleared_by_reset(tmp_path):
    log, actor, session = setup(tmp_path, ScriptedModel())
    for _ in range(RECENT_ROWS + 2):
        log.record_manual(Press("B"), actor.manual(session, Press("B")))
    recent = log.recent()
    assert len(recent) == RECENT_ROWS
    assert recent[0]["id"] == RECENT_ROWS + 2
    assert recent[0]["source"] == "manual"
    log.record_reset("frames/000000.png")
    assert log.recent() == []
    log.record_manual(Press("B"), actor.manual(session, Press("B")))
    assert [row["id"] for row in log.recent()] == [1]


def test_the_feed_keeps_every_kind_of_entry_in_order_without_log_only_fields(tmp_path):
    log, actor, session = setup(tmp_path, ScriptedModel(stop=votes(False, True)))
    tasks = TaskList(("Find exit",))
    input = OrchestratorInput(tasks.tasks, "", "", session.last_observation)
    log.record_orchestration(input, Choice("Play.", 1, "North."), USAGE)
    log.record_attempt_start(1, "Find exit")
    assert log.attempt == 1
    log.record_turn(*actor.act(session))
    log.record_turn(*actor.act(session))
    log.record_attempt_end("stop", "complete", 1, 30, "frames/000002.png")
    assert log.attempt is None
    log.record_review("Find exit", Review("Left.", ("Exit north.",), (1,)), 1, [USAGE])
    log.record_reconcile(Reconciled(("Exit north.",), 1, None), "", "- Exit north.", [USAGE])
    tasks.edit(1, "Leave")  # the choice keeps the text it was made on
    log.record_orchestration(input, Choice("Again.", 1, ""), None)
    recent = log.recent()[::-1]
    assert [row["event"] for row in recent] == [
        "orchestrator", "attempt_start", "action", "stop", "attempt_end", "review",
        "reconcile", "orchestrator"]
    assert [row["attempt"] for row in recent] == [None, 1, 1, 1, 1, 1, 1, None]
    assert recent[0]["choice"]["task"] == recent[-1]["choice"]["task"] == "Find exit"
    assert recent[5] == {"id": 6, "event": "review", "attempt": 1, "task": "Find exit",
                         "error": None, "progress": "Left.", "learned": ("Exit north.",)}
    assert not {"tokens", "time", "memory", "model"} & {key for row in recent for key in row}


def test_the_feed_shows_how_reconcile_changed_memory(tmp_path):
    log = RunLog(tmp_path / "run", ScriptedModel(), {"kind": "test"})
    before = "## Square\n- Kecleon shop west\n- Well in the middle\n\n## Dungeons\n- A\n- B"
    after = "## Square\n- Kecleon shop east\n- Well in the middle\n\n## Dungeons\n- A\n- B\n- C"
    log.record_reconcile(Reconciled(("East.",), 2, None), before, after, [])
    log.record_reconcile(Reconciled(("Same.",), 3, None), after, after, [])
    unchanged, changed = log.recent()
    assert {"added": 2, "removed": 1, "diff": [
        [[" ", "## Square"], ["-", "- Kecleon shop west"], ["+", "- Kecleon shop east"],
         [" ", "- Well in the middle"]],
        [[" ", "- B"], ["+", "- C"]]]}.items() <= changed.items()
    assert (unchanged["diff"], unchanged["added"], unchanged["removed"]) == ([], 0, 0)


def test_rows_carry_the_attempt_they_belong_to(tmp_path):
    log, actor, session = setup(tmp_path, ScriptedModel())
    log.record_attempt_start(3, "Find exit")
    log.record_turn(*actor.act(session))
    log.record_attempt_end("limit", None, 1, 1, "frames/000001.png")
    log.record_reset("frames/000002.png")
    start, turn, end, reset = turns(tmp_path)
    assert start["event"] == "attempt_start" and start["task"] == "Find exit"
    assert end["event"] == "attempt_end"
    assert {"ended": "limit", "outcome": None, "actions": 1, "limit": 1,
            "screenshot": "frames/000001.png"}.items() <= end.items()
    assert [row["attempt"] for row in (start, turn, end, reset)] == [3, 3, 3, None]


def test_an_attempt_cannot_start_while_one_is_open_or_reuse_its_number(tmp_path):
    log = RunLog(tmp_path / "run", ScriptedModel(), {"kind": "test"})
    log.record_attempt_start(1, "Find exit")
    with pytest.raises(ValueError, match="open"):
        log.record_attempt_start(2, "Find exit")
    log.record_attempt_end("stop", "complete", 0, 5, "frames/000000.png")
    with pytest.raises(ValueError, match="used"):
        log.record_attempt_start(1, "Find exit")


def test_feed_ids_distinguish_stops_from_actions_at_the_same_observation(tmp_path):
    log, actor, session = setup(tmp_path, ScriptedModel(stop=votes(True, True, False)))
    for _ in range(3):
        log.record_turn(*actor.act(session))
    recent = log.recent()
    assert [row["id"] for row in recent] == [3, 2, 1]
    assert [row["event"] for row in recent] == ["action", "stop", "stop"]
    assert len({row["screenshot"] for row in recent}) == 1
    assert all("id" not in row for row in turns(tmp_path))


def test_a_review_row_needs_a_review_or_its_error(tmp_path):
    log = RunLog(tmp_path / "run", ScriptedModel(), {"kind": "test"})
    with pytest.raises(TypeError, match="not a review"):
        log.record_review("Find exit", [], None, ())
    assert turns(tmp_path) == []


def test_review_rows_carry_the_turns_whose_screenshots_the_review_saw(tmp_path):
    log = RunLog(tmp_path / "run", ScriptedModel(), {"kind": "test"})
    log.record_review("Find exit", Review("Left the room.", ("The door is north of the hall.",),
                                          (1, 3)), 7, [USAGE, {}])
    log.record_review("Find exit", ReviewError("TimeoutError: timed out"), 8, [USAGE])
    reviewed, failed = turns(tmp_path)
    assert {"progress": "Left the room.", "shown_turns": [1, 3], "error": None,
            "attempt": 7}.items() <= reviewed.items()
    assert reviewed["learned"] == ["The door is north of the hall."]
    assert reviewed["tokens"] == [TOKENS, None]  # one per response, None when unreported
    assert {"error": "TimeoutError: timed out", "progress": None, "shown_turns": None,
            "learned": None, "attempt": 8, "tokens": [TOKENS]}.items() <= failed.items()


def test_review_rows_log_every_tool_call_with_why_a_rejected_one_failed(tmp_path):
    log = RunLog(tmp_path / "run", ScriptedModel(), {"kind": "test"})
    calls = (ToolCall("screenshots", {"turns": "2, 12"}, "invalid screenshots arguments"),
             ToolCall("screenshots", {"turns": [2, 12]}, None))
    log.record_review("Find exit", Review("Left.", (), (1, 2, 12), calls), 1, ())
    log.record_review("Find exit", ReviewError("TimeoutError: timed out"), 2, ())
    reviewed, failed = turns(tmp_path)
    assert reviewed["tool_calls"] == [
        {"name": "screenshots", "arguments": {"turns": "2, 12"},
         "error": "invalid screenshots arguments"},
        {"name": "screenshots", "arguments": {"turns": [2, 12]}, "error": None}]
    assert failed["tool_calls"] is None


def test_reconcile_rows_carry_the_memory_after_it_its_tokens_and_who_served_it(tmp_path):
    log = RunLog(tmp_path / "run", ScriptedModel(), {"kind": "test"})
    served = {**USAGE, "model": "vendor/reconciler", "provider": "Novita",
              "choices": [{"finish_reason": "stop"}]}
    log.record_reconcile(Reconciled(("The door is north.",), 3, None), "", "## Doors",
                         [served])
    log.record_reconcile(Reconciled(("Locked.",), 4, "TimeoutError: busy", "URLError: down"),
                         "## Doors", "## Doors\n\n## Unreconciled lines\n- (attempt 4) Locked.",
                         [served, None])
    reconciled, failed = turns(tmp_path)
    assert {"event": "reconcile", "attempt": 3, "learned": ["The door is north."], "error": None,
            "retried": None, "tokens": [TOKENS], "model": "vendor/reconciler",
            "provider": "Novita", "finish_reason": "stop",
            "memory": "## Doors"}.items() <= reconciled.items()
    assert {"attempt": 4, "error": "TimeoutError: busy", "retried": "URLError: down",
            "tokens": [TOKENS, None], "model": None, "provider": None,
            "finish_reason": None}.items() <= failed.items()
    assert failed["memory"].endswith("- (attempt 4) Locked.")


def test_orchestrator_rows_carry_the_choice_and_calls_what_it_was_shown(tmp_path):
    log, _, session = setup(tmp_path, ScriptedModel())
    screen = session.last_observation
    input = OrchestratorInput(TaskList(("Find exit",)).tasks, "# Game instructions", "",
                              screen)
    log.record_orchestration(input, Choice("New.", NewTask("Talk to Lombre"), "North."), USAGE)
    log.record_orchestration(input, Choice("Done.", 1, ""), None)
    log.record_orchestration(input, Choice("Nothing left.", None, ""), None)
    log.record_orchestration(input, OrchestratorError("InvalidAnswer: cut off"), None)
    new, listed, end, failed = (row for row in turns(tmp_path) if row["event"] == "orchestrator")
    assert new["choice"] == {"reasoning": "New.", "next": "new", "new": "Talk to Lombre",
                             "guidance": "North."}
    assert (listed["choice"]["next"], end["choice"]["next"]) == (1, None)
    assert {"call": 4, "error": "InvalidAnswer: cut off", "choice": None}.items() <= (
        failed.items())
    calls = rows(tmp_path / "run/orchestrator_calls.jsonl")
    assert [call["call"] for call in calls] == [1, 2, 3, 4]
    assert calls[0] == {"call": 1, "input": render(input), "screenshot": screen.screenshot,
                        "response": USAGE}
