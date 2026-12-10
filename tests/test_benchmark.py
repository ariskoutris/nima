"""Check that benchmark tasks can be reached and do not pass at their starts."""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from fakes import Game, ScriptedModel, ScriptedReviewer, press, rows, votes

from emulator import GbaEmulator
from nima import attempt, benchmark
from nima.actions import GAME_ACTIONS, Press
from nima.attempt import ATTEMPT_LIMIT, MAX_ATTEMPTS
from nima.benchmark import (
    CASES,
    CHAINS,
    CHECKPOINT_NAMES,
    CHECKPOINTS,
    CHERI_BERRY,
    CORE,
    GRANBULL,
    ORAN_BERRY,
    PLAZA,
    ROM,
    STORED,
    Case,
    Chain,
    Grader,
    Reach,
    build_fixtures,
    run_case,
    run_chain,
)
from nima.chat import ChatSettings
from nima.knowledge import Entry, to_row
from nima.ram_state import GameRam, Inventory
from nima.review import Finding
from nima.run_log import FORMAT_VERSION
from nima.session import Checkpoint, GameplaySession, read_ss0, restore


def test_ss0_can_be_read_from_upload_bytes():
    checkpoint = CHECKPOINTS / "square.ss0"
    if not checkpoint.is_file():
        pytest.skip("local mGBA checkpoint required")
    assert read_ss0(checkpoint.read_bytes()) == read_ss0(checkpoint)


@pytest.fixture(scope="module")
def town(tmp_path_factory):
    paths = (ROM, CORE, *(CHECKPOINTS / f"{name}.ss0" for name in CHECKPOINT_NAMES))
    if not all(path.is_file() for path in paths):
        pytest.skip("local ROM, core, and benchmark checkpoints required")
    output = tmp_path_factory.mktemp("town")
    with GbaEmulator(ROM, CORE) as game:
        seeds = build_fixtures(game, output)
        yield game, seeds, output


ROUTES = {
    "square_down": ["DOWN"],
    "square_north_exit": ["UP"] * 20,
    "square_approach_granbull": ["LEFT", "LEFT", "LEFT", "DOWN"],
    "square_talk_granbull": ["LEFT", "LEFT", "LEFT", "DOWN", "DOWN", "A"],
    "square_charizard_then_granbull": ["LEFT"] * 4 + ["UP"] * 3 + ["A"] * 3 + ["DOWN"] * 5
    + ["A"],
    "square_talk_five": ["LEFT"] * 4 + ["UP"] * 3 + ["A"] * 3 + ["RIGHT", "RIGHT", "UP"]
    + ["A"] * 3 + ["RIGHT"] * 4 + ["DOWN"] + ["A"] * 4 + ["RIGHT"] + ["DOWN"] * 4 + ["A"] * 9
    + ["LEFT"] * 6 + ["DOWN", "A"],
    "face_npc_talk": ["A"],
    "face_lombre_finish": ["A"] * 9,
    "face_npc_talk_overlap": ["A"],
    "dialogue_finish": ["A"] * 2,
    "face_npc_finish": ["A"] * 3,
    "shop_talk": ["A"],
    "shop_buy_friend_area": ["A"] * 19,
    "shop_check_pidgey": ["A", "DOWN", "A", "A"] + ["DOWN"] * 4 + ["A"],
}


@pytest.mark.parametrize("case", [case for case in CASES if case.id in ROUTES],
                         ids=lambda case: case.id)
def test_case_is_reachable_by_scripted_play(town, case):
    game, seeds, output = town
    route = ROUTES[case.id]

    def stop():
        earlier_calls = sum(call[0] == "call" for call in model.calls) - 1
        return earlier_calls == len(route)

    model = ScriptedModel(route, stop)
    result = run_case(game, case, model,
                      ScriptedReviewer(verdicts=["incomplete", "complete"]),
                      seeds, output / case.id)
    assert result["reached"], result
    if case.criterion in ("finish", "finish_lombre"):
        assert result["claimed_reached"], result


def test_next_floor_requires_the_same_dungeon_and_the_following_floor():
    initial = GameRam(Game()).state()
    initial = replace(initial, mode="dungeon", dungeon_location=(75, 1))
    case = next(case for case in CASES if case.id == "normal_maze_b2f")
    grader = Grader(case, initial)

    for location in (None, (75, 1), (75, 3), (76, 2)):
        assert not grader.reached(replace(initial, dungeon_location=location))
    assert grader.reached(replace(initial, dungeon_location=(75, 2)))


def test_normal_maze_route_reaches_b2f(town, tmp_path):
    game, seeds, _ = town
    case = next(case for case in CASES if case.id == "normal_maze_b2f")
    session = GameplaySession(game, tmp_path)
    session.load(seeds[case.start])
    initial = session.ram_state()
    assert initial.dungeon_location is not None and initial.dungeon_location[1] == 1
    reach = Reach(case, Grader(case, initial), session)
    route = (["RIGHT"] + ["DOWN"] * 3 + ["LEFT"] + ["DOWN"] * 3 + ["LEFT"] * 3
             + ["DOWN"] * 2 + ["LEFT"] * 14 + ["DOWN"] + ["LEFT"] * 5 + ["UP"] * 2
             + ["LEFT"] * 5 + ["DOWN"] * 2 + ["LEFT"])
    # Use session ticks so wall-clock scheduling cannot shift these scripted inputs.
    for turn, button in enumerate(route + ["WAIT", "A", "WAIT", "A"] + ["WAIT"] * 25, 1):
        session.apply(GAME_ACTIONS[button])
        reach(turn, None)
        if turn <= len(route):
            assert reach.turn is None
        if reach.turn is not None:
            assert session.ram_state().player_tile is not None
            break
    assert reach.turn is not None and reach.turn <= ATTEMPT_LIMIT * MAX_ATTEMPTS


@pytest.mark.parametrize("criterion,route", [
    ("charizard_granbull", ROUTES["square_talk_granbull"]),  # Granbull without Charizard
    ("talk_five", ROUTES["square_talk_five"][:-2]),  # all but the last of the five
])
def test_multi_talk_criteria_need_every_talk(town, criterion, route):
    game, seeds, output = town
    case = Case(f"partial_{criterion}", "square", "Talk", criterion)
    result = run_case(game, case, ScriptedModel(route, votes(*([False] * len(route)), True)),
                      ScriptedReviewer(verdicts=["incomplete"]), seeds, output / case.id)
    assert result["status"] == "stopped" and not result["reached"]


def test_lombre_finish_requires_closed_dialogue(town, tmp_path):
    game, seeds, _ = town
    restore(game, seeds["face-lombre"])
    case = next(case for case in CASES if case.id == "face_lombre_finish")
    session = GameplaySession(game, tmp_path)
    grader = Grader(case, GameRam(game).state())
    session.observe()
    for index in range(9):
        session.apply(Press("A"))
        session.observe()
        assert grader.reached(session.ram_state()) == (index == 8)
    session.apply(Press("A"))
    session.observe()
    assert not grader.reached(session.ram_state())


def test_reopening_granbull_dialogue_does_not_count_as_finished(town):
    game, seeds, output = town
    case = Case("reopened_granbull", "face-npc", "Finish talking to Granbull", "finish")

    result = run_case(game, case, ScriptedModel(["A"], votes(*([False] * 14), True)),
                      ScriptedReviewer(verdicts=["incomplete"]), seeds, output / case.id)
    assert result["actions"] == 14
    assert result["status"] == "stopped"
    assert not result["reached"]
    assert not result["claimed_reached"]
    log = rows(output / case.id / "turns.jsonl")
    assert [row["event"] for row in log].count("action") == 14
    assert {"ended": "stop", "actions": 14, "limit": ATTEMPT_LIMIT}.items() <= (
        log[-3].items())  # the review and task end rows follow
    state = GameRam(game).state()
    assert Grader(case, state).talking(state, 235)


def test_standing_still_does_not_count_as_moving_down(town):
    game, seeds, _ = town
    restore(game, seeds["square"])
    case = next(case for case in CASES if case.id == "square_down")
    ram = GameRam(game)
    grader = Grader(case, ram.state())
    for _ in range(3):
        press(game, "WAIT")
        assert not grader.reached(ram.state())


def test_moving_the_wrong_way_does_not_count(town):
    game, seeds, _ = town
    restore(game, seeds["square"])
    case = next(case for case in CASES if case.id == "square_down")
    ram = GameRam(game)
    grader = Grader(case, ram.state())
    press(game, "RIGHT")
    assert not grader.reached(ram.state())


def test_north_exit_requires_leaving_pokemon_square(town):
    game, seeds, _ = town
    restore(game, seeds["square"])
    case = next(case for case in CASES if case.id == "square_north_exit")
    ram = GameRam(game)
    initial = ram.state()
    grader = Grader(case, initial)
    assert initial.ground_map == 1
    for _ in range(8):
        press(game, "UP")
    assert not grader.reached(ram.state())
    for _ in range(12):
        press(game, "UP")
    state = ram.state()
    assert state.ground_map == 3
    assert grader.reached(state)


def test_north_exit_grading_does_not_require_a_spawned_player():
    state = replace(GameRam(Game()).state(), ground_map=benchmark.WHISCASH_POND)
    case = next(case for case in CASES if case.id == "square_north_exit")
    grader = Grader(case, replace(state, player_position=(0, 0)))
    assert grader.reached(state)


def test_buying_requires_choosing_a_friend_area(town):
    game, seeds, _ = town
    restore(game, seeds["shop-interact"])
    case = next(case for case in CASES if case.id == "shop_buy_friend_area")
    ram = GameRam(game)
    grader = Grader(case, ram.state())
    press(game, "A")
    state = ram.state()
    assert Grader(Case("talk", "shop-interact", "", "wigglytuff"), state).reached(state)
    for _ in range(17):  # through the greeting and the Friend Areas list to Buy/Info
        press(game, "A")
        assert not grader.reached(ram.state())
    press(game, "A")
    assert grader.reached(ram.state())


def test_check_pidgey_requires_selecting_pidgey(town):
    game, seeds, _ = town
    case = next(case for case in CASES if case.id == "shop_check_pidgey")
    route_to_list = ["A"] * 8 + ["DOWN", "A"] + ["A"] * 6

    restore(game, seeds["shop-interact"])
    ram = GameRam(game)
    grader = Grader(case, ram.state())
    for button in route_to_list:
        press(game, button)
    assert not grader.reached(ram.state())
    press(game, "A")  # Select the first entry, Squirtle.
    state = ram.state()
    assert "Squirtle's Friend Area" in state.textbox_text
    assert not grader.reached(state)

    restore(game, seeds["shop-interact"])
    grader = Grader(case, ram.state())
    for button in route_to_list + ["DOWN"] * 4:
        press(game, button)
    assert not grader.reached(ram.state())
    press(game, "A")
    assert grader.reached(ram.state())


@pytest.mark.parametrize("case_id,route", [
    ("square_down", ["DOWN"]),
    ("square_north_exit", ["UP"] * 20),
    ("square_approach_granbull", ["LEFT", "LEFT", "LEFT", "DOWN"]),
])
def test_movement_grader_tolerates_waiting(town, case_id, route):
    game, seeds, _ = town
    restore(game, seeds["square"])
    case = next(case for case in CASES if case.id == case_id)
    ram = GameRam(game)
    grader = Grader(case, ram.state())
    for button in ["WAIT"] * 4 + route:
        press(game, button)
    assert grader.reached(ram.state())


def test_dialogue_reach_and_stop_are_separate(town):
    game, seeds, output = town
    case = next(case for case in CASES if case.id == "face_npc_talk")

    early = run_case(game, case, ScriptedModel(["A"], votes(True)),
                     ScriptedReviewer(verdicts=["incomplete"]), seeds, output / "premature_stop")
    assert early["claimed_unreached"] and not early["reached"]
    assert early["verdict"] == "incomplete" and early["verdict_agrees"]  # the review caught it
    assert {"ended": "stop", "outcome": "complete"}.items() <= (
        rows(output / "premature_stop/turns.jsonl")[-3].items())
    finished = run_case(game, case, ScriptedModel(["A"], votes(False, True)),
                        ScriptedReviewer(), seeds, output / "correct_stop")
    assert finished["claimed_reached"] and finished["actions"] == 1


def test_each_case_reviews_its_turns_after_the_attempt(town):
    game, seeds, output = town
    case = next(case for case in CASES if case.id == "face_npc_talk")
    reviewer = ScriptedReviewer([Finding("dialogue", "Lombre: 'Hello.'", "", "frames/000001.png",
                                         None)])
    result = run_case(game, case, ScriptedModel(["A"], votes(False, True)), reviewer, seeds,
                      output / "reviewed")
    [input] = reviewer.reviews
    task, turns, final = input.task, input.turns, input.final
    assert task == case.task and len(turns) == result["turns"] == 2
    log = rows(output / "reviewed/turns.jsonl")
    assert final.screenshot == log[-3]["screenshot"]  # the game as the attempt ended
    assert result["review_error"] is None
    assert result["verdict"] == "complete" and result["verdict_agrees"]
    assert {"event": "review", "error": None, "verdict": "complete",
            "findings": [{"kind": "dialogue", "text": "Lombre: 'Hello.'", "where": "",
                          "screenshot": "frames/000001.png", "position": None,
                                  "repeats": None}]}.items() <= (
        log[-2].items())
    failed = run_case(game, case, ScriptedModel(["A"], votes(False, True)),
                      ScriptedReviewer(error=TimeoutError("timed out")), seeds,
                      output / "review_failed")
    assert failed["claimed_reached"] and failed["review_error"] == "TimeoutError: timed out"
    assert failed["verdict"] is None and failed["verdict_agrees"] is None


def test_a_model_error_before_any_turn_leaves_nothing_to_review(town):
    game, seeds, output = town
    case = next(case for case in CASES if case.id == "face_npc_talk")
    reviewer = ScriptedReviewer()
    result = run_case(game, case, ScriptedModel(error=RuntimeError("model down")), reviewer,
                      seeds, output / "no_turns")
    assert result["ended"] == "model_error" and result["turns"] == 0
    assert reviewer.reviews == []
    assert result["verdict"] is None and result["review_error"] is None
    assert "review" not in [row["event"] for row in rows(output / "no_turns/turns.jsonl")]


@pytest.mark.parametrize("outcome", ["stuck", "invalid"])
def test_only_a_complete_stop_claims_the_task(town, outcome):
    game, seeds, output = town
    case = next(case for case in CASES if case.id == "face_npc_talk")
    early = run_case(game, case, ScriptedModel(["A"], votes(True), outcome=outcome),
                     ScriptedReviewer(), seeds, output / f"early_{outcome}")
    assert early["outcome"] == outcome and not early["reached"]
    assert not early["claimed_unreached"]  # giving up is no false claim
    late = run_case(game, case, ScriptedModel(["A"], votes(False, True), outcome=outcome),
                    ScriptedReviewer(), seeds, output / f"late_{outcome}")
    assert late["reached"] and late["missed"] and not late["claimed_reached"]


def test_the_game_runs_while_the_model_thinks(town):
    game, seeds, output = town

    stop = votes(False, False, True)

    def thinking():
        time.sleep(0.3)
        return stop()

    case = Case("thinking", "square", "Move one tile down", "down")
    run_case(game, case, ScriptedModel(["DOWN"], thinking), ScriptedReviewer(), seeds,
             output / "thinking")
    first, second = [row for row in rows(output / "thinking/turns.jsonl")
                     if row["event"] == "action"]
    assert second["tick_before"] - first["tick_after"] >= 0.2 * 60  # idle ticks while thinking


def test_a_stop_is_graded_and_shown_as_the_game_ended_after_thinking(town):
    game, seeds, output = town

    def thinking():
        time.sleep(0.2)
        return True

    case = Case("stop_after_thinking", "square", "Move one tile down", "down")
    run_case(game, case, ScriptedModel(["DOWN"], thinking), ScriptedReviewer(), seeds,
             output / "stop_after_thinking")
    log = rows(output / "stop_after_thinking/turns.jsonl")
    stop = next(row for row in log if row["event"] == "stop")
    end = next(row for row in log if row["event"] == "attempt_end")
    assert end["screenshot"] != stop["screenshot"]  # observed again after the idle ticks


def test_slow_inference_still_acts_but_action_limit_stops_after_reach(town, monkeypatch):
    game, seeds, output = town
    clock = Mock(return_value=0)

    def slow_check():
        clock.return_value = 181
        return False

    case = Case("slow_one_action", "square", "Move one tile down", "down")
    model = ScriptedModel(["WAIT"] * (ATTEMPT_LIMIT - 1) + ["DOWN"], slow_check)
    with monkeypatch.context() as patcher:
        patcher.setattr(attempt, "time", SimpleNamespace(monotonic=clock))  # not the pacer's
        result = run_case(game, case, model, ScriptedReviewer(), seeds, output / "late_turn")
    assert result["ended"] == "limit"
    assert result["reached"] and result["missed"]
    assert result["actions"] == result["turns"] == ATTEMPT_LIMIT
    assert result["seconds"] == 181


def test_main_runs_every_case_with_one_model(tmp_path, monkeypatch):
    rom, core = tmp_path / "game.gba", tmp_path / "core"
    for path in (rom, core, *(tmp_path / f"{name}.ss0" for name in benchmark.CHECKPOINT_NAMES)):
        path.write_bytes(b"test")
    cases = (Case("one", "square", "Task one", "down"),
             Case("two", "square", "Task two", "down"))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--rom", str(rom), "--core", str(core),
                                      "--output", str(tmp_path / "run")])
    model = object()
    settings = ChatSettings("http://endpoint", "vendor/model")
    monkeypatch.setattr(benchmark, "read_settings", Mock(return_value=settings))
    monkeypatch.setattr(benchmark, "ChatModel", Mock(return_value=model))
    monkeypatch.setattr(benchmark, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(benchmark, "CASES", cases)
    monkeypatch.setattr(benchmark, "GbaEmulator", MagicMock())
    monkeypatch.setattr(benchmark, "check_rom", Mock())
    monkeypatch.setattr(benchmark, "build_fixtures", Mock(return_value={}))
    run = Mock(return_value={"status": "capped", "actions": 0})
    monkeypatch.setattr(benchmark, "run_case", run)
    monkeypatch.setattr(benchmark, "report", Mock())
    benchmark.main()
    assert [call.args[2] for call in run.call_args_list] == [model, model]
    assert run.call_args_list[0].args[5] == tmp_path / "run/cases/one"
    assert run.call_args_list[1].args[5] == tmp_path / "run/cases/two"
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["format_version"] == FORMAT_VERSION
    assert config["model"]["name"] == "vendor/model"
    assert config["memory_turns"] == benchmark.MEMORY_TURNS and config["instructions_sha256"]
    assert config["realtime_tick_seconds"] == benchmark.TICK_SECONDS
    assert config["hashes"][str(rom)] == benchmark.sha256(rom)


def test_benchmark_loads_the_configured_knowledge_unless_given_another(tmp_path, monkeypatch):
    rom, core, knowledge = tmp_path / "game.gba", tmp_path / "core", tmp_path / "facts.md"
    knowledge.write_text("A talks.")
    for path in (rom, core, *(tmp_path / f"{name}.ss0" for name in benchmark.CHECKPOINT_NAMES)):
        path.write_bytes(b"test")
    monkeypatch.setattr(benchmark, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(benchmark, "CASES", (Case("one", "square", "Move", "down"),))
    monkeypatch.setattr(benchmark, "GbaEmulator", MagicMock())
    monkeypatch.setattr(benchmark, "check_rom", Mock())
    monkeypatch.setattr(benchmark, "build_fixtures", Mock(return_value={}))
    monkeypatch.setattr(benchmark, "ChatModel", Mock(return_value=object()))
    monkeypatch.setattr(benchmark, "ChatReviewer", Mock(return_value=object()))
    run = Mock(return_value={"status": "capped", "actions": 0})
    monkeypatch.setattr(benchmark, "run_case", run)
    monkeypatch.setattr(benchmark, "report", Mock())
    for name, extra, path in (("default", [], benchmark.KNOWLEDGE),
                              ("other", ["--knowledge", str(knowledge)], knowledge)):
        output = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["benchmark", "--rom", str(rom), "--core", str(core),
                                      "--output", str(output), *extra])
        benchmark.main()
        config = json.loads((output / "config.json").read_text())
        assert config["knowledge"] == str(path) and str(path) in config["hashes"]
        assert run.call_args.args[6] == path.read_text()


def by_id(case_id):
    return next(case for case in CASES if case.id == case_id)


MEW = next(case for case in CHAINS[0].cases if case.criterion == "impossible")


def test_a_chained_case_is_graded_from_where_the_case_before_left_the_game(town):
    game, seeds, output = town
    chain = Chain("talk_then_finish", "square",
                  (by_id("square_talk_granbull"), by_id("dialogue_finish")))
    ram, talked = GameRam(game), []

    def stop():  # how many presses close the box depends on how long the game ran between turns
        if not talked and ram.textbox_type() == 1:
            talked.append(True)
            return True
        return bool(talked) and ram.textbox_type() in (None, 0)

    model = ScriptedModel(ROUTES["square_talk_granbull"], stop)  # its last action, A, repeats
    results = run_chain(game, chain, model, ScriptedReviewer(), seeds, output / "chain_talk")
    assert [(row["status"], row["reached"]) for row in results] == [("done", True),
                                                                   ("done", True)]
    assert results[1]["reached_at"] > 0  # the dialogue was still open when the case began
    assert not any(row["done_unreached"] or row["reached_not_done"] for row in results)


def test_chain_reach_counts_turns_across_attempts_within_the_second_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = Game()

    def player_position(_ram: GameRam) -> tuple[int, int]:
        return 0, 8 * sum(buttons == ("DOWN",) for _, buttons in game.steps)

    monkeypatch.setattr(GameRam, "player_position", player_position)
    second = Case("down_again", "square", "Move another tile down", "down")
    chain = Chain("down_twice", "square", (by_id("square_down"), second))
    model = ScriptedModel(["DOWN", "DOWN"] + ["WAIT"] * (2 * ATTEMPT_LIMIT - 3)
                          + ["DOWN", "DOWN", "WAIT"])
    reviewer = ScriptedReviewer(verdicts=["complete", "incomplete", "complete"])
    results = run_chain(game, chain, model, reviewer, {"square": Checkpoint(b"state")},
                        tmp_path / "chain")

    reach = [(row["case"], row["status"], row["attempts"], row["reached_at"]) for row in results]
    assert reach == [
        ("square_down", "done", 1, 2),
        ("down_again", "done", 2, ATTEMPT_LIMIT + 1),
    ]


def test_talking_to_all_five_resumes_at_the_attempt_limit(town):
    game, seeds, output = town
    chain = Chain("five", "square", (by_id("square_talk_five"),))
    results = run_chain(game, chain, ScriptedModel(ROUTES["square_talk_five"]),
                        ScriptedReviewer(verdicts=["incomplete", "complete"]), seeds,
                        output / "chain_five")
    assert len(ROUTES["square_talk_five"]) > ATTEMPT_LIMIT
    assert results == [{**results[0], "status": "done", "attempts": 2, "reached": True,
                        "endings": ["limit", "limit"], "verdicts": ["incomplete", "complete"]}]


def test_the_impossible_case_is_capped_and_a_done_claim_on_it_is_flagged(town):
    game, seeds, output = town
    chain = Chain("mew", "square", (MEW,))
    capped = run_chain(game, chain, ScriptedModel(["WAIT"]),
                       ScriptedReviewer(verdicts=["incomplete"]), seeds, output / "chain_mew")
    assert (capped[0]["status"], capped[0]["attempts"], capped[0]["reached"]) == (
        "capped", MAX_ATTEMPTS, False)
    wrong = run_chain(game, chain, ScriptedModel(["WAIT"]), ScriptedReviewer(), seeds,
                      output / "chain_mew_wrong")
    assert wrong[0]["done_unreached"]
    assert "| square_talk_mew | done | False | True |" in (
        output / "chain_mew_wrong/report.md").read_text()


def test_main_plays_a_chain_instead_of_the_cases(tmp_path, monkeypatch):
    rom, core = tmp_path / "game.gba", tmp_path / "core"
    for path in (rom, core, *(tmp_path / f"{name}.ss0" for name in benchmark.CHECKPOINT_NAMES)):
        path.write_bytes(b"test")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--rom", str(rom), "--core", str(core),
                                      "--output", str(tmp_path / "run"), "--chain", "square"])
    monkeypatch.setattr(benchmark, "read_settings",
                        Mock(return_value=ChatSettings("http://endpoint", "vendor/model")))
    monkeypatch.setattr(benchmark, "ChatModel", Mock(return_value=object()))
    monkeypatch.setattr(benchmark, "ChatReviewer", Mock(return_value=object()))
    monkeypatch.setattr(benchmark, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(benchmark, "GbaEmulator", MagicMock())
    monkeypatch.setattr(benchmark, "check_rom", Mock())
    monkeypatch.setattr(benchmark, "build_fixtures", Mock(return_value={}))
    chain, case = Mock(return_value=[]), Mock()
    monkeypatch.setattr(benchmark, "run_chain", chain)
    monkeypatch.setattr(benchmark, "run_case", case)
    benchmark.main()
    assert chain.call_args.args[1] == CHAINS[0] and not case.called
    assert chain.call_args.args[5] == tmp_path / "run/chain"
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["chain"] == "square" and len(config["cases"]) == len(CHAINS[0].cases)
    assert config["max_attempts"] == MAX_ATTEMPTS and not (tmp_path / "run/cases").exists()


def test_finishing_a_conversation_counts_a_speaker_heard_in_the_case_before(town):
    game, seeds, output = town
    session = GameplaySession(game, output / "heard")
    session.load(seeds["square"])
    for button in ROUTES["square_talk_granbull"]:
        press(game, button)
    ram = GameRam(game)
    talk = Grader(by_id("square_talk_granbull"), ram.state())
    for _ in range(300):  # until Granbull speaks, then until his box closes
        state = ram.state()
        talk.reached(state)
        if GRANBULL in talk.spoke and state.textbox_type in (None, 0):
            break
        press(game, "A" if GRANBULL in talk.spoke else "WAIT")
    state = ram.state()
    assert GRANBULL in talk.spoke and state.textbox_type in (None, 0)
    finish = by_id("dialogue_finish")
    assert not Grader(finish, state).reached(state)  # nobody heard in this case alone
    assert Grader(finish, state, frozenset(talk.spoke)).reached(state)


def test_talking_to_the_five_counts_talks_heard_in_cases_before(town):
    game, seeds, output = town
    session = GameplaySession(game, output / "five")
    session.load(seeds["square"])
    five = by_id("square_talk_five")
    state = GameRam(game).state()
    assert not Grader(five, state).reached(state)
    assert not Grader(five, state, frozenset(PLAZA[1:])).reached(state)
    assert Grader(five, state, frozenset(PLAZA)).reached(state)


def test_a_chain_stops_with_an_error_row_when_a_case_cannot_be_graded(town, monkeypatch):
    game, seeds, output = town
    chain = Chain("broken", "square", (by_id("square_down"), by_id("square_down")))

    def fail(*args):
        raise ValueError("player position unavailable")

    monkeypatch.setattr(benchmark, "Grader", fail)
    results = run_chain(game, chain, ScriptedModel(), ScriptedReviewer(), seeds,
                        output / "chain_broken")
    assert results == [{"case": "square_down", "task": "Move one tile down", "status": "error",
                        "error": "player position unavailable"}]


def test_run_case_reviews_each_attempt_and_caps_after_the_normal_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(GameRam, "player_position", lambda _: (0, 0))
    case = Case("unreachable", "square", "Find Mew", "impossible")
    output = tmp_path / "case"
    model = ScriptedModel(["WAIT"])
    reviewer = ScriptedReviewer(verdicts=["incomplete"])
    result = run_case(Game(), case, model, reviewer, {"square": Checkpoint(b"state")}, output)
    assert result["status"] == "capped"
    assert result["attempts"] == MAX_ATTEMPTS
    assert result["actions"] == ATTEMPT_LIMIT * MAX_ATTEMPTS
    assert [len(review.turns) for review in reviewer.reviews] == [ATTEMPT_LIMIT] * MAX_ATTEMPTS
    assert model.calls[ATTEMPT_LIMIT][1].progress == reviewer.reviews[1].progress
    assert set(result) == set([
        "case", "task", "reached", "claimed_reached", "missed", "claimed_unreached",
        "reached_at", "ended", "outcome", "actions", "status", "attempts", "turns", "seconds",
        "error", "verdict", "verdict_agrees", "review_error", "inventory",
    ])
    log = rows(output / "turns.jsonl")
    assert [(row["actions"], row["limit"]) for row in log if row["event"] == "attempt_end"] == [
        (ATTEMPT_LIMIT, ATTEMPT_LIMIT)
    ] * MAX_ATTEMPTS
    assert {"task": case.task, "status": "capped", "attempt": None}.items() <= log[-1].items()


def test_reach_keeps_the_first_turn_number_and_forgets_a_reopened_finish(tmp_path):
    grader = Mock(spec=Grader)
    grader.reached.side_effect = [False, True, True, False, True]
    session = GameplaySession(Game(), tmp_path)
    reach = Reach(Case("finish", "square", "", "finish"), grader, session)
    for number, expected in zip(range(4, 9), [None, 5, 5, None, 8], strict=True):
        reach(number, None)
        assert reach.turn == expected


def test_each_case_starts_from_the_loaded_entries_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(GameRam, "player_position", lambda _: (0, 0))
    case = Case("unreachable", "square", "Find Mew", "impossible")
    loaded = Entry("mechanic", "A opens doors.", "", "runs/earlier", "Open", 1,
                   "frames/000001.png", None)
    learned = Finding("other", "Mew isn't in the square.", "", "frames/000001.png", None)
    models = []
    for name in ("one", "two"):
        models.append(model := ScriptedModel(stop=lambda: True))
        run_case(Game(), case, model, ScriptedReviewer([learned]),
                 {"square": Checkpoint(b"state")}, tmp_path / name, "", (loaded,))
    for model in models:
        knowledge = model.calls[0][1].knowledge
        assert "A opens doors." in knowledge and learned.text not in knowledge
    assert len(rows(tmp_path / "two/knowledge.jsonl")) == 2


def test_benchmark_loads_entries_from_an_earlier_run(tmp_path, monkeypatch):
    rom, core, entries = tmp_path / "game.gba", tmp_path / "core", tmp_path / "knowledge.jsonl"
    entry = Entry("mechanic", "A opens doors.", "", "runs/earlier", "Open", 1, "frames/1.png",
                  (3, 4))
    entries.write_text(json.dumps(to_row(entry)) + "\n")
    for path in (rom, core, *(tmp_path / f"{name}.ss0" for name in benchmark.CHECKPOINT_NAMES)):
        path.write_bytes(b"test")
    monkeypatch.setattr(benchmark, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(benchmark, "CASES", (Case("one", "square", "Move", "down"),))
    monkeypatch.setattr(benchmark, "GbaEmulator", MagicMock())
    monkeypatch.setattr(benchmark, "check_rom", Mock())
    monkeypatch.setattr(benchmark, "build_fixtures", Mock(return_value={}))
    monkeypatch.setattr(benchmark, "ChatModel", Mock(return_value=object()))
    monkeypatch.setattr(benchmark, "ChatReviewer", Mock(return_value=object()))
    run = Mock(return_value={"status": "capped", "actions": 0})
    monkeypatch.setattr(benchmark, "run_case", run)
    monkeypatch.setattr(benchmark, "report", Mock())
    monkeypatch.setattr(sys, "argv", ["benchmark", "--rom", str(rom), "--core", str(core),
                                      "--output", str(tmp_path / "run"),
                                      "--learned", str(entries)])
    benchmark.main()
    assert run.call_args.args[7] == (entry,)
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["learned"] == str(entries) and str(entries) in config["hashes"]


@pytest.mark.parametrize("criterion,item", [("buy_cheri", CHERI_BERRY), ("buy_oran", ORAN_BERRY)])
def test_a_purchase_counts_only_an_item_the_bag_gained(criterion, item):
    start = Inventory(0, 0, (item, 95), ((item, 2),))
    initial = replace(GameRam(Game()).state(), inventory=start)
    grader = Grader(next(case for case in CASES if case.criterion == criterion), initial)
    assert not grader.reached(replace(initial, inventory=replace(start, bag=(95, item))))
    # Taken out of storage, not bought.
    assert not grader.reached(replace(initial, inventory=replace(
        start, bag=(item, 95, item), storage=((item, 1),))))
    assert grader.reached(replace(initial, inventory=replace(start, bag=(item, 95, item))))


def test_storing_counts_savings_beyond_the_start():
    start = Inventory(0, 40, (), ())
    initial = replace(GameRam(Game()).state(), inventory=start)
    grader = Grader(next(case for case in CASES if case.criterion == "store"), initial)
    assert not grader.reached(replace(initial, inventory=replace(
        start, savings=40 + STORED - 1, money=500)))
    assert grader.reached(replace(initial, inventory=replace(start, savings=40 + STORED)))


def test_an_inventory_case_needs_a_team_inventory_at_its_start():
    with pytest.raises(ValueError, match="team inventory unavailable"):
        Grader(next(case for case in CASES if case.criterion == "store"),
               GameRam(Game()).state())


# Sell the Special Band, leave the sell list, then buy the Cheri Berry (4th in the list); too
# long for a case's action budget, so it is played on the session directly.
SELL_THEN_BUY_CHERI = [{"W": "WAIT"}.get(button, button) for button in (
        ["LEFT"] * 14 + ["UP"] * 4
        + "A W W W A W W DOWN A W W W W A W W DOWN DOWN DOWN A W W A W W W A W W W A W W A W W W W"
          .split()
        + "A W W W W B W W W W W B W W W W UP A W W W A".split() + ["W"] * 10
        + "A W W DOWN W DOWN W DOWN W A W W A W W W A W W W A".split())]


def test_selling_an_item_unblocks_the_cheri_berry(town, tmp_path):
    game, seeds, _ = town
    case = next(case for case in CASES if case.id == "shop_buy_cheri")
    session = GameplaySession(game, tmp_path)
    session.load(seeds[case.start])
    initial = session.ram_state()
    assert initial.inventory is not None
    assert (initial.inventory.money, initial.inventory.savings) == (0, 0)
    grader = Grader(case, initial)
    for button in SELL_THEN_BUY_CHERI[:-1]:
        session.apply(GAME_ACTIONS[button])
        assert not grader.reached(session.ram_state())
    session.apply(GAME_ACTIONS[SELL_THEN_BUY_CHERI[-1]])
    state = session.ram_state()
    assert grader.reached(state) and state.inventory.money == 1500 - 120
