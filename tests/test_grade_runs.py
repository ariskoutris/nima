"""Test offline grading of synthetic task-list logs."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from nima.benchmark import CASES, CHAINS, CHERI_BERRY, GRANBULL, PLAZA, STORED
from nima.ram_state import GroundCharacter, Inventory, RamState, TeamMember
from scripts.grade_runs import decode_snapshot, grade_run, main

TASKS = {case.id: case.task for case in CASES}
SQUARE = next(chain for chain in CHAINS if chain.id == "square")
BUY = TASKS["shop_buy_cheri"]
STORE = TASKS["bank_store"]
INVENTORY = Inventory(200, 20, (1,), ((2, 3),))
START = RamState(
    mode="ground", textbox_type=None, text_printing=False, speaker_species=None,
    player_position=(30, 40), player_tile=None, player_direction="south", textbox_text="",
    ground_map=1, characters=(GroundCharacter(GRANBULL, (30, 56), "north"),),
    dungeon_location=None, team=(), inventory=INVENTORY,
)


def _talk(species: int) -> RamState:
    return replace(START, speaker_species=species, textbox_type=1)


def _run(path: Path, tasks: list[str], *attempts: tuple[str, list[RamState]]) -> Path:
    path.mkdir(exist_ok=True)
    config = {"format_version": 46, "run": {"tasks": tasks}}
    (path / "config.json").write_text(json.dumps(config))
    turn = 0
    with (path / "turns.jsonl").open("w") as turns, (path / "ram.jsonl").open("w") as ram:
        for number, (task, states) in enumerate(attempts, 1):
            start = {"event": "attempt_start", "attempt": number, "task": task}
            print(json.dumps(start), file=turns)
            for index, state in enumerate(states):
                ended = "stop" if index == len(states) - 1 else None
                print(json.dumps({"attempt": number, "after_turn": turn, "ended": ended,
                                  "state": asdict(state)}), file=ram)
                if ended is None:
                    turn += 1
                    print(json.dumps({"event": "turn", "turn": turn}), file=turns)
    return path


def test_a_logged_ram_state_decodes_to_the_state_it_was() -> None:
    state = replace(START, player_tile=(4, 5), dungeon_location=(6, 1),
                    team=(TeamMember(GRANBULL, (4, 5), 30, 34, True),))
    row = {"attempt": 1, "after_turn": 0, "ended": None, "state": asdict(state)}
    assert decode_snapshot(json.loads(json.dumps(row))).state == state


def test_buy_in_own_attempt_and_store_during_buy(tmp_path: Path) -> None:
    bought = replace(START, inventory=replace(INVENTORY, bag=(1, CHERI_BERRY)))
    stored = replace(bought, inventory=replace(bought.inventory, savings=20 + STORED))
    run = _run(tmp_path, [f" {BUY}", STORE], (BUY, [START, bought]), (BUY, [bought, stored]),
               ("Sell | item", [stored, stored]))
    main([str(run)])
    report = json.loads((run / "grades.json").read_text())
    buy, store = report["grades"]
    assert buy == {
        "case": "shop_buy_cheri", "task": BUY, "attempts": 2, "reached": True, "final": True,
        "first_reached_at": {"attempt": 1, "after_turn": 1, "task": BUY, "own_task": True},
    }
    assert store["case"] == "bank_store"
    assert store["attempts"] == 0
    assert store["reached"] and store["final"]
    assert store["first_reached_at"] == {
        "attempt": 2, "after_turn": 2, "task": BUY, "own_task": False,
    }
    assert report["ungraded"] == [{"task": "Sell | item", "reason": "no benchmark case"}]


def test_chain_hears_speakers_across_attempts_and_keeps_first_finish(tmp_path: Path) -> None:
    tasks = [case.task for case in SQUARE.cases]
    run = _run(tmp_path, tasks, (tasks[0], [_talk(GRANBULL), START]),
               (tasks[2], [_talk(species) for species in PLAZA[:-1]]))
    talk, finish, five, exit_square, mew = grade_run(run).grades
    assert talk.first_reached_at.after_turn == 0
    assert finish.reached and not finish.final
    assert finish.first_reached_at.attempt == 1
    assert finish.first_reached_at.after_turn == 1
    assert five.reached and five.final
    assert five.first_reached_at.attempt == 2
    assert five.first_reached_at.after_turn == 4
    assert not exit_square.reached and exit_square.first_reached_at is None
    assert mew.case == "square_talk_mew"
    assert mew.reached == "impossible" and mew.first_reached_at is None and mew.final is None


def test_summary_counts_runs_with_each_case(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    mew = SQUARE.cases[-1].task
    stored = replace(START, inventory=replace(INVENTORY, savings=120))
    a = _run(tmp_path / "a", [mew], (STORE, [START, stored]))
    b = _run(tmp_path / "b", [STORE, BUY], ("Sell | item", [START, START]))
    output = tmp_path / "reports"
    main([str(a), str(b), "--output", str(output)])
    for run in (a, b):
        assert (output / run.name / "grades.json").is_file()
        assert not (run / "grades.json").exists()
    tables, summary = capsys.readouterr().out.split("## Summary")
    assert "## a" in tables and "## b" in tables
    assert r"| ungraded | Sell \| item | - | no benchmark case |" in tables
    assert "| bank_store | 1/2 |" in summary
    assert "| shop_buy_cheri | 0/1 |" in summary
    assert "| square_talk_mew | impossible |" in summary


def test_a_run_without_its_ram_log_is_named_in_the_error(tmp_path: Path,
                                                         capsys: pytest.CaptureFixture) -> None:
    run = tmp_path / "early-run"
    run.mkdir()
    with pytest.raises(SystemExit):
        main([str(run)])
    assert "early-run/ram.jsonl" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["{", "[]", "unknown attempt", "bad pair", "bad type"])
def test_an_invalid_ram_row_is_named_by_its_line(tmp_path: Path, bad: str) -> None:
    run = _run(tmp_path, [BUY], (BUY, [START, START]))
    path = run / "ram.jsonl"
    first, last = path.read_text().splitlines()
    row = json.loads(last)
    if bad == "unknown attempt":
        row["attempt"] = 2
    elif bad == "bad pair":
        row["state"]["characters"][0]["position"] = [1]
    elif bad == "bad type":
        row["state"]["inventory"]["bag"] = [True]
    path.write_text(first + "\n" + (bad if bad in ("{", "[]") else json.dumps(row)))
    with pytest.raises(ValueError, match=r"ram.jsonl line 2"):
        grade_run(run)


def test_a_case_whose_grader_cannot_start_is_ungraded_with_why(tmp_path: Path) -> None:
    maze = next(case for case in CASES if case.criterion == "next_floor").task
    run = _run(tmp_path, [maze, BUY], (BUY, [START, START]))
    report = grade_run(run)
    assert [grade.case for grade in report.grades] == ["shop_buy_cheri"]
    [ungraded] = report.ungraded
    assert ungraded.task == maze and "dungeon location unavailable" in ungraded.reason


def test_a_run_from_before_the_ram_log_is_refused(tmp_path: Path) -> None:
    run = _run(tmp_path, [BUY], (BUY, [START, START]))
    (run / "config.json").write_text(json.dumps({"format_version": 45}))
    with pytest.raises(ValueError, match="format_version"):
        grade_run(run)
