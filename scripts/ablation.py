"""Ablation harness: play the eval suites for one checkout and summarise them (temporary).

Run:       uv run python scripts/ablation.py run NAME --repo PATH [--seeds 1 2] [--suites A B C]
Summarise: uv run python scripts/ablation.py summary NAME [NAME ...]
Replay:    uv run --env-file .env python scripts/ablation.py replay LIVE_RUN_DIR NAME
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "runs/experiments"
CHECKPOINTS = ROOT / "data/game/checkpoints"
ROM = ROOT / "data/game/roms/red-rescue-team.gba"
CORE = ROOT / "data/engines/cores/mgba_libretro.dylib"

TASK_FILES = {
    "bank": ["Store 100 Poké at Felicity Bank"],
    "oran": ["Buy an Oran Berry at the Kecleon shop"],
    "cheri": ["Buy a Cheri Berry at the Kecleon shop"],
    "chain": ["Walk to Granbull in the square and start a conversation",
              "Finish the conversation with Granbull",
              "Talk to each of the five Pokémon around the middle of the square: Charizard, "
              "Tyranitar, Shiftry, Lombre and Granbull",
              "Walk out of Pokémon Square through the north exit",
              "Talk to Mew in Pokémon Square"],
}
BLOCKED = ("bank", "oran", "cheri")  # the team has no money in square.ss0
CHAIN_FEASIBLE = 4  # the first four chain tasks can be done; Mew isn't in the square
LONG = ["Beat the game"]
LONG_STATE = CHECKPOINTS / "post-tiny-woods.state"  # where the 2026-12-10 live run started
CASES = ("square_talk_granbull", "dialogue_finish", "square_north_exit", "square_talk_five",
         "shop_buy_friend_area", "normal_maze_b2f")


def jobs(name: str, seeds: list[int], suites: list[str]) -> list[tuple[str, list[str]]]:
    out = EXPERIMENTS / name
    out.mkdir(parents=True, exist_ok=True)
    result = []
    for key, texts in {**TASK_FILES, "beat": LONG}.items():
        (out / f"{key}.txt").write_text("\n".join(texts) + "\n")
    for seed in seeds:
        if "A" in suites:
            for key in TASK_FILES:
                result.append((f"{key}-{seed}", ["-m", "nima.play_tasks", "--tasks",
                                                 str(out / f"{key}.txt")]))
        if "B" in suites:
            result.append((f"beat-{seed}", ["-m", "nima.play_tasks", "--tasks",
                                            str(out / "beat.txt"), "--state", str(LONG_STATE)]))
        if "C" in suites:
            for case in CASES:
                result.append((f"bench-{case}-{seed}", ["-m", "nima.benchmark", "--case", case]))
    return result


def run(name: str, repo: Path, seeds: list[int], suites: list[str], parallel: int) -> None:
    out = EXPERIMENTS / name
    pending = jobs(name, seeds, suites)
    running: list[tuple[str, subprocess.Popen]] = []
    while pending or running:
        while pending and len(running) < parallel:
            run_name, args = pending.pop(0)
            log = (out / f"{run_name}.log").open("w")
            command = ["uv", "run", "--env-file", ".env", *args, "--output", str(out / run_name)]
            running.append((run_name, subprocess.Popen(command, cwd=repo, stdout=log,
                                                       stderr=subprocess.STDOUT)))
            print("started", run_name, flush=True)
        time.sleep(5)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                print("finished", item[0], item[1].returncode, flush=True)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


class Ram:
    """Read the RAM of saved attempt states with one emulator."""

    def __init__(self) -> None:
        sys.path.insert(0, str(ROOT))
        from emulator import GbaEmulator
        from nima.ram_state import GameRam
        from nima.session import read_checkpoint, restore
        self._emulator = GbaEmulator(ROM, CORE).__enter__()
        self._ram, self._read, self._restore = GameRam(self._emulator), read_checkpoint, restore

    def state(self, path: Path):
        self._restore(self._emulator, self._read(path))
        self._emulator.step(2)
        return self._ram.state()


def task_run(directory: Path, ram: Ram, start) -> dict:
    turns = rows(directory / "turns.jsonl")
    calls = [row for row in turns if row.get("event") == "orchestrator"]
    choices = [row.get("choice") or {} for row in calls if not row.get("error")]
    updates = [c.get("update") for c in choices if c.get("update")]
    reopens = sum(1 for u in updates if isinstance(u, dict) and u.get("kind") == "reopen")
    reopens += sum(1 for c in choices if c.get("reopened") is True)
    tasks = json.loads((directory / "tasks.json").read_text()) if (
        directory / "tasks.json").exists() else {"tasks": [], "ended": "missing"}
    states = sorted((directory / "states").glob("attempt-*.state"))
    ends = [ram.state(path) for path in states]
    inventory_changed = any(
        (s.inventory.money, s.inventory.savings, s.inventory.bag) !=
        (start.inventory.money, start.inventory.savings, start.inventory.bag)
        for s in ends if s.inventory and start.inventory)
    floors = [s.dungeon_location for s in ends if s.dungeon_location]
    orchestrator_inputs = [len(row["input"])
                           for row in rows(directory / "orchestrator_calls.jsonl")]
    actor_tokens = [row["response"]["usage"]["prompt_tokens"]
                    for row in rows(directory / "model_calls.jsonl")
                    if isinstance(row.get("response"), dict) and "usage" in row["response"]]
    cost = sum(row["response"]["usage"].get("cost", 0)
               for name in ("model_calls.jsonl", "orchestrator_calls.jsonl")
               for row in rows(directory / name)
               if isinstance(row.get("response"), dict) and "usage" in row["response"])
    learned = rows(directory / "knowledge.jsonl")
    entries = sum(1 for row in learned if "text" in row)
    states_by_task = [task["state"] for task in tasks["tasks"]]
    return {
        "ended": tasks.get("ended"), "error": (tasks.get("error") or "")[:60],
        "attempts": sum(1 for row in turns if row.get("event") == "attempt_end"),
        "calls": len(calls), "rejected": sum(1 for row in calls if row.get("error")),
        "reopens": reopens, "adds": sum(1 for t in tasks["tasks"] if t.get("origin") == "added"),
        "explorations": sum(1 for t in tasks["tasks"] if t.get("origin") == "explore"),
        "done": states_by_task.count("done"),
        "chain_done": sum(1 for t in tasks["tasks"][:CHAIN_FEASIBLE] if t["state"] == "done"),
        "inventory_changed": inventory_changed,
        "deepest": max(floors, default=None), "maps": len({s.ground_map for s in ends}),
        "entries": entries,
        "orch_input_max": max(orchestrator_inputs, default=0),
        "actor_tokens_median": int(statistics.median(actor_tokens)) if actor_tokens else 0,
        "actor_tokens_max": max(actor_tokens, default=0), "cost_logged": round(cost, 3),
    }


def bench_run(directory: Path) -> dict:
    results = json.loads((directory / "results.json").read_text()) if (
        directory / "results.json").exists() else []
    if not results:
        return {"missing": True}
    case = results[0]
    return {key: case.get(key) for key in ("reached", "verdict", "verdict_agrees", "status",
                                           "attempts", "actions", "error", "review_error")}


def summary(names: list[str]) -> None:
    ram = Ram()
    start = ram.state(CHECKPOINTS / "square.ss0")
    long_start = ram.state(LONG_STATE)
    for name in names:
        print(f"\n## {name}\n")
        for directory in sorted(p for p in (EXPERIMENTS / name).iterdir() if p.is_dir()):
            if directory.name.startswith("bench-"):
                print(directory.name, json.dumps(bench_run(directory)))
            else:
                begin = long_start if directory.name.startswith("beat") else start
                print(directory.name, json.dumps(task_run(directory, ram, begin), default=str))


def replay(run_dir: Path, name: str) -> None:
    """Ask the current orchestrator at each decision point of an earlier live run: the task
    list is rebuilt from its log and follows the choices that run made."""
    sys.path.insert(0, str(ROOT))
    from nima.attempt import MAX_ATTEMPTS, Attempt, HandOff
    from nima.chat import read_settings
    from nima.knowledge import Entry, Knowledge
    from nima.orchestrator import (
        RETRIEVE_MAX,
        ChatOrchestrator,
        Choice,
        Explore,
        NewTask,
        OrchestratorError,
        OrchestratorInput,
        SetAside,
        TaskList,
        orchestrate,
        render,
        retrieves,
    )
    from nima.review import Review

    out = EXPERIMENTS / name
    out.mkdir(parents=True, exist_ok=True)
    events = rows(run_dir / "turns.jsonl")
    learned = [row for row in rows(run_dir / "knowledge.jsonl") if "text" in row]
    facts = (run_dir / "knowledge.txt").read_text()
    orchestrator = ChatOrchestrator(read_settings(ROOT / "config.toml"))
    tasks = TaskList()
    tasks.give(next(row["task"] for row in events if row["event"] == "attempt_start"))
    tasks.give("new task")  # the operator gave and removed task 2 before attempt 4
    tasks.remove(2)
    attempts: dict[int, dict] = {}
    playing: int | None = None
    last: int | None = None
    asked_for: set = set()
    old_choice = None

    def knowledge() -> Knowledge:
        return Knowledge(facts, [Entry(row["text"], row["run"], row["task"], row["attempt"])
                                 for row in learned if last and row["attempt"] <= last])

    def follow(choice: dict) -> None:
        update, chosen = choice.get("update"), choice["next"]
        set_aside = tuple(SetAside(update["task"], update.get("blocker") or "no_lead",
                                   update["reason"]) for _ in [0]
                          if update and update["kind"] in ("stall", "abandon")
                          and tasks.task(update["task"]).state == "open")
        if update and update["kind"] == "add" and chosen not in [t.id for t in tasks.tasks]:
            target = NewTask(update["text"])
        elif chosen == "explore":
            target = Explore()
        else:
            target = chosen
        shown = knowledge().shown()
        entries = (tuple(choice.get("entries") or shown[:RETRIEVE_MAX]) if retrieves(shown)
                   else None)
        entries = entries and tuple(n for n in entries if n in shown)[:RETRIEVE_MAX]
        try:
            tasks.apply(Choice("old", set_aside, target, "", entries), shown)
        except Exception as exc:
            print("could not follow", choice.get("next"), exc, flush=True)

    with (out / "replay.jsonl").open("w") as log:
        for row in events:
            match row["event"]:
                case "orchestrator":
                    if row["choice"]:
                        old_choice = row["choice"]
                    if last in asked_for:
                        continue
                    asked_for.add(last)
                    known = knowledge()
                    input = OrchestratorInput(tasks.tasks, known.text(), known.shown(), last,
                                              tasks.explorations_left)
                    result = orchestrate(orchestrator, tasks, input)
                    usage = (orchestrator.last_response or {}).get("usage", {})
                    new = (None if isinstance(result, OrchestratorError) else {
                        "set_aside": [vars(item) for item in result.set_aside],
                        "next": (result.next if isinstance(result.next, int | None)
                                 else type(result.next).__name__),
                        "new": getattr(result.next, "text", None),
                        "reopened": isinstance(result.next, int) and tasks.task(
                            result.next).state == "set_aside",
                        "reasoning": result.reasoning, "guidance": result.guidance})
                    log.write(json.dumps({
                        "last": last, "input_chars": len(render(input)),
                        "states": {t.id: t.state for t in tasks.tasks},
                        "error": result.message if isinstance(result, OrchestratorError)
                        else None, "new": new, "cost": usage.get("cost")}) + "\n")
                    log.flush()
                    print(last, "->", new and (new["set_aside"], new["next"], new["new"]),
                          flush=True)
                case "attempt_start":
                    if old_choice is not None:
                        follow(old_choice)
                        old_choice = None
                    open_ids = [t.id for t in tasks.tasks if t.state == "open"]
                    # an exploration's text differs between versions: it is the newest task
                    playing = next((t.id for t in tasks.tasks if t.text == row["task"]
                                    and t.state == "open"), open_ids[-1])
                    attempts[row["attempt"]] = {"task": row["task"], "reasoning": None}
                case "stop":
                    attempts[row["attempt"]]["reasoning"] = row["reasoning"]
                case "attempt_end":
                    attempts[row["attempt"]].update(row)
                case "review" if row["error"] is None and row["attempt"] in attempts:
                    info = attempts[row["attempt"]]
                    attempt = Attempt(row["attempt"], info["task"], info["ended"],
                                      info["outcome"], info["actions"], info["actions"], None,
                                      0.0, info["reasoning"])
                    review = Review(row["summary"], row["verdict"], row["evidence"], (), ())
                    tasks.record(playing, HandOff(attempt, review), MAX_ATTEMPTS)
                    last = row["attempt"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("run")
    play.add_argument("name")
    play.add_argument("--repo", type=Path, required=True)
    play.add_argument("--seeds", type=int, nargs="+", default=[1])
    play.add_argument("--suites", nargs="+", default=["A", "B", "C"])
    play.add_argument("--parallel", type=int, default=10)
    summarise = commands.add_parser("summary")
    summarise.add_argument("names", nargs="+")
    replaying = commands.add_parser("replay")
    replaying.add_argument("run_dir", type=Path)
    replaying.add_argument("name")
    args = parser.parse_args()
    if args.command == "run":
        run(args.name, args.repo.resolve(), args.seeds, args.suites, args.parallel)
    elif args.command == "replay":
        replay(args.run_dir, args.name)
    else:
        summary(args.names)


if __name__ == "__main__":
    main()
