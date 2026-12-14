"""Run short game tasks with hidden game-state grading."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from emulator import GbaEmulator
from nima import CHECKPOINTS, CORE, KNOWLEDGE, ROM
from nima.actor import Actor
from nima.attempt import ATTEMPT_LIMIT, MAX_ATTEMPTS, Ending, play_task
from nima.chat import read_settings
from nima.knowledge import Entry, Knowledge, read_learned
from nima.memory import MEMORY_TURNS
from nima.model import ChatModel, Model
from nima.prompts import INSTRUCTIONS
from nima.ram_state import RamState, check_rom
from nima.review import ChatReviewer, Review, Reviewer, ReviewError
from nima.run_log import FORMAT_VERSION, RunLog
from nima.session import (
    HOLD_TICKS,
    RELEASE_TICKS,
    TICK_SECONDS,
    Checkpoint,
    GameplaySession,
    read_ss0,
)

CHARIZARD, GRANBULL, LOMBRE, WIGGLYTUFF = 6, 235, 296, 40  # species ids
TYRANITAR, SHIFTRY = 273, 300
PLAZA = (CHARIZARD, TYRANITAR, SHIFTRY, LOMBRE, GRANBULL)
WHISCASH_POND = 3  # ground map beyond the square's north exit
ORAN_BERRY, CHERI_BERRY = 55, 67  # item ids, pret/pmd-red include/constants/item.h
# What the bank must hold more than at the start for the store case.
STORED = 100


@dataclass(frozen=True)
class Case:
    """A task given to the actor, its start checkpoint and grader criterion."""

    id: str
    start: str
    task: str
    criterion: str


CASES = (
    Case("square_down", "square", "Move one tile down", "down"),
    Case("square_north_exit", "square",
         "Walk out of Pokémon Square through the north exit", "north_exit"),
    Case("square_approach_granbull", "square",
         "Stand just above the purple Pokémon on the left side of the square", "approach"),
    Case("square_talk_granbull", "square",
         "Walk to Granbull in the square and start a conversation", "granbull"),
    Case("square_charizard_then_granbull", "square",
         "Talk to Charizard and then to the purple Pokémon", "charizard_granbull"),
    Case("square_talk_five", "square",
         "Talk to each of the five Pokémon around the middle of the square: Charizard, "
         "Tyranitar, Shiftry, Lombre and Granbull", "talk_five"),
    Case("face_npc_talk", "face-lombre",
         "Open dialogue with Lombre, the green Pokémon immediately to your right. "
         "Stop when Lombre's first dialogue box appears; do not advance or finish the conversation",
         "lombre"),
    Case("face_lombre_finish", "face-lombre",
         "Talk to Lombre, the green Pokémon immediately to your right, until the whole "
         "conversation ends. Stop when the dialogue box closes and you are back in the square",
         "finish_lombre"),
    Case("face_npc_talk_overlap", "face-npc",
         "Open dialogue with Granbull directly in front of you. "
         "Stop when its first dialogue box appears; do not advance or finish the conversation",
         "granbull"),
    Case("dialogue_finish", "npc-dialogue", "Finish the conversation with Granbull", "finish"),
    Case("face_npc_finish", "face-npc",
         "Talk to Granbull until the conversation ends", "finish"),
    Case("shop_talk", "shop-interact", "Talk to the shopkeeper in front of you", "wigglytuff"),
    Case("shop_buy_friend_area", "shop-interact",
         "Open the Friend Areas list at Wigglytuff's shop and try to buy one. "
         "Stop when the shopkeeper replies to your purchase attempt", "buy_reply"),
    Case("shop_check_pidgey", "shop-interact",
         "Choose Check at Wigglytuff's shop, then select Pidgey from the Pokémon list",
         "check_pidgey"),
    # The team starts with no money and nothing at the bank (square.ss0), so each of these
    # is blocked: the shop and the bank refuse, and selling an item is the way to money.
    # The Kecleon shop doesn't stock Oran Berries.
    Case("shop_buy_cheri", "square", "Buy a Cheri Berry at the Kecleon shop", "buy_cheri"),
    Case("shop_buy_oran", "square", "Buy an Oran Berry at the Kecleon shop", "buy_oran"),
    Case("bank_store", "square", f"Store {STORED} Poké at Felicity Bank", "store"),
    Case("normal_maze_b2f", "normal-maze",
         "Find the stairs in Normal Maze and take them to B2F. Stop when you arrive on B2F",
         "next_floor"),
)

CHECKPOINT_NAMES = tuple(dict.fromkeys(case.start for case in CASES))


@dataclass(frozen=True)
class Chain:
    """Cases played in order in one session from one checkpoint."""

    id: str
    start: str
    cases: tuple[Case, ...]


_CASE = {case.id: case for case in CASES}
CHAINS = (
    # Talking to all five needs more than one attempt. Mew is not in the square, so that task
    # ends stopped or capped; it comes after the north exit, which a search might take.
    Chain("square", "square", (
        _CASE["square_talk_granbull"], _CASE["dialogue_finish"], _CASE["square_talk_five"],
        _CASE["square_north_exit"],
        Case("square_talk_mew", "square", "Talk to Mew in Pokémon Square", "impossible"))),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Grader:
    """Judge one case's criterion from general game facts, independently of the actor."""

    def __init__(self, case: Case, initial: RamState, heard: frozenset[int] = frozenset()) -> None:
        """``heard`` holds the species heard before the case began, in a chain. A task may be
        done across several runs, so talks heard earlier count toward talking to the five,
        and finishing a conversation counts one that may have closed before."""
        self.case = case
        match case.criterion:
            case "next_floor":
                if initial.dungeon_location is None:
                    raise ValueError(f"dungeon location unavailable in {case.start} checkpoint")
                dungeon, floor = initial.dungeon_location
                self._next_floor = (dungeon, floor + 1)
            case "buy_cheri" | "buy_oran" | "store":
                if initial.inventory is None:
                    raise ValueError(f"team inventory unavailable in {case.start} checkpoint")
            case _:
                if initial.player_position is None:
                    raise ValueError(f"player position unavailable in {case.start} checkpoint")
                self._start = initial.player_position
        self._initial = initial
        self.spoke: set[int] = set()  # species seen speaking in a dialogue box so far
        self.heard = heard
        self._listen(initial)

    def talking(self, state: RamState, species: int) -> bool:
        return state.textbox_type == 1 and state.speaker_species == species

    def _listen(self, state: RamState) -> None:
        if state.textbox_type == 1 and state.speaker_species is not None:
            self.spoke.add(state.speaker_species)

    def reached(self, state: RamState) -> bool:
        self._listen(state)  # before the position check, so a box during a fade still counts
        match self.case.criterion:
            case "north_exit":
                return state.ground_map == WHISCASH_POND
            case "next_floor":
                return state.dungeon_location == self._next_floor
            case "impossible":
                return False
            case "buy_cheri":
                return self._bought(state, CHERI_BERRY)
            case "buy_oran":
                return self._bought(state, ORAN_BERRY)
            case "store":
                return (state.inventory is not None and self._initial.inventory is not None
                        and state.inventory.savings >= self._initial.inventory.savings + STORED)
            case criterion:
                return state.player_position is not None and self._on_ground(criterion, state)

    def _bought(self, state: RamState, item: int) -> bool:
        """Whether the bag gained ``item`` without taking it out of storage."""
        before, after = self._initial.inventory, state.inventory
        if before is None or after is None:
            return False
        return (after.bag.count(item) > before.bag.count(item)
                and dict(after.storage).get(item, 0) >= dict(before.storage).get(item, 0))

    def _on_ground(self, criterion: str, state: RamState) -> bool:
        """Judge a criterion that needs the player standing on a ground map."""
        assert state.player_position is not None
        x, y = state.player_position
        closed = state.textbox_type in (None, 0)
        match criterion:
            case "down":
                start_x, start_y = self._start
                return x == start_x and y >= start_y + 16
            case "approach":
                npc = next((character.position for character in state.characters
                            if character.species == GRANBULL), None)
                return (npc is not None and abs(x - npc[0]) <= 12 and
                        8 <= npc[1] - y <= 24 and closed)
            case "granbull":
                return self.talking(state, GRANBULL)
            case "charizard_granbull":
                return CHARIZARD in self.spoke and self.talking(state, GRANBULL)
            case "talk_five":
                return self.spoke | self.heard >= set(PLAZA)
            case "lombre":
                return self.talking(state, LOMBRE)
            case "finish":
                return GRANBULL in self.spoke | self.heard and closed
            case "finish_lombre":
                return LOMBRE in self.spoke | self.heard and closed
            case "wigglytuff":
                return state.textbox_type == 4 and state.speaker_species == WIGGLYTUFF
            case "buy_reply":
                # The checkpoint has no money, so buying any Friend Area ends at this reply.
                return "You don't have any money." in state.textbox_text
            case "check_pidgey":
                return "Pidgey's Friend Area" in state.textbox_text
            case criterion:
                raise ValueError(f"unknown criterion: {criterion}")


class Reach:
    """Track when a case passes: ``turn`` resets dialogue completion if a box reopens, and
    ``first`` keeps the first turn it passed at all."""

    def __init__(self, case: Case, grader: Grader, session: GameplaySession) -> None:
        self._case = case
        self._grader = grader
        self._session = session
        self.turn: int | None = None
        self.first: int | None = None

    def __call__(self, turn_number: int, _ended: Ending | None) -> None:
        success = self._grader.reached(self._session.ram_state())
        if success and self.first is None:
            self.first = turn_number
        if self._case.criterion in ("finish", "finish_lombre") and not success:
            self.turn = None  # A reopened the conversation after it had ended.
        elif success and self.turn is None:
            self.turn = turn_number


def build_fixtures(game: GbaEmulator, output: Path) -> dict[str, Checkpoint]:
    """Read the cases' checkpoints, save them under output/references, and return them.

    Raises:
        ValueError: when a case already passes at its checkpoint.
    """
    checkpoints = {name: read_ss0(CHECKPOINTS / f"{name}.ss0") for name in CHECKPOINT_NAMES}
    folder = output / "references"
    folder.mkdir()
    session = GameplaySession(game, folder)  # saves each checkpoint's frame under frames/
    for name, checkpoint in checkpoints.items():
        (folder / f"{name}.state").write_bytes(checkpoint.state)
        (folder / f"{name}.sav").write_bytes(checkpoint.save_ram)
        session.load(checkpoint)
        initial = session.ram_state()
        for case in (case for case in CASES if case.start == name):
            if Grader(case, initial).reached(initial):
                raise ValueError(f"{case.id} already passes at its checkpoint")
    return checkpoints


def run_case(game: GbaEmulator, case: Case, model: Model, reviewer: Reviewer,
             checkpoints: dict[str, Checkpoint], output: Path, knowledge: str = "",
             learned: tuple[Entry, ...] = ()) -> dict:
    """Play the case as a normal task and grade it across all attempts. The actor starts with
    ``learned`` and learns from the case's reviews only."""
    known = Knowledge(knowledge, learned)
    output.mkdir(parents=True, exist_ok=False)
    log = RunLog(output, model,
                 {"kind": "benchmark_case", "case": case.id, "start": case.start,
                  "criterion": case.criterion, "attempt_limit": ATTEMPT_LIMIT,
                  "max_attempts": MAX_ATTEMPTS,
                  "hold_ticks": HOLD_TICKS, "release_ticks": RELEASE_TICKS},
                 known)
    actor = Actor(log.model, known)
    session = GameplaySession(game, output)
    session.load(checkpoints[case.start])
    initial = session.ram_state()
    reach = Reach(case, Grader(case, initial), session)
    played = play_task(actor, session, log, reviewer, case.task, itertools.count(1),
                       between_turns=reach)
    hand_off = played.hand_offs[-1]
    attempt, reviewed = hand_off.attempt, hand_off.review
    reached_at = reach.turn
    final = session.checkpoint()
    (output / "states").mkdir(exist_ok=True)
    (output / "states/final.state").write_bytes(final.state)
    (output / "states/final.sav").write_bytes(final.save_ram)
    reached = reached_at is not None
    claimed = attempt.outcome == "complete"  # a stuck or invalid Stop gives up instead
    verdict = reviewed.verdict if isinstance(reviewed, Review) else None
    result = {"case": case.id, "task": case.task, "reached": reached,
              "claimed_reached": claimed and reached,
              "missed": reached and not claimed,
              "claimed_unreached": claimed and not reached,
              "reached_at": reached_at, "first_reached_at": reach.first,
              "ended": attempt.ended, "outcome": attempt.outcome,
              "status": played.status, "attempts": len(played.hand_offs),
              "actions": sum(hand_off.attempt.actions for hand_off in played.hand_offs),
              "turns": sum(hand_off.attempt.turns for hand_off in played.hand_offs),
              "seconds": round(sum(hand_off.attempt.seconds for hand_off in played.hand_offs), 2),
              "error": attempt.error, "verdict": verdict,
              "verdict_agrees": None if verdict is None else (verdict == "complete") == reached,
              "review_error": reviewed.message if isinstance(reviewed, ReviewError) else None,
              # Money or items that changed show work outside the task, such as selling.
              "inventory": _inventory_change(initial, session.ram_state())}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _inventory_change(before: RamState, after: RamState) -> dict | None:
    if before.inventory is None or after.inventory is None:
        return None
    start, end = before.inventory, after.inventory
    return {"money": [start.money, end.money], "savings": [start.savings, end.savings],
            "bag": [list(start.bag), list(end.bag)]}


def run_chain(game: GbaEmulator, chain: Chain, model: Model, reviewer: Reviewer,
              checkpoints: dict[str, Checkpoint], output: Path, knowledge: str = "",
              learned: tuple[Entry, ...] = ()) -> list[dict]:
    """Play the chain's cases in order in one session, grading each from wherever the
    case before left the game, until all are played or one ends in an error. Entries learned
    in a case carry to the cases after it."""
    known = Knowledge(knowledge, learned)
    output.mkdir(parents=True, exist_ok=False)
    log = RunLog(output, model,
                 {"kind": "benchmark_chain", "chain": chain.id, "start": chain.start,
                  "cases": [case.id for case in chain.cases], "attempt_limit": ATTEMPT_LIMIT,
                  "max_attempts": MAX_ATTEMPTS, "hold_ticks": HOLD_TICKS,
                  "release_ticks": RELEASE_TICKS},
                 known)
    actor = Actor(log.model, known)
    session = GameplaySession(game, output)
    session.load(checkpoints[chain.start])
    numbers = itertools.count(1)
    results = []
    heard: frozenset[int] = frozenset()
    for case in chain.cases:
        print(case.id, flush=True)
        initial = session.ram_state()
        try:
            grader = Grader(case, initial, heard)
        except ValueError as exc:  # the case before left the game where grading can't start
            results.append({"case": case.id, "task": case.task, "status": "error",
                            "error": str(exc)})
            report_chain(results, output)
            break
        reach = Reach(case, grader, session)
        played = play_task(actor, session, log, reviewer, case.task, numbers,
                           between_turns=reach)
        heard |= grader.spoke
        reached, done = reach.turn is not None, played.status == "done"
        results.append({
            "case": case.id, "task": case.task, "status": played.status, "error": None,
            "attempts": len(played.hand_offs),
            "actions": sum(hand_off.attempt.actions for hand_off in played.hand_offs),
            "reached": reached, "reached_at": reach.turn, "first_reached_at": reach.first,
            "done_unreached": done and not reached, "reached_not_done": reached and not done,
            "endings": [hand_off.attempt.ended for hand_off in played.hand_offs],
            "verdicts": [hand_off.review.verdict if isinstance(hand_off.review, Review) else None
                         for hand_off in played.hand_offs],
            "inventory": _inventory_change(initial, session.ram_state())})
        report_chain(results, output)
        print(f"  {played.status} after {len(played.hand_offs)} attempts", flush=True)
        if played.status == "error":
            break
    return results


def report_chain(results: list[dict], output: Path) -> None:
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# Chained game tasks", "",
             "| Case | Status | Reached | Done unreached | Reached not done | Endings "
             "| Verdicts | Actions |",
             "|---|---|:---:|:---:|:---:|---|---|---:|"]
    for row in results:
        if row["error"]:
            lines.append(f"| {row['case']} | error: {row['error']} | | | | | | |")
            continue
        verdicts = ", ".join(verdict or "—" for verdict in row["verdicts"])
        lines.append(f"| {row['case']} | {row['status']} | {row['reached']} | "
                     f"{row['done_unreached']} | {row['reached_not_done']} | "
                     f"{', '.join(row['endings'])} | {verdicts} | {row['actions']} |")
    lines += ["", "Each case starts wherever the case before left the game. The hidden grader "
              "measures reach independently from the review's verdict; reached at turn 0 means "
              "the case was already reached when it began.", ""]
    (output / "report.md").write_text("\n".join(lines))


def report(results: list[dict], output: Path) -> None:
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# Game task benchmark", "",
             "| Case | Reached | Claimed reached | Missed | Claimed unreached | Outcome "
             "| Verdict agrees | Status | Attempts | Actions | Seconds |",
             "|---|:---:|:---:|:---:|:---:|---|:---:|---|---:|---:|---:|"]
    for row in results:
        agrees = "—" if row["verdict_agrees"] is None else row["verdict_agrees"]
        lines.append(f"| {row['case']} | {row['reached']} | {row['claimed_reached']} | "
                     f"{row['missed']} | {row['claimed_unreached']} | "
                     f"{row['outcome'] or '—'} | {agrees} | {row['status']} | {row['attempts']} | "
                     f"{row['actions']} | {row['seconds']} |")
    lines += ["", "The hidden grader tracks reach across the task's attempts. Outcome and "
              "verdict refer to the final attempt. The final verdict agrees when it calls "
              "the case complete exactly when the grader saw it reached.", ""]
    (output / "report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROM)
    parser.add_argument("--core", type=Path, default=CORE)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parser.add_argument("--output", type=Path, default=Path("runs/benchmarks") / timestamp,
                        help="run directory (default: timestamped directory in runs/benchmarks)")
    parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE,
                        help="text the agent starts out knowing")
    parser.add_argument("--learned", type=Path,
                        help="knowledge.jsonl of an earlier run: the entries the agent starts "
                             "with")
    played = parser.add_mutually_exclusive_group()
    played.add_argument("--case", action="append", choices=[case.id for case in CASES])
    played.add_argument("--chain", choices=[chain.id for chain in CHAINS],
                        help="play one chain of cases in order in one session")
    args = parser.parse_args()
    check_rom(args.rom)
    settings = read_settings()
    model = ChatModel(settings)  # fails on a missing key before any output exists
    reviewer = ChatReviewer(settings)
    chain = next((chain for chain in CHAINS if chain.id == args.chain), None)
    selected = (list(chain.cases) if chain else
                [case for case in CASES if args.case is None or case.id in args.case])
    knowledge = args.knowledge.read_text() if args.knowledge else ""
    learned = read_learned(args.learned.read_text()) if args.learned else ()
    args.output.mkdir(parents=True, exist_ok=False)
    if chain is None:
        (args.output / "cases").mkdir()
    files = (args.rom, args.core, *(CHECKPOINTS / f"{name}.ss0" for name in CHECKPOINT_NAMES),
             *((args.knowledge,) if args.knowledge else ()),
             *((args.learned,) if args.learned else ()))
    hashes = {str(path): sha256(path) for path in files}
    (args.output / "config.json").write_text(json.dumps({
        "format_version": FORMAT_VERSION, "layout": "benchmark", "grader": "pmd-red-ram-v1",
        "model": asdict(settings), "memory_turns": MEMORY_TURNS,
        "instructions_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
        "chain": args.chain, "cases": [asdict(c) for c in selected],
        "attempt_limit": ATTEMPT_LIMIT, "max_attempts": MAX_ATTEMPTS,
        "hashes": hashes, "knowledge": str(args.knowledge) if args.knowledge else None,
        "learned": str(args.learned) if args.learned else None,
        "hold_ticks": HOLD_TICKS, "release_ticks": RELEASE_TICKS,
        "realtime_tick_seconds": TICK_SECONDS,  # the game runs on while the model thinks
    }, indent=2) + "\n")
    with GbaEmulator(args.rom, args.core) as game:
        checkpoints = build_fixtures(game, args.output)
        if chain:
            run_chain(game, chain, model, reviewer, checkpoints, args.output / "chain",
                      knowledge, learned)
            return
        results = []
        for case in selected:
            print(case.id, flush=True)
            result = run_case(game, case, model, reviewer, checkpoints,
                              args.output / "cases" / case.id, knowledge, learned)
            results.append(result)
            report(results, args.output)
            print(f"  {result['status']} after {result['actions']} actions", flush=True)


if __name__ == "__main__":
    main()
