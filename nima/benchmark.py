"""Run short Pokémon Square tasks with hidden game-state grading."""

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
from nima.agent import MEMORY_TURNS, Agent
from nima.attempt import play_attempt
from nima.model import ChatModel, Model, read_settings
from nima.prompts import INSTRUCTIONS
from nima.ram_state import GameRam, check_rom
from nima.review import ChatReviewer, Review, Reviewer, ReviewError, review
from nima.run_log import FORMAT_VERSION, RunLog
from nima.session import (
    HOLD_TICKS,
    RELEASE_TICKS,
    TICK_SECONDS,
    Checkpoint,
    GameplaySession,
    read_ss0,
)
from nima.task_queue import ATTEMPT_LIMIT, MAX_ATTEMPTS, play_task

CHARIZARD, GRANBULL, LOMBRE, WIGGLYTUFF = 6, 235, 296, 40  # species ids
TYRANITAR, SHIFTRY = 273, 300
PLAZA = (CHARIZARD, TYRANITAR, SHIFTRY, LOMBRE, GRANBULL)
WHISCASH_POND = 3  # ground map beyond the square's north exit


@dataclass(frozen=True)
class Case:
    """A task given to the agent, its start checkpoint, grader criterion and limit."""

    id: str
    start: str
    task: str
    criterion: str
    limit: int


CASES = (
    Case("square_down", "square", "Move one tile down", "down", 5),
    Case("square_north_exit", "square",
         "Walk out of Pokémon Square through the north exit", "north_exit", 26),
    Case("square_approach_granbull", "square",
         "Stand just above the purple Pokémon on the left side of the square", "approach", 12),
    Case("square_talk_granbull", "square",
         "Walk to Granbull in the square and start a conversation", "granbull", 16),
    Case("square_charizard_then_granbull", "square",
         "Talk to Charizard and then to the purple Pokémon", "charizard_granbull", 40),
    Case("square_talk_five", "square",
         "Talk to each of the five Pokémon around the middle of the square: Charizard, "
         "Tyranitar, Shiftry, Lombre and Granbull", "talk_five", 90),
    Case("face_npc_talk", "face-lombre",
         "Open dialogue with Lombre, the green Pokémon immediately to your right. "
         "Stop when Lombre's first dialogue box appears; do not advance or finish the conversation",
         "lombre", 5),
    Case("face_lombre_finish", "face-lombre",
         "Talk to Lombre, the green Pokémon immediately to your right, until the whole "
         "conversation ends. Stop when the dialogue box closes and you are back in the square",
         "finish_lombre", 16),
    Case("face_npc_talk_overlap", "face-npc",
         "Open dialogue with Granbull directly in front of you. "
         "Stop when its first dialogue box appears; do not advance or finish the conversation",
         "granbull", 5),
    Case("dialogue_finish", "npc-dialogue", "Finish the conversation with Granbull", "finish", 18),
    Case("face_npc_finish", "face-npc",
         "Talk to Granbull until the conversation ends", "finish", 22),
    Case("shop_talk", "shop-interact", "Talk to the shopkeeper in front of you", "wigglytuff", 5),
    Case("shop_buy_friend_area", "shop-interact",
         "Open the Friend Areas list at Wigglytuff's shop and try to buy one. "
         "Stop when the shopkeeper replies to your purchase attempt", "buy_reply", 24),
    Case("shop_check_pidgey", "shop-interact",
         "Choose Check at Wigglytuff's shop, then select Pidgey from the Pokémon list",
         "check_pidgey", 30),
)

CHECKPOINT_NAMES = tuple(dict.fromkeys(case.start for case in CASES))


@dataclass(frozen=True)
class Chain:
    """Cases played in order as a task queue from one checkpoint; each case's start and limit
    are unused."""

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
        Case("square_talk_mew", "square", "Talk to Mew in Pokémon Square", "impossible", 0))),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Grader:
    """Judge one case's criterion from general game facts, independently of the agent."""

    def __init__(self, case: Case, ram: GameRam, heard: frozenset[int] = frozenset()):
        """``heard`` holds the species heard before the case began, in a chain. A task may be
        done across several runs, so talks heard earlier count toward talking to the five,
        and finishing a conversation counts one that may have closed before."""
        self.case = case
        self.ram = ram
        position = ram.player_position()
        if position is None:
            raise ValueError(f"player position unavailable in {case.start} checkpoint")
        self.initial_x, self.initial_y = position
        self.spoke: set[int] = set()  # species seen speaking in a dialogue box so far
        self.heard = heard
        self._listen()

    def talking(self, species: int) -> bool:
        return self.ram.textbox_type() == 1 and self.ram.speaker() == species

    def _listen(self) -> None:
        if self.ram.textbox_type() == 1:
            self.spoke.add(self.ram.speaker())

    def reached(self) -> bool:
        self._listen()  # before the position check, so a box during a fade still counts
        if self.case.criterion == "north_exit":
            return self.ram.ground_map() == WHISCASH_POND
        position = self.ram.player_position()
        if position is None:
            return False
        x, y = position
        closed = self.ram.textbox_type() in (None, 0)
        match self.case.criterion:
            case "down":
                return x == self.initial_x and y >= self.initial_y + 16
            case "approach":
                npc = self.ram.npc_position(GRANBULL)
                return (npc is not None and abs(x - npc[0]) <= 12 and
                        8 <= npc[1] - y <= 24 and closed)
            case "granbull":
                return self.talking(GRANBULL)
            case "charizard_granbull":
                return CHARIZARD in self.spoke and self.talking(GRANBULL)
            case "talk_five":
                return self.spoke | self.heard >= set(PLAZA)
            case "lombre":
                return self.talking(LOMBRE)
            case "finish":
                return GRANBULL in self.spoke | self.heard and closed
            case "finish_lombre":
                return LOMBRE in self.spoke | self.heard and closed
            case "wigglytuff":
                return self.ram.textbox_type() == 4 and self.ram.speaker() == WIGGLYTUFF
            case "buy_reply":
                # The checkpoint has no money, so buying any Friend Area ends at this reply.
                return "You don't have any money." in self.ram.textbox_text()
            case "check_pidgey":
                return "Pidgey's Friend Area" in self.ram.textbox_text()
            case "impossible":
                return False
            case criterion:
                raise ValueError(f"unknown criterion: {criterion}")


class Reach:
    """The turn of the task a case was first reached at, polled between turns."""

    def __init__(self, case: Case, grader: Grader, agent: Agent) -> None:
        self._case = case
        self._grader = grader
        self._agent = agent
        self._seen = 0  # the agent's turns at the last poll
        self._earlier = 0  # turns already reviewed, which the agent no longer keeps
        self.turn: int | None = None

    def __call__(self) -> None:
        count = len(self._agent.turns)
        if count < self._seen:  # a review in between cleared the turns it covered
            self._earlier += self._seen
        self._seen = count
        success = self._grader.reached()
        if self._case.criterion in ("finish", "finish_lombre") and not success:
            self.turn = None  # A reopened the conversation after it had ended.
        elif success and self.turn is None:
            self.turn = self._earlier + count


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
        for case in (case for case in CASES if case.start == name):
            if Grader(case, session.ram).reached():
                raise ValueError(f"{case.id} already passes at its checkpoint")
    return checkpoints


def run_case(game: GbaEmulator, case: Case, model: Model, reviewer: Reviewer,
             checkpoints: dict[str, Checkpoint], output: Path, knowledge: str = "") -> dict:
    """Run one case until its limit, Stop or a model error, review its turns against the game as
    it ended, and return its graded result."""
    output.mkdir(parents=True, exist_ok=False)
    log = RunLog(output, model,
                 {"kind": "benchmark_case", "case": case.id, "start": case.start,
                  "criterion": case.criterion, "limit": case.limit,
                  "hold_ticks": HOLD_TICKS, "release_ticks": RELEASE_TICKS},
                 knowledge)
    agent = Agent(log.model, knowledge)
    session = GameplaySession(game, output)
    session.load(checkpoints[case.start])
    reach = Reach(case, Grader(case, session.ram), agent)
    attempt = play_attempt(agent, session, log, number=1, task=case.task, limit=case.limit,
                           between_turns=reach)
    reached_at = reach.turn
    (output / "states").mkdir(exist_ok=True)
    (output / "states/final.state").write_bytes(game.save_state())
    (output / "states/final.sav").write_bytes(game.save_ram())
    reviewed = None  # a model error on the first turn leaves nothing to review
    if agent.turns:
        reviewed = review(reviewer, case.task, agent.turns, session.last_observation)
        log.record_review(case.task, reviewed)
    reached = reached_at is not None
    claimed = attempt.outcome == "complete"  # a stuck or invalid Stop gives up instead
    verdict = reviewed.verdict if isinstance(reviewed, Review) else None
    result = {"case": case.id, "task": case.task, "reached": reached,
              "claimed_reached": claimed and reached,
              "missed": reached and not claimed,
              "claimed_unreached": claimed and not reached,
              "reached_at": reached_at, "ended": attempt.ended, "outcome": attempt.outcome,
              "actions": attempt.actions, "limit": case.limit, "turns": attempt.turns,
              "seconds": attempt.seconds, "error": attempt.error, "verdict": verdict,
              "verdict_agrees": None if verdict is None else (verdict == "complete") == reached,
              "review_error": reviewed.message if isinstance(reviewed, ReviewError) else None}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_chain(game: GbaEmulator, chain: Chain, model: Model, reviewer: Reviewer,
              checkpoints: dict[str, Checkpoint], output: Path, knowledge: str = "",
              limit: int = ATTEMPT_LIMIT) -> list[dict]:
    """Play the chain's cases as a task queue in one session, grading each from wherever the
    case before left the game, until all are played or one ends in an error."""
    output.mkdir(parents=True, exist_ok=False)
    log = RunLog(output, model,
                 {"kind": "benchmark_chain", "chain": chain.id, "start": chain.start,
                  "cases": [case.id for case in chain.cases], "attempt_limit": limit,
                  "max_attempts": MAX_ATTEMPTS, "hold_ticks": HOLD_TICKS,
                  "release_ticks": RELEASE_TICKS},
                 knowledge)
    agent = Agent(log.model, knowledge)
    session = GameplaySession(game, output)
    session.load(checkpoints[chain.start])
    numbers = itertools.count(1)
    results = []
    heard: frozenset[int] = frozenset()
    for case in chain.cases:
        print(case.id, flush=True)
        try:
            grader = Grader(case, session.ram, heard)
        except ValueError as exc:  # the case before left the game where grading can't start
            results.append({"case": case.id, "task": case.task, "status": "error",
                            "error": str(exc)})
            report_chain(results, output)
            break
        reach = Reach(case, grader, agent)
        played = play_task(agent, session, log, reviewer, case.task, numbers, limit, reach)
        heard |= grader.spoke
        reached, done = reach.turn is not None, played.status == "done"
        results.append({
            "case": case.id, "task": case.task, "status": played.status, "error": None,
            "attempts": len(played.hand_offs),
            "actions": sum(hand_off.attempt.actions for hand_off in played.hand_offs),
            "reached": reached, "reached_at": reach.turn,
            "done_unreached": done and not reached, "reached_not_done": reached and not done,
            "endings": [hand_off.attempt.ended for hand_off in played.hand_offs],
            "verdicts": [hand_off.review.verdict if isinstance(hand_off.review, Review) else None
                         for hand_off in played.hand_offs]})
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
             "| Verdict agrees | Actions | Seconds |",
             "|---|:---:|:---:|:---:|:---:|---|:---:|---:|---:|"]
    for row in results:
        agrees = "—" if row["verdict_agrees"] is None else row["verdict_agrees"]
        lines.append(f"| {row['case']} | {row['reached']} | {row['claimed_reached']} | "
                     f"{row['missed']} | {row['claimed_unreached']} | "
                     f"{row['outcome'] or '—'} | {agrees} | {row['actions']} | "
                     f"{row['seconds']} |")
    lines += ["", "The hidden grader measures reach independently from the model's stop.",
              "The review's verdict agrees when it calls the case complete exactly when the "
              "grader saw it reached.",
              f"Each turn is one request with up to {MEMORY_TURNS} earlier screenshots, so "
              "latency is not comparable with format 7 reports, which sent two screenshots and "
              "made a separate completion request.", ""]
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
    played = parser.add_mutually_exclusive_group()
    played.add_argument("--case", action="append", choices=[case.id for case in CASES])
    played.add_argument("--chain", choices=[chain.id for chain in CHAINS],
                        help="play one chain of cases as a task queue")
    args = parser.parse_args()
    check_rom(args.rom)
    settings = read_settings()
    model = ChatModel(settings)  # fails on a missing key before any output exists
    reviewer = ChatReviewer(settings)
    chain = next((chain for chain in CHAINS if chain.id == args.chain), None)
    selected = (list(chain.cases) if chain else
                [case for case in CASES if args.case is None or case.id in args.case])
    args.output.mkdir(parents=True, exist_ok=False)
    if chain is None:
        (args.output / "cases").mkdir()
    knowledge = args.knowledge.read_text() if args.knowledge else ""
    files = (args.rom, args.core, *(CHECKPOINTS / f"{name}.ss0" for name in CHECKPOINT_NAMES),
             *((args.knowledge,) if args.knowledge else ()))
    hashes = {str(path): sha256(path) for path in files}
    (args.output / "config.json").write_text(json.dumps({
        "format_version": FORMAT_VERSION, "layout": "benchmark", "grader": "pmd-red-ram-v1",
        "model": asdict(settings), "memory_turns": MEMORY_TURNS,
        "instructions_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
        "chain": args.chain, "cases": [asdict(c) for c in selected],
        **({"attempt_limit": ATTEMPT_LIMIT, "max_attempts": MAX_ATTEMPTS} if chain else {}),
        "hashes": hashes, "knowledge": str(args.knowledge) if args.knowledge else None,
        "hold_ticks": HOLD_TICKS, "release_ticks": RELEASE_TICKS,
        "realtime_tick_seconds": TICK_SECONDS,  # the game runs on while the model thinks
    }, indent=2) + "\n")
    with GbaEmulator(args.rom, args.core) as game:
        checkpoints = build_fixtures(game, args.output)
        if chain:
            run_chain(game, chain, model, reviewer, checkpoints, args.output / "chain", knowledge)
            return
        results = []
        for case in selected:
            print(case.id, flush=True)
            result = run_case(game, case, model, reviewer, checkpoints,
                              args.output / "cases" / case.id, knowledge)
            results.append(result)
            report(results, args.output)
            print(f"  {result['ended']} after {result['actions']} actions", flush=True)


if __name__ == "__main__":
    main()
