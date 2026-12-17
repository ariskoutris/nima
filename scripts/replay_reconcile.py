"""Replay what a run's reviews learned, in order, and save each rewrite of the memory."""

import argparse
import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

from nima import GAME_INSTRUCTIONS, chat
from nima.memory import MEMORY_FILE, Memory
from nima.reconcile import ChatReconciler, Reconciler


def reviews(run_dir: Path) -> Iterator[tuple[int | None, tuple[str, ...]]]:
    """Yield the attempt and learned lines of each successful review that learned any. Runs
    logged before format 48 name the lines ``findings``, as text or as objects with a text."""
    with (run_dir / "turns.jsonl").open(encoding="utf-8") as turns:
        for line in turns:
            row = json.loads(line)
            if row["event"] != "review" or row.get("error"):
                continue
            learned = row["learned"] if "learned" in row else row["findings"]
            if not isinstance(learned, list):
                raise ValueError("expected a list of learned lines")
            if learned:
                yield row["attempt"], tuple(item["text"] if isinstance(item, dict) else item
                                            for item in learned)


def replay(run_dir: Path, output: Path, reconciler: Reconciler,
           game_instructions: str = "") -> None:
    """Save the log and rewrites in a fresh output directory.

    Raises:
        FileExistsError: when the output path already exists.
    """
    output.mkdir(parents=True)
    rewrites = output / "rewrites"
    rewrites.mkdir()
    memory = Memory(output / MEMORY_FILE, reconciler, game_instructions)
    index = 0
    with (output / "replay.jsonl").open("a", encoding="utf-8") as log:
        for attempt, lines in reviews(run_dir):
            started = time.perf_counter()
            result = memory.learn(lines, attempt)
            ms = round((time.perf_counter() - started) * 1000)
            if result is None:
                continue
            index += 1
            tokens = [chat.token_usage(response) for response in memory.last_responses]
            row = {"index": index, **asdict(result), "ms": ms, "tokens": tokens,
                   "chars": len(memory.text)}
            (rewrites / f"{index:03}.md").write_text(memory.text, encoding="utf-8")
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(f"{index:03} attempt {attempt} | {ms} ms | {len(memory.text)} chars | "
                  f"{result.error or 'ok'}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--game-instructions", type=Path, default=GAME_INSTRUCTIONS)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    game_instructions = args.game_instructions.read_text(encoding="utf-8")
    reconciler = ChatReconciler(chat.read_settings("reconcile"))
    replay(args.run_dir, args.output, reconciler, game_instructions)


if __name__ == "__main__":
    main()
