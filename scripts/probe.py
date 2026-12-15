"""Compare actor variants on the Pokémon Square game benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nima import (  # noqa: E402 (needs ROOT on sys.path)
    GAME_INSTRUCTIONS,
    benchmark,
    chat,
    model,
    prompts,
)
from nima.benchmark import CASES, CHAINS  # noqa: E402
from nima.chat import read_settings  # noqa: E402

VARIANTS = {"baseline": None, "game-instructions": GAME_INSTRUCTIONS,
            "no-notes": GAME_INSTRUCTIONS}


def benchmark_without_notes() -> None:
    """Run the benchmark with a two-field actor answer and an empty note on each turn."""
    prompt = prompts.ACTOR_PROMPT.replace(" your notes since that review;", "")
    start = prompt.index("- note:")
    prompt = prompt[:start] + prompt[prompt.index("- action:", start):]
    schema = deepcopy(model.ANSWER_SCHEMA)
    del schema["properties"]["note"]
    schema["required"].remove("note")

    def decode(response: dict, name: str) -> object:
        answer = chat.decode(response, name)
        # ChatModel checks the exact keys before reading the turn's note.
        if isinstance(answer, dict) and answer.keys() == schema["properties"].keys():
            return defaultdict(str, answer)
        return answer

    actor_chat = SimpleNamespace(**vars(chat))
    actor_chat.decode = decode
    with (
        patch.object(prompts, "ACTOR_PROMPT", prompt),
        patch.object(benchmark, "ACTOR_PROMPT", prompt),
        patch.object(model, "ANSWER_SCHEMA", schema),
        patch.object(model, "chat", actor_chat),
    ):
        benchmark.main()


def _median_turn_ms(logs: list[Path]) -> int | None:
    latencies = []
    for log in logs:
        for line in log.read_text().splitlines():
            turn = json.loads(line)
            if turn["event"] in ("action", "stop") and turn["source"] == "actor":
                latencies.append(turn["model_ms"])
    return round(statistics.median(latencies)) if latencies else None


def summarize(output: Path, model: str, variants: list[str], cases: list[str],
              chain: str | None = None) -> list[dict]:
    """Write summary.json and report.md for variants with results, and return their summaries."""
    summaries = []
    for variant in variants:
        folder = output / variant
        if chain:
            folder /= "chain"
        result_file = folder / "results.json"
        if not result_file.is_file():
            continue
        rows = json.loads(result_file.read_text())
        if chain:
            played = [row for row in rows if not row["error"]]
            logs = [folder / "turns.jsonl"] if played else []
            counts = {
                "reached": sum(row["reached"] for row in played),
                "model_errors": sum(row["endings"].count("model_error") for row in played),
            }
        else:
            logs = [folder / "cases" / row["case"] / "turns.jsonl" for row in rows]
            counts = {
                "reached": sum(row["reached"] for row in rows),
                "claimed_reached": sum(row["claimed_reached"] for row in rows),
                "missed": sum(row["missed"] for row in rows),
                "claimed_unreached": sum(row["claimed_unreached"] for row in rows),
                "model_errors": sum(row["ended"] == "model_error" for row in rows),
            }
        summaries.append({"variant": variant, "cases": rows, **counts,
                          "median_turn_ms": _median_turn_ms(logs)})
    (output / "summary.json").write_text(json.dumps({
        "model": model, "chain": chain, "selected_cases": cases, "variants": summaries,
    }, indent=2) + "\n")
    (output / "report.md").write_text(_report(model, cases, chain, summaries))
    return summaries


def _report(model: str, cases: list[str], chain: str | None, summaries: list[dict]) -> str:
    lines = ["# Probe comparison", "", f"Model: {model}", ""]
    if chain:
        lines += [f"Chain: {chain}", ""]
    metrics = {"reached": "Reached"}
    if not chain:
        metrics.update(claimed_reached="Claimed reached", missed="Missed",
                       claimed_unreached="Claimed unreached")
    metrics.update(model_errors="Model errors", median_turn_ms="Median turn ms")
    lines += ["| Variant | Cases | " + " | ".join(metrics.values()) + " |",
              "|---|---:|" + "---:|" * len(metrics)]
    for item in summaries:
        values = [str(item[key]) if item[key] is not None else "—" for key in metrics]
        lines.append(f"| {item['variant']} | {len(item['cases'])}/{len(cases)} | "
                     + " | ".join(values) + " |")
    lines += ["", "## Case outcomes", ""]
    if chain:
        lines += ["| Variant | Case | Status | Reached | Endings | Actions |",
                  "|---|---|---|:---:|---|---:|"]
        for item in summaries:
            for row in item["cases"]:
                prefix = f"| {item['variant']} | {row['case']} | {row['status']}"
                if row["error"]:
                    lines.append(f"{prefix}: {row['error']} | | | |")
                else:
                    lines.append(f"{prefix} | {row['reached']} | {', '.join(row['endings'])} | "
                                 f"{row['actions']} |")
    else:
        lines += ["| Variant | Case | Reached | Claimed reached | Ended | Outcome | Actions "
                  "| Seconds |",
                  "|---|---|:---:|:---:|---|---|---:|---:|"]
        for item in summaries:
            for row in item["cases"]:
                lines.append(f"| {item['variant']} | {row['case']} | {row['reached']} | "
                             f"{row['claimed_reached']} | {row['ended']} | "
                             f"{row['outcome'] or '—'} | {row['actions']} | {row['seconds']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    played = parser.add_mutually_exclusive_group()
    played.add_argument("--chain", choices=[chain.id for chain in CHAINS])
    played.add_argument("--case", action="append", choices=[case.id for case in CASES])
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    parser.add_argument("--output", type=Path,
                        help="new run directory (default: timestamped under runs/experiments)")
    args = parser.parse_args(argv)
    model = read_settings().name
    chain = next((chain for chain in CHAINS if chain.id == args.chain), None)
    if chain:
        cases = [case.id for case in chain.cases]
        selection = ["--chain", chain.id]
    else:
        cases = [case.id for case in CASES if args.case is None or case.id in args.case]
        selection = [arg for case in cases for arg in ("--case", case)]
    variants = list(dict.fromkeys(args.variant or VARIANTS))
    output = (args.output or ROOT / "runs/experiments" /
              f"probe-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({
        "model": model, "chain": args.chain, "cases": cases, "variants": variants,
    }, indent=2) + "\n")
    try:
        for variant in variants:
            game_instructions = VARIANTS[variant]
            if game_instructions is None:
                game_instructions = output / "empty-game-instructions.md"
                game_instructions.write_text("")
            entry = ["-m", "nima.benchmark"]
            if variant == "no-notes":
                entry = ["-c", "from scripts.probe import benchmark_without_notes; "
                               "benchmark_without_notes()"]
            command = [sys.executable, *entry, "--output", str(output / variant),
                       "--game-instructions", str(game_instructions), *selection]
            print(variant, flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            summaries = summarize(output, model, variants, cases, args.chain)
            if summaries[-1]["model_errors"]:
                raise SystemExit(f"{variant} had model errors; see {output / 'report.md'}")
    except subprocess.CalledProcessError as exc:
        summarize(output, model, variants, cases, args.chain)
        raise SystemExit(exc.returncode) from exc
    print(f"Report: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
