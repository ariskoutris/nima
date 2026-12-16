"""Compare actor variants and models on the game benchmark or on one task list."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nima import (  # noqa: E402 (needs ROOT on sys.path)
    GAME_INSTRUCTIONS,
    STATE,
    benchmark,
    chat,
    model,
    play_tasks,
    prompts,
)
from nima.benchmark import CASES, CHAINS  # noqa: E402
from nima.chat import ChatSettings, read_settings  # noqa: E402


@dataclass(frozen=True)
class Variant:
    """The game instructions a variant plays with (None: empty) and, for a model variant, the
    OpenRouter model and providers that replace [model] name and provider.only. A task list
    run's review, orchestrator and reconcile use the model of the variant each names, or this
    variant's model when it names none."""

    game_instructions: Path | None
    model: str | None = None
    providers: tuple[str, ...] = ()
    review: str | None = None
    orchestrator: str | None = None
    reconcile: str | None = None


# Model variants keep the rest of [model]. Providers chosen on 2026-12-15 among OpenRouter
# endpoints that take images, tools and structured outputs, preferring the model's maker;
# "openai" names OpenAI's standard tier, not its flex or priority tier. Measured that day:
# Google's Muse Ember endpoint wrote prose before the JSON answer, Parasail's MiniMax endpoint
# filled max_tokens with whitespace, and DeepSeek's own endpoint is excluded by the account's
# privacy setting against providers that train on paid requests.
VARIANTS = {
    "baseline": Variant(None),
    "game-instructions": Variant(GAME_INSTRUCTIONS),
    "no-notes": Variant(GAME_INSTRUCTIONS),
    "muse-ember-1.1": Variant(GAME_INSTRUCTIONS, "meta/muse-ember-1.1", ("Meta",)),
    "deepseek-v4.1-flash": Variant(GAME_INSTRUCTIONS, "deepseek/deepseek-v4.1-flash-1214",
                                   ("Parasail",)),
    "minimax-m3.1-flash": Variant(GAME_INSTRUCTIONS, "minimax/minimax-m3.1-flash", ("Together",)),
    "mimo-v2.6-flash": Variant(GAME_INSTRUCTIONS, "xiaomi/mimo-v2.6-flash", ("Xiaomi",)),
    "hy4-flash": Variant(GAME_INSTRUCTIONS, "tencent/hy4-flash", ("Tencent",)),
    "gpt-6-luna": Variant(GAME_INSTRUCTIONS, "openai/gpt-6-luna", ("openai",)),
    "ember-actor-glm-rest": Variant(GAME_INSTRUCTIONS, "meta/muse-ember-1.1", ("Meta",),
                                    review="game-instructions",
                                    orchestrator="game-instructions",
                                    reconcile="game-instructions"),
    "ember-glm-reconcile": Variant(GAME_INSTRUCTIONS, "meta/muse-ember-1.1", ("Meta",),
                                   reconcile="game-instructions"),
}


def settings(variant: str) -> ChatSettings:
    """The [model] settings a variant plays with."""
    config, chosen = read_settings(), VARIANTS[variant]
    if chosen.model is None:
        return config
    provider = {**config.request.get("provider", {}), "only": list(chosen.providers)}
    return replace(config, name=chosen.model, request={**config.request, "provider": provider})


def benchmark_with_model(variant: str) -> None:
    """Run the benchmark with a model variant's model and providers."""
    chosen = settings(variant)
    with patch.object(benchmark, "read_settings", lambda: chosen):
        benchmark.main()


def role_settings(variant: str, role: str) -> ChatSettings:
    """The settings of a variant's review, orchestrator or reconcile."""
    return settings(getattr(VARIANTS[variant], role) or variant)


def play_tasks_with_model(variant: str, attempts: int) -> None:
    """Play a task list with a variant's models and providers, ending after ``attempts``."""
    chosen = settings(variant)
    capped = partial(play_tasks.play_tasks, max_run_attempts=attempts)
    reviewer = partial(play_tasks.ChatReviewer, role_settings(variant, "review"))
    orchestrator = partial(play_tasks.ChatOrchestrator, role_settings(variant, "orchestrator"))
    reconciler = partial(play_tasks.ChatReconciler, role_settings(variant, "reconcile"))
    with (patch.object(play_tasks, "read_settings", lambda: chosen),
          patch.object(play_tasks, "play_tasks", capped),
          patch.object(play_tasks, "ChatReviewer", lambda _: reviewer()),
          patch.object(play_tasks, "ChatOrchestrator", lambda _: orchestrator()),
          patch.object(play_tasks, "ChatReconciler", lambda _: reconciler())):
        play_tasks.main()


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


def _rows(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []


def _cost(logs: list[Path]) -> float | None:
    """The USD cost of the model requests in turn logs and the model_calls.jsonl and
    orchestrator_calls.jsonl beside them, or None when an endpoint didn't report one."""
    tokens = []
    for log in logs:
        for row in _rows(log) + _rows(log.with_name("model_calls.jsonl")):
            used = row.get("tokens")
            tokens += used if isinstance(used, list) else [used]
        tokens += [chat.token_usage(row["response"])
                   for row in _rows(log.with_name("orchestrator_calls.jsonl"))]
    # A request with no usage failed before the endpoint charged for it.
    costs = [used["cost"] for used in tokens if used is not None]
    return None if None in costs else round(sum(costs), 4)


def _median_turn_ms(logs: list[Path]) -> int | None:
    latencies = []
    for log in logs:
        for line in log.read_text().splitlines():
            turn = json.loads(line)
            if turn["event"] in ("action", "stop") and turn["source"] == "actor":
                latencies.append(turn["model_ms"])
    return round(statistics.median(latencies)) if latencies else None


def summarize(output: Path, variants: list[str], cases: list[str],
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
        summaries.append({"variant": variant, "model": settings(variant).name, "cases": rows,
                          **counts, "median_turn_ms": _median_turn_ms(logs),
                          "cost_usd": _cost(logs)})
    (output / "summary.json").write_text(json.dumps({
        "chain": chain, "selected_cases": cases, "variants": summaries,
    }, indent=2) + "\n")
    (output / "report.md").write_text(_report(cases, chain, summaries))
    return summaries


def summarize_task_lists(output: Path, variants: list[str]) -> list[dict]:
    """Write summary.json and report.md comparing how far each variant's task list run got,
    and return their summaries."""
    summaries = []
    for variant in variants:
        folder = output / variant
        if not (folder / "tasks.json").is_file():
            continue
        run = json.loads((folder / "tasks.json").read_text())
        turns = _rows(folder / "turns.jsonl")
        states = _rows(folder / "ram.jsonl")
        dungeon = [(row["attempt"], tuple(row["state"]["dungeon_location"])) for row in states
                   if row["state"]["dungeon_location"]]
        summaries.append({
            "variant": variant, "model": settings(variant).name, "ended": run["ended"],
            "error": run["error"], "attempts": run["attempts"],
            "actions": sum(row["event"] in ("action", "stop") for row in turns),
            "first_dungeon_attempt": dungeon[0][0] if dungeon else None,
            # Dungeon ids don't follow story order, so each dungeon keeps its deepest floor.
            "deepest_floors": {str(place): max(floor for _, (other, floor) in dungeon
                                               if other == place)
                               for place in dict.fromkeys(place for _, (place, _) in dungeon)},
            "ground_maps": len({row["state"]["ground_map"] for row in states
                                if row["state"]["ground_map"] is not None}),
            "median_turn_ms": _median_turn_ms([folder / "turns.jsonl"]),
            "cost_usd": _cost([folder / "turns.jsonl"])})
    (output / "summary.json").write_text(json.dumps({"variants": summaries}, indent=2) + "\n")
    columns = {"model": "Model", "ended": "Ended", "attempts": "Attempts", "actions": "Actions",
               "first_dungeon_attempt": "First dungeon attempt",
               "deepest_floors": "Deepest floor by dungeon", "ground_maps": "Ground maps",
               "median_turn_ms": "Median turn ms", "cost_usd": "Cost USD"}
    lines = ["# Task list comparison", "", "| Variant | " + " | ".join(columns.values()) + " |",
             "|---|" + "---|" * len(columns)]
    for item in summaries:
        values = [str(item[key]) if item[key] is not None else "—" for key in columns]
        lines.append(f"| {item['variant']} | " + " | ".join(values) + " |")
    lines += [f"- {item['variant']}: {item['error']}" for item in summaries if item["error"]]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return summaries


def _report(cases: list[str], chain: str | None, summaries: list[dict]) -> str:
    lines = ["# Probe comparison", ""]
    if chain:
        lines += [f"Chain: {chain}", ""]
    metrics = {"reached": "Reached"}
    if not chain:
        metrics.update(claimed_reached="Claimed reached", missed="Missed",
                       claimed_unreached="Claimed unreached")
    metrics.update(model_errors="Model errors", median_turn_ms="Median turn ms",
                   cost_usd="Cost USD")
    lines += ["| Variant | Model | Cases | " + " | ".join(metrics.values()) + " |",
              "|---|---|---:|" + "---:|" * len(metrics)]
    for item in summaries:
        values = [str(item[key]) if item[key] is not None else "—" for key in metrics]
        lines.append(f"| {item['variant']} | {item['model']} | "
                     f"{len(item['cases'])}/{len(cases)} | " + " | ".join(values) + " |")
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


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    played = parser.add_mutually_exclusive_group()
    played.add_argument("--chain", choices=[chain.id for chain in CHAINS])
    played.add_argument("--case", action="append", choices=[case.id for case in CASES])
    played.add_argument("--tasks", type=Path,
                        help="play this task file with each variant instead of benchmark cases")
    parser.add_argument("--state", type=Path,
                        help="save state a task list starts from (default: [game] state)")
    parser.add_argument("--attempts", type=_positive,
                        help="attempts after which a task list run ends "
                             f"(default: {play_tasks.MAX_RUN_ATTEMPTS})")
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    parser.add_argument("--output", type=Path,
                        help="new run directory (default: timestamped under runs/experiments)")
    args = parser.parse_args(argv)
    # Model variants are paid and run only when named.
    defaults = [variant for variant, chosen in VARIANTS.items()
                if chosen.model is None and not (args.tasks and variant == "no-notes")]
    variants = list(dict.fromkeys(args.variant or defaults))
    if args.tasks and "no-notes" in variants:
        parser.error("no-notes plays benchmark cases only")
    if not args.tasks and (args.state or args.attempts is not None):
        parser.error("--state and --attempts need --tasks")
    output = (args.output or ROOT / "runs/experiments" /
              f"probe-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}").resolve()
    if args.tasks:
        compare_task_lists(args.tasks, args.state or STATE,
                           args.attempts or play_tasks.MAX_RUN_ATTEMPTS, variants, output)
        return
    chain = next((chain for chain in CHAINS if chain.id == args.chain), None)
    if chain:
        cases = [case.id for case in chain.cases]
        selection = ["--chain", chain.id]
    else:
        cases = [case.id for case in CASES if args.case is None or case.id in args.case]
        selection = [arg for case in cases for arg in ("--case", case)]
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({
        "chain": args.chain, "cases": cases,
        "variants": {variant: settings(variant).name for variant in variants},
    }, indent=2) + "\n")
    try:
        for variant in variants:
            game_instructions = _game_instructions(variant, output)
            entry = ["-m", "nima.benchmark"]
            if variant == "no-notes":
                entry = ["-c", "from scripts.probe import benchmark_without_notes; "
                               "benchmark_without_notes()"]
            elif VARIANTS[variant].model:
                entry = ["-c", "from scripts.probe import benchmark_with_model; "
                               f"benchmark_with_model({variant!r})"]
            command = [sys.executable, *entry, "--output", str(output / variant),
                       "--game-instructions", str(game_instructions), *selection]
            print(variant, flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            summaries = summarize(output, variants, cases, args.chain)
            if summaries[-1]["model_errors"]:
                raise SystemExit(f"{variant} had model errors; see {output / 'report.md'}")
    except subprocess.CalledProcessError as exc:
        summarize(output, variants, cases, args.chain)
        raise SystemExit(exc.returncode) from exc
    print(f"Report: {output / 'report.md'}", flush=True)


def _game_instructions(variant: str, output: Path) -> Path:
    game_instructions = VARIANTS[variant].game_instructions
    if game_instructions is None:
        game_instructions = output / "empty-game-instructions.md"
        game_instructions.write_text("")
    return game_instructions


def compare_task_lists(tasks: Path, state: Path, attempts: int, variants: list[str],
                       output: Path) -> None:
    """Play the task file from ``state`` with each variant, every run ending after
    ``attempts``. A run that ends in an error or crashes doesn't stop the variants after it;
    a crashed run without tasks.json is left out of the report."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({
        "tasks": str(tasks), "state": str(state), "attempts": attempts,
        "variants": {variant: settings(variant).name for variant in variants},
    }, indent=2) + "\n")
    for variant in variants:
        command = [sys.executable, "-c", "from scripts.probe import play_tasks_with_model; "
                   f"play_tasks_with_model({variant!r}, {attempts})",
                   "--tasks", str(tasks.resolve()), "--state", str(state.resolve()),
                   "--output", str(output / variant),
                   "--game-instructions", str(_game_instructions(variant, output))]
        print(variant, flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"{variant} exited with {exc.returncode}", flush=True)
        summarize_task_lists(output, variants)
    print(f"Report: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
