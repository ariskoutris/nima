"""Grade task-list runs from their logged RAM states."""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints

from nima.attempt import Ending
from nima.benchmark import CASES, CHAINS, Case, Grader
from nima.ram_state import GroundCharacter, Inventory, RamState, TeamMember

RAM_FORMAT = 46
BY_TASK = {case.task.strip(): case for case in CASES}
BY_TASK.update({case.task.strip(): case for chain in CHAINS for case in chain.cases})


@dataclass(frozen=True)
class Snapshot:
    attempt: int
    after_turn: int
    ended: Ending | None
    state: RamState


@dataclass(frozen=True)
class FirstReach:
    attempt: int
    after_turn: int
    task: str
    own_task: bool


@dataclass(frozen=True)
class Grade:
    case: str
    task: str
    attempts: int
    reached: bool | Literal["impossible"]
    first_reached_at: FirstReach | None
    final: bool | None


@dataclass(frozen=True)
class Ungraded:
    task: str
    reason: str  # no benchmark case has the task, or why its grader could not start


@dataclass(frozen=True)
class Report:
    grades: tuple[Grade, ...]
    ungraded: tuple[Ungraded, ...]


@cache
def _fields(cls: type) -> dict:
    return get_type_hints(cls)


def _decode(value, expected):
    """Validate the RAM log's JSON types and restore its dataclasses and tuples."""
    args = get_args(expected)
    if type(None) in args:
        return None if value is None else _decode(value, args[0])
    if expected in (Snapshot, RamState, GroundCharacter, TeamMember, Inventory):
        fields = _fields(expected)
        if isinstance(value, dict) and value.keys() == fields.keys():
            return expected(**{key: _decode(value[key], kind) for key, kind in fields.items()})
    elif get_origin(expected) is tuple and isinstance(value, list):
        if args[-1] is Ellipsis:
            return tuple(_decode(item, args[0]) for item in value)
        if len(value) == len(args):
            return tuple(_decode(item, kind) for item, kind in zip(value, args, strict=True))
    elif get_origin(expected) is Literal:
        if value in args:
            return value
    elif type(value) is expected:
        return value
    raise ValueError(f"expected {expected}, got {value!r}")


def decode_snapshot(row: dict) -> Snapshot:
    """Restore a logged RAM state and its attempt and turn numbers.

    Raises:
        ValueError: if the row does not match the RAM log schema.
    """
    return _decode(row, Snapshot)


def _rows(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open() as source:
        for line, text in enumerate(source, 1):
            try:
                row = json.loads(text)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except ValueError as error:
                raise ValueError(f"{path} line {line}: {error}") from error
            yield line, row


def _task(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"invalid task {text!r}")
    return text.strip()


def _attempts(path: Path) -> dict[int, str]:
    attempts = {}
    for line, row in _rows(path):
        try:
            if row["event"] == "attempt_start":
                number = _decode(row["attempt"], int)
                if number in attempts:
                    raise ValueError(f"duplicate attempt {number}")
                attempts[number] = _task(row["task"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"{path} line {line}: {error}") from error
    return attempts


def _snapshots(path: Path, attempts: dict[int, str]) -> list[Snapshot]:
    states = []
    for line, row in _rows(path):
        try:
            snapshot = decode_snapshot(row)
            if snapshot.attempt not in attempts:
                raise ValueError(f"unknown attempt {snapshot.attempt}")
            states.append(snapshot)
        except ValueError as error:
            raise ValueError(f"{path} line {line}: {error}") from error
    if not states:
        raise ValueError(f"{path} has no states")
    return states


def _grade(case: Case, states: list[Snapshot], attempts: dict[int, str]) -> Grade:
    task = case.task.strip()
    count = sum(played == task for played in attempts.values())
    if case.criterion == "impossible":
        return Grade(case.id, task, count, "impossible", None, None)

    grader = Grader(case, states[0].state)
    first = None
    for snapshot in states:
        final = grader.reached(snapshot.state)
        if final and first is None:
            played = attempts[snapshot.attempt]
            first = FirstReach(snapshot.attempt, snapshot.after_turn, played, played == task)
    return Grade(case.id, task, count, first is not None, first, final)


def grade_run(run: Path) -> Report:
    """Grade each distinct given or played task over the entire run.

    Raises:
        ValueError: if the log format or a RAM snapshot is invalid.
        OSError: if a required file cannot be read.
    """
    ram = run / "ram.jsonl"
    if not ram.is_file():
        raise ValueError(f"missing {ram}")
    config = json.loads((run / "config.json").read_text())
    if _decode(config["format_version"], int) < RAM_FORMAT:
        raise ValueError(f"RAM grading requires format_version >= {RAM_FORMAT}")
    given = config["run"]["tasks"]
    if not isinstance(given, list):
        raise ValueError("expected a list of run.tasks")
    attempts = _attempts(run / "turns.jsonl")
    states = _snapshots(ram, attempts)
    tasks = dict.fromkeys(_task(text) for text in [*given, *attempts.values()])
    grades, ungraded = [], []
    for task in tasks:
        if task not in BY_TASK:
            ungraded.append(Ungraded(task, "no benchmark case"))
            continue
        try:
            grades.append(_grade(BY_TASK[task], states, attempts))
        except ValueError as error:  # a grader that needs a start the run's first state lacks
            ungraded.append(Ungraded(task, str(error)))
    return Report(tuple(grades), tuple(ungraded))


def _cell(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", r"\|")


def _print_run(run: Path, report: Report) -> None:
    print(f"## {run.name}\n")
    print("| Case | Task | Attempts | Reached | First attempt | After turn "
          "| Task played | Own task | Final |")
    print("|---|---|---:|---|---:|---:|---|---|---|")
    for grade in report.grades:
        first = grade.first_reached_at
        where = "- | - | - | -"
        if first:
            where = (f"{first.attempt} | {first.after_turn} | {_cell(first.task)} | "
                     f"{'yes' if first.own_task else 'no'}")
        reached = {True: "yes", False: "no", "impossible": "impossible"}[grade.reached]
        final = {True: "yes", False: "no", None: "-"}[grade.final]
        print(f"| {grade.case} | {_cell(grade.task)} | {grade.attempts} | {reached} | "
              f"{where} | {final} |")
    for item in report.ungraded:
        print(f"| ungraded | {_cell(item.task)} | - | {_cell(item.reason)} | - | - | - | - | - |")
    print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--output", type=Path, metavar="DIR")
    args = parser.parse_args(argv)
    results = defaultdict(list)
    for run in args.runs:
        try:
            report = grade_run(run)
            output = args.output / run.name if args.output else run
            output.mkdir(parents=True, exist_ok=True)
            (output / "grades.json").write_text(
                json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n"
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"{run}: {error}")
        _print_run(run, report)
        for grade in report.grades:
            results[grade.case].append(grade.reached)

    if len(args.runs) > 1:
        print("## Summary\n\n| Case | Runs reached |\n|---|---|")
        for case, values in results.items():
            score = ("impossible" if "impossible" in values
                     else f"{values.count(True)}/{len(values)}")
            print(f"| {case} | {score} |")


if __name__ == "__main__":
    main()
