"""Serve the live view and coordinate operator input with an orchestrated task list run."""

from __future__ import annotations

import argparse
import itertools
import json
import signal
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from emulator import Frame, GbaEmulator
from nima import CORE, KNOWLEDGE, ROM, STATE
from nima.actions import GAME_ACTIONS, GameAction
from nima.actor import Actor
from nima.attempt import ATTEMPT_LIMIT, MAX_ATTEMPTS, Attempt, Ending, HandOff, Interrupted
from nima.chat import read_settings
from nima.knowledge import Knowledge, Learned, read_learned
from nima.memory import ReviewInput
from nima.model import ChatModel, Model
from nima.orchestrator import ChatOrchestrator, Orchestrator, OrchestratorError, TaskList
from nima.play_tasks import RunResult, TaskRun, report
from nima.ram_state import check_rom
from nima.review import ChatReviewer, Finding, Review, Reviewer, ReviewError
from nima.run_log import RunLog
from nima.session import (
    HOLD_TICKS,
    RELEASE_TICKS,
    TICK_SECONDS,
    Checkpoint,
    GameplaySession,
    read_checkpoint,
    read_ss0,
)

COMMANDS = ("start", "pause", "turn", "manual", "reset", "give", "edit", "remove")
MAX_TASK_LENGTH = 1000
SCREEN_WAIT_SECONDS = 15


@dataclass(frozen=True)
class Manual:
    action: GameAction


@dataclass(frozen=True)
class Load:
    checkpoint: Checkpoint | None  # None reloads the current checkpoint


@dataclass(frozen=True)
class GiveTask:
    text: str


@dataclass(frozen=True)
class EditTask:
    id: int
    text: str


@dataclass(frozen=True)
class RemoveTask:
    id: int


@dataclass(frozen=True)
class Published:
    """What the view shows of the log and the actor's memory, copied by the worker when
    neither is changing."""

    history: list[dict]
    notes: list[str]


@dataclass(frozen=True)
class Step:
    """Let the orchestrator choose and the actor play the chosen task's next attempt."""


TaskChange = GiveTask | EditTask | RemoveTask
Request = Manual | Load | TaskChange
Work = Request | Step
# What the worker is doing, shown as the status while the run isn't paused or in error.
Phase = Literal["choosing", "thinking", "reviewing"]


class _ReviewerPhase:
    """The reviewer, showing the run as reviewing while it judges."""

    def __init__(self, reviewer: Reviewer, run: LiveRun) -> None:
        self._reviewer, self._run = reviewer, run

    def review(self, input: ReviewInput) -> Review:
        self._run.set_phase("reviewing")
        return self._reviewer.review(input)


class LiveRun:
    """Play a task list the operator keeps, with the orchestrator choosing each task, on a
    worker thread, and apply operator input at turn boundaries.

    The run never ends by itself: when the orchestrator chooses no task it idles until the
    operator gives or edits one. Pause takes effect after the turn in progress; manual moves
    and task changes made while paused apply at once, except an edit or removal of the task
    being played, which waits for its attempt to end. Loading a state (or reset) interrupts
    the attempt in progress and starts a fresh task list; knowledge is kept.
    """

    def __init__(self, rom: Path, core: Path, state: Path, output: Path, model: Model,
                 reviewer: Reviewer, orchestrator: Orchestrator, hold_ticks: int,
                 release_ticks: int, knowledge: str = "",
                 learned: tuple[Learned, ...] = ()) -> None:
        if output.exists():
            raise FileExistsError(f"session output already exists: {output}")
        self.output = output
        self._rom, self._core = rom, core
        self._checkpoint = read_checkpoint(state)
        self._hold_ticks, self._release_ticks = hold_ticks, release_ticks
        self._known = Knowledge(knowledge, learned)
        self._log = RunLog(output, model,
                           {"kind": "live", "rom": str(rom), "core": str(core),
                            "initial_state": str(state), "hold_ticks": hold_ticks,
                            "release_ticks": release_ticks, "attempt_limit": ATTEMPT_LIMIT,
                            "max_attempts": MAX_ATTEMPTS},
                           self._known)
        self._actor = Actor(self._log.model, self._known)
        self._reviewer = _ReviewerPhase(reviewer, self)
        self._orchestrator = orchestrator
        self._attempts = itertools.count(1)
        self._session: GameplaySession | None = None
        self._tasks: TaskRun | None = None
        self._played = 0  # attempts of the current list
        self._playing: int | None = None  # the task whose attempt is in progress
        self._findings: list[Finding] = []  # from the last review
        self._published_memory = Published([], [])
        self._condition = threading.Condition()
        self._mode = "paused"  # paused | running | one_turn
        self._idle = False  # the orchestrator chose no task since the list last changed
        self._phase: Phase | None = None
        self._requests: deque[Request] = deque()
        self._error = self._notice = ""
        self._loaded = self._stopping = False
        self._reset_count = 0
        self._published: tuple[int, int] | None = None  # image index and tick
        self._game_state: dict | None = None
        self._screen_condition = threading.Condition()
        self._screen: Frame | None = None
        self._screen_revision = 0
        self._stream_tick = 0

    def snapshot(self) -> dict:
        with self._condition:
            tasks = self._tasks.tasks.tasks if self._tasks else ()
            choice = self._tasks.choice if self._tasks else None
            playing = self._tasks.tasks.task(self._playing) if self._tasks and self._playing \
                else None
            return {"status": self._status(), "error": self._error, "notice": self._notice,
                    "running": self._mode != "paused", "idle": self._idle,
                    "reset_count": self._reset_count,  # also the number of the task list
                    "tasks": [{"id": task.id, "text": task.text, "state": task.state,
                               "reason": task.reason, "blocker": task.blocker,
                               "origin": task.origin, "attempts": len(task.hand_offs)}
                              for task in tasks],
                    "playing": None if playing is None else {"id": playing.id,
                                                              "text": playing.text},
                    "orchestrator": None if choice is None else {
                        "reasoning": choice.reasoning, "guidance": choice.guidance,
                        "update": None if choice.update is None else {
                            "kind": type(choice.update).__name__.lower(),
                            **asdict(choice.update)}},
                    "pending": [self._describe(request) for request in self._requests
                                if not isinstance(request, Manual)],
                    "game_state": self._game_state,
                    "history": self._published_memory.history,
                    "notes": self._published_memory.notes,
                    "findings": [asdict(finding) for finding in self._findings],
                    "model": self._log.model.name,
                    "actions": list(GAME_ACTIONS), "output": str(self.output)}

    def wait_for_screen(self, after: int | None) -> tuple[bytes, int, int]:
        """Return the screen PNG, its revision and tick once it is newer than ``after``.

        Returns the current screen immediately when ``after`` is None, and after
        SCREEN_WAIT_SECONDS at the latest.
        """
        with self._screen_condition:
            if after is not None:
                self._screen_condition.wait_for(
                    lambda: self._screen_revision > after or self._stopping,
                    timeout=SCREEN_WAIT_SECONDS)
            screen, revision, tick = self._screen, self._screen_revision, self._stream_tick
        return (screen.png_bytes() if screen else b""), revision, tick

    def control(self, data: dict) -> None:
        """Apply operator input from the live view.

        Raises:
            ValueError: when the input is malformed or cannot run yet.
        """
        if not isinstance(data, dict) or set(data) - {"command", "action", "id", "text", "list"}:
            raise ValueError("unknown control field")
        command = data.get("command")
        if command not in COMMANDS:
            raise ValueError("unknown command")
        action, id, text = data.get("action"), data.get("id"), data.get("text")
        if (action is not None) != (command == "manual") or (
                command == "manual" and action not in GAME_ACTIONS):
            raise ValueError("a manual command needs a valid action, and only it")
        names_task = command in ("edit", "remove")
        if any((data.get(key) is not None) != names_task or (names_task and (
                not isinstance(data[key], int) or isinstance(data[key], bool)))
               for key in ("id", "list")):
            raise ValueError("edit and remove need a task id and the list it is in, and only they")
        if (text is not None) != (command in ("give", "edit")) or (text is not None and (
                not isinstance(text, str) or not text.strip() or len(text) > MAX_TASK_LENGTH)):
            raise ValueError(f"give and edit need task text of at most {MAX_TASK_LENGTH} "
                             "characters, and only they")
        with self._condition:
            self._require_loaded()
            # Task ids start again in each list; a request made on an earlier one names
            # another task.
            if names_task and data["list"] != self._reset_count:
                raise ValueError("the task list was replaced; look at the new list and try again")
            match command:
                case "start" | "turn":
                    self._error = self._notice = ""
                    self._mode = "running" if command == "start" else "one_turn"
                case "pause":
                    self._mode = "paused"
                case "manual":
                    self._mode = "paused"
                    self._error = self._notice = ""
                    self._requests.append(Manual(GAME_ACTIONS[action]))
                case "reset":
                    self._queue_load(Load(None))
                case "give":
                    self._requests.append(GiveTask(text.strip()))
                case "edit":
                    self._requests.append(EditTask(id, text.strip()))
                case "remove":
                    self._requests.append(RemoveTask(id))
            self._condition.notify_all()

    def load_state_upload(self, data: bytes, format: str) -> None:
        """Load an uploaded .state or .ss0 checkpoint and make it the reset target.

        Raises:
            ValueError: for an unknown format, unreadable data, or before the emulator is ready.
        """
        if format not in ("state", "ss0"):
            raise ValueError("choose a .state or .ss0 file")
        if not data:
            raise ValueError("state file is empty")
        checkpoint = read_ss0(data) if format == "ss0" else Checkpoint(data)
        with self._condition:
            self._require_loaded()
            self._queue_load(Load(checkpoint))
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        with self._screen_condition:
            self._screen_condition.notify_all()

    def set_phase(self, phase: Phase) -> None:
        with self._condition:
            self._phase = phase

    def run(self) -> None:
        """Run the worker loop until stop(); failures end the loop and show as an error."""
        try:
            self._run()
        except Exception as exc:
            self._fail(f"{type(exc).__name__}: {exc}")

    def _run(self) -> None:
        with GbaEmulator(self._rom, self._core) as emulator:
            emulator.on_frame = self._stream
            session = GameplaySession(emulator, self.output,
                                      self._hold_ticks, self._release_ticks)
            session.load(self._checkpoint)
            self._session = session
            with self._condition:
                self._new_list()
            self._after_step()
            with self._condition:
                self._loaded = True
                self._condition.notify_all()
            while work := self._next():
                match work:
                    case Step():
                        self._step()
                    case _:
                        self._apply(work)

    def _next(self) -> Work | None:
        """Wait for the next request, or a step when the run should go on; None to stop."""
        with self._condition:
            self._condition.wait_for(lambda: self._stopping or self._requests or (
                self._mode != "paused" and not self._idle and self._has_tasks()))
            if self._stopping:
                return None
            return self._requests.popleft() if self._requests else Step()

    def _step(self) -> None:
        assert self._tasks is not None
        self.set_phase("choosing")
        chosen = self._tasks.choose()
        with self._condition:
            self._phase = None
            match chosen:
                case OrchestratorError(message=message):
                    self._error = f"Orchestrator failed: {message}"
                    self._mode = "paused"
                    return
                case None:
                    self._idle = True
                    self._notice = "No task to play: give or edit a task to go on."
                    self._write_report()
                    return
            # A change to the chosen task, or a load, made while the orchestrator chose
            # applies first; the orchestrator then chooses again.
            if self._stopping or any(
                    isinstance(request, Load) or (isinstance(request, EditTask | RemoveTask)
                                                  and request.id == chosen)
                    for request in self._requests):
                self._write_report()
                return
            self._playing = chosen
            self._write_report()
        hand_off = self._tasks.play(chosen, self._between_turns)
        with self._condition:
            self._phase, self._playing = None, None
            self._played += 1
            match hand_off:
                case HandOff(attempt=Attempt(ended="model_error", error=error)):
                    self._error = f"Model failed: {error}"
                    self._mode = "paused"
                case HandOff(review=ReviewError(message=message)):
                    self._error = f"Review failed: {message}"
                    self._mode = "paused"
                    self._findings = []
                case HandOff(review=Review(findings=findings)):
                    self._findings = list(findings)
            self._write_report()
        self._after_step()

    def _between_turns(self, _turn: int, ended: Ending | None) -> None:
        """Before a turn, hold the attempt while paused, applying operator input meanwhile.
        Raise Interrupted when a load is waiting or the run stops, also once the attempt has
        ended, so the replaced game is not reviewed."""
        self._after_step()
        if ended is not None:
            with self._condition:
                if self._stopping or any(isinstance(item, Load) for item in self._requests):
                    raise Interrupted
            return
        while True:
            with self._condition:
                self._phase = None
                self._condition.wait_for(lambda: self._stopping or self._mode != "paused"
                                         or self._applicable() is not None)
                if self._stopping or any(isinstance(item, Load) for item in self._requests):
                    raise Interrupted
                request = self._applicable()
                if request is None:
                    if self._mode == "one_turn":
                        self._mode = "paused"
                    self._phase = "thinking"
                    return
                self._requests.remove(request)
            self._apply(request)

    def _applicable(self) -> Request | None:
        """The first waiting request that can apply mid-attempt: a load, a manual move or a
        task change that leaves the task being played alone."""
        for request in self._requests:
            match request:
                case EditTask(id=id) | RemoveTask(id=id) if id == self._playing:
                    continue
                case _:
                    return request
        return None

    def _apply(self, request: Request) -> None:
        assert self._session is not None and self._tasks is not None
        match request:
            case Manual(action):
                transition = self._actor.manual(self._session, action)
                with self._condition:
                    self._log.record_manual(action, transition)
                self._after_step()
            case Load(checkpoint):
                self._archive_list()
                self._load(checkpoint)
            case _:
                with self._condition:
                    try:
                        match request:
                            case GiveTask(text):
                                self._tasks.tasks.give(text)
                            case EditTask(id, text):
                                self._tasks.tasks.edit(id, text)
                            case RemoveTask(id):
                                self._tasks.tasks.remove(id)
                    except ValueError as exc:
                        self._notice = f"Task list unchanged: {exc}"
                        return
                    if not isinstance(request, RemoveTask):
                        self._idle = False
                    self._write_report()

    def _load(self, checkpoint: Checkpoint | None) -> None:
        assert self._session is not None
        session = self._session
        session.save_state(f"before-reset-{session.image_index:06d}.state")
        try:
            session.load(checkpoint if checkpoint is not None else self._checkpoint)
        except Exception as exc:
            self._fail(f"Could not load state: {exc}")
            return
        if checkpoint is not None:
            self._checkpoint = checkpoint
        self._actor.reset()
        with self._condition:
            self._log.record_reset(session.last_observation.screenshot)
            self._reset_count += 1
            self._new_list()
            self._error = ""
            self._notice = ("Loaded state" if checkpoint is not None else "Reset") + \
                "; the task list starts afresh."
        self._after_step()

    def _archive_list(self) -> None:
        """Keep the report of the list a load replaces, named by its number."""
        for name in ("tasks.json", "report.md"):
            path = self.output / name
            if path.exists():
                path.replace(self.output / f"{path.stem}-{self._reset_count}{path.suffix}")

    def _new_list(self) -> None:
        assert self._session is not None
        self._tasks = TaskRun(TaskList(), self._actor, self._known, self._log, self._session,
                              self._orchestrator, self._reviewer, self._attempts)
        self._played, self._idle, self._findings = 0, False, []
        self._write_report()

    def _write_report(self) -> None:
        if self._tasks is not None:
            report(RunResult(None, None, self._tasks.tasks.tasks, self._played), self.output)

    def _has_tasks(self) -> bool:
        return self._tasks is not None and bool(self._tasks.tasks.tasks)

    def _after_step(self) -> None:
        """Publish the log and memory, and save and publish the session's state if the game
        ran since the last call. Called on the worker when neither is changing.

        The live screen shows only streamed ticks; screenshots appear with their action.
        """
        session = self._session
        assert session is not None
        with self._condition:
            self._published_memory = Published(self._log.recent(), list(self._actor.notes))
        # The tick alone repeats after a reset; the image index alone misses idle ticks.
        if (session.image_index, session.tick) == self._published:
            return
        self._published = (session.image_index, session.tick)
        session.save_state("latest.state")
        with self._condition:
            self._game_state = asdict(session.ram_state())
            self._condition.notify_all()
        with self._screen_condition:
            self._stream_tick = session.tick

    def _fail(self, message: str) -> None:
        with self._condition:
            self._error = message
            self._mode = "paused"
            self._condition.notify_all()

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise ValueError(self._error or "emulator is not ready")

    def _queue_load(self, load: Load) -> None:
        self._mode = "paused"
        self._error = self._notice = ""
        self._requests.append(load)

    def _status(self) -> str:
        if self._error:
            return "error"
        if not self._loaded:
            return "loading"
        if any(isinstance(request, Load) for request in self._requests):
            return "resetting"
        if self._phase is not None:
            return self._phase
        if self._mode == "paused":
            return "paused"
        return "idle" if self._idle or not self._has_tasks() else "running"

    def _describe(self, request: TaskChange | Load) -> str:
        match request:
            case GiveTask(text):
                return f"give: {text}"
            case EditTask(id, text):
                return f"edit task {id}: {text}{self._waits(id)}"
            case RemoveTask(id):
                return f"remove task {id}{self._waits(id)}"
            case Load():
                return "load state"

    def _waits(self, id: int) -> str:
        return " (after its attempt)" if id == self._playing else ""

    def _stream(self, frame: Frame) -> None:
        with self._screen_condition:
            self._stream_tick += 1
            if self._screen is None or frame.rgba != self._screen.rgba:
                self._screen = frame
                self._screen_revision += 1
                self._screen_condition.notify_all()
        time.sleep(TICK_SECONDS)




def handler_for(run: LiveRun):
    page = (Path(__file__).parent / "static/live.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, body: bytes, content_type: str,
                    headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            request = urlsplit(self.path)
            path = request.path
            observation_number = path.removeprefix("/api/observation/")
            if path == "/":
                self.respond(200, page, "text/html; charset=utf-8")
            elif path == "/api/state":
                self.respond(200, json.dumps(run.snapshot()).encode(), "application/json")
            elif path == "/api/screen":
                after = request.query.removeprefix("after=")
                valid = (request.query.startswith("after=") and after.isascii() and
                         after.isdecimal() and len(after) <= 12)
                if request.query and not valid:
                    self.respond(400, b"Invalid screen revision", "text/plain; charset=utf-8")
                    return
                screen, revision, tick = run.wait_for_screen(int(after) if request.query else None)
                if screen and (not request.query or revision > int(after)):
                    self.respond(200, screen, "image/png", {
                        "X-Screen-Revision": str(revision), "X-Game-Tick": str(tick)})
                elif screen:
                    self.respond(204, b"", "image/png")
                else:
                    self.respond(404, b"Screen is loading", "text/plain; charset=utf-8")
            elif path.startswith("/api/observation/") and observation_number.isascii() \
                    and observation_number.isdecimal() and len(observation_number) <= 12:
                screenshot = run.output / "frames" / f"{int(observation_number):06d}.png"
                if screenshot.is_file():
                    self.respond(200, screenshot.read_bytes(), "image/png")
                else:
                    self.respond(404, b"No such observation", "text/plain; charset=utf-8")
            else:
                self.respond(404, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            request = urlsplit(self.path)
            if request.path not in ("/api/control", "/api/load-state"):
                self.respond(404, b"Not found", "text/plain; charset=utf-8")
                return
            try:
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                length = int(self.headers.get("Content-Length", "0"))
                limit = 16 * 1024 * 1024 if request.path == "/api/load-state" else 16384
                if length < 1 or length > limit:
                    raise ValueError("invalid request size")
                if request.path == "/api/control":
                    if content_type != "application/json":
                        raise ValueError("Content-Type must be application/json")
                    run.control(json.loads(self.rfile.read(length)))
                else:
                    if content_type != "application/octet-stream":
                        raise ValueError("Content-Type must be application/octet-stream")
                    if request.query not in ("format=state", "format=ss0"):
                        raise ValueError("choose a .state or .ss0 file")
                    run.load_state_upload(self.rfile.read(length),
                                          request.query.removeprefix("format="))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.respond(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            self.respond(200, json.dumps(run.snapshot()).encode(), "application/json")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROM)
    parser.add_argument("--core", type=Path, default=CORE)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE,
                        help="text the agent starts out knowing")
    parser.add_argument("--learned", type=Path,
                        help="knowledge.jsonl of an earlier run: the entries, retractions and "
                             "confirmations "
                             "the agent starts with")
    parser.add_argument("--port", type=int, default=4545)
    parser.add_argument("--hold-ticks", type=int, default=HOLD_TICKS)
    parser.add_argument("--release-ticks", type=int, default=RELEASE_TICKS)
    args = parser.parse_args()
    if min(args.hold_ticks, args.release_ticks) < 1:
        parser.error("tick counts must be positive")
    check_rom(args.rom)
    settings = read_settings()
    model = ChatModel(settings)  # fails on a missing key before any output exists
    output = args.output or Path("runs/live") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = LiveRun(args.rom, args.core, args.state, output, model, ChatReviewer(settings),
                  ChatOrchestrator(settings), args.hold_ticks, args.release_ticks,
                  args.knowledge.read_text() if args.knowledge else "",
                  read_learned(args.learned.read_text()) if args.learned else ())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(run))
    worker = threading.Thread(target=run.run, daemon=True)
    try:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        worker.start()
        print(f"Live view: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Session files: {output}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        run.stop()
        server.server_close()
        if worker.ident is not None:
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
