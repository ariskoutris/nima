"""Checkpoint loading, observations and the game running in real time."""

import struct
import time
import zlib
from pathlib import Path

import pytest
from fakes import FRAME, Dungeon, Game

from emulator import Frame
from nima.actions import Press, Wait
from nima.ram_state import (
    DUNGEON_MENU_WINDOWS,
    DUNGEON_WINDOW_KIND,
)
from nima.session import (
    CURSOR_BLINK_TICKS,
    DUNGEON_MENU_RELEASE_TICKS,
    DUNGEON_TURN_WAIT_LIMIT,
    HOLD_TICKS,
    MENU_AFTER_TEXT_TICKS,
    RELEASE_TICKS,
    TICK_SECONDS,
    Checkpoint,
    GameplaySession,
    RealtimeSession,
    read_ss0,
)


def png_chunk(kind, payload):
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload)))


@pytest.fixture
def checkpoint_png():
    return (b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"gbAs", zlib.compress(b"core-state"))
            + png_chunk(b"gbAx", b"\x02\0\0\0" + b"\0" * 4 + zlib.compress(b"save-ram"))
            + png_chunk(b"IEND", b""))


def test_ss0_extracts_state_and_ram_from_complete_png(checkpoint_png):
    assert read_ss0(checkpoint_png) == Checkpoint(b"core-state", b"save-ram")


@pytest.mark.parametrize("ending", [
    b"", b"partial", png_chunk(b"IEND", b"unexpected"),
    png_chunk(b"IEND", b"") + b"trailing",
])
def test_ss0_rejects_missing_or_invalid_png_end(checkpoint_png, ending):
    with pytest.raises(ValueError, match="PNG end marker"):
        read_ss0(checkpoint_png[:-12] + ending)


def test_load_resets_counters_and_restores_save_ram(tmp_path):
    game = Game()
    session = GameplaySession(game, tmp_path)
    session.load(Checkpoint(b"start"))
    session.apply(Press("A"))
    session.load(Checkpoint(b"seed-state", b"seed-ram"))
    assert (game.state, game.ram) == (b"seed-state", b"seed-ram")
    assert (session.tick, session.action_count) == (1, 0)
    loaded = session.last_observation
    assert session.observe() == loaded  # nothing ran since the load


def test_checkpoint_round_trips_through_load(tmp_path: Path) -> None:
    game = Game()
    session = GameplaySession(game, tmp_path)
    original = Checkpoint(b"seed-state", b"seed-ram")
    session.load(original)
    captured = session.checkpoint()
    assert captured == original

    session.load(Checkpoint(b"other-state", b"other-ram"))
    session.load(captured)
    assert (game.state, game.ram) == (original.state, original.save_ram)


def test_failed_load_restores_the_previous_game(tmp_path):
    game = Game()
    session = GameplaySession(game, tmp_path)
    session.load(Checkpoint(b"start"))
    with pytest.raises(RuntimeError, match="invalid core state"):
        session.load(Checkpoint(b"bad", b"seed-ram"))
    assert (game.state, game.ram) == (b"start", b"current-ram")


def test_observe_after_idle_records_what_the_idle_ticks_did(tmp_path):
    game = Game()
    session = GameplaySession(game, tmp_path)
    before = session.observe()
    game.frame = Frame(16, 16, b"\xff" * len(FRAME.rgba))
    session.idle(3)
    after = session.observe()
    assert after.frame == game.frame and after.screenshot != before.screenshot
    assert session.observe() == after


def test_apply_needs_an_observation_first(tmp_path):
    session = GameplaySession(Game(), tmp_path)
    with pytest.raises(RuntimeError, match="no observation yet"):
        session.apply(Press("A"))


def test_dungeon_capture_waits_until_the_leader_can_act_again(tmp_path: Path) -> None:
    # The enemy's reply and its battle messages come after the step itself has ended.
    game = Dungeon(acting=range(1, 40))
    session = GameplaySession(game, tmp_path)
    session.observe()
    transition = session.apply(Press("RIGHT"))

    assert transition.tick_after == 40
    assert session.observe() == transition.after
    assert [buttons for _, buttons in game.steps if buttons] == [("RIGHT",)]


def test_observing_waits_out_a_turn_already_playing(tmp_path: Path) -> None:
    session = GameplaySession(Dungeon(acting=range(40)), tmp_path)
    session.observe()
    assert session.tick == 40


def test_observing_waits_for_the_leader_on_a_new_floor(tmp_path: Path) -> None:
    # Taking the stairs leaves no leader until the next floor has loaded.
    session = GameplaySession(Dungeon(placed=50), tmp_path)
    session.observe()
    assert session.tick == 50


def test_a_dungeon_window_waiting_for_input_ends_the_wait_for_the_leader(tmp_path: Path) -> None:
    # A prompt can wait for input while no leader is on the floor, as after the team faints.
    session = GameplaySession(Dungeon(placed=10**6, menu_until=10**6), tmp_path)
    session.observe()
    assert session.tick == MENU_AFTER_TEXT_TICKS + CURSOR_BLINK_TICKS


def test_a_dungeon_window_left_open_does_not_cut_the_leaders_turn_short(tmp_path: Path) -> None:
    # With the leader on the floor, its turn decides, whatever the window kind still says.
    session = GameplaySession(Dungeon(acting=range(40), menu_until=40), tmp_path)
    session.observe()
    assert session.tick == 40


def test_a_turn_that_never_ends_is_captured_at_the_wait_limit(tmp_path: Path) -> None:
    session = GameplaySession(Dungeon(acting=range(1, 10**6)), tmp_path)
    session.observe()
    transition = session.apply(Press("A"))
    assert transition.tick_after - transition.tick_before == (
        HOLD_TICKS + RELEASE_TICKS + DUNGEON_TURN_WAIT_LIMIT)


def test_a_press_in_a_dungeon_menu_waits_for_the_next_window(tmp_path: Path) -> None:
    # The menu closes during the press, as when B leaves the item list for the main menu.
    session = GameplaySession(Dungeon(menu_until=40), tmp_path)
    session.observe()  # gives up on the cursor, which the fake never shows, with the menu open
    transition = session.apply(Press("B"))
    assert transition.tick_after - transition.tick_before == (
        HOLD_TICKS + DUNGEON_MENU_RELEASE_TICKS)


def test_the_game_runs_at_real_speed_between_observe_and_apply(tmp_path):
    session = GameplaySession(Game(), tmp_path)
    realtime = RealtimeSession(session)
    realtime.observe()
    tick = session.tick
    time.sleep(30 * TICK_SECONDS)
    realtime.apply(Press("A"))  # halts the game first
    idle = session.tick - tick - session.hold_ticks - session.release_ticks
    assert 10 <= idle <= 90  # about one tick per TICK_SECONDS, not thousands
    after = session.tick
    time.sleep(10 * TICK_SECONDS)
    assert session.tick == after  # nothing runs after the action until the next observe


def test_observing_again_keeps_one_idle_thread(tmp_path):
    session = GameplaySession(Game(), tmp_path)
    realtime = RealtimeSession(session)
    realtime.observe()
    realtime.observe()
    realtime.halt()
    tick = session.tick
    time.sleep(10 * TICK_SECONDS)
    assert session.tick == tick  # no thread from the first observe is left running


def test_a_tick_failure_is_raised_at_halt(tmp_path):
    game = Game()
    session = GameplaySession(game, tmp_path)
    realtime = RealtimeSession(session)
    realtime.observe()
    game.step = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("core crashed"))
    time.sleep(5 * TICK_SECONDS)
    with pytest.raises(RuntimeError, match="core crashed"):
        realtime.halt()


def test_a_press_is_not_sent_into_a_window_that_opened_after_the_observation(tmp_path):
    # The dungeon menu opens by itself while the model is still deciding.
    game = Dungeon(menu_from=100, menu_until=10**6)
    session = GameplaySession(game, tmp_path)
    before = session.observe()
    session.idle(200)
    transition = session.apply_if_unchanged(Press("UP"))
    assert not transition.sent and transition.before == before
    assert transition.after == session.last_observation != before
    assert transition.action_number == session.action_count == 1
    assert [buttons for _, buttons in game.steps if buttons] == []


def test_a_press_is_sent_when_no_window_changed(tmp_path):
    game = Dungeon()
    session = GameplaySession(game, tmp_path)
    session.observe()
    session.idle(200)
    transition = session.apply_if_unchanged(Press("UP"))
    assert transition.sent and session.action_count == 1
    assert [buttons for _, buttons in game.steps if buttons] == [("UP",)]


def test_a_realtime_action_is_not_sent_into_a_window_that_opened_while_deciding(tmp_path):
    session = GameplaySession(Dungeon(menu_from=3, menu_until=10**6), tmp_path)
    realtime = RealtimeSession(session)
    realtime.observe()
    time.sleep(20 * TICK_SECONDS)
    assert not realtime.apply(Press("UP")).sent


def test_a_wait_is_applied_whatever_window_opened(tmp_path):
    session = GameplaySession(Dungeon(menu_from=100, menu_until=10**6), tmp_path)
    session.observe()
    session.idle(200)
    transition = session.apply_if_unchanged(Wait())
    assert transition.sent and transition.tick_after - transition.tick_before >= HOLD_TICKS


class SwappedWindow(Dungeon):
    """A dungeon whose open window turns into another kind of menu from tick ``swap``."""

    def __init__(self, swap: int) -> None:
        super().__init__(menu_until=10**6)
        self.swap = swap

    def read_memory(self, address: int, size: int) -> bytes:
        ticks = sum(count for count, _ in self.game.steps)
        if address == DUNGEON_WINDOW_KIND and ticks >= self.swap:
            return max(DUNGEON_MENU_WINDOWS).to_bytes(size, "little")
        return super().read_memory(address, size)


def test_a_press_is_not_sent_into_another_kind_of_menu(tmp_path):
    game = SwappedWindow(swap=100)
    session = GameplaySession(game, tmp_path)
    session.observe()
    session.idle(200)
    assert not session.apply_if_unchanged(Press("A")).sent
    assert [buttons for _, buttons in game.steps if buttons] == []


class ClosingLog(Dungeon):
    """A dungeon whose battle message log, a window without input, closes at tick ``closes``."""

    def __init__(self, closes: int) -> None:
        super().__init__()
        self.closes = closes

    def read_memory(self, address: int, size: int) -> bytes:
        ticks = sum(count for count, _ in self.game.steps)
        if address == DUNGEON_WINDOW_KIND and ticks < self.closes:
            return (3).to_bytes(size, "little")
        return super().read_memory(address, size)


def test_a_press_is_sent_when_only_a_window_without_input_closed(tmp_path):
    session = GameplaySession(ClosingLog(closes=100), tmp_path)
    session.observe()
    session.idle(200)
    assert session.apply_if_unchanged(Press("UP")).sent
