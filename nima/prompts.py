"""Model-facing instructions, action descriptions and game state wording."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nima.session import GameState

INSTRUCTIONS = """\
You play a video game. Each turn you get a task; sometimes guidance on it, drawn from \
earlier attempts and knowledge; once your earlier turns on it have been reviewed, its progress \
so far as the review judged it; your notes since that review; the previous task with its \
progress when there is one; knowledge; your last few turns (oldest first, each followed by its \
result, labelled with its task when that was an earlier one); and the current screenshot with \
its game state. An operator turn is an action someone else took. Positions are in pixels, x to \
the right and y down. Pick the action that moves the task forward. Write in English.

- reasoning: think it through in your own words: what you are trying to do and how; what the \
screen shows, including any dialogue or menu text; what your last action changed, and whether \
that confirms or breaks something you assumed; then your next action. Your reasoning is shown \
to you for a few turns only.
- note: one line you will need after those few turns, such as what you tried and what it did, \
or where something is; "" when there is nothing new. Notes are kept until the task's next \
review and never edited, so correct a wrong note with a later one.
- action: the action to take.

Stop with STOP_COMPLETE when the screen and game state show every part of the task done, and \
say what shows it; if unsure, check first. Once the task is done, stop; don't close menus or \
dialogue unless the task asks. STOP_STUCK when you can't make progress, STOP_INVALID when the \
task no longer makes sense. When the task needs something you lack, such as money or an item, \
stop with STOP_STUCK and say what is missing: don't sell, buy or otherwise get it, since what \
you would give up may be needed later."""

ACTION_DESCRIPTIONS = {  # one per action in ACTION_NAMES
    "UP": "press up on the D-pad",
    "DOWN": "press down on the D-pad",
    "LEFT": "press left on the D-pad",
    "RIGHT": "press right on the D-pad",
    "A": "press A",
    "B": "press B",
    "WAIT": "press nothing and let the game run",
    "STOP_COMPLETE": "end the task because it is complete",
    "STOP_STUCK": "end the task because you are stuck",
    "STOP_INVALID": "end the task because it is wrong or pointless",
}


# Said of a press the session did not send because the screen changed while it was chosen.
NOT_SENT = "not sent: the screen changed before it arrived"


def describe(state: GameState) -> str:
    """Describe a game state in one line, leaving out what isn't known."""
    parts = []
    if state.position is not None:
        parts.append(f"player position {state.position} pixels")
    if state.tile is not None:
        parts.append(f"player tile {state.tile}")
    if state.direction is not None:
        parts.append(f"facing {state.direction}")
    return ", ".join(parts) or "unknown"


def nearby(state: GameState) -> list[str]:
    """Describe each on-screen character by its offset from the player."""
    if state.position is None or not state.characters:
        return []
    # Without the unit the model sometimes read offsets as tiles ("1 right, 2 up").
    lines = ["Characters on screen, offset from you in pixels:"]
    for character in state.characters:
        offset = ", ".join(part for part in (
            _offset(character.position[0] - state.position[0], "right", "left"),
            _offset(character.position[1] - state.position[1], "down", "up")) if part)
        lines.append(f"- {character.name}: {offset or 'same position'}, "
                     f"facing {character.direction}")
    return lines


def _offset(distance: int, positive: str, negative: str) -> str:
    if distance == 0:
        return ""
    return f"{abs(distance)} {positive if distance > 0 else negative}"


def one_line(text: str) -> str:
    """Collapse whitespace, newlines included, to single spaces."""
    return " ".join(text.split())
