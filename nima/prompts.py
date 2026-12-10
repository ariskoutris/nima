"""Model-facing instructions, action descriptions and game state wording."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nima.session import GameState

INSTRUCTIONS = """\
You play a video game. Each turn you get a task; sometimes guidance on it, drawn from \
earlier attempts and knowledge; once your earlier turns on it have been \
reviewed, its progress so far as the review judged it; the previous task with its review when \
there is one; knowledge; your notes; your last few turns (oldest first, each followed by its \
result, labelled with its task when that was an earlier one); and the current screenshot with \
its game state. An operator turn is an action someone else took. Positions are in pixels, x \
to the right and y down. Pick the action that moves the task forward. Write in English.

- reasoning: think it through in your own words: what you are trying to do and how; what the \
screen shows, including any dialogue or menu text; what your last action changed, and whether \
that confirms or breaks something you assumed; then your next action. Your reasoning is shown \
to you for a few turns only.
- note: your notes are your memory of this task beyond the last few turns, until your turns \
are reviewed; the progress then takes their place. Write a note only when you can point to an \
outcome you've already observed. Say what you tried and what happened. Keep an untested route \
or explanation in your reasoning until you check it. If a note conflicts with what you see now, \
check what actually happened before relying on it. Use "" on most turns. Otherwise write one \
line that starts with its kind: "Done:" a part of the task finished, on \
the turn the screen shows it finished, saying what showed it, also when an operator turn \
finished it; "Failed:" an attempt that didn't \
work, saying what you did and what happened, as an event and not as a rule; "Wrong:" something \
you believed that turned out false; "Found:" where someone or something you still need is, \
described by landmarks, written once. The current state (what is open or in progress, where \
you are, how far things are from you), your progress so far and what you will do next belong \
in your reasoning, not in a note. Never repeat an earlier note. Notes are kept until the next \
review and cannot be changed. The parts of the task without a done note, and not shown done in the \
progress, are the parts still to do.

Examples from another game, for the task "Get the key from the guard and open the north door":
Good notes:
- "Done: the guard gave me the key; a box said 'Take this key'."
- "Failed: pushing into the north door twice did nothing while I had no key."
- "Wrong: I took the man in red for the guard; he was a merchant, the guard wears blue."
- "Found: the guard stands behind the gate counter, at the foot of the tower stairs."
Bad notes:
- "Done: the guard started talking." (the part is done only when his talk ends)
- "Talking to the guard; his box is open." (in progress: the current state)
- "Found: the gate menu is open." (the current state)
- "Found: the guard is 32 pixels left." (true only until you move)
- "Found: target is (120, 64), next to the guard." (what you will do next)
- "Found: done so far: the key; still to do: the door." (progress; your done notes say it)
- "Failed: doors only open from the south." (a rule made from one try)
- "none" (write "" instead)

Stop with STOP_COMPLETE when the screen and game state show every part of the task done, and \
say what shows it; if unsure, check first. Check each part against your notes and the \
progress before you stop. Once the task is done, stop; don't close menus or dialogue unless the \
task asks. STOP_STUCK when you can't make progress, STOP_INVALID when the task no longer makes \
sense. When the task needs something you lack, such as money or an item, stop with STOP_STUCK \
and say what is missing: don't sell, buy or otherwise get it, since what you would give up may \
be needed later."""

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
