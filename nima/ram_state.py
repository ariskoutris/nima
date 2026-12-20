"""Read game state from RAM for the matching Red Rescue Team GBA ROM."""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from emulator import GbaEmulator

ROM_SHA1 = "9f4cfc5b5f4859d17169a485462e977c7aac2b89"

# Addresses from https://github.com/pret/pmd-red for ROM_SHA1.
MAIN_LOOP = 0x0203B03C  # sMainLoopsUnk: 1 dungeon, 2 ground
TEXTBOX = 0x03001B64  # sTextbox
TEXT_PHASE = 0x0202E778  # observed text printer phase: 1 while characters stream, 2 at page end
DIALOGUE_TEXT = 0x0202E798  # sDialogueTextBuffer, the formatted text of the open textbox
DIALOGUE_TEXT_SIZE = 1000
GROUND_LIVES = 0x03001B84  # gGroundLives
GROUND_LIVE_COUNT, GROUND_LIVE_SIZE = 24, 0x1F0
GROUND_MAP_ACTION = 0x03001B6C  # gGroundMapAction -> groundMapId at +0xE4
GROUND_LIVE_POSITION, GROUND_LIVE_DIRECTION = 0x144, 0x142  # GroundLive unk144, direction1
GROUND_LIVE_SPECIES = 0x8
# The species table in ROM: one entry per species id, each starting with a pointer to the
# species name. Found from the pointers to "Wigglytuff", "Granbull" and "Lombre" (ids 40, 235
# and 296), which sit exactly SPECIES_ENTRY_SIZE apart per id.
SPECIES_TABLE, SPECIES_ENTRY_SIZE = 0x08357B98, 0x48
SPECIES_NAME_SIZE = 16  # longest name read; names end at the first zero byte
# pmd-red names gDungeon without an address; this is the EWRAM_INIT pointer whose team slot 0
# points at its own teamPokemonEntities, found by scanning RAM in normal-maze.ss0.
DUNGEON = 0x0203B418  # gDungeon
# gTeamInventoryRef has no address in pmd-red; this pointer leads to a TeamInventory in
# square.ss0 and normal-maze.ss0, found by scanning the EWRAM_INIT pointers for its layout.
TEAM_INVENTORY = 0x0203B460
# TeamInventory.teamItems: 20 Items of 4 bytes (flags, quantity, id), bit 0 of flags set when
# the slot holds an item; teamStorage: a count per item id; then teamMoney and teamSavings.
BAG_SIZE, BAG_ITEM_SIZE, ITEM_EXISTS = 20, 4, 1
STORAGE, STORAGE_SIZE = 0x50, 240
TEAM_MONEY, TEAM_SAVINGS = 0x260, 0x264
DUNGEON_WINDOW_KIND = 0x0202EDD0  # gUnknown_202EDD0, set by the dungeon window renderer
# The renderer uses these kinds for menu windows, including custom windows drawn by
# DungeonShowWindows.
DUNGEON_MENU_WINDOWS = frozenset({6, 7, 8, 9, 10})
DUNGEON_LOCATION = 0x644  # Dungeon.unk644.dungeonLocation
TEAM_POKEMON, TEAM_SIZE = 0x1357C, 4  # Dungeon.teamPokemon
ENTITY_MONSTER = 1
ENTITY_POSITION, ENTITY_INFO = 0x4, 0x70  # Entity.pos (tiles), Entity.axObj.info.monster
INFO_SPECIES = 0x2  # EntityInfo.id
INFO_IS_LEADER, INFO_DIRECTION = 0x7, 0x46  # EntityInfo.isTeamLeader, .action.direction
# EntityInfo.HP and .maxHPStat, measured against the HP the dungeon header shows for the leader
# and against a partner's HP reaching 0 as its faint message appeared.
INFO_HP, INFO_MAX_HP = 0xE, 0x10
# EntityInfo.action.action: set from the leader's input until the game takes input again,
# after the step, the other Pokémon's turns and the turn's battle messages.
INFO_ACTION = 0x44
# enum Direction. The cardinal values were measured on square.ss0 and normal-maze.ss0 by
# walking each way; the diagonals follow the enum order. The game masks direction bytes
# with DIRECTION_MASK because higher bits can carry flags.
DIRECTION_MASK = 7
DIRECTIONS = ("south", "southeast", "east", "northeast",
              "north", "northwest", "west", "southwest")
# Object attribute memory: 128 sprites of three 16-bit attributes and a padding halfword.
OAM, OAM_SPRITES, OAM_SPRITE_SIZE = 0x07000000, 128, 8
OAM_TILE_MASK, OAM_Y_MASK = 0x3FF, 0xFF
SCREEN_HEIGHT = 160
# The menu cursor's sprite tile, measured in the shop popup, the shop list, the dungeon menu
# and the dungeon item list. While the cursor blinks off, the game parks its sprite at
# y=SCREEN_HEIGHT with tile 0 instead of disabling it.
CURSOR_TILE = 0x3F4

# Formatting codes in dialogue text: "~27" is a hex-escaped character, "#c\x06" and
# "#C5" set a colour, and other "#X" codes reset colour or pause printing.
_ESCAPED = re.compile(r"~([0-9a-fA-F]{2})")
_CODE = re.compile(r"#[cC].|#[A-Za-z]", re.DOTALL)


def check_rom(rom: Path) -> None:
    """Check that ``rom`` is the ROM whose RAM layout GameRam reads.

    Raises:
        ValueError: for any other ROM.
    """
    if hashlib.sha1(rom.read_bytes()).hexdigest() != ROM_SHA1:
        raise ValueError(f"RAM addresses require the Red Rescue Team ROM {ROM_SHA1}")


def _ewram(pointer: int, size: int) -> bool:
    return 0x02000000 <= pointer and pointer + size <= 0x02040000


def _position(raw: bytes) -> tuple[int, int]:
    x, y = struct.unpack("<ii", raw)  # PixelPos, s24.8
    return x // 256, y // 256


@dataclass(frozen=True)
class GroundCharacter:
    """A character loaded on the ground map, positioned in pixels like the leader."""

    species: int
    position: tuple[int, int]
    direction: str


@dataclass(frozen=True)
class TeamMember:
    """A Pokémon of the team on the dungeon floor."""

    species: int
    tile: tuple[int, int]
    hp: int
    max_hp: int
    leader: bool


@dataclass(frozen=True)
class Inventory:
    """What the team owns."""

    money: int
    savings: int  # money stored at the bank
    bag: tuple[int, ...]  # the item ids the team carries, in bag order
    storage: tuple[tuple[int, int], ...]  # (item id, count) for each item kept in storage


@dataclass(frozen=True)
class RamState:
    """A full snapshot of what the session reads from RAM, for grading and the operator."""

    mode: str
    textbox_type: int | None
    text_printing: bool
    speaker_species: int | None
    player_position: tuple[int, int] | None
    player_tile: tuple[int, int] | None
    player_direction: str | None
    textbox_text: str
    ground_map: int | None
    characters: tuple[GroundCharacter, ...]
    dungeon_location: tuple[int, int] | None
    team: tuple[TeamMember, ...]  # () outside dungeons
    inventory: Inventory | None  # None while the game has no team inventory


class GameRam:
    """Read game state from the RAM of the ROM that check_rom accepts."""

    def __init__(self, game: GbaEmulator) -> None:
        self._game = game

    def _value(self, address: int, fmt: str) -> int:
        return struct.unpack(fmt, self._game.read_memory(address, struct.calcsize(fmt)))[0]

    def _textbox(self) -> int | None:
        textbox = self._value(TEXTBOX, "<I")
        return textbox if _ewram(textbox, 0x464) else None

    def _ground_lives(self) -> int | None:
        if self._value(MAIN_LOOP, "<I") != 2:
            return None
        lives = self._value(GROUND_LIVES, "<I")
        return lives if _ewram(lives, GROUND_LIVE_COUNT * GROUND_LIVE_SIZE) else None

    def _team_entities(self) -> list[tuple[int, int]]:
        """Return the Entity and EntityInfo addresses of the team Pokémon on the floor, in team
        order, or [] outside dungeons."""
        if self._value(MAIN_LOOP, "<I") != 1:
            return []
        dungeon = self._value(DUNGEON, "<I")
        if not _ewram(dungeon, TEAM_POKEMON + TEAM_SIZE * 4):
            return []
        team = []
        for slot in range(TEAM_SIZE):
            entity = self._value(dungeon + TEAM_POKEMON + slot * 4, "<I")
            if not _ewram(entity, ENTITY_INFO + 4) or self._value(entity, "<I") != ENTITY_MONSTER:
                continue
            info = self._value(entity + ENTITY_INFO, "<I")
            if _ewram(info, INFO_DIRECTION + 1):
                team.append((entity, info))
        return team

    def _dungeon_leader(self) -> tuple[int, int] | None:
        """Return the leader's Entity and EntityInfo addresses, or None outside dungeons."""
        return next(((entity, info) for entity, info in self._team_entities()
                     if self._value(info + INFO_IS_LEADER, "<B")), None)

    def textbox_type(self) -> int | None:
        """Return the open textbox's type (1 dialogue, 4 dialogue with a menu), or None."""
        textbox = self._textbox()
        return self._value(textbox, "<I") if textbox is not None else None

    def text_printing(self) -> bool:
        return self.textbox_type() in (1, 4) and self._value(TEXT_PHASE, "<I") == 1

    def leader_ready(self) -> bool:
        """Return whether the game can take the leader's input: always outside dungeons; in a
        dungeon once the leader's last turn has played out, or while no leader is on the
        floor and a menu waits for input."""
        if self.mode() != "dungeon":
            return True
        leader = self._dungeon_leader()
        if leader is None:
            return self.menu_open()
        return self._value(leader[1] + INFO_ACTION, "<H") == 0

    def textbox_text(self) -> str:
        """Return the open textbox's whole page, complete even while it prints; "" when closed."""
        if self.textbox_type() in (None, 0):
            return ""
        raw = self._game.read_memory(DIALOGUE_TEXT, DIALOGUE_TEXT_SIZE).split(b"\0")[0]
        text = _ESCAPED.sub(lambda match: chr(int(match[1], 16)), raw.decode("latin-1"))
        return _CODE.sub("", text)

    def speaker(self) -> int | None:
        """Return the species in the open textbox's speaker portrait, or None."""
        textbox = self._textbox()
        return self._value(textbox + 0x462, "<h") if textbox is not None else None

    def player_position(self) -> tuple[int, int] | None:
        """Return the leader's ground position in pixels, or None when it is unavailable."""
        lives = self._ground_lives()
        if lives is None or self._value(lives + 2, "<h") == -1:
            return None
        return _position(self._game.read_memory(lives + GROUND_LIVE_POSITION, 8))

    def player_species(self) -> int | None:
        """Return the leader's species on ground maps, or None elsewhere or before it spawns."""
        lives = self._ground_lives()
        if lives is None or self._value(lives + 2, "<h") == -1:
            return None
        return self._value(lives + GROUND_LIVE_SPECIES, "<h")

    def player_tile(self) -> tuple[int, int] | None:
        """Return the leader's dungeon tile as (x, y), or None outside dungeons."""
        leader = self._dungeon_leader()
        if leader is None:
            return None
        x, y = struct.unpack("<hh", self._game.read_memory(leader[0] + ENTITY_POSITION, 4))
        return x, y

    def dungeon_team(self) -> tuple[TeamMember, ...]:
        """Return the team Pokémon on the dungeon floor in team order, or () outside dungeons."""
        team = []
        for entity, info in self._team_entities():
            x, y = struct.unpack("<hh", self._game.read_memory(entity + ENTITY_POSITION, 4))
            team.append(TeamMember(self._value(info + INFO_SPECIES, "<h"), (x, y),
                                   self._value(info + INFO_HP, "<h"),
                                   self._value(info + INFO_MAX_HP, "<h"),
                                   bool(self._value(info + INFO_IS_LEADER, "<B"))))
        return tuple(team)

    def dungeon_location(self) -> tuple[int, int] | None:
        """Return (dungeon id, floor number) when the leader is on a dungeon floor."""
        if self._dungeon_leader() is None:
            return None
        dungeon = self._value(DUNGEON, "<I")
        return struct.unpack("<BB", self._game.read_memory(dungeon + DUNGEON_LOCATION, 2))

    def player_direction(self) -> str | None:
        """Return the way the leader faces on ground maps and in dungeons, or None elsewhere."""
        if (lives := self._ground_lives()) is not None:
            if self._value(lives + 2, "<h") == -1:  # the leader's live isn't spawned yet
                return None
            direction = self._value(lives + GROUND_LIVE_DIRECTION, "<B")
        elif (leader := self._dungeon_leader()) is not None:
            direction = self._value(leader[1] + INFO_DIRECTION, "<B")
        else:
            return None
        return DIRECTIONS[direction & DIRECTION_MASK]

    def menu_cursor_shown(self) -> bool:
        """Return whether a menu cursor is drawn on screen this tick."""
        oam = self._game.read_memory(OAM, OAM_SPRITES * OAM_SPRITE_SIZE)
        for offset in range(0, len(oam), OAM_SPRITE_SIZE):
            y, _, tile = struct.unpack_from("<HHH", oam, offset)
            if tile & OAM_TILE_MASK == CURSOR_TILE and y & OAM_Y_MASK < SCREEN_HEIGHT:
                return True
        return False

    def dungeon_window(self) -> int:
        """Return the kind of window open in a dungeon, 0 for none."""
        return self._value(DUNGEON_WINDOW_KIND, "<I")

    def menu_open(self) -> bool:
        """Return whether the current window can contain a menu cursor."""
        mode = self.mode()
        if mode == "dungeon":
            return self._value(DUNGEON_WINDOW_KIND, "<I") in DUNGEON_MENU_WINDOWS
        return mode == "menu"

    def ground_characters(self) -> tuple[GroundCharacter, ...]:
        """Return the characters loaded on the ground map besides the leader; () elsewhere."""
        lives = self._ground_lives()
        characters = []
        for index in range(1, GROUND_LIVE_COUNT if lives is not None else 0):
            entry = lives + index * GROUND_LIVE_SIZE
            if self._value(entry + 2, "<h") == -1:  # an empty slot
                continue
            direction = self._value(entry + GROUND_LIVE_DIRECTION, "<B")
            characters.append(GroundCharacter(
                self._value(entry + GROUND_LIVE_SPECIES, "<h"),
                _position(self._game.read_memory(entry + GROUND_LIVE_POSITION, 8)),
                DIRECTIONS[direction & DIRECTION_MASK]))
        return tuple(characters)

    def species_name(self, species: int) -> str:
        """Return a species' name from the ROM's species table."""
        pointer = self._value(SPECIES_TABLE + species * SPECIES_ENTRY_SIZE, "<I")
        return self._game.read_memory(pointer, SPECIES_NAME_SIZE).split(b"\0")[0].decode("latin-1")

    def ground_map(self) -> int | None:
        """Return the current ground map id (1 Pokémon Square, 3 Whiscash Pond), or None."""
        action = self._value(GROUND_MAP_ACTION, "<I")
        return self._value(action + 0xE4, "<h") if _ewram(action, 0xE6) else None

    def mode(self) -> str:
        """Return the game's current mode; the session times captures by it."""
        main_loop = self._value(MAIN_LOOP, "<I")
        if main_loop == 1:
            return "dungeon"
        if main_loop != 2:
            return "unknown"
        textbox_type = self.textbox_type()
        if textbox_type == 1 or self.text_printing():
            return "dialogue"
        if textbox_type == 4:
            # Type 4 also carries shop dialogue; the phase only distinguishes active printing.
            return "menu"
        return "field"

    def state(self) -> RamState:
        """Return the full snapshot for grading and the operator."""
        textbox_type = self.textbox_type()
        speaker = self.speaker() if textbox_type in (1, 4) else None  # boxes with a portrait
        return RamState(self.mode(), textbox_type, self.text_printing(), speaker,
                        self.player_position(), self.player_tile(), self.player_direction(),
                        self.textbox_text(), self.ground_map(), self.ground_characters(),
                        self.dungeon_location(), self.dungeon_team(), self.inventory())

    def inventory(self) -> Inventory | None:
        """Return what the team owns, or None while there is no team inventory."""
        inventory = self._value(TEAM_INVENTORY, "<I")
        if not _ewram(inventory, TEAM_SAVINGS + 4):
            return None
        bag = self._game.read_memory(inventory, BAG_SIZE * BAG_ITEM_SIZE)
        items = tuple(bag[slot + 2] for slot in range(0, len(bag), BAG_ITEM_SIZE)
                      if bag[slot] & ITEM_EXISTS)
        counts = struct.unpack(f"<{STORAGE_SIZE}H",
                               self._game.read_memory(inventory + STORAGE, STORAGE_SIZE * 2))
        return Inventory(self._value(inventory + TEAM_MONEY, "<i"),
                         self._value(inventory + TEAM_SAVINGS, "<i"), items,
                         tuple((item, count) for item, count in enumerate(counts) if count))
