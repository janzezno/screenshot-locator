"""Where a structure's template blocks end up, given its start chunk."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Spread:
    """Placement grid of a `random_spread` structure set, in chunks."""

    spacing: int
    separation: int

    def allows(self, chunk_x, chunk_z):
        """Whether the structure can start in this chunk. Accepts arrays."""
        limit = self.spacing - self.separation
        # % floors, so negative chunks work too.
        return (chunk_x % self.spacing < limit) & (chunk_z % self.spacing < limit)


def load_spread(path):
    placement = json.loads(Path(path).read_text())["placement"]
    if placement["type"] != "minecraft:random_spread":
        raise ValueError(f"{path} does not use random_spread placement")
    return Spread(placement["spacing"], placement["separation"])


BUILT_IN_CODE = ("desert_pyramid", "jungle_temple", "swamp_hut")
# They face one of these directions, in the game's random order:
# north, east, south, west. Each is a rotation and whether it is mirrored.
FACINGS = ((2, True), (3, True), (0, False), (1, False))

# A bastion starts at the chunk corner with one of four pieces, and three of those are only air.
# These are the pieces that always join the first one at the same place and occur once per
# bastion: the first piece, the lowest corner next to it, and clockwise quarter turns to it.
BASTION_PIECES = {
    "bastion/bridge/starting_pieces/entrance": ("bridge", (0, 32, 0), 0),
    "bastion/bridge/starting_pieces/entrance_face": ("bridge", (-5, 40, 0), 0),
    **{
        f"bastion/hoglin_stable/starting_pieces/starting_stairs_{i}": ("hoglin_stable", (0, 0, 16), 0)
        for i in range(5)
    },
    "bastion/treasure/bases/lava_basin": ("treasure", (7, 0, 7), 0),
    "bastion/treasure/entrances/entrance_0": ("treasure", (25, 33, -19), 1),
    **{f"bastion/units/center_pieces/center_{i}": ("units", (19, 0, 19), 0) for i in range(3)},
    "bastion/units/wall_units/edge_0_large": ("units", (8, 0, 15), 1),
}


@dataclass(frozen=True)
class Rules:
    """How the game may place one template."""

    pivot: tuple[int, int] = (0, 0)
    can_mirror: bool = False
    # Possible template corners relative to the start piece, before rotation.
    shifts: tuple[tuple[int, int, int], ...] = ((0, 0, 0),)
    # (rotation, mirror, pivot) of each way to turn it, where the game has its own list.
    turns: tuple[tuple[int, bool, tuple[int, int]], ...] = ()
    # Left and right look the same, at least from most sides, so a user can't tell which of
    # the two they clicked.
    symmetric: bool = False
    # Height of the start piece, where the game always uses the same one.
    height: int | None = None

    def heights(self, y_range):
        """First height to search and the one after the last, within `y_range` if unknown."""
        return y_range if self.height is None else (self.height, self.height + 1)


def rules_for(structure, size, template=None):
    """Placement rules by structure name, for a template of the given size.

    `template` is its id, which only bastions need.
    """
    if structure in ("village", "abandoned_camp"):
        return Rules()
    if structure == "pillager_outpost":
        # The watchtower joins the base plate at one of two entrance jigsaws.
        return Rules(shifts=((0, 0, 0), (1, 0, 0)))
    if structure == "ancient_city":
        # The game puts the city_anchor jigsaw, in the top of the big frame, at the chunk
        # corner and turns the city centre around it. The three centres have it at the same block.
        return Rules(shifts=((-13, -24, -20),), height=-28)
    if structure == "bastion":
        _, (x, y, z), turn = BASTION_PIECES[template]
        # The corner is measured before the bastion is turned, the shift before the piece is.
        for _ in range(turn):
            x, z = z, -x
        return Rules(shifts=((x, y, z),), height=32)
    if structure == "ruined_portal":
        return Rules(pivot=(size[0] // 2, size[2] // 2), can_mirror=True)
    if structure == "shipwreck":
        return Rules(pivot=(4, 15))
    if structure == "igloo":
        return Rules(pivot=(3, 5))
    if structure in BUILT_IN_CODE:
        # Always starts at the chunk corner, so each turn has a pivot. Depths are odd.
        middle = size[2] // 2
        pivots = ((0, middle), (0, 0), (0, 0), (middle, middle))
        turns = tuple((*facing, pivot) for facing, pivot in zip(FACINGS, pivots))
        # Only the hut has a window that shows whether it is mirrored.
        return Rules(turns=turns, can_mirror=structure == "swamp_hut", symmetric=True)
    raise ValueError(f"no placement rules for {structure!r}")


@dataclass(frozen=True)
class Orientation:
    """One way to turn a template. Rotation counts clockwise quarter turns."""

    rotation: int
    mirror: bool
    pivot: tuple[int, int]
    shift: tuple[int, int, int]

    def apply(self, blocks):
        """Template block indices, shape (..., 3), to offsets from the origin.

        The origin is the start chunk's lowest corner at the start piece's height.
        """
        x, y, z = np.moveaxis(np.asarray(blocks) + np.asarray(self.shift), -1, 0)
        a, b = self.pivot
        if self.mirror:
            x = -x
        x, z = [
            (x, z),
            (a + b - z, b - a + x),
            (2 * a - x, 2 * b - z),
            (a - b + z, a + b - x),
        ][self.rotation]
        return np.stack([x, y, z], axis=-1)


def orientations(rules):
    turns = rules.turns or [
        (rotation, mirror, rules.pivot)
        for mirror in ((False, True) if rules.can_mirror else (False,))
        for rotation in range(4)
    ]
    return [Orientation(*turn, shift) for shift in rules.shifts for turn in turns]
