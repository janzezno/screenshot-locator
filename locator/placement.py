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


@dataclass(frozen=True)
class Rules:
    """How the game may place one template."""

    pivot: tuple[int, int] = (0, 0)
    can_mirror: bool = False
    # Possible template corners relative to the start piece, before rotation.
    shifts: tuple[tuple[int, int, int], ...] = ((0, 0, 0),)


def rules_for(structure, size):
    """Placement rules by structure name, for a template of the given size."""
    if structure == "village":
        return Rules()
    if structure == "pillager_outpost":
        # The watchtower joins the base plate at one of two entrance jigsaws.
        return Rules(shifts=((0, 0, 0), (1, 0, 0)))
    if structure == "ruined_portal":
        return Rules(pivot=(size[0] // 2, size[2] // 2), can_mirror=True)
    if structure == "shipwreck":
        return Rules(pivot=(4, 15))
    if structure == "igloo":
        return Rules(pivot=(3, 5))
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
    return [
        Orientation(rotation, mirror, rules.pivot, shift)
        for shift in rules.shifts
        for mirror in ((False, True) if rules.can_mirror else (False,))
        for rotation in range(4)
    ]
