import numpy as np
import pytest

from locator.nbt import parse_nbt
from locator.placement import (
    BASTION_PIECES,
    Orientation,
    Spread,
    load_spread,
    orientations,
    rules_for,
)


@pytest.mark.parametrize(
    "rotation, expected", [(0, (1, 5, 2)), (1, (-2, 5, 1)), (2, (-1, 5, -2)), (3, (2, 5, -1))]
)
def test_rotation_around_the_corner(rotation, expected):
    turned = Orientation(rotation, False, (0, 0), (0, 0, 0)).apply((1, 5, 2))
    assert tuple(turned) == expected


@pytest.mark.parametrize("rotation", range(4))
def test_pivot_block_stays_in_place(rotation):
    turned = Orientation(rotation, False, (4, 15), (0, 0, 0)).apply((4, 0, 15))
    assert tuple(turned) == (4, 0, 15)


def test_mirror_flips_x_before_rotating():
    assert tuple(Orientation(0, True, (4, 4), (0, 0, 0)).apply((3, 0, 2))) == (-3, 0, 2)
    assert tuple(Orientation(1, True, (0, 0), (0, 0, 0)).apply((3, 0, 2))) == (-2, 0, -3)


def test_shift_is_applied_before_rotating():
    assert tuple(Orientation(1, False, (0, 0), (1, 0, 0)).apply((0, 0, 0))) == (0, 0, 1)


def test_orientation_counts():
    assert len(orientations(rules_for("village", (9, 7, 9)))) == 4
    assert len(orientations(rules_for("abandoned_camp", (8, 8, 8)))) == 4
    assert len(orientations(rules_for("ruined_portal", (9, 7, 9)))) == 8
    assert len(orientations(rules_for("pillager_outpost", (15, 21, 15)))) == 8


def test_igloo_turns_around_its_middle():
    # From the 26.2 game code: the template starts at the chunk corner and turns
    # around block (3, 5). Turned by 180 degrees, block (0, 0) lands at (6, 10).
    rules = rules_for("igloo", (7, 5, 8))
    turned = [tuple(int(v) for v in o.apply((0, 0, 0))) for o in orientations(rules)]
    assert turned == [(0, 0, 0), (8, 0, 2), (6, 0, 10), (-2, 0, 8)]


def test_city_centre_turns_around_its_anchor():
    # Checked against twelve cities in saved worlds from 1.21.11, 26.2 and 26.3: the lowest
    # corner of the template at y -52, and at these places next to the start chunk's corner.
    rules = rules_for("ancient_city", (18, 31, 41))
    turned = [tuple(int(v) for v in o.apply((0, 0, 0))) for o in orientations(rules)]
    assert turned == [(-13, -24, -20), (20, -24, -13), (13, -24, 20), (-20, -24, 13)]
    assert rules.height - 24 == -52
    assert rules.heights((-64, 320)) == (-28, -27)
    assert rules_for("igloo", (7, 5, 8)).heights((-64, 320)) == (-64, 320)


@pytest.mark.needs_data
@pytest.mark.parametrize("number", [1, 2, 3])
def test_city_anchor_is_where_the_rules_say(root, number):
    path = root / f"data/structure/ancient_city/city_center/city_center_{number}.nbt"
    anchors = [
        tuple(block["pos"])
        for block in parse_nbt(path.read_bytes())["blocks"]
        if block.get("nbt", {}).get("name") == "minecraft:city_anchor"
    ]
    assert len(anchors) == 1
    rules = rules_for("ancient_city", (18, 31, 41))
    assert all(tuple(o.apply(anchors[0])) == (0, 0, 0) for o in orientations(rules))


def test_bastion_pieces_turn_with_the_first_piece():
    # Where four bastions in a saved 26.3 world have the lowest corner of these templates,
    # next to the start chunk's corner: two turned by 180 degrees and two by 90.
    def corner(name, turn):
        rules = rules_for("bastion", (1, 1, 1), name)
        x, y, z = orientations(rules)[turn].apply((0, 0, 0))
        return int(x), int(y) + rules.height, int(z)

    # The turn is that of the piece itself.
    assert corner("bastion/treasure/bases/lava_basin", 2) == (-7, 32, -7)
    assert corner("bastion/treasure/entrances/entrance_0", 3) == (-25, 65, 19)
    assert corner("bastion/units/center_pieces/center_1", 2) == (-19, 32, -19)
    assert corner("bastion/units/center_pieces/center_1", 1) == (-19, 32, 19)
    assert corner("bastion/units/wall_units/edge_0_large", 3) == (-8, 32, -15)
    assert corner("bastion/units/wall_units/edge_0_large", 2) == (-15, 32, 8)


FIRST_PIECES = {
    "bridge": "bridge/starting_pieces/entrance_base",
    "hoglin_stable": "hoglin_stable/air_base",
    "treasure": "treasure/big_air_full",
    "units": "units/air_base",
}
STEPS = {"up": (0, 1, 0), "down": (0, -1, 0), "north": (0, 0, -1), "south": (0, 0, 1),
         "west": (-1, 0, 0), "east": (1, 0, 0)}  # fmt: skip


@pytest.mark.needs_data
@pytest.mark.parametrize("name", BASTION_PIECES)
def test_bastion_pieces_join_where_the_rules_say(root, name):
    def jigsaws(path):
        nbt = parse_nbt((root / f"data/structure/{path}.nbt").read_bytes())
        for block in nbt["blocks"]:
            if "pool" in block.get("nbt", {}):
                state = nbt["palette"][block["state"]]
                orientation = (state.get("properties") or state["Properties"])["orientation"]
                yield np.array(block["pos"]), orientation.split("_"), block["nbt"]

    def turned(vector, turn):
        x, y, z = vector
        for _ in range(turn):
            x, z = -z, x
        return np.array([x, y, z])

    kind, corner, turn = BASTION_PIECES[name]
    first, corner = f"bastion/{FIRST_PIECES[kind]}", np.array(corner)
    if name.endswith("entrance_face"):  # joins the entrance, which joins the first piece
        first = "bastion/bridge/starting_pieces/entrance"
        corner = corner - BASTION_PIECES[first][1]
    joined = 0
    for from_, (front, top), source in jigsaws(first):
        for to, (other_front, other_top), target in jigsaws(name):
            if source["target"] != target["name"] or source["target"] == "minecraft:empty":
                continue
            joined += 1
            assert (turned(STEPS[other_front], turn) == -np.array(STEPS[front])).all()
            if source["joint"] == "aligned":
                assert (turned(STEPS[other_top], turn) == STEPS[top]).all()
            assert (corner + turned(to, turn) == from_ + STEPS[front]).all()
    assert joined == 1


def test_pyramid_fills_the_same_blocks_in_every_direction():
    # Checked against the 26.2 game code, which places every block at these spots.
    turned = [
        tuple(tuple(int(v) for v in o.apply(p)) for p in ((0, 0, 0), (2, 0, 5)))
        for o in orientations(rules_for("desert_pyramid", (21, 11, 21)))
    ]
    north, east, south, west = turned
    assert north == ((0, 0, 20), (2, 0, 15))
    assert east == ((0, 0, 0), (5, 0, 2))
    assert south == ((0, 0, 0), (2, 0, 5))
    assert west == ((20, 0, 0), (15, 0, 2))


@pytest.mark.parametrize("structure, size", [("jungle_temple", (12, 10, 15)), ("swamp_hut", (7, 5, 9))])
def test_hut_and_temple_start_at_the_chunk_corner(structure, size):
    # Every block was compared with the 26.2 game code in all four directions.
    width, _, depth = size
    turned = [
        tuple(tuple(int(v) for v in o.apply(p)) for p in ((0, 0, 0), (width - 1, 0, 1)))
        for o in orientations(rules_for(structure, size))
    ]
    north, east, south, west = turned
    assert north == ((0, 0, depth - 1), (width - 1, 0, depth - 2))
    assert east == ((0, 0, 0), (1, 0, width - 1))
    assert south == ((0, 0, 0), (width - 1, 0, 1))
    assert west == ((depth - 1, 0, 0), (depth - 2, 0, width - 1))


def test_unknown_structure_is_rejected():
    with pytest.raises(ValueError):
        rules_for("mineshaft", (1, 1, 1))


def test_spacing_check_with_negative_chunks():
    spread = Spread(spacing=40, separation=15)
    x = np.array([0, 24, 25, 39, 40, -1, -16, -40])
    assert spread.allows(x, 0).tolist() == [True, True, False, False, True, False, True, True]


def test_known_structures_pass_their_spacing_check(root, cases):
    files = {
        "portal_9": "ruined_portals",
        "portal_7": "ruined_portals",
        "shipwreck": "shipwrecks",
        "outpost": "pillager_outposts",
        "savanna_village": "villages",
    }
    for case, file in files.items():
        spread = load_spread(root / f"data/structure_set/{file}.json")
        assert spread.allows(*cases[case]["expect"]["chunk"]), case


@pytest.mark.needs_data
def test_other_placement_types_are_rejected(root):
    with pytest.raises(ValueError):
        load_spread(root / "data/structure_set/strongholds.json")
