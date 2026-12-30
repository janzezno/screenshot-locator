import numpy as np
import pytest

from locator.placement import (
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
    assert len(orientations(rules_for("ruined_portal", (9, 7, 9)))) == 8
    assert len(orientations(rules_for("pillager_outpost", (15, 21, 15)))) == 8


def test_unknown_structure_is_rejected():
    with pytest.raises(ValueError):
        rules_for("igloo", (1, 1, 1))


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


def test_other_placement_types_are_rejected(root):
    with pytest.raises(ValueError):
        load_spread(root / "data/structure_set/strongholds.json")
