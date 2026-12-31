from dataclasses import replace

import numpy as np
import pytest
from conftest import camera_of

from locator.camera import Camera, focal_to_fov, fov_to_focal
from locator.nbt import load_template
from locator.placement import Orientation, Rules, Spread, load_spread, rules_for
from locator.shapes import block_middle
from locator.solver import solve

SETS = {
    "ruined_portal": "ruined_portals",
    "village": "villages",
    "pillager_outpost": "pillager_outposts",
    "swamp_hut": "swamp_huts",
    "jungle_temple": "jungle_temples",
    "abandoned_camp": "abandoned_camp",
    "bastion": "nether_complexes",
    "ancient_city": "ancient_cities",
}


def solve_case(root, case, size=1):
    """Solve a case as if the screenshot were `size` times as large."""
    template = load_template(root / case["template"])
    name = case["template"].removeprefix("data/structure/").removesuffix(".nbt")
    blocks = [tuple(p["block"]) for p in case["points"]]
    camera = camera_of(case)
    return solve(
        replace(camera, centre=tuple(size * c for c in camera.centre)),
        blocks,
        [[size * p for p in point["pixel"]] for point in case["points"]],
        rules_for(case["structure"], template.size, name),
        load_spread(root / f"data/structure_set/{SETS[case['structure']]}.json"),
        # Points on the corner of a cell have no block of their own.
        middles=case["middles"]
        if "middles" in case
        else [block_middle(template.blocks[block]) for block in blocks],
        frame_height=case.get("frame_height", 1080) * size,
    )


CERTAIN = ["portal_9", "portal_7", "swamp_hut", "jungle_temple", "abandoned_camp", "bastion",
           "ancient_city"]  # fmt: skip


@pytest.mark.parametrize("name", CERTAIN)
def test_structures_are_found_with_certainty(root, cases, name):
    case = cases[name]
    solution = solve_case(root, case)
    best = solution.best
    assert solution.certain, solution.doubts
    assert best.chunk == tuple(case["expect"]["chunk"])
    assert best.orientation.rotation == case["expect"]["rotation"]
    assert best.orientation.mirror == case["expect"]["mirror"]
    assert best.origin_y == case["expect"]["origin_y"]
    # The FOV was searched. The stream screenshots were taken at 90.
    fov = focal_to_fov(best.focal, case.get("frame_height", 1080))
    assert fov == pytest.approx(case.get("fov_setting", 90), abs=2)


@pytest.mark.parametrize("size", [0.5, 2])
@pytest.mark.parametrize("name, certain", [("portal_9", True), ("outpost", False)])
def test_certainty_does_not_depend_on_the_resolution(root, cases, name, certain, size):
    solution = solve_case(root, cases[name], size)
    assert solution.certain == certain, solution.doubts


@pytest.mark.parametrize("name", ["outpost", "savanna_village"])
def test_ambiguous_screenshots_are_not_certain(root, cases, name):
    assert not solve_case(root, cases[name]).certain


BLOCKS = [(0, 0, 0), (6, 1, 0), (0, 5, 7), (6, 3, 7), (3, 0, 3)]
RULES = Rules(pivot=(3, 3), can_mirror=True)
ANYWHERE = Spread(1, 0)


def view(origin, yaw_error=0.0):
    """A synthetic camera, and the pixels of BLOCKS placed at `origin`."""
    camera = Camera((8.0, 70.0, 8.0), -45.0, 5.0)
    turned = Camera(camera.eye, camera.yaw + yaw_error, camera.pitch)
    centres = Orientation(1, True, (3, 3), (0, 0, 0)).apply(BLOCKS) + np.array(origin) + 0.5
    return camera, turned.project(centres, fov_to_focal(80, 1080))


def test_synthetic_view_is_recovered_despite_a_yaw_error():
    camera, pixels = view((16, 64, 16), yaw_error=2.4)
    solution = solve(camera, BLOCKS, pixels, RULES, ANYWHERE, radius=4)
    best = solution.best
    assert solution.certain, solution.doubts
    assert (best.chunk, best.origin_y) == ((1, 1), 64)
    assert best.yaw_error == pytest.approx(2.4)
    assert best.rms < 0.1
    expected = Orientation(1, True, (3, 3), (0, 0, 0)).apply(BLOCKS) + [16, 64, 16]
    assert (best.world_blocks(BLOCKS) == expected).all()


def test_distant_structure_is_not_certain_even_with_perfect_clicks():
    camera, pixels = view((192, 64, 192))
    solution = solve(camera, BLOCKS, pixels, RULES, ANYWHERE)
    assert solution.best.rms < 1
    assert not solution.certain


def test_repeating_one_block_does_not_add_certainty():
    camera, pixels = view((16, 64, 16))
    solution = solve(camera, BLOCKS[:1] * 5, [pixels[0]] * 5, RULES, ANYWHERE, radius=2)
    assert not solution.certain


def test_no_possible_chunk():
    camera, pixels = view((16, 64, 16))
    never = Spread(1000, 999)  # only chunk (0, 0) of every 1000
    camera = Camera((8000.0, 70.0, 8000.0), camera.yaw, camera.pitch)
    solution = solve(camera, BLOCKS, pixels, RULES, never, radius=4)
    assert solution.best is None
    assert not solution.certain


def test_mismatched_input_is_rejected():
    camera, pixels = view((16, 64, 16))
    with pytest.raises(ValueError):
        solve(camera, BLOCKS, pixels[:2], RULES, ANYWHERE)


def test_clicks_on_the_middle_of_thin_blocks():
    middles = np.tile([0.5, 0.5, 0.9], (len(BLOCKS), 1))
    camera, _ = view((16, 64, 16))
    turn = Orientation(1, True, (3, 3), (0, 0, 0))
    placed = turn.apply(np.array(BLOCKS) + middles - 0.5) + np.array((16, 64, 16)) + 0.5
    pixels = camera.project(placed, fov_to_focal(80, 1080))
    best = solve(camera, BLOCKS, pixels, RULES, ANYWHERE, middles=middles, radius=4).best
    assert (best.chunk, best.origin_y) == ((1, 1), 64)
    assert best.rms < 0.1


def test_a_corner_shared_by_blocks_counts_once():
    # Four blocks meet in this corner, but it is still one place.
    blocks = [(1, 0, 0), (0, 0, 0), (1, 0, 1), (0, 0, 1)]
    corners = [(0, 0, 1), (1, 0, 1), (0, 0, 0), (1, 0, 0)]
    camera, _ = view((16, 64, 16))
    solution = solve(
        camera, blocks, [[900, 500]] * 4, RULES, ANYWHERE, middles=corners, radius=2
    )
    assert "only 1 different blocks, need 4" in solution.doubts
