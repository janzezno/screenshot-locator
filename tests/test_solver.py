import numpy as np
import pytest
from conftest import camera_of

from locator.camera import Camera, focal_to_fov, fov_to_focal
from locator.nbt import load_template
from locator.placement import Orientation, Rules, Spread, load_spread, rules_for
from locator.solver import solve

SETS = {
    "ruined_portal": "ruined_portals",
    "village": "villages",
    "pillager_outpost": "pillager_outposts",
}


def solve_case(root, case):
    template = load_template(root / case["template"])
    return solve(
        camera_of(case),
        [p["block"] for p in case["points"]],
        [p["pixel"] for p in case["points"]],
        rules_for(case["structure"], template.size),
        load_spread(root / f"data/structure_set/{SETS[case['structure']]}.json"),
    )


@pytest.mark.parametrize("name", ["portal_9", "portal_7"])
def test_portals_are_found_with_certainty(root, cases, name):
    case = cases[name]
    solution = solve_case(root, case)
    best = solution.best
    assert solution.certain, solution.doubts
    assert best.chunk == tuple(case["expect"]["chunk"])
    assert best.orientation.rotation == case["expect"]["rotation"]
    assert best.orientation.mirror == case["expect"]["mirror"]
    assert best.origin_y == case["expect"]["origin_y"]
    assert focal_to_fov(best.focal, 1080) == pytest.approx(90, abs=2)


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
