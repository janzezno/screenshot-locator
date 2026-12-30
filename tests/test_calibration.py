import numpy as np
import pytest
from conftest import camera_of

from locator.calibration import calibrate_from_outline
from locator.camera import Camera, fov_to_focal


def test_screenshot_05_from_four_clicks(cases):
    case = cases["fov_block"]
    pixels = [c["pixel"] for c in case["world_corners"]]
    fits, doubts = calibrate_from_outline(camera_of(case), pixels)
    assert not doubts
    assert fits[0].fov == pytest.approx(90, abs=1.5)
    assert fits[0].rms < 2
    x, y, z = case["world_corners"][1]["world"]
    assert fits[0].block == (x, int(y), z)


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1), (3, 2, 1, 0)])
def test_corners_may_be_clicked_in_any_order(cases, order):
    case = cases["fov_block"]
    pixels = [case["world_corners"][i]["pixel"] for i in order]
    fits, _ = calibrate_from_outline(camera_of(case), pixels)
    assert fits[0].fov == pytest.approx(90.6, abs=0.1)


# Camera, outlined block, and the face the crosshair is on.
VIEWS = {
    "top": (Camera((0.3, 66.62, 0.4), -30, 50), (0, 64, 1), 1, 65),
    "west side": (Camera((0.3, 65.62, 0.4), -80, 10), (3, 65, 0), 0, 3),
    "east side": (Camera((0.3, 65.62, 0.4), 80, 10), (-4, 65, 0), 0, -3),
    "bottom": (Camera((0.3, 65.62, 0.4), 20, -60), (-1, 68, 1), 1, 68),
}


@pytest.mark.parametrize("name", VIEWS)
@pytest.mark.parametrize("fov", [70, 100])
def test_every_kind_of_face(name, fov):
    camera, block, axis, level = VIEWS[name]
    u, v = (i for i in range(3) if i != axis)
    corners = np.tile(np.array(block, dtype=float), (4, 1))
    corners[:, axis] = level
    corners[[1, 2], u] += 1
    corners[[2, 3], v] += 1
    fits, _ = calibrate_from_outline(camera, camera.project(corners, fov_to_focal(fov, 1080)))
    assert fits[0].block == block
    assert fits[0].fov == pytest.approx(fov, abs=0.01)
    assert fits[0].rms < 0.01


def test_careless_clicks_are_doubted(cases):
    case = cases["fov_block"]
    pixels = np.array([c["pixel"] for c in case["world_corners"]], dtype=float)
    pixels += [(12, 0), (-12, 5), (0, 12), (9, -9)]
    assert calibrate_from_outline(camera_of(case), pixels)[1]


@pytest.mark.parametrize("height", [540, 1080, 2160, 4320])
@pytest.mark.parametrize("error, certain", [(3, True), (6, False)])
def test_the_limit_follows_the_resolution(height, error, certain):
    # Every corner is `error` pixels off in a 1080 high frame.
    scale = height / 1080
    camera = Camera((0.3, 66.62, 0.4), -30, 50, centre=(960 * scale, 540 * scale))
    corners = [(0, 65, 1), (1, 65, 1), (1, 65, 2), (0, 65, 2)]
    pixels = camera.project(np.array(corners, dtype=float), fov_to_focal(90, height))
    pixels += np.array([(error, 0), (-error, 0), (error, 0), (-error, 0)]) * scale
    assert (not calibrate_from_outline(camera, pixels, height)[1]) == certain


def test_nothing_in_reach():
    fits, doubts = calibrate_from_outline(
        Camera((0.5, 64.5, 0.5), 0, 0), [(0, 0), (1, 0), (1, 1), (0, 1)]
    )
    assert not fits and doubts


def test_wrong_number_of_corners_is_rejected():
    with pytest.raises(ValueError):
        calibrate_from_outline(Camera((0, 0, 0), 0, 0), [(0, 0)] * 3)
