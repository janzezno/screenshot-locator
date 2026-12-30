import numpy as np
import pytest

from locator.camera import (
    Camera,
    calibrate_focal,
    focal_to_fov,
    fov_to_focal,
    rms_error,
)


def camera_of(case):
    c = case["camera"]
    return Camera((c["x"], c["eye_y"], c["z"]), c["yaw"], c["pitch"])


def test_fov_of_screenshot_05(cases):
    case = cases["fov_block"]
    corners = case["world_corners"]
    focal, rms = calibrate_focal(
        camera_of(case), [c["world"] for c in corners], [c["pixel"] for c in corners]
    )
    assert focal_to_fov(focal, 1080) == pytest.approx(90, abs=1.5)
    assert focal == pytest.approx(case["expect"]["focal_px"], abs=2)
    assert rms < 2


def test_portal_9_projects_onto_its_labelled_pixels(cases):
    case = cases["portal_9"]
    blocks = np.array([p["block"] for p in case["points"]])
    # Known answer: mirrored, rotated 180 degrees around the pivot (5, 4).
    chunk_x, chunk_z = case["expect"]["chunk"]
    centres = 0.5 + np.stack(
        [
            chunk_x * 16 + 10 + blocks[:, 0],
            case["expect"]["origin_y"] + blocks[:, 1],
            chunk_z * 16 + 8 - blocks[:, 2],
        ],
        axis=-1,
    )
    focal = fov_to_focal(90, 1080)
    rms = rms_error(
        camera_of(case).project(centres, focal), [p["pixel"] for p in case["points"]]
    )
    assert rms == pytest.approx(case["expect"]["rms_px"], abs=0.5)


@pytest.mark.parametrize(
    "yaw, ahead", [(0, (0, 0, 9)), (90, (-9, 0, 0)), (180, (0, 0, -9)), (-90, (9, 0, 0))]
)
def test_yaw_directions(yaw, ahead):
    camera = Camera((0, 0, 0), yaw, 0)
    assert camera.project(ahead, 540) == pytest.approx([960, 540])


def test_image_axes():
    camera = Camera((0, 0, 0), 0, 0)  # facing south, so west is on the right
    assert camera.project((-1, 0, 2), 540) == pytest.approx([1230, 540])
    assert camera.project((0, 1, 2), 540) == pytest.approx([960, 270])


def test_positive_pitch_looks_down():
    assert Camera((0, 0, 0), 0, 90).project((0, -5, 0), 540) == pytest.approx([960, 540])


def test_points_behind_the_camera_are_nan():
    pixels = Camera((0, 0, 0), 0, 0).project([(0, 0, -5), (0, 0, 5)], 540)
    assert np.isnan(pixels[0]).all()
    assert not np.isnan(pixels[1]).any()


def test_custom_centre_for_cropped_screenshots():
    camera = Camera.from_f3(0, 0, 0, 0, 0, centre=(960, 463))
    assert camera.project((0, 1.62, 5), 540) == pytest.approx([960, 463])


def test_fov_and_focal_convert_both_ways():
    assert fov_to_focal(90, 1080) == pytest.approx(540)
    assert focal_to_fov(fov_to_focal(70, 1080), 1080) == pytest.approx(70)


@pytest.mark.parametrize("point", [(0, 0, -5), (0, 0, 5)])
def test_unusable_calibration_points_are_rejected(point):
    with pytest.raises(ValueError):
        calibrate_focal(Camera((0, 0, 0), 0, 0), [point], [(960, 540)])
