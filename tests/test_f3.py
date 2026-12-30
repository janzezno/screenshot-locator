import numpy as np
import pytest
from conftest import f3_of, private
from PIL import Image, ImageDraw

from locator.f3 import _render, _resize, read_f3

SHOTS = ["fov_block", "portal_9", "portal_7", "shipwreck", "outpost", "savanna_village"]


@pytest.mark.parametrize("name", SHOTS)
def test_screenshots_are_read_exactly(root, cases, name):
    reading = read_f3(Image.open(root / cases[name]["screenshot"]))
    expected = f3_of(cases[name])
    assert reading.problems == []
    # truth.json rounds the eye height to two or three decimals.
    assert reading.xyz == pytest.approx(expected["xyz"], abs=0.002)
    assert list(reading.facing) == expected["facing"]


def test_covered_text_is_not_guessed(root):
    reading = read_f3(Image.open(private(root / "screenshots/02.png")))
    assert (reading.xyz, reading.facing) == (None, None)
    assert len(reading.problems) == 2


def screen(xyz, facing, scale=3.0, noise=6):
    """Right-aligned F3 lines on a grey box over a noisy sky."""
    rng = np.random.default_rng(1)
    pixels = np.full((270, 480), 170.0)
    for line, text in enumerate([f"XYZ: {xyz}", f"Facing: {facing}"]):
        mask = _render(text, 1)
        box = pixels[40 + 9 * line : 49 + 9 * line, 478 - mask.shape[1] : 478]
        box[:] = np.where(mask > 0, 224, 110)
    pixels = np.kron(pixels, np.ones((4, 4)))
    image = _resize(Image.fromarray(pixels.astype(np.uint8)), scale / 4)
    noisy = np.asarray(image) + rng.normal(0, noise, (image.height, image.width))
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


XYZ = "-12345.678 / -59.90000 / 0.042"
EAST = "east (Towards positive X) (-90.0 / -7.5)"


@pytest.mark.parametrize("scale", [2, 2.25, 3, 4])
def test_other_text_sizes_and_signs(scale):
    reading = read_f3(screen(XYZ, EAST, scale))
    assert reading.xyz == (-12345.678, -59.9, 0.042)
    assert reading.facing == (-90.0, -7.5)


def test_facing_must_match_its_direction():
    reading = read_f3(screen(XYZ, "east (Towards positive X) (90.0 / 7.5)"))
    assert reading.xyz and reading.facing is None
    assert "direction" in reading.problems[0]


@pytest.mark.parametrize("colour", [0, 110, 224])
def test_partly_covered_digit_is_refused_not_misread(colour):
    image = screen(XYZ, EAST)
    # The lower half of the first digits of the last number.
    draw = ImageDraw.Draw(image)
    draw.rectangle([1434 - 5 * 18, 40 * 3 + 12, 1434 - 3 * 18, 40 * 3 + 26], fill=colour)
    reading = read_f3(image)
    assert reading.xyz is None
    assert reading.facing == (-90.0, -7.5)


def test_picture_without_f3_text():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, (270, 480), dtype=np.uint8)
    reading = read_f3(Image.fromarray(pixels))
    assert (reading.xyz, reading.facing) == (None, None)
    assert reading.problems == ["no F3 text found"]


def test_tiny_picture():
    assert read_f3(Image.new("RGB", (3, 2))).xyz is None
