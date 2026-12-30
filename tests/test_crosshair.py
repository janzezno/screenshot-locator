import numpy as np
import pytest
from PIL import Image, ImageDraw

from locator.camera import Camera
from locator.crosshair import find_crosshair, find_frame
from locator.f3 import Reading, read_f3

SIZE = (960, 540)
FACING = (-50.0, 20.0)


def window(facing=FACING, cross=True):
    """A noisy green game window, with the crosshair that F3 shows."""
    rng = np.random.default_rng(3)
    pixels = rng.normal((70, 110, 60), 12, (SIZE[1], SIZE[0], 3))
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if cross:
        draw = ImageDraw.Draw(image)
        right, up, _ = Camera((0, 0, 0), *facing).axes()
        x, y = SIZE[0] // 2, SIZE[1] // 2
        colours = [(255, 0, 0), (0, 255, 0), (127, 127, 255)]
        for width, inks in [(5, [(0, 0, 0)] * 3), (3, colours)]:
            for axis, ink in zip(np.eye(3), inks):
                draw.line([x, y, x + 27 * (axis @ right), y - 27 * (axis @ up)], ink, width)
    return image


def reading(facing=FACING, display=SIZE, text_scale=2.0):
    return Reading((0, 0, 0), facing, [], display, text_scale)


@pytest.mark.parametrize("facing", [FACING, (130.0, -30.0), (0.0, 0.0), (90.0, 60.0)])
@pytest.mark.parametrize("box", [(0, 37, 960, 540), (200, 0, 900, 400), (301, 203, 960, 471)])
def test_cropped_on_any_side(box, facing):
    frame = find_frame(window(facing).crop(box), reading(facing))
    assert frame.size == SIZE and frame.problem is None
    assert frame.centre == pytest.approx((480 - box[0], 270 - box[1]), abs=2)


def test_a_side_that_was_not_cropped_gives_the_exact_middle():
    assert find_frame(window().crop((0, 37, 960, 540)), reading()).centre[0] == 480


def test_window_inside_a_larger_picture():
    desktop = Image.new("RGB", (1200, 700), (40, 40, 60))
    desktop.paste(window(), (100, 90))
    assert find_frame(desktop, reading()).centre == pytest.approx((580, 360), abs=2)


def test_whole_and_resized_pictures_are_left_alone():
    assert find_frame(window(), reading()) is None
    assert find_frame(window(), reading(display=None)) is None
    assert find_frame(window(), reading(display=(1920, 1080), text_scale=1.5)) is None
    assert find_frame(window(), reading(display=(1920, 1080))) is None


def test_what_is_missing_is_said_and_not_guessed():
    box = (0, 37, 960, 540)
    for image, read, word in [
        (window(cross=False).crop(box), reading(), "not found"),
        (window().crop((0, 300, 960, 540)), reading(), "not found"),
        (window().crop(box), reading(facing=None), "Facing"),
        (window().crop(box), reading(text_scale=2.5), "resized"),
    ]:
        frame = find_frame(image, read)
        assert frame.centre is None and word in frame.problem


def test_two_equal_crosses_are_refused():
    image = window()
    image.paste(image.crop((440, 230, 520, 310)), (600, 300))
    assert find_crosshair(image, FACING, (300, 700), (200, 400)) is None


@pytest.mark.parametrize("name", ["fov_block", "outpost", "savanna_village", "shipwreck"])
def test_cropped_screenshots(root, cases, name):
    # The F3 text is in the upper part and reaches both sides.
    image = Image.open(root / cases[name]["screenshot"])
    whole = read_f3(image)
    assert whole.display == image.size == (1920, 1080)
    assert find_frame(image, whole) is None
    frame = find_frame(image.crop((0, 0, 1920, 900)), whole)
    if frame.problem is None:  # clear in most, but a refusal is allowed
        assert frame.centre == pytest.approx((960, 540), abs=2)
    assert name == "shipwreck" or frame.problem is None
