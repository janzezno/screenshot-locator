"""Find the full height and the crosshair of a cropped screenshot.

With F3 open the crosshair is a small cross of the three world axes: X red, Y green,
Z blue. The facing says exactly how it is turned, so only its place and length are
unknown.
"""

from dataclasses import dataclass

import numpy as np

from .camera import Camera

MIN_MATCH = 0.5  # correlation from which the cross counts as found
MIN_LEAD = 0.1  # how much worse any other place must fit
LENGTHS = np.arange(18, 46, 3)  # of a line seen from the side, in screenshot pixels
NEAR_MIDDLE = 8  # up to 1.20 the cross is drawn about 5 pixels off the middle
_AXES = np.eye(3)
_SEARCH_STEP = 2  # screenshot pixels per pixel while searching


def _colour_excess(pixels):
    """How much each colour stands out from the other two; grey areas are zero."""
    red, green, blue = np.moveaxis(pixels.astype(np.float32), 2, 0)
    layers = [
        red - np.maximum(green, blue),
        green - np.maximum(red, blue),
        blue - np.maximum(red, green),
    ]
    return np.clip(np.stack(layers), 0, 255)


def _cross(facing, length, step):
    """The expected colour excess around the crosshair, for each colour."""
    camera = Camera((0, 0, 0), *facing, (0, 0))
    half = int(np.ceil((length + 6) / step))
    ys, xs = np.mgrid[-half : half + 1, -half : half + 1] * step
    right, up, _ = camera.axes()
    ends = np.array([[axis @ right, -(axis @ up)] for axis in _AXES]) * length
    distances = []
    for x, y in ends:
        along = np.clip((xs * x + ys * y) / max(x * x + y * y, 1e-9), 0, 1)
        distances.append(np.hypot(xs - along * x, ys - along * y))
    nearest = np.argmin(distances, axis=0)
    lines = [(nearest == i) & (distances[i] <= max(1.5, step)) for i in range(3)]
    return np.stack(lines).astype(np.float32)


def _box_sums(values, height, width):
    sums = np.pad(values.astype(float), ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)
    return (
        sums[:, height:, width:]
        - sums[:, :-height, width:]
        - sums[:, height:, :-width]
        + sums[:, :-height, :-width]
    )


def _correlate(layers, mask):
    """Normalised correlation of the mask at every place where it fits whole."""
    _, h, w = mask.shape
    _, height, width = layers.shape
    if h > height or w > width:
        return np.zeros((0, 0))
    centred = mask - mask.mean(axis=(1, 2), keepdims=True)
    size = (height, width)
    # The places where the mask would wrap around are cut off below.
    product = np.fft.rfft2(layers) * np.conj(np.fft.rfft2(centred, size))
    overlap = np.fft.irfft2(product.sum(axis=0), size)[: height - h + 1, : width - w + 1]
    pixels = h * w
    variance = (_box_sums(layers**2, h, w) - _box_sums(layers, h, w) ** 2 / pixels).sum(axis=0)
    variance = np.maximum(variance, 25.0 * pixels)  # flat areas would match by rounding
    return overlap / np.sqrt(variance * np.sum(centred**2))


def _best_places(layers, facing, lengths, step):
    """The best correlation over all lengths for each centre, and its length."""
    height, width = layers.shape[1:]
    best = np.full((height, width), -1.0)
    length_of = np.zeros((height, width))
    for length in lengths:
        mask = _cross(facing, length, step)
        half = mask.shape[1] // 2
        match = _correlate(layers, mask)
        if not match.size:
            continue
        part = np.s_[half : half + match.shape[0], half : half + match.shape[1]]
        better = match > best[part]
        best[part][better] = match[better]
        length_of[part][better] = length
    return best, length_of


def find_crosshair(image, facing, x_range, y_range):
    """The crosshair pixel of a Pillow image, or None if it is not clear.

    `facing` is yaw and pitch from F3; the ranges say where the crosshair can be.
    """
    margin = int(LENGTHS[-1]) + 8
    left = max(0, int(x_range[0]) - margin)
    top = max(0, int(y_range[0]) - margin)
    right = min(image.width, int(x_range[1]) + margin + 1)
    bottom = min(image.height, int(y_range[1]) + margin + 1)
    if right <= left or bottom <= top:
        return None
    layers = _colour_excess(np.asarray(image.convert("RGB").crop((left, top, right, bottom))))

    step = _SEARCH_STEP
    height, width = (n // step * step for n in layers.shape[1:])
    small = layers[:, :height, :width].reshape(3, height // step, step, width // step, step)
    match, lengths = _best_places(small.mean(axis=(2, 4)), facing, LENGTHS, step)
    ys, xs = np.mgrid[: match.shape[0], : match.shape[1]]
    full_x, full_y = left + (xs + 0.5) * step, top + (ys + 0.5) * step
    slack = 2 * step
    outside = (full_x < x_range[0] - slack) | (full_x > x_range[1] + slack)
    outside |= (full_y < y_range[0] - slack) | (full_y > y_range[1] + slack)
    match[outside] = -1
    if not match.size or match.max() < MIN_MATCH:
        return None
    y, x = np.unravel_index(np.argmax(match), match.shape)
    elsewhere = match[np.hypot(xs - x, ys - y) * step > 12]
    if elsewhere.size and elsewhere.max() > match[y, x] - MIN_LEAD:
        return None

    # Once more around that place, in whole pixels.
    length = lengths[y, x]
    reach = int(length) + 16
    x0, y0 = max(0, x * step - reach), max(0, y * step - reach)
    near = layers[:, y0 : y * step + reach + 1, x0 : x * step + reach + 1]
    match, _ = _best_places(near, facing, np.arange(length - 3, length + 4), 1)
    y, x = np.unravel_index(np.argmax(match), match.shape)
    return float(left + x0 + x + 0.5), float(top + y0 + y + 0.5)


@dataclass(frozen=True)
class Frame:
    """The game window, when a screenshot shows only a part of it or more than it."""

    size: tuple[int, int]
    centre: tuple[float, float] | None  # crosshair pixel in the screenshot
    problem: str | None = None


def find_frame(image, reading):
    """The Frame of a cropped Pillow image, or None if it seems to be the whole window.

    `reading` is what `read_f3` found in it.
    """
    if reading.display is None or image.size == reading.display:
        return None
    (width, height), (full_width, full_height) = image.size, reading.display
    # The game draws a font pixel as a whole number of screen pixels.
    resized = abs(reading.text_scale - round(reading.text_scale)) > 0.03 * reading.text_scale
    same_shape = abs(width / height * full_height / full_width - 1) < 0.005
    if resized:
        problem = "the picture was resized too"
        return None if same_shape else Frame(reading.display, None, problem)
    if reading.facing is None:
        return None if same_shape else Frame(reading.display, None, "the crosshair needs Facing")

    # Also right for a picture of the whole desktop, with the game window in it.
    x_range = sorted((width - full_width / 2, full_width / 2))
    y_range = sorted((height - full_height / 2, full_height / 2))
    centre = find_crosshair(image, reading.facing, x_range, y_range)
    if centre is None:
        problem = "the crosshair was not found"
        return None if same_shape else Frame(reading.display, None, problem)
    if same_shape and np.hypot(centre[0] - width / 2, centre[1] - height / 2) < NEAR_MIDDLE:
        return None  # a resized picture whose text happens to be a whole size
    # A side that was not cropped leaves only one possible place.
    x, y = (min(max(c, low), high) for c, (low, high) in zip(centre, (x_range, y_range)))
    return Frame(reading.display, (x, y))
