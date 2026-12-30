"""Read position, facing and window size from the F3 text in a screenshot.

Minecraft's font is a fixed pixel grid and these lines have a fixed format, so
the known letter shapes are compared directly. General text recognition mixes up
digits in this font without noticing.
"""

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

# Rows from the top; rows left out at the bottom are empty. One column of space
# follows each glyph. Only the letters of these lines are here.
_GLYPHS = {
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.",
    "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. #####",
    "2": ".###. #...# ....# ..##. .#... #...# #####",
    "3": ".###. #...# ....# ..##. ....# #...# .###.",
    "4": "...## ..#.# .#..# #...# ##### ....# ....#",
    "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.",
    "7": "##### #...# ....# ...#. ..#.. ..#.. ..#..",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "9": ".###. #...# #...# .#### ....# ...#. .##..",
    "-": "..... ..... ..... #####",
    ".": ". . . . . . #",
    ":": ". . # . . . #",
    "/": "....# ...#. ...#. ..#.. .#... .#... #....",
    "(": "..# .#. #.. #.. #.. .#. ..#",
    ")": "#.. .#. ..# ..# ..# .#. #..",
    " ": "...",
    "D": "####. #...# #...# #...# #...# #...# ####.",
    "F": "##### #.... ###.. #.... #.... #.... #....",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "X": "#...# .#.#. ..#.. .#.#. #...# #...# #...#",
    "Y": "#...# .#.#. ..#.. ..#.. ..#.. ..#.. ..#..",
    "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "a": "..... ..... .###. ....# .#### #...# .####",
    "c": "..... ..... .###. #...# #.... #...# .###.",
    "d": "....# ....# .##.# #..## #...# #...# .####",
    "e": "..... ..... .###. #...# ##### #.... .####",
    "g": "..... ..... .#### #...# #...# .#### ....# ####.",
    "h": "#.... #.... #.##. ##..# #...# #...# #...#",
    "i": "# . # # # # #",
    "l": "#. #. #. #. #. #. .#",
    "n": "..... ..... ####. #...# #...# #...# #...#",
    "o": "..... ..... .###. #...# #...# #...# .###.",
    "p": "..... ..... #.##. ##..# #...# ####. #.... #....",
    "r": "..... ..... #.##. ##..# #.... #.... #....",
    "s": "..... ..... .#### #.... .###. ....# ####.",
    "t": ".#. .#. ### .#. .#. .#. ..#",
    "u": "..... ..... #...# #...# #...# #...# .####",
    "v": "..... ..... #...# #...# #...# .#.#. ..#..",
    "w": "..... ..... #...# #...# #.#.# #.#.# .####",
    "x": "..... ..... #...# .#.#. ..#.. .#.#. #...#",
    "y": "..... ..... #...# #...# #...# .#### ....# ####.",
}
_ROWS = 9  # one empty row above the glyph, then up to eight rows

_XYZ = "XYZ: "
_FACING = "Facing: "
_DISPLAY = "Display: "
# The fixed text after it, and the middle yaw of each direction.
_DIRECTIONS = {
    "south (Towards positive Z) (": 0,
    "west (Towards negative X) (": 90,
    "north (Towards negative Z) (": 180,
    "east (Towards positive X) (": -90,
}
# Most digits before the point, then the exact number of digits after it.
_XYZ_FORMAT = [(8, 3), (5, 5), (8, 3)]
_FACING_FORMAT = [(3, 1), (2, 1)]
_DISPLAY_FORMAT = [(5, 0), (5, 0)]


@dataclass(frozen=True)
class _Layout:
    """How the text after a label is drawn."""

    gap: int  # font pixels between the label's space and the value
    value: float  # brightness compared with the label
    marks: float  # the same for the characters in _MARKS


_MARKS = "/()"
_LAYOUTS = [
    _Layout(0, 1, 1),
    _Layout(-1, 255 / 224, 208 / 224),  # since 26.4
]

# Screen pixels per font pixel, 4% apart. The usual 3 comes first.
SCALES = sorted(3 * 1.04 ** np.arange(-17, 26), key=lambda scale: abs(np.log(scale / 3)))
CLEAR_MATCH = 0.85  # correlation at which no other scale needs a try
MIN_MATCH = 0.6  # correlation from which a line counts as found
MIN_MARGIN = 0.05  # how much worse the next best digit must fit
MAX_WIDTH = 2560
SEARCHED_HEIGHT = 0.6  # both lines are in the upper part of the screen

_FIND = 2  # pixels per font pixel while searching
_READ = 3  # and while reading
_COLUMN_COST = 0.12  # fit error per column between a right and a wrong glyph


def _glyph(char):
    rows = _GLYPHS[char].split()
    mask = np.zeros((_ROWS, len(rows[0]) + 1))
    for y, row in enumerate(rows, start=1):
        mask[y, : len(row)] = [c == "#" for c in row]
    return mask


def _render(text, scale):
    mask = np.hstack([_glyph(char) for char in text])
    return np.kron(mask, np.ones((scale, scale)))


def _resize(image, factor):
    size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
    return image.resize(size, Image.Resampling.BOX if factor < 1 else Image.Resampling.BICUBIC)


class _Searcher:
    """Finds rendered text in one image by normalised correlation."""

    def __init__(self, image):
        self.pixels = np.asarray(image, dtype=np.float32)
        self.shape = [_fast_size(n) for n in self.pixels.shape]
        self.spectrum = np.fft.rfft2(self.pixels - self.pixels.mean(), self.shape)
        padded = np.pad(self.pixels.astype(float) - self.pixels.mean(), ((1, 0), (1, 0)))
        self.sums = padded.cumsum(0).cumsum(1)
        self.squares = (padded**2).cumsum(0).cumsum(1)

    def best(self, mask):
        """Highest correlation, and the x and y where it is."""
        h, w = mask.shape
        height, width = self.pixels.shape
        if h > height or w > width:
            return 0.0, 0, 0
        centred = (mask - mask.mean()).astype(np.float32)
        product = self.spectrum * np.conj(np.fft.rfft2(centred, self.shape))
        overlap = np.fft.irfft2(product, self.shape)[: height - h + 1, : width - w + 1]

        def box(sums):
            return sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w]

        variance = box(self.squares) - box(self.sums) ** 2 / mask.size
        # Nearly flat areas would turn rounding noise into matches.
        variance = np.maximum(variance, 25.0 * mask.size)
        match = overlap / np.sqrt(variance * np.sum(centred**2))
        y, x = np.unravel_index(np.argmax(match), match.shape)
        return float(match[y, x]), int(x), int(y)


def _fast_size(n):
    """The next size with only small prime factors, for a quick transform."""
    while True:
        rest = n
        for prime in (2, 3, 5):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return n
        n += 1


def _find_scale(image):
    """Text scale at which either line stands out most, and its correlation."""
    def match(scale):
        searcher = _Searcher(_resize(image, _FIND / scale))
        return max(searcher.best(_render(text, _FIND))[0] for text in (_XYZ, _FACING))

    best = (0.0, 1.0)
    for scale in SCALES:
        best = max(best, (match(scale), scale))
        if best[0] >= CLEAR_MATCH:
            break
    fine = [best[1] * factor for factor in (0.97, 0.98, 0.99, 1.01, 1.02, 1.03)]
    return max(best, *((match(scale), scale) for scale in fine))


def _cell_errors(strip, char, foreground):
    """Fit error of a glyph at every x of the strip, in columns of full contrast.

    The text colour is known; the background is whatever fits best at each place.
    """
    mask = np.kron(_glyph(char), np.ones((_READ, _READ))).astype(bool)
    windows = np.lib.stride_tricks.sliding_window_view(strip, mask.shape)[0]
    ink, paper = windows[:, mask], windows[:, ~mask]
    background = paper.mean(axis=1)
    contrast = np.maximum(foreground - background, 20.0)
    error = np.sum((ink - foreground) ** 2, axis=1) + paper.var(axis=1) * paper.shape[1]
    return error / contrast**2 / (_ROWS * _READ * _READ)


def _is_damaged(strip, char, x, foreground):
    """Whether any font pixel at x contradicts the glyph, as when it is partly covered.

    A half-hidden digit can still look more like a wrong digit than any other.
    """
    mask = _glyph(char).astype(bool)
    cell = strip[:, x : x + mask.shape[1] * _READ]
    pixels = cell.reshape(_ROWS, _READ, -1, _READ).mean(axis=(1, 3))
    middle = (foreground + np.median(pixels[~mask])) / 2
    return bool(((pixels > middle) != mask).any())


def _tokens(start, number_format, separator, end):
    """The line as steps of (allowed characters, may be skipped)."""
    steps = [(char, False) for char in start]
    for i, (whole, decimals) in enumerate(number_format):
        if i:
            steps += [(char, False) for char in separator]
        if decimals:  # sizes have no decimals and no sign
            steps += [("-", True)]
        steps += [("0123456789", True)] * (whole - 1) + [("0123456789", False)]
        if decimals:
            steps += [(".", False)] + [("0123456789", False)] * decimals
    return steps + [(char, False) for char in end]


def _decode(strip, start, number_format, separator, end, label, layout):
    """The best numbers after `start`, their cost, and whether they are doubtful.

    `label` is the brightness of the label in front of the strip.
    """

    def ink(char):
        return min(255.0, label * (layout.marks if char in _MARKS else layout.value))

    steps = _tokens(start, number_format, separator, end)
    chars = {char for allowed, _ in steps for char in allowed}
    errors = {c: _cell_errors(strip, c, ink(c)) for c in chars}
    widths = {c: _glyph(c).shape[1] for c in errors}

    # Best way to reach each x after each step: (cost, characters with their x).
    # Letters may sit a pixel off, since the scale is not known exactly.
    reached = {x: (0.0, ()) for x in range(-1, 2)}
    for allowed, optional in steps:
        after = dict(reached) if optional else {}
        for x, (cost, path) in reached.items():
            for char in allowed:
                if not 0 <= x < len(errors[char]):
                    continue
                total = cost + errors[char][x] - _COLUMN_COST * widths[char]
                for nudge in (-1, 0, 1):
                    place = x + widths[char] * _READ + nudge
                    value = total + 0.02 * abs(nudge)
                    if place not in after or value < after[place][0]:
                        after[place] = (value, (*path, (char, x)))
        reached = after
    if not reached:
        return np.inf, None, True
    cost, path = min(reached.values())
    path = path[len(start) :]

    # Digits and the minus sign are equally wide, so they can only be mistaken
    # for each other.
    doubtful = any(_is_damaged(strip, char, x, ink(char)) for char, x in path)
    for char, x in path:
        if char in "0123456789-":
            rivals = [
                errors[c][x + d]
                for c in "0123456789-"
                for d in (-1, 0, 1)
                if c != char and c in errors and 0 <= x + d < len(errors[c])
            ]
            doubtful |= bool(min(rivals) - errors[char][x] < MIN_MARGIN)
    return cost, "".join(char for char, _ in path), doubtful


@dataclass(frozen=True)
class Reading:
    xyz: tuple[float, float, float] | None
    facing: tuple[float, float] | None
    problems: list[str]  # why position or facing is missing
    display: tuple[int, int] | None = None  # size of the game window, if it is readable
    text_scale: float | None = None  # screenshot pixels per font pixel


def _numbers(text):
    return tuple(float(part) for part in re.findall(r"-?[\d.]+", text))


def read_f3(image):
    """Read the XYZ, Facing and Display lines of a Pillow image.

    A value that could be wrong is left out: a wrong digit would not be noticed.
    """
    image = image.convert("L")
    image = image.crop((0, 0, image.width, max(1, round(image.height * SEARCHED_HEIGHT))))
    shrink = min(1, MAX_WIDTH / image.width)
    if shrink < 1:
        image = _resize(image, shrink)
    match, scale = _find_scale(image)
    if match < MIN_MATCH:
        return Reading(None, None, ["no F3 text found"])

    image = _resize(image, _READ / scale)
    searcher = _Searcher(image)

    def read(label, starts, number_format, end, separator=" / "):
        """Numbers, the start that fits best, and the problem if there is one."""
        mask = _render(label, _READ)
        found, x, y = searcher.best(mask)
        if found < MIN_MATCH:
            return None, None, "not found, or covered"
        mask = mask.astype(bool)
        h, w = mask.shape
        foreground = float(np.median(searcher.pixels[y : y + h, x : x + w][mask]))
        fits = []
        for layout in _LAYOUTS:
            strip = searcher.pixels[y : y + h, x + w + layout.gap * _READ :]
            strip = np.pad(strip, ((0, 0), (0, 8 * _READ)), mode="edge")
            for start in starts:
                fit = _decode(strip, start, number_format, separator, end, foreground, layout)
                fits.append((fit, start))
        (cost, text, _), start = min(fits, key=lambda fit: fit[0][0])
        # At some text sizes the other layout fits a little better, with the same numbers
        # but slightly out of place. One layout that has no doubt about them is enough.
        doubtful = all(fit[2] for fit, other in fits if (fit[1], other) == (text, start))
        if text is None or cost > 0:
            return None, start, "covered or cut off"
        if doubtful:
            return None, start, f"not clear enough, perhaps {text.rstrip(')')}"
        return _numbers(text), start, None

    problems = []
    xyz, _, problem = read(_XYZ, [""], _XYZ_FORMAT, "")
    if problem:
        problems.append(f"XYZ: {problem}")
    facing, start, problem = read(_FACING, list(_DIRECTIONS), _FACING_FORMAT, ")")
    if facing:
        yaw, pitch = facing
        off = abs((yaw - _DIRECTIONS[start] + 180) % 360 - 180)
        if off > 45.1 or abs(pitch) > 90 or abs(yaw) > 180:
            facing, problem = None, f"{yaw} / {pitch} does not match the direction"
    if problem:
        problems.append(f"Facing: {problem}")
    display, _, _ = read(_DISPLAY, [""], _DISPLAY_FORMAT, " (", separator="x")
    display = display and tuple(int(size) for size in display)
    return Reading(xyz, facing, problems, display, scale / shrink)
