"""Find a structure's start chunk from blocks labelled in a screenshot."""

from dataclasses import dataclass, replace

import numpy as np

from .camera import fov_to_focal
from .placement import Orientation, orientations

MIN_POINTS = 4
MAX_RMS = 12.0  # pixels in a 1080 high frame; hand-clicked blocks are often 5-10 px off
MIN_GAP = 3.0  # how many times worse the second-best chunk must be

COARSE_YAW_STEP = 1.0
FINE_YAW_STEP = 0.2
REFINED_CHUNKS = 30  # how many of the best chunks get the fine yaw search


@dataclass(frozen=True)
class Candidate:
    chunk: tuple[int, int]
    origin_y: int
    orientation: Orientation
    focal: float
    yaw_error: float  # degrees the view was turned from the F3 yaw
    rms: float
    flipped: bool = False  # the clicked blocks were on the other side of the template

    def world_blocks(self, blocks):
        """World positions of template blocks, shape (..., 3)."""
        origin = (self.chunk[0] * 16, self.origin_y, self.chunk[1] * 16)
        return self.orientation.apply(blocks) + np.array(origin)

    def world_points(self, points):
        """World positions of points in template space, where a block spans index to
        index + 1. Rotation moves indices, so corners must go through the centre.
        """
        return self.world_blocks(np.asarray(points, dtype=float) - 0.5) + 0.5

    def camera(self, camera):
        """The F3 camera, turned by this candidate's yaw error."""
        return replace(camera, yaw=camera.yaw + self.yaw_error)


@dataclass(frozen=True)
class Solution:
    candidates: list[Candidate]  # best placement of each chunk, best chunk first
    doubts: list[str]  # why the best chunk is not certain; empty if it is

    @property
    def best(self):
        return self.candidates[0] if self.candidates else None

    @property
    def certain(self):
        return not self.doubts


def _chunks_in_range(eye, radius, spread):
    here_x, here_z = int(eye[0] // 16), int(eye[2] // 16)
    x, z = np.meshgrid(
        np.arange(here_x - radius, here_x + radius + 1),
        np.arange(here_z - radius, here_z + radius + 1),
        indexing="ij",
    )
    allowed = spread.allows(x, z)
    return np.stack([x[allowed], z[allowed]], axis=-1)


def _fit(camera, centres, offsets, focal_range):
    """Best focal length and RMS error for each placement in `centres`.

    For a fixed placement the squared error is a parabola in the focal length, so
    the best value within the range is its lowest point, clamped to the range.
    """
    directions = camera.directions(centres)
    along = np.sum(directions * offsets, axis=(-2, -1))
    spread = np.sum(directions**2, axis=(-2, -1))
    # Zero spread means every point is at the crosshair: any focal length fits.
    ideal = along / np.maximum(spread, 1e-12)
    focal = np.clip(ideal, *focal_range)
    squared = np.sum(offsets**2) - 2 * focal * along + focal**2 * spread
    rms = np.sqrt(np.maximum(squared, 0) / len(offsets))
    return focal, np.where(np.isnan(rms), np.inf, rms)


def _search(camera, blocks, offsets, rules, chunks, heights, focal_range, yaw_errors):
    """Best placement of each chunk over all heights, orientations and yaw errors."""
    chunks = np.asarray(chunks)
    origins = np.zeros((len(chunks), len(heights), 1, 3))
    origins[..., 0] = chunks[:, 0, None, None] * 16
    origins[..., 1] = heights[None, :, None]
    origins[..., 2] = chunks[:, 1, None, None] * 16

    best = {}
    for orientation in orientations(rules):
        centres = origins + orientation.apply(blocks) + 0.5
        for yaw_error in yaw_errors:
            turned = replace(camera, yaw=camera.yaw + yaw_error)
            focal, rms = _fit(turned, centres, offsets, focal_range)
            for i, j in enumerate(np.argmin(rms, axis=1)):
                chunk = (int(chunks[i, 0]), int(chunks[i, 1]))
                error = float(rms[i, j])
                if np.isfinite(error) and (chunk not in best or error < best[chunk].rms):
                    best[chunk] = Candidate(
                        chunk,
                        int(heights[j]),
                        orientation,
                        float(focal[i, j]),
                        float(yaw_error),
                        error,
                    )
    return sorted(best.values(), key=lambda c: c.rms)


def solve(
    camera,
    blocks,
    pixels,
    rules,
    spread,
    *,
    middles=0.5,
    frame_height=1080,
    fov_range=(60, 110),
    max_yaw_error=4.0,
    y_range=(-64, 320),
    radius=16,
    flip_width=None,
):
    """Rank start chunks by how well they explain the labelled blocks.

    `blocks` are template block indices and `pixels` the screenshot positions of
    the clicks on them. `middles` is where in its cell each block was clicked, usually
    its middle: one for all or shape (n, 3). `radius` is the search distance in chunks.

    While the player turns, the picture and the F3 text can be a few degrees
    apart, so the yaw may differ from F3 by up to `max_yaw_error`.

    With `flip_width`, the width of a symmetric template, the blocks are also tried
    on the other side.
    """
    blocks = np.asarray(blocks, dtype=int).reshape(-1, 3)
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if len(blocks) != len(pixels) or not len(blocks):
        raise ValueError("need the same number of blocks and pixels, at least one")

    offsets = pixels - np.asarray(camera.centre)
    focal_range = sorted(fov_to_focal(fov, frame_height) for fov in fov_range)
    heights = np.arange(*rules.heights(y_range))
    chunks = _chunks_in_range(camera.eye, radius, spread)
    clicked = blocks + np.asarray(middles) - 0.5

    sides = [clicked]
    if flip_width is not None:
        sides.append(np.array([flip_width - 1, 0, 0]) + clicked * [-1, 1, 1])

    def search(chunks, step):
        steps = int(max_yaw_error / step + 1e-9)
        yaw_errors = np.arange(-steps, steps + 1) * step
        best = {}
        for i, side in enumerate(sides):
            for c in _search(
                camera, side, offsets, rules, chunks, heights, focal_range, yaw_errors
            ):
                if c.chunk not in best or c.rms < best[c.chunk].rms:
                    best[c.chunk] = replace(c, flipped=i == 1)
        return sorted(best.values(), key=lambda c: c.rms)

    candidates = search(chunks, COARSE_YAW_STEP) if len(chunks) else []
    if candidates and max_yaw_error > 0:
        # The rest stay out of the result: they are ranked by a rougher error.
        candidates = search([c.chunk for c in candidates[:REFINED_CHUNKS]], FINE_YAW_STEP)
    # Blocks that touch share corners, and one place clicked twice says nothing new.
    places = np.unique(np.round(np.broadcast_to(clicked, blocks.shape), 3), axis=0)
    point_count = min(len(np.unique(blocks, axis=0)), len(places))
    return Solution(candidates, _doubts(candidates, point_count, frame_height))


def _doubts(candidates, point_count, frame_height, min_points=MIN_POINTS):
    limit = MAX_RMS * frame_height / 1080
    if not candidates:
        return ["no possible chunk is in view"]
    doubts = []
    if point_count < min_points:
        doubts.append(f"only {point_count} different blocks, need {min_points}")
    best = candidates[0]
    if best.rms > limit:
        doubts.append(f"the best fit is {best.rms:.1f} px off, limit {limit:.1f}")
    if len(candidates) == 1:
        doubts.append("there is no second chunk to compare with")
    else:
        second = candidates[1]
        # Two chunks that both fit within click error can't be told apart, even if
        # one of them happens to fit many times better.
        needed = max(MIN_GAP * best.rms, limit)
        if second.rms < needed:
            doubts.append(
                f"chunk {second.chunk} fits almost as well: "
                f"{second.rms:.1f} px against {best.rms:.1f} px"
            )
    return doubts
