"""Measure the FOV from the outline of the block under the crosshair."""

from dataclasses import dataclass

import numpy as np

from .camera import calibrate_focal, focal_to_fov

REACH = 5.0  # blocks; the game outlines nothing further away
TOP_STEP = 1 / 16  # block tops, such as snow layers and slabs, lie on this grid
FOV_LIMITS = (30, 130)
MAX_RMS = 4.0  # pixels in a 1080 high frame; an outline can be clicked more exactly than a block centre
MIN_GAP = 2.0  # how many times worse the best different answer must be
SAME_FOV = 3.0  # degrees; answers closer than this do not contradict each other


@dataclass(frozen=True)
class Calibration:
    fov: float
    focal: float
    rms: float
    block: tuple[int, int, int]
    corners: np.ndarray  # world corners of the outlined face, shape (4, 3)


def _faces_under_crosshair(camera):
    """Yield (block, corners) for every face the crosshair could be pointing at.

    Covers blocks of full width, with their top at any sixteenth.
    """
    eye = np.asarray(camera.eye, dtype=float)
    forward = camera.axes()[2]
    for axis in range(3):
        if abs(forward[axis]) < 1e-9:
            continue
        step = TOP_STEP if axis == 1 and forward[axis] < 0 else 1.0
        low, high = sorted((eye[axis], eye[axis] + REACH * forward[axis]))
        for level in np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step:
            distance = (level - eye[axis]) / forward[axis]
            if distance <= 0:
                continue
            hit = eye + distance * forward
            corner = np.floor(hit)
            corner[axis] = level
            u, v = (i for i in range(3) if i != axis)
            corners = np.tile(corner, (4, 1))
            corners[[1, 2], u] += 1
            corners[[2, 3], v] += 1
            inside = corner.copy()
            inside[axis] = np.floor(level + 1e-6 * np.sign(forward[axis]))
            yield tuple(int(i) for i in inside), corners


def _around_centre(points):
    """Order of the points by angle around their middle."""
    x, y = (points - points.mean(axis=0)).T
    return np.argsort(np.arctan2(y, x))


def calibrate_from_outline(camera, pixels, frame_height=1080):
    """Best fit for each possible FOV, best first, and why the first is doubtful.

    `pixels` are the four corners of the outlined face, in any order. The block
    need not be known: the crosshair is on it, which leaves few choices.
    """
    pixels = np.asarray(pixels, dtype=float)
    if pixels.shape != (4, 2):
        raise ValueError("need the four corners of the outlined face")
    pixels = pixels[_around_centre(pixels)]

    fits = []
    for block, corners in _faces_under_crosshair(camera):
        directions = camera.directions(corners)
        if np.isnan(directions).any():
            continue
        corners = corners[_around_centre(directions)]
        for shift in range(4):
            turned = np.roll(corners, shift, axis=0)
            try:
                focal, rms = calibrate_focal(camera, turned, pixels)
            except ValueError:  # this order puts the corners on the wrong side
                continue
            fov = focal_to_fov(focal, frame_height)
            if FOV_LIMITS[0] <= fov <= FOV_LIMITS[1]:
                fits.append(Calibration(fov, focal, rms, block, turned))
    fits.sort(key=lambda fit: fit.rms)
    return fits, _doubts(fits, MAX_RMS * frame_height / 1080)


def _doubts(fits, limit):
    if not fits:
        return ["no block under the crosshair fits these corners"]
    best = fits[0]
    doubts = []
    if best.rms > limit:
        doubts.append(f"the best fit is {best.rms:.1f} px off, limit {limit:.1f}")
    rival = next((f for f in fits if abs(f.fov - best.fov) > SAME_FOV), None)
    if rival and rival.rms < max(MIN_GAP * best.rms, limit):
        doubts.append(
            f"FOV {rival.fov:.0f} fits almost as well: "
            f"{rival.rms:.1f} px against {best.rms:.1f} px"
        )
    return doubts
