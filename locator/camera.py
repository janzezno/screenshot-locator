"""Minecraft camera: world position to screenshot pixel, and FOV calibration."""

from dataclasses import dataclass

import numpy as np

EYE_HEIGHT = 1.62  # above the F3 Y value, standing or in a boat
# What the game multiplies the FOV setting by, with "FOV effects" at 100%.
FOV_EFFECTS = {"underwater": 60 / 70, "flying": 1.1, "sprinting": 1.15}
# Since 26.4 flying and sprinting can't raise the FOV above this. Water still lowers it afterwards.
MAX_FAST_FOV = 135
NEAR = 0.05  # points closer than this along the view axis count as behind


def fov_to_focal(fov_deg, frame_height):
    return frame_height / 2 / np.tan(np.radians(fov_deg) / 2)


def focal_to_fov(focal, frame_height):
    return float(np.degrees(2 * np.arctan(frame_height / 2 / focal)))


@dataclass(frozen=True)
class Camera:
    """Where the player looks from, and where the crosshair is in the image.

    `centre` is the crosshair pixel. In a cropped screenshot it is not half the
    image size.
    """

    eye: tuple[float, float, float]
    yaw: float
    pitch: float
    centre: tuple[float, float] = (960, 540)

    @classmethod
    def from_f3(cls, x, y, z, yaw, pitch, centre=(960, 540)):
        return cls((x, y + EYE_HEIGHT, z), yaw, pitch, centre)

    def axes(self):
        """Unit vectors (right, up, forward) as the rows of a 3x3 array."""
        yaw, pitch = np.radians([self.yaw, self.pitch])
        forward = np.array(
            [-np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)]
        )
        right = np.array([-np.cos(yaw), 0.0, -np.sin(yaw)])
        return np.array([right, np.cross(right, forward), forward])

    def directions(self, points):
        """Pixel offsets from the centre at focal length 1, shape (..., 2).

        Points behind the camera become NaN. y grows downwards, as in images.
        """
        offsets = np.asarray(points, dtype=float) - np.asarray(self.eye, dtype=float)
        right, up, depth = np.moveaxis(offsets @ self.axes().T, -1, 0)
        depth = np.where(depth > NEAR, depth, np.nan)
        return np.stack([right / depth, -up / depth], axis=-1)

    def project(self, points, focal):
        """Pixels of world points, shape (..., 2). NaN if behind the camera."""
        return np.asarray(self.centre) + focal * self.directions(points)


def rms_error(projected, pixels):
    """Root mean square distance in pixels between two sets of points."""
    distance_squared = np.sum((np.asarray(projected) - np.asarray(pixels)) ** 2, axis=-1)
    return float(np.sqrt(np.mean(distance_squared)))


def calibrate_focal(camera, points, pixels):
    """Best focal length for known world points, and its RMS error in pixels.

    Pixel offsets scale linearly with focal length, so least squares has an exact
    answer and no search is needed.
    """
    directions = camera.directions(points)
    if np.isnan(directions).any():
        raise ValueError("a calibration point is behind the camera")
    offsets = np.asarray(pixels, dtype=float) - np.asarray(camera.centre)
    spread = np.sum(directions**2)
    if spread < 1e-12:
        raise ValueError("calibration points must not all be at the crosshair")
    focal = float(np.sum(directions * offsets) / spread)
    if focal <= 0:
        raise ValueError("points do not match the camera direction")
    return focal, rms_error(camera.project(points, focal), pixels)
