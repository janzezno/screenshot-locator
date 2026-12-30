import numpy as np
import pytest

from locator.camera import Camera
from locator.nbt import Block, Template
from locator.placement import Orientation
from locator.shapes import FULL, block_box, projected_faces
from locator.solver import Candidate

CAMERA = Camera((0.5, 0.5, -5.0), 0, 0)  # looks along +Z


def candidate(rotation=0, mirror=False):
    return Candidate((0, 0), 0, Orientation(rotation, mirror, (0, 0), (0, 0, 0)), 540, 0, 0)


def template(*blocks):
    return Template((9, 9, 9), {b.pos: b for b in blocks})


@pytest.mark.parametrize("rotation", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_world_points_agree_with_world_blocks(rotation, mirror):
    placed = candidate(rotation, mirror)
    block = np.array([3, 1, 2])
    corners = placed.world_points([block, block + 1])
    assert corners.min(axis=0).tolist() == placed.world_blocks(block).tolist()
    assert np.ptp(corners, axis=0).tolist() == [1, 1, 1]


def test_block_straight_ahead_shows_one_face():
    faces = projected_faces(CAMERA, candidate(), template(Block((0, 0, 0), "stone")))
    assert faces.shape == (1, 4, 2)
    # Half a block at distance 5 and focal length 540 is 54 px.
    assert faces[0].min(axis=0) == pytest.approx([906, 486])
    assert faces[0].max(axis=0) == pytest.approx([1014, 594])


def test_faces_between_solid_blocks_are_left_out():
    row = template(Block((0, 0, 0), "stone"), Block((0, 0, 1), "stone"))
    assert len(projected_faces(CAMERA, candidate(), row)) == 1


def test_solid_block_behind_a_post_stays_visible():
    row = template(Block((0, 0, 0), "oak_fence"), Block((0, 0, 1), "stone"))
    assert len(projected_faces(CAMERA, candidate(), row)) == 2


def test_air_and_blocks_behind_the_camera_are_left_out():
    for block in (Block((0, 0, 0), "air"), Block((0, 0, -8), "stone")):
        assert projected_faces(CAMERA, candidate(), template(block)).shape == (0, 4, 2)


def test_flat_blocks():
    assert block_box(Block((0, 0, 0), "white_carpet"))[1] == (1, 1 / 16, 1)
    assert block_box(Block((0, 0, 0), "red_bed"))[1] == (1, 9 / 16, 1)


def test_slab_boxes():
    assert block_box(Block((0, 0, 0), "oak_slab", {"type": "top"}))[0] == (0, 0.5, 0)
    assert block_box(Block((0, 0, 0), "oak_slab", {"type": "double"})) == FULL
    assert block_box(Block((0, 0, 0), "oak_planks")) == FULL
