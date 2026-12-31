import numpy as np
import pytest

from locator.camera import Camera
from locator.nbt import Block, Template
from locator.placement import Orientation
from locator.shapes import (
    FULL,
    MIDDLE,
    block_box,
    block_middle,
    click_spots,
    projected_faces,
    spot_position,
)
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
    assert block_box(Block((0, 0, 0), "straw_bed"))[1] == (1, 4 / 16, 1)
    assert block_box(Block((0, 0, 0), "redstone_wire"))[1] == (1, 1 / 16, 1)
    assert block_box(Block((0, 0, 0), "repeater"))[1] == (1, 2 / 16, 1)


def test_a_lantern_is_low_in_its_cell():
    standing = Block((0, 0, 0), "oxidized_copper_lantern", {"hanging": "false"})
    hanging = Block((0, 0, 0), "soul_lantern", {"hanging": "true"})
    assert block_middle(standing).tolist() == [0.5, 4.5 / 16, 0.5]
    assert block_middle(hanging).tolist() == [0.5, 5.5 / 16, 0.5]


def test_slab_boxes():
    assert block_box(Block((0, 0, 0), "oak_slab", {"type": "top"}))[0] == (0, 0.5, 0)
    assert block_box(Block((0, 0, 0), "oak_slab", {"type": "double"})) == FULL
    assert block_box(Block((0, 0, 0), "oak_planks")) == FULL


def test_spots_of_a_slab():
    slab = Block((0, 0, 0), "oak_slab", {"type": "top"})
    spots = click_spots(slab)
    assert len(spots) == 1 + 6 + 8
    assert spot_position(slab, (0, 0, 1)).tolist() == [0, 0.5, 1]
    assert spot_position(slab, (0.5, 1, 0.5)).tolist() == [0.5, 1, 0.5]
    assert (spot_position(slab, MIDDLE) == block_middle(slab)).all()


@pytest.mark.parametrize("half, flat", [("bottom", 0), ("top", 1)])
def test_stairs_have_corners_only_on_their_flat_side(half, flat):
    corners = click_spots(Block((0, 0, 0), "oak_stairs", {"half": half}))[1:]
    assert len(corners) == 4 and {y for _, y, _ in corners} == {flat}


@pytest.mark.parametrize("name", ["chest", "oak_fence", "torch", "lantern", "oak_door", "red_bed", "candle"])
def test_rough_shapes_have_only_a_middle(name):
    assert click_spots(Block((0, 0, 0), name)) == [MIDDLE]
