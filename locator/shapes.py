"""Rough block shapes, and the faces of a placed structure as seen in a screenshot."""

import numpy as np

# Never part of the finished structure.
HIDDEN = {"air", "cave_air", "structure_void", "structure_block"}

FULL = ((0, 0, 0), (1, 1, 1))
_POST = ((0.35, 0, 0.35), (0.65, 1, 0.65))
_POST_ENDINGS = ("_fence", "_wall", "iron_bars", "chain", "torch", "_tulip", "_sapling")
_PLANTS = ("dandelion", "short_grass", "tall_grass", "potted_cactus", "potted_dead_bush",
           "potted_red_mushroom", "fern", "large_fern", "bush", "short_dry_grass", "tall_dry_grass",
           "sweet_berry_bush", "firefly_bush", "rose_bush", "dead_bush", "peony", "lilac", "poppy",
           "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "cornflower", "lily_of_the_valley",
           "closed_eyeblossom", "brown_mushroom", "red_mushroom", "seagrass", "sugar_cane",
           "cactus_flower", "nether_wart")  # fmt: skip
_THIN = 0.19
# The box of these is only roughly their shape, so its corners are not on the block.
_ROUGH = {"bell", "cauldron", "chest", "dirt_path", "jigsaw", "lava", "vine", "water",
          "cobweb", "cocoa", "oxidized_copper_golem_statue", "water_cauldron",
          "candle", "lectern", "piston_head", "sculk_sensor", "soul_fire"}  # fmt: skip
_ROUGH_ENDINGS = ("_door", "_wall_banner", "_bed", "lantern")
MIDDLE = (0.5, 0.5, 0.5)
# A door or open trapdoor sits on the side opposite to where it faces.
_PANELS = {
    "north": ((0, 0, 1 - _THIN), (1, 1, 1)),
    "south": ((0, 0, 0), (1, 1, _THIN)),
    "west": ((1 - _THIN, 0, 0), (1, 1, 1)),
    "east": ((0, 0, 0), (_THIN, 1, 1)),
}

# Corners of each cube face, in order around it: 0 is the low side, 1 the high side.
_FACES = [
    ((-1, 0, 0), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1))),
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 1, 0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
]


def visible_blocks(template):
    return [block for block in template.blocks.values() if block.name not in HIDDEN]


def block_box(block):
    """Low and high corner of the block inside its cell. Stairs count as full."""
    name, properties = block.name, block.properties
    if name.endswith("_slab"):
        return {
            "bottom": ((0, 0, 0), (1, 0.5, 1)),
            "top": ((0, 0.5, 0), (1, 1, 1)),
        }.get(properties.get("type"), FULL)
    if name.endswith("_trapdoor") and properties.get("open") != "true":
        low = 1 - _THIN if properties.get("half") == "top" else 0
        return (0, low, 0), (1, low + _THIN, 1)
    if name.endswith(("_door", "_trapdoor", "_wall_banner")):
        return _PANELS.get(properties.get("facing"), FULL)
    if name in ("pink_petals", "wildflowers", "lily_pad"):
        return (0, 0, 0), (1, 1 / 16, 1)
    if name.endswith("_carpet") or name == "redstone_wire":
        return (0, 0, 0), (1, 1 / 16, 1)
    if name in ("repeater", "comparator"):
        return (0, 0, 0), (1, 2 / 16, 1)
    if name == "candle":
        return (5 / 16, 0, 5 / 16), (11 / 16, 6 / 16, 11 / 16)
    if name == "straw_bed":
        return (0, 0, 0), (1, 4 / 16, 1)
    if name.endswith("_bed"):
        return (0, 0, 0), (1, 9 / 16, 1)
    if name == "snow":
        return (0, 0, 0), (1, int(properties.get("layers", 1)) / 8, 1)
    if name.endswith("lantern"):  # without the handle or chain above it
        low = 1 / 16 if properties.get("hanging") == "true" else 0
        return (5 / 16, low, 5 / 16), (11 / 16, low + 9 / 16, 11 / 16)
    if name.endswith(_POST_ENDINGS) or name in _PLANTS:
        return _POST
    return FULL


def block_middle(block):
    """Middle of the block's shape inside its cell, which is what a user clicks.

    A trapdoor or a slab is not in the middle of its cell.
    """
    return np.mean(block_box(block), axis=0)


def click_spots(block):
    """Where a click on the block can be: its middle, a face's middle or a corner.

    Each is a position in the block's box, from 0 at the low side to 1 at the high
    side. Blocks that don't fill their box have only the middle.
    """
    name = block.name
    if name in _ROUGH or name.endswith(_ROUGH_ENDINGS) or block_box(block) == _POST:
        return [MIDDLE]
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    if name.endswith("_stairs"):  # only the flat side has all of its corners
        flat = 1 if block.properties.get("half") == "top" else 0
        return [MIDDLE, *(corner for corner in corners if corner[1] == flat)]
    faces = [
        tuple(side if i == axis else 0.5 for i in range(3))
        for axis in range(3)
        for side in (0, 1)
    ]
    return [MIDDLE, *faces, *corners]


def spot_position(block, spot):
    """Where in its cell a spot from `click_spots` is."""
    low, high = np.array(block_box(block), dtype=float)
    return low + np.array(spot) * (high - low)


def projected_faces(camera, candidate, template):
    """Outlines of the faces that point at the camera, far to near, shape (n, 4, 2).

    Faces between two full blocks and faces partly behind the camera are left out.
    """
    blocks = visible_blocks(template)
    boxes = [block_box(block) for block in blocks]
    solid = {block.pos for block, box in zip(blocks, boxes) if box == FULL}

    corners, middles = [], []
    for block, box in zip(blocks, boxes):
        pos, box = np.array(block.pos), np.array(box, dtype=float)
        for normal, face in _FACES:
            points = np.array([[box[c[i], i] for i in range(3)] for c in face])
            axis = np.flatnonzero(normal)[0]
            on_cell_edge = points[0, axis] in (0, 1)
            if on_cell_edge and tuple(int(p) for p in pos + normal) in solid:
                continue
            corners.append(pos + points)
            middles.append(pos + box.mean(axis=0))
    if not corners:
        return np.empty((0, 4, 2))

    camera = candidate.camera(camera)
    eye = np.asarray(camera.eye)
    corners = candidate.world_points(corners)
    centres = corners.mean(axis=1)
    outward = centres - candidate.world_points(middles)
    faces_camera = np.sum((eye - centres) * outward, axis=1) > 0
    pixels = camera.project(corners, candidate.focal)
    keep = faces_camera & np.isfinite(pixels).all(axis=(1, 2))
    far_to_near = np.argsort(-np.linalg.norm(centres - eye, axis=1)[keep])
    return pixels[keep][far_to_near]
