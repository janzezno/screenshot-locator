"""Rough block shapes, and the faces of a placed structure as seen in a screenshot."""

import numpy as np

# Never part of the finished structure.
HIDDEN = {"air", "cave_air", "structure_void", "structure_block"}

FULL = ((0, 0, 0), (1, 1, 1))
_POST = ((0.35, 0, 0.35), (0.65, 1, 0.65))
_POST_ENDINGS = ("_fence", "_wall", "iron_bars", "lantern", "torch")
_PLANTS = ("dandelion", "short_grass", "tall_grass", "potted_cactus", "potted_dead_bush",
           "potted_red_mushroom")  # fmt: skip
_THIN = 0.19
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
    if name.endswith("_carpet"):
        return (0, 0, 0), (1, 1 / 16, 1)
    if name.endswith("_bed"):
        return (0, 0, 0), (1, 9 / 16, 1)
    if name == "snow":
        return (0, 0, 0), (1, int(properties.get("layers", 1)) / 8, 1)
    if name.endswith(_POST_ENDINGS) or name in _PLANTS:
        return _POST
    return FULL


def block_middle(block):
    """Middle of the block's shape inside its cell, which is what a user clicks.

    A trapdoor or a slab is not in the middle of its cell.
    """
    return np.mean(block_box(block), axis=0)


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
