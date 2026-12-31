"""Find the template as well as the chunk, from clicks labelled only by block type.

The labelled solver knows which template block each click is. Here a click is only
"gold" or "chest", so the search also decides which block it was:

1. Anchor: take the click whose type is rarest and put each block of that type on its
   line of sight. For a given chunk and FOV this fixes the yaw and nearly the height.
2. Prune: the other clicks must each have a block of their type close by.
3. Refine: give every click a block of its own and fit yaw and FOV exactly.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from .camera import NEAR, fov_to_focal
from .placement import orientations
from .shapes import FULL, block_box, block_middle, visible_blocks
from .solver import Candidate, _chunks_in_range, _doubts, _fit

MIN_CLICKS = 6  # one more unknown per click than in the labelled solver
COARSE_LIMIT = 40.0  # pixels in a 1080 high frame; the rough grid must not lose the runner-up either
HEIGHT_LIMIT = 25.0  # how far off the anchor may be vertically
YAW_SLACK = 15.0  # and horizontally, past the largest yaw error
CLICK_LIMIT = 60.0  # how far off any single click may be in the rough search
FINE_YAW_STEP = 0.2
FOCAL_STEP = 1.05  # ratio between neighbouring focal lengths
KEPT_PER_CHUNK = 2  # rough placements refined per template and chunk
REFINED = 300  # rough placements refined in total
BATCH = 2_000  # placements checked at once; small, to fit the CPU cache

MAX_PLACEMENTS = 5_000_000  # a few seconds of work

_WOODS = re.compile(r"^(stripped_)?(dark_oak|pale_oak|oak|spruce|birch|jungle|acacia)_")

_GROUND_COVER = {
    "dirt", "grass_block", "podzol", "short_grass", "tall_grass", "short_dry_grass",
    "tall_dry_grass", "fern", "large_fern", "bush",
}  # fmt: skip


class TooVague(ValueError):
    """The clicks allow too many placements to check them all."""

    def __init__(self):
        super().__init__(
            "these blocks are too common to search for. Add a rarer block, such as a "
            "chest, or one further from the others, or measure the FOV"
        )


def block_type(structure, name):
    """The type a user picks for a block, or None if it can't be picked.

    Blocks that the game swaps for each other when it builds the structure share a
    type. So do those that are hard to tell apart in a screenshot.
    """
    if name == "jigsaw":  # replaced by another block in the finished structure
        return None
    if structure == "ruined_portal":
        if name.endswith("obsidian"):
            return "obsidian"
        if "stone" in name:  # ages into cracked or mossy bricks, stairs and slabs
            return "stone"
        if name in ("netherrack", "magma_block", "lava"):
            return "netherrack, magma or lava"
    if structure == "igloo" and name.endswith("_trapdoor"):
        return None  # under the carpet, and only there if the igloo has a basement
    if structure == "desert_pyramid" and name == "sand":
        return None  # in the floor inside, and too easy to mix up with the desert
    if structure == "abandoned_camp" and name in _GROUND_COVER:
        return None  # looks like the ground around the camp, and can change with time
    if structure == "ancient_city":
        if name == "deepslate":
            return None  # looks like the natural stone around the city
        return name.removeprefix("cracked_")  # the game cracks some of the bricks and tiles
    if structure == "bastion":
        if name in ("lava", "netherrack"):
            return None  # looks like the Nether around the bastion
        # The game cracks some of the bricks, and swaps plain and gilded blackstone.
        return name.removeprefix("cracked_").removeprefix("gilded_")
    if structure == "shipwreck":  # each ship picks its own woods
        return _WOODS.sub("", name)
    return name.removeprefix("mossy_")


def blocks_by_type(structure, template):
    """Type to array of block positions. Blocks buried on all sides are left out.

    A position is moved by how far the middle of the block's shape is from the middle
    of its cell. That is under half a block, so rounding gives the cell.
    """
    blocks = visible_blocks(template)
    solid = {b.pos for b in blocks if block_box(b) == FULL}
    found = {}
    for block in blocks:
        x, y, z = block.pos
        around = [
            (x - 1, y, z), (x + 1, y, z), (x, y - 1, z),
            (x, y + 1, z), (x, y, z - 1), (x, y, z + 1),
        ]  # fmt: skip
        kind = block_type(structure, block.name)
        if kind is not None and not all(pos in solid for pos in around):
            found.setdefault(kind, []).append(block.pos + block_middle(block) - 0.5)
    return {kind: np.array(positions) for kind, positions in found.items()}


@dataclass(frozen=True)
class Match:
    template: str
    blocks: list[tuple[int, int, int]]  # the template block of each click
    candidate: Candidate


@dataclass(frozen=True)
class Matching:
    matches: list[Match]  # best match of each chunk, best chunk first
    doubts: list[str]  # why the best chunk is not certain
    templates: list[str]  # templates that fit in the best chunk, best first


def _groups(types):
    """Type to the indices of the clicks that have it."""
    return {kind: [i for i, t in enumerate(types) if t == kind] for kind in types}


def _nearest(origins, axes, focal, blocks, pixel):
    """Squared pixel distance from a click to the closest block, per placement.

    `origins` are relative to the eye and `axes` are the camera axes, one of each per
    placement. `blocks` are the block centres relative to the origin.
    """
    blocks = blocks.T.astype(np.float32)
    right, up, depth = (
        np.sum(origins * axis, axis=1, keepdims=True) + axis @ blocks for axis in axes
    )
    behind = depth <= NEAR
    depth[behind] = 1
    scale = focal[:, None] / depth
    right *= scale
    right -= np.float32(pixel[0])
    up *= scale
    up += np.float32(pixel[1])
    squared = right * right + up * up
    squared[behind] = np.inf
    return squared.min(axis=1)


def _camera_axes(yaw, pitch):
    """Right, up and forward of many cameras, each of shape (n, 3). In radians."""
    sin, cos, zero = np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)
    tilt, level = np.sin(pitch), np.cos(pitch)
    right = np.stack([-cos, zero, -sin], axis=-1)
    up = np.stack([-sin * tilt, zero + level, cos * tilt], axis=-1)
    forward = np.stack([-sin * level, zero - tilt, cos * level], axis=-1)
    return tuple(axis.astype(np.float32) for axis in (right, up, forward))


def _rough(
    camera, types, offsets, kinds, anchor, rules, chunks, focals,
    max_yaw, y_range, size, count,
):  # fmt: skip
    """Rough placements of one template: (rms, chunk, y, orientation, focal, yaw).

    `size` is the frame height relative to 1080, which the pixel limits scale with.
    `count` is called with each number of placements before they are checked.
    """
    # Direction of the anchor click for each focal length. The yaw error only turns it.
    ax, ay = offsets[anchor]
    ray = np.stack([ax / focals, -ay / focals, np.ones(len(focals))], axis=-1)
    ray = ray @ camera.axes()
    slope = ray[:, 1] / np.hypot(ray[:, 0], ray[:, 2])
    bearing = np.arctan2(ray[:, 2], ray[:, 0])
    window = np.radians(max_yaw) + YAW_SLACK * size / focals * np.sqrt(1 + slope**2)
    window = np.minimum(window, np.pi / 2)
    angle = HEIGHT_LIMIT * size / focals

    # The structure is at most `across` wide, so clicks this far apart in angle limit
    # how far away it can be. Click errors may add to the angle.
    rays = np.stack(
        np.broadcast_arrays(offsets[:, None, 0] / focals, offsets[:, None, 1] / focals, 1.0),
        axis=-1,
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    apart = np.arccos(np.clip(np.sum(rays * rays[anchor], axis=-1), -1, 1)).max(axis=0)
    apart = np.clip(apart - 1.5 * CLICK_LIMIT * size / focals, 1e-6, np.pi / 2)
    corners = np.concatenate([[p.min(axis=0), p.max(axis=0)] for p in kinds.values()])
    across = np.linalg.norm(np.ptp(corners, axis=0))
    furthest = across / np.sin(apart)

    eye = np.asarray(camera.eye)
    pitch = np.radians(camera.pitch)
    others = [i for i in range(len(types)) if i != anchor]
    others.sort(key=lambda i: len(kinds[types[i]]))  # rare types prune the most
    limit = (COARSE_LIMIT * size) ** 2 * len(types)
    results = []

    for orientation in orientations(rules):
        placed = {kind: orientation.apply(pos) + 0.5 for kind, pos in kinds.items()}
        columns = placed[types[anchor]]
        x = (chunks[:, None, 0] * 16 + columns[None, :, 0] - eye[0]).ravel()
        z = (chunks[:, None, 1] * 16 + columns[None, :, 2] - eye[2]).ravel()
        chunk_of = np.repeat(np.arange(len(chunks)), len(columns))
        height_of = np.tile(columns[:, 1], len(chunks))
        distance = np.hypot(x, z)
        angles = np.arctan2(z, x)
        order = np.argsort(angles)
        # Three turns, so that a window may cross the +-180 degree seam.
        turns = np.concatenate([angles[order] + t for t in (-2 * np.pi, 0, 2 * np.pi)])
        low = np.searchsorted(turns, bearing - window)
        counts = np.searchsorted(turns, bearing + window) - low
        zoom = np.repeat(np.arange(len(focals)), counts)
        within = np.arange(len(zoom)) - np.repeat(np.cumsum(counts) - counts, counts)
        place = low[zoom] + within
        yaw = turns[place] - bearing[zoom]  # turns the click onto the anchor block
        spot = order[place % len(order)]
        near = distance[spot] <= furthest[zoom]
        zoom, spot, yaw = zoom[near], spot[near], yaw[near]

        # The line of sight fixes the height, up to the pixel limit.
        middle = eye[1] + slope[zoom] * distance[spot] - height_of[spot]
        reach = angle[zoom] * distance[spot] * (1 + slope[zoom] ** 2) + 0.5
        first = np.maximum(np.ceil(middle - reach), y_range[0]).astype(int)
        last = np.minimum(np.floor(middle + reach), y_range[1] - 1).astype(int)
        heights = np.maximum(last - first + 1, 0)
        count(int(heights.sum()))
        repeat = np.repeat(np.arange(len(zoom)), heights)
        y = first[repeat] + (
            np.arange(len(repeat)) - np.repeat(np.cumsum(heights) - heights, heights)
        )
        zoom, chunk, yaw = zoom[repeat], chunk_of[spot[repeat]], yaw[repeat]

        zooms = focals[zoom].astype(np.float32)
        survivors = []
        for start in range(0, len(y), BATCH):
            part = np.arange(start, min(start + BATCH, len(y)))
            error = np.zeros(len(part))
            corner = chunks[chunk[part]] * 16
            origins = np.stack([corner[:, 0], y[part], corner[:, 1]], axis=-1)
            origins = (origins - eye).astype(np.float32)
            axes = _camera_axes(np.radians(camera.yaw) + yaw[part], pitch)
            for i in [anchor, *others]:
                nearest = _nearest(
                    origins, axes, zooms[part], placed[types[i]], offsets[i]
                )
                error += nearest
                keep = (error <= limit) & (nearest <= (CLICK_LIMIT * size) ** 2)
                part, error, origins = part[keep], error[keep], origins[keep]
                axes = tuple(axis[keep] for axis in axes)
            survivors.append((part, error))
        if not survivors:
            continue
        part, error = (np.concatenate(s) for s in zip(*survivors))
        best = {}
        for n in np.argsort(error):
            k = part[n]
            best.setdefault((int(chunk[k]), int(y[k])), (k, error[n]))
        for (c, height), (k, squared) in best.items():
            results.append(
                (
                    float(np.sqrt(squared / len(types))),
                    (int(chunks[c, 0]), int(chunks[c, 1])),
                    height,
                    orientation,
                    float(focals[zoom[k]]),
                    float(np.clip(np.degrees(yaw[k]), -max_yaw, max_yaw)),
                )
            )

    results.sort(key=lambda r: r[0])
    kept, per_chunk = [], {}
    for result in results:
        per_chunk[result[1]] = per_chunk.get(result[1], 0) + 1
        if per_chunk[result[1]] <= KEPT_PER_CHUNK:
            kept.append(result)
    return kept


def _assign(costs):
    """Cheapest way to give every row a column of its own (Hungarian method)."""
    rows, columns = costs.shape
    row_price, column_price = np.zeros(rows + 1), np.zeros(columns + 1)
    owner = np.zeros(columns + 1, dtype=int)  # row using each column, 0 = free
    for row in range(1, rows + 1):
        owner[0], column = row, 0
        lowest = np.full(columns + 1, np.inf)
        came_from = np.zeros(columns + 1, dtype=int)
        used = np.zeros(columns + 1, dtype=bool)
        while owner[column]:
            used[column] = True
            current = owner[column]
            price = costs[current - 1] - row_price[current] - column_price[1:]
            better = ~used[1:] & (price < lowest[1:])
            lowest[1:][better] = price[better]
            came_from[1:][better] = column
            following = int(np.argmin(np.where(used, np.inf, lowest)))
            step = lowest[following]
            row_price[owner[used]] += step
            column_price[used] -= step
            lowest[~used] -= step
            column = following
        while column:
            owner[column] = owner[came_from[column]]
            column = came_from[column]
    result = np.empty(rows, dtype=int)
    for column in range(1, columns + 1):
        if owner[column]:
            result[owner[column] - 1] = column - 1
    return result


def _refine(camera, groups, offsets, kinds, rough, focal_range, yaws):
    """Alternate between choosing blocks and fitting the view until both settle."""
    _, chunk, y, orientation, focal, yaw = rough
    origin = np.array([chunk[0] * 16, y, chunk[1] * 16])
    turned = [replace(camera, yaw=camera.yaw + error) for error in yaws]
    best, seen = None, set()
    for _ in range(8):
        view = replace(camera, yaw=camera.yaw + yaw)
        blocks = np.empty((len(offsets), 3))
        for kind, clicks in groups.items():
            centres = orientation.apply(kinds[kind]) + origin + 0.5
            gaps = focal * view.directions(centres)[None] - offsets[clicks][:, None]
            costs = np.nan_to_num(np.sum(gaps**2, axis=-1), nan=1e9)
            blocks[clicks] = kinds[kind][_assign(np.minimum(costs, 1e9))]
        key = blocks.tobytes()
        if key in seen:
            break
        seen.add(key)
        centres = orientation.apply(blocks) + origin + 0.5
        fits = [_fit(t, centres, offsets, focal_range) for t in turned]
        i = int(np.argmin([rms for _, rms in fits]))
        focal, rms = float(fits[i][0]), float(fits[i][1])
        yaw = float(yaws[i])
        if best is None or rms < best[1].rms:
            best = (
                [tuple(int(v) for v in b) for b in np.rint(blocks)],
                Candidate(chunk, y, orientation, focal, yaw, rms),
            )
    return best


def match(
    camera,
    types,
    pixels,
    templates,
    spread,
    *,
    frame_height=1080,
    fov_range=(60, 110),
    max_yaw_error=4.0,
    y_range=(-64, 320),
    radius=16,
):
    """Rank start chunks over several templates.

    `types` and `pixels` describe the clicks. `templates` maps a template name to
    its placement rules and its blocks from `blocks_by_type`.
    """
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if len(types) != len(pixels) or not len(types):
        raise ValueError("need the same number of types and pixels, at least one")
    groups = _groups(types)
    possible = {
        name: (rules, kinds)
        for name, (rules, kinds) in templates.items()
        if all(len(kinds.get(kind, ())) >= len(clicks) for kind, clicks in groups.items())
    }
    if not possible:
        return Matching([], ["no template has all of these blocks"], [])
    chunks = _chunks_in_range(camera.eye, radius, spread)
    if not len(chunks):
        return Matching([], ["no possible chunk is in range"], [])

    offsets = pixels - np.asarray(camera.centre)
    shortest, longest = sorted(fov_to_focal(fov, frame_height) for fov in fov_range)
    steps = int(np.ceil(np.log(longest / shortest) / np.log(FOCAL_STEP))) + 1
    focals = np.geomspace(shortest, longest, max(steps, 2))

    def yaw_errors(step):
        count = int(max_yaw_error / step + 1e-9)
        return np.arange(-count, count + 1) * step

    total = {
        kind: sum(len(kinds[kind]) for _, kinds in possible.values()) for kind in groups
    }
    anchor = min(range(len(types)), key=lambda i: total[types[i]])

    placed, lock = 0, Lock()

    def count(more):
        nonlocal placed
        with lock:
            placed += more
            if placed > MAX_PLACEMENTS:
                raise TooVague()

    def rough(name):
        rules, kinds = possible[name]
        kinds = {kind: kinds[kind] for kind in groups}
        found = _rough(
            camera, types, offsets, kinds, anchor, rules, chunks, focals,
            max_yaw_error, rules.heights(y_range), frame_height / 1080, count,
        )  # fmt: skip
        return [(result, name) for result in found]

    # numpy releases the interpreter lock in its loops, so threads do help.
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        placements = [r for results in pool.map(rough, possible) for r in results]
    placements.sort(key=lambda p: p[0][0])

    matches = []
    for result, name in placements[:REFINED]:
        blocks, candidate = _refine(
            camera, groups, offsets, possible[name][1], result,
            (shortest, longest), yaw_errors(FINE_YAW_STEP),
        )  # fmt: skip
        if np.isfinite(candidate.rms):
            matches.append(Match(name, blocks, candidate))
    matches.sort(key=lambda m: m.candidate.rms)

    best = {}
    for m in matches:
        best.setdefault(m.candidate.chunk, m)
    ranked = list(best.values())
    click_count = len(np.unique(pixels, axis=0))
    return Matching(ranked, *_judge(ranked, matches, click_count, chunks, frame_height))


def _judge(ranked, matches, click_count, chunks, frame_height):
    """Doubts about the best chunk, and the templates that fit there."""
    doubts = _doubts([m.candidate for m in ranked], click_count, frame_height, MIN_CLICKS)
    if not ranked:
        return doubts, []
    if len(ranked) == 1 and len(chunks) > 1:
        # The others were searched and are all worse than the rough limit.
        doubts = [d for d in doubts if "no second chunk" not in d]
    best = ranked[0].candidate
    close = best.rms * 1.5 + 2 * frame_height / 1080
    fitting = [
        m.template
        for m in matches
        if m.candidate.chunk == best.chunk and m.candidate.rms < close
    ]
    return doubts, list(dict.fromkeys(fitting))
