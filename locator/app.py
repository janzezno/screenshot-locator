"""Local web page: click blocks in a screenshot and get the structure's chunk.

Run with `python3 -m locator.app`. A screenshot is sent here only to read its F3
text, and is not stored.
"""

import argparse
import math
from functools import cache
from pathlib import Path
from threading import Lock

import numpy as np
from flask import Flask, abort, jsonify, request
from PIL import Image

from .calibration import FOV_LIMITS, calibrate_from_outline
from .camera import FOV_EFFECTS, MAX_FAST_FOV, Camera, focal_to_fov
from .crosshair import find_frame
from .f3 import read_f3
from .matching import MIN_CLICKS, TooVague, block_type, blocks_by_type, match
from .nbt import load_template
from .placement import BASTION_PIECES, load_spread, rules_for
from .seed import (
    MAX_STRUCTURES,
    STARTS_FROM_POOL,
    Cancelled,
    Job,
    Sighting,
    find_seed,
    load_bastion_kinds,
    load_grid,
    load_start_pool,
    suspect_structure,
    typed_seed,
    world_seeds,
)
from .shapes import (
    MIDDLE,
    block_box,
    click_spots,
    projected_faces,
    spot_position,
    visible_blocks,
)
from .solver import MIN_POINTS, solve
from .suspect import suspect_click

DATA = Path(__file__).resolve().parent.parent / "data"

# Structure name: its structure set, and the templates that can be fitted directly.
STRUCTURES = {
    "ruined_portal": ("ruined_portals", "*.nbt"),
    "shipwreck": ("shipwrecks", "*.nbt"),
    "pillager_outpost": ("pillager_outposts", "watchtower*.nbt"),
    "village": ("villages", "**/town_centers/*.nbt"),
    "igloo": ("igloos", "top.nbt"),  # the basement is out of sight
    "desert_pyramid": ("desert_pyramids", "*.nbt"),  # this and the next two: made by tools/get_data.py
    "jungle_temple": ("jungle_temples", "*.nbt"),
    "swamp_hut": ("swamp_huts", "*.nbt"),
    "abandoned_camp": ("abandoned_camp", "tent/*/*.nbt"),  # from 26.3 on; the tent comes first
    "ancient_city": ("ancient_cities", "city_center/*.nbt"),  # the other pieces join the centre
    "bastion": ("nether_complexes", "**/*.nbt"),  # only those in BASTION_PIECES
}
MAX_RADIUS = 32  # chunks; memory and time grow with the square of this
MAX_POINTS = 100
MAX_TYPED_POINTS = 30  # each one is compared with every block of its type
MAX_CHECKED_POINTS = 20  # the check for a bad click solves once per click
SHOWN_CANDIDATES = 5
UNKNOWN_FOV = (60, 110)  # settings searched when the FOV is not given
FOV_MARGIN = 2  # degrees around a given FOV
MAX_CHUNK = 1_875_000  # the world border
MAX_IMAGE_BYTES = 50_000_000


def list_templates(data):
    """Template id (path below data/structure, no suffix) to structure name."""
    root = data / "structure"
    names = {
        path.relative_to(root).with_suffix("").as_posix(): structure
        for structure, (_, pattern) in STRUCTURES.items()
        for path in sorted((root / structure).glob(pattern))
    }
    return {n: s for n, s in names.items() if s != "bastion" or n in BASTION_PIECES}


def group_of(name, structure):
    """The templates that "template unknown" compares with this one.

    There are 180 tents, but only ten per biome, and F3 shows the biome.
    """
    return f"{structure}/{name.split('/')[2]}" if structure == "abandoned_camp" else structure


def _numbers(data, key, count):
    values = data.get(key)
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values)
        or not all(math.isfinite(v) and abs(v) <= 1e8 for v in values)
    ):
        raise ValueError(f"{key} must be {count} number{'s' if count > 1 else ''}")
    return values


def _read_camera(body):
    """The camera, and the full height of the uncropped frame."""
    (frame_height,) = _numbers(body, "frame_height", 1)
    if frame_height <= 0:
        raise ValueError("frame height must be above 0")
    camera = Camera.from_f3(
        *_numbers(body, "xyz", 3),
        *_numbers(body, "facing", 2),
        centre=tuple(_numbers(body, "centre", 2)),
    )
    return camera, frame_height


def _read_fov_range(body):
    """FOVs to search: around the given FOV once the effects have changed it."""
    effects = body.get("fov_effects", [])
    if not isinstance(effects, list) or any(
        not isinstance(e, str) or e not in FOV_EFFECTS for e in effects
    ):
        raise ValueError(f"fov_effects must be a list of {', '.join(FOV_EFFECTS)}")
    factor = math.prod(FOV_EFFECTS[effect] for effect in set(effects))
    if body.get("fov") is None:
        return tuple(fov * factor for fov in UNKNOWN_FOV)
    (fov,) = _numbers(body, "fov", 1)
    if not FOV_LIMITS[0] <= fov <= FOV_LIMITS[1]:
        raise ValueError(f"FOV must be {FOV_LIMITS[0]} to {FOV_LIMITS[1]}")
    lowest = highest = fov * factor
    if "flying" in effects or "sprinting" in effects:
        # The version is unknown, so search from the capped FOV up to the one without a cap.
        water = FOV_EFFECTS["underwater"] if "underwater" in effects else 1
        lowest = min(highest, MAX_FAST_FOV * water)
    return lowest - FOV_MARGIN, highest + FOV_MARGIN


def _json_object():
    body = request.get_json()
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    return body


def _read_points(data, template):
    """Blocks, the spot clicked on each (see `click_spots`) and pixels."""
    points = data.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= MAX_POINTS:
        raise ValueError(f"points must be a list of 1 to {MAX_POINTS} items")
    if not all(isinstance(point, dict) for point in points):
        raise ValueError("each point must have a block and a pixel")
    blocks = [tuple(_numbers(point, "block", 3)) for point in points]
    for block in blocks:
        if block not in template.blocks:
            raise ValueError(f"block {block} is not in the template")
    spots = [tuple(_numbers({"spot": list(MIDDLE)} | point, "spot", 3)) for point in points]
    for block, spot in zip(blocks, spots):
        if spot not in click_spots(template.blocks[block]):
            raise ValueError(f"block {block} can't be clicked at spot {spot}")
    return blocks, spots, [_numbers(point, "pixel", 2) for point in points]


def _read_typed_points(data, known_types):
    points = data.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= MAX_TYPED_POINTS:
        raise ValueError(f"points must be a list of 1 to {MAX_TYPED_POINTS} items")
    if not all(isinstance(point, dict) for point in points):
        raise ValueError("each point must have a type and a pixel")
    types = [point.get("type") for point in points]
    for kind in types:
        if not isinstance(kind, str) or kind not in known_types:
            raise ValueError(f"unknown block type {kind!r}")
    return types, [_numbers(point, "pixel", 2) for point in points]


def _read_radius(body):
    (radius,) = _numbers(body, "radius", 1)
    if radius != int(radius) or not 1 <= radius <= MAX_RADIUS:
        raise ValueError(f"search distance must be 1 to {MAX_RADIUS} chunks")
    return int(radius)


def _read_sightings(body, templates, data):
    """The structures of a seed search, as the page saved them."""
    items = body.get("structures")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_STRUCTURES:
        raise ValueError(f"structures must be a list of 1 to {MAX_STRUCTURES} items")
    sightings = []
    for item in items:
        name = item.get("template") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in templates:
            raise ValueError("each structure needs a known template")
        chunk = _numbers(item, "chunk", 2)
        if any(c != int(c) or abs(c) > MAX_CHUNK for c in chunk):
            raise ValueError("chunk must be 2 whole numbers inside the world")
        if item.get("rotation") not in (0, 90, 180, 270):
            raise ValueError("rotation must be 0, 90, 180 or 270")
        if not isinstance(item.get("mirror"), bool):
            raise ValueError("mirror must be true or false")
        structure = templates[name]
        start, rotation = name.rsplit("/", 1)[-1], int(item["rotation"]) // 90
        start_pool = ()
        if structure == "bastion":
            start, _, turn = BASTION_PIECES[name]
            rotation = (rotation - turn) % 4
            start_pool = tuple(load_bastion_kinds(data / "template_pool/bastion/starts.json"))
        elif structure in STARTS_FROM_POOL:
            kind = name.split("/")
            path = {
                "village": f"{kind[1]}/town_centers.json",
                "abandoned_camp": f"tent/{kind[2]}.json",
                "ancient_city": "city_center.json",
            }[structure]
            start_pool = tuple(load_start_pool(data / "template_pool" / structure / path))
        sightings.append(
            Sighting(
                structure,
                start,
                (int(chunk[0]), int(chunk[1])),
                rotation,
                item["mirror"],
                load_grid(data / "structure_set" / f"{STRUCTURES[structure][0]}.json"),
                start_pool,
            )
        )
    return sightings


def _positions(blocks, spots, template):
    """Where in its cell each block was clicked."""
    return np.array([spot_position(template.blocks[b], s) for b, s in zip(blocks, spots)])


def _same_on_other_side(blocks, template):
    """Whether the blocks look the same on the other side of the template.

    If not, such as the window of a swamp hut, the user knew which side it is.
    """
    width = template.size[0]
    for x, y, z in blocks:
        other = template.blocks.get((width - 1 - x, y, z))
        if other is None or other.name != template.blocks[x, y, z].name:
            return False
    return True


def _describe(candidate, camera, blocks, spots, pixels, template, frame_height):
    clicked = np.array(blocks) + _positions(blocks, spots, template)
    if candidate.flipped:
        width = template.size[0]
        blocks = [(width - 1 - x, y, z) for x, y, z in blocks]
        clicked = np.array([width, 0, 0]) + clicked * [-1, 1, 1]
    projected = candidate.camera(camera).project(
        candidate.world_points(clicked), candidate.focal
    )
    placed = candidate.world_blocks(list(template.blocks))
    return {
        "chunk": candidate.chunk,
        "rms": candidate.rms,
        "fov": focal_to_fov(candidate.focal, frame_height),
        "yaw_error": candidate.yaw_error,
        "rotation": candidate.orientation.rotation * 90,
        "mirror": candidate.orientation.mirror,
        "lowest": placed.min(axis=0).tolist(),
        "highest": placed.max(axis=0).tolist(),
        "points": [
            {"world": world, "pixel": pixel, "error": error}
            for world, pixel, error in zip(
                candidate.world_blocks(blocks).tolist(),
                projected.tolist(),
                np.linalg.norm(projected - np.array(pixels), axis=1).tolist(),
            )
        ],
        "faces": np.round(projected_faces(camera, candidate, template), 1).tolist(),
    }


def create_app(data=DATA):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1_000_000
    # Stops other websites from reaching this server under a name of their own.
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    app.json.sort_keys = False
    templates = list_templates(data)
    groups = {name: group_of(name, structure) for name, structure in templates.items()}
    group_structures = {groups[name]: structure for name, structure in templates.items()}
    seed_search = Lock()  # one search uses nearly all processor cores
    seed_job = Job()  # the running search, or the last one

    # Only listed templates are opened, so a request can't name any other file.
    def open_template(name):
        return load_template(data / "structure" / f"{name}.nbt")

    def open_spread(structure):
        return load_spread(data / "structure_set" / f"{STRUCTURES[structure][0]}.json")

    @cache
    def typed_templates(group):
        """Template name to its rules and blocks by type, for matching."""
        structure = group_structures[group]
        opened = {n: open_template(n) for n, g in groups.items() if g == group}
        return {
            name: (rules_for(structure, t.size, name), blocks_by_type(structure, t))
            for name, t in opened.items()
        }

    def types_of(group):
        return sorted({t for _, kinds in typed_templates(group).values() for t in kinds})

    def doubts_without_template(
        name, template, blocks, spots, pixels, chunk, **options
    ):
        """Doubts that remain about `chunk` when all templates are compared.

        The labelled solver sees one template. If the matcher chose it, a good fit
        doesn't rule out the others. The matcher only knows the middles of blocks, so
        clicks on corners and faces can't help here.
        """
        structure = templates[name]
        clicks = {}  # the matcher needs a different block for each click
        for block, spot, pixel in zip(blocks, spots, pixels):
            kind = block_type(structure, template.blocks[block].name)
            if kind is not None and spot == MIDDLE:
                clicks.setdefault(block, (kind, pixel))
        if not clicks:
            return ["no block with its middle clicked can be compared with the other templates"]
        types, pixels = zip(*list(clicks.values())[:MAX_TYPED_POINTS])
        try:
            matching = match(
                types=types,
                pixels=pixels,
                templates=typed_templates(groups[name]),
                spread=open_spread(structure),
                **options,
            )
        except TooVague as error:
            return [str(error)]
        doubts = list(matching.doubts)
        if matching.matches and matching.matches[0].candidate.chunk != chunk:
            other = matching.matches[0]
            doubts.append(f"{other.template} in chunk {other.candidate.chunk} fits better")
        return doubts

    @app.errorhandler(ValueError)
    def bad_input(error):
        return jsonify(error=str(error)), 400

    @app.get("/")
    def page():
        return app.send_static_file("index.html")

    @app.get("/api/templates")
    def template_list():
        return jsonify(
            [{"id": i, "structure": s, "group": groups[i]} for i, s in templates.items()]
        )

    @app.get("/api/template/<path:name>")
    def template_blocks(name):
        if name not in templates:
            abort(404)
        template = open_template(name)
        return jsonify(
            size=template.size,
            can_mirror=rules_for(templates[name], template.size, name).can_mirror,
            blocks=[
                {
                    "pos": block.pos,
                    "name": block.name,
                    "box": block_box(block),
                    "spots": click_spots(block),
                }
                for block in visible_blocks(template)
            ],
        )

    @app.post("/api/read")
    def read_text():
        request.max_content_length = MAX_IMAGE_BYTES
        try:
            image = Image.open(request.stream)
            image.load()
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            raise ValueError("the image could not be read") from error
        reading = read_f3(image)
        frame = find_frame(image, reading)
        return jsonify(
            xyz=reading.xyz,
            facing=reading.facing,
            problems=reading.problems,
            frame=frame and {"size": frame.size, "centre": frame.centre, "problem": frame.problem},
        )

    @app.post("/api/calibrate")
    def calibrate():
        body = _json_object()
        camera, frame_height = _read_camera(body)
        corners = body.get("corners")
        if not isinstance(corners, list) or len(corners) != 4:
            raise ValueError("corners must be a list of 4 pixels")
        pixels = [_numbers({"corner": corner}, "corner", 2) for corner in corners]
        fits, doubts = calibrate_from_outline(camera, pixels, frame_height)
        if not fits:
            return jsonify(doubts=doubts, fov=None)
        best = fits[0]
        return jsonify(
            doubts=doubts,
            fov=best.fov,
            rms=best.rms,
            block=best.block,
            outline=camera.project(best.corners, best.focal).tolist(),
        )

    def read_view(body):
        """The search options that the solver and the matcher share."""
        camera, frame_height = _read_camera(body)
        return {
            "camera": camera,
            "frame_height": frame_height,
            "fov_range": _read_fov_range(body),
            "radius": _read_radius(body),
        }

    def read_labelled(body):
        """Template name, template, blocks, spots, pixels, whether the matcher chose it."""
        name = body.get("template")
        if not isinstance(name, str) or name not in templates:
            raise ValueError("choose a template")
        template = open_template(name)
        blocks, spots, pixels = _read_points(body, template)
        matched = body.get("matched", False)
        if not isinstance(matched, bool):
            raise ValueError("matched must be true or false")
        return name, template, blocks, spots, pixels, matched

    def solve_labelled(name, template, blocks, spots, pixels, matched, view):
        """Candidates and doubts for clicks on known blocks of one template."""
        structure = templates[name]
        rules = rules_for(structure, template.size, name)
        flip = rules.symmetric and _same_on_other_side(blocks, template)
        solution = solve(
            blocks=blocks,
            pixels=pixels,
            rules=rules,
            spread=open_spread(structure),
            middles=_positions(blocks, spots, template),
            flip_width=template.size[0] if flip else None,
            **view,
        )
        doubts = list(solution.doubts)
        if matched and solution.best:
            doubts += [
                f"with all templates compared: {doubt}"
                for doubt in doubts_without_template(
                    name, template, blocks, spots, pixels, solution.best.chunk, **view
                )
                if doubt not in solution.doubts
            ]
        return solution.candidates, doubts

    def read_typed(body):
        """Template group (see `group_of`), block types and pixels."""
        group = body.get("structure")
        if not isinstance(group, str) or group not in group_structures:
            raise ValueError("choose a structure")
        return group, *_read_typed_points(body, types_of(group))

    def match_typed(group, types, pixels, view):
        return match(
            types=types,
            pixels=pixels,
            templates=typed_templates(group),
            spread=open_spread(group_structures[group]),
            **view,
        )

    @app.post("/api/solve")
    def solve_points():
        body = _json_object()
        name, template, blocks, spots, pixels, matched = read_labelled(body)
        view = read_view(body)
        camera, frame_height = view["camera"], view["frame_height"]
        candidates, doubts = solve_labelled(
            name, template, blocks, spots, pixels, matched, view
        )
        return jsonify(
            certain=not doubts,
            doubts=doubts,
            candidates=[
                _describe(c, camera, blocks, spots, pixels, template, frame_height)
                for c in candidates[:SHOWN_CANDIDATES]
            ],
        )

    @app.get("/api/types/<path:group>")
    def type_list(group):
        if group not in group_structures:
            abort(404)
        return jsonify(types_of(group))

    @app.post("/api/match")
    def match_points():
        body = _json_object()
        group, types, pixels = read_typed(body)
        view = read_view(body)
        camera, frame_height = view["camera"], view["frame_height"]
        matching = match_typed(group, types, pixels, view)
        candidates = []
        for found in matching.matches[:SHOWN_CANDIDATES]:
            template = open_template(found.template)
            middles = [MIDDLE] * len(pixels)
            described = _describe(
                found.candidate, camera, found.blocks, middles, pixels, template, frame_height
            )
            for point, block in zip(described["points"], found.blocks):
                point |= {"block": block, "name": template.blocks[block].name}
            candidates.append({"template": found.template, **described})
        return jsonify(
            certain=not matching.doubts,
            doubts=matching.doubts,
            templates=matching.templates,
            candidates=candidates,
        )

    @app.post("/api/check")
    def check_clicks():
        """Which click to check, for the body of an /api/solve or /api/match request.

        This only points at a click. It never makes an answer certain.
        """
        body = _json_object()
        view = read_view(body)
        if "structure" in body:
            group, types, pixels = read_typed(body)
            needed = MIN_CLICKS

            def judge(kept):
                some_types, some_pixels = [types[i] for i in kept], [pixels[i] for i in kept]
                try:
                    matching = match_typed(group, some_types, some_pixels, view)
                except TooVague:
                    return math.inf, False
                found = [m.candidate for m in matching.matches]
                return found[0].rms if found else math.inf, not matching.doubts
        else:
            name, template, blocks, spots, pixels, matched = read_labelled(body)
            needed = MIN_CLICKS if matched else MIN_POINTS

            def judge(kept):
                some = ([values[i] for i in kept] for values in (blocks, spots, pixels))
                found, doubts = solve_labelled(name, template, *some, matched, view)
                return found[0].rms if found else math.inf, not doubts

        if not needed < len(pixels) <= MAX_CHECKED_POINTS:
            return jsonify(suspect=None)  # the rest could not be certain, or it takes too long
        return jsonify(suspect=suspect_click(len(pixels), judge))

    @app.get("/api/seed/progress")
    def progress():
        return jsonify(running=seed_search.locked(), percent=seed_job.percent)

    @app.post("/api/seed/cancel")
    def cancel():
        seed_job.cancel()
        return jsonify(cancelled=True)

    def run_seed_search(work, sightings):
        """The answer of `work`, which gets a new job that the page can watch and cancel."""
        nonlocal seed_job
        if not seed_search.acquire(blocking=False):
            raise ValueError("another seed search is still running; try again when it is done")
        try:
            seed_job = Job()
            return work(sightings, job=seed_job)
        finally:
            seed_search.release()

    @app.post("/api/seed/suspect")
    def suspect_in_list():
        sightings = _read_sightings(_json_object(), templates, data)
        try:
            return jsonify(suspect=run_seed_search(suspect_structure, sightings))
        except Cancelled:
            return jsonify(cancelled=True)

    @app.post("/api/seed")
    def seed():
        sightings = _read_sightings(_json_object(), templates, data)
        try:
            search = run_seed_search(find_seed, sightings)
        except Cancelled:
            return jsonify(cancelled=True)

        # Seeds go out as text: they are too long for a JavaScript number.
        def text(number):
            return None if number is None else str(number)

        return jsonify(
            certain=bool(search.candidates) and not search.doubts,
            doubts=search.doubts,
            total=search.total,
            candidates=[
                {
                    "structure_seed": text(c.structure_seed),
                    "random": [text(w) for w in world_seeds(c.structure_seed)],
                    "typed": text(typed_seed(c.structure_seed)),
                    "probability": c.probability,
                    "variants": c.variants,
                }
                for c in search.candidates
            ],
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=5000)
    port = parser.parse_args().port
    if not list_templates(DATA):
        parser.exit(1, "No structure templates found. Run python3 tools/get_data.py first.\n")
    create_app().run(host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
