import json
import subprocess
import time
from dataclasses import replace
from threading import Thread

import numpy as np
import pytest
from conftest import private

from locator import seed as seed_module
from locator.app import create_app, list_templates
from locator.placement import BUILT_IN_CODE
from locator.seed import (
    GIANT_PORTALS,
    OCEAN_SHIPS,
    PORTALS,
    Cancelled,
    Job,
    Random,
    Sighting,
    chunk_fits,
    find_seed,
    load_bastion_kinds,
    load_grid,
    load_start_pool,
    search_steps,
    structure_seeds,
    suspect_structure,
    typed_seed,
    variant_fits,
    world_seeds,
)

# Set name, spacing, separation and templates. The salts below are invented, so these
# tests need none of Mojang's files.
SETS = {
    "ruined_portal": ("ruined_portals", 40, 15, PORTALS + GIANT_PORTALS),
    "shipwreck": ("shipwrecks", 24, 4, sorted(set(OCEAN_SHIPS))),
    "village": ("villages", 34, 8, []),
    "pillager_outpost": ("pillager_outposts", 32, 8, ["watchtower"]),
    "igloo": ("igloos", 32, 8, ["top"]),
    "desert_pyramid": ("desert_pyramids", 32, 8, ["desert_pyramid"]),
    "jungle_temple": ("jungle_temples", 32, 8, ["jungle_temple"]),
    "swamp_hut": ("swamp_huts", 32, 8, ["swamp_hut"]),
    "abandoned_camp": ("abandoned_camp", 37, 8, []),
    "ancient_city": ("ancient_cities", 24, 8, []),
    "bastion": ("nether_complexes", 27, 4, []),
}
CENTRES = [f"city_center_{i}" for i in range(1, 4)]
BASTIONS = {
    "units": "units/center_pieces/center_0",
    "hoglin_stable": "hoglin_stable/starting_pieces/starting_stairs_0",
    "treasure": "treasure/entrances/entrance_0",  # a quarter turn from the first piece
    "bridge": "bridge/starting_pieces/entrance",
}
TENTS = [f"tent_forest_{i}" for i in range(1, 11)]
WORLD = 1234567890123  # invented


@pytest.fixture
def data(tmp_path):
    """A made-up data folder. The templates are empty: the seed search only uses their names."""
    (tmp_path / "structure_set").mkdir()
    for number, (structure, (file, spacing, separation, names)) in enumerate(SETS.items()):
        placement = {
            "type": "minecraft:random_spread",
            "spacing": spacing,
            "separation": separation,
            "salt": 1_000_003 * (number + 1),
        }
        if structure == "pillager_outpost":
            placement |= {"frequency": 0.2, "frequency_reduction_method": "legacy_type_1"}
        (tmp_path / f"structure_set/{file}.json").write_text(json.dumps({"placement": placement}))
        (tmp_path / "structure" / structure).mkdir(parents=True)
        for name in names:
            (tmp_path / "structure" / structure / f"{name}.nbt").touch()
    pool = tmp_path / "template_pool/village/plains"
    pool.mkdir(parents=True)
    elements = [
        {"weight": weight, "element": {"location": f"minecraft:village/plains/town_centers/{name}"}}
        for name, weight in (("well", 50), ("square", 50), ("tree", 100), ("ruin", 4))
    ]
    (pool / "town_centers.json").write_text(json.dumps({"elements": elements}))
    pool = tmp_path / "template_pool/abandoned_camp/tent"
    tents = tmp_path / "structure/abandoned_camp/tent/forest"
    pool.mkdir(parents=True)
    tents.mkdir(parents=True)
    elements = [
        {"weight": 1, "element": {"location": f"minecraft:abandoned_camp/tent/forest/{name}"}}
        for name in TENTS
    ]
    (pool / "forest.json").write_text(json.dumps({"elements": elements}))
    for name in TENTS:
        (tents / f"{name}.nbt").touch()
    pool = tmp_path / "template_pool/ancient_city"
    centres = tmp_path / "structure/ancient_city/city_center"
    pool.mkdir(parents=True)
    centres.mkdir(parents=True)
    elements = [
        {"weight": 1, "element": {"location": f"minecraft:ancient_city/city_center/{name}"}}
        for name in CENTRES
    ]
    (pool / "city_center.json").write_text(json.dumps({"elements": elements}))
    for name in CENTRES:
        (centres / f"{name}.nbt").touch()
    pool = tmp_path / "template_pool/bastion"
    pool.mkdir(parents=True)
    elements = [
        {"weight": 1, "element": {"location": f"minecraft:bastion/{kind}/air_base"}}
        for kind in BASTIONS
    ]
    (pool / "starts.json").write_text(json.dumps({"elements": elements}))
    for name in BASTIONS.values():
        path = tmp_path / "structure/bastion" / f"{name}.nbt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return tmp_path


@pytest.fixture
def plant(data):
    """Makes the sighting that a seed gives in one region of the grid."""

    def make(structure, region, seed=WORLD):
        grid = load_grid(data / "structure_set" / f"{SETS[structure][0]}.json")
        random = Random([(region[0] * 341873128712 + region[1] * 132897987541 + grid.salt + seed) % 2**48])
        chunk = tuple(r * grid.spacing + int(random.int(grid.range)[0]) for r in region)
        centers = ()
        names = ["watchtower"]
        if structure == "village":
            centers = tuple(load_start_pool(data / "template_pool/village/plains/town_centers.json"))
            names = sorted(set(centers))
        elif structure == "abandoned_camp":
            centers = tuple(load_start_pool(data / "template_pool/abandoned_camp/tent/forest.json"))
            names = TENTS
        elif structure == "ancient_city":
            centers = tuple(load_start_pool(data / "template_pool/ancient_city/city_center.json"))
            names = CENTRES
        elif structure == "bastion":
            centers = tuple(load_bastion_kinds(data / "template_pool/bastion/starts.json"))
            names = centers
        elif structure == "igloo":
            names = ["top"]
        elif structure in BUILT_IN_CODE:
            names = [structure]
        elif structure != "pillager_outpost":
            names = [t.split("/")[-1] for t, s in list_templates(data).items() if s == structure]
        for name in names:
            for rotation in range(4):
                for mirror in (False, True) if structure in ("ruined_portal", *BUILT_IN_CODE) else (False,):
                    sighting = Sighting(structure, name, chunk, rotation, mirror, grid, centers)
                    if variant_fits(sighting, [seed])[0]:
                        return sighting
        raise AssertionError(f"the seed gives {structure} no variant")

    return make


@pytest.fixture
def planted(plant):
    return [
        plant("shipwreck", (0, -2)),
        plant("shipwreck", (-3, 1)),
        plant("village", (1, -1)),
        plant("ruined_portal", (-1, 0)),
        plant("ruined_portal", (2, 2)),
    ]


def test_random_matches_java():
    # new java.util.Random(42): nextInt(10) twice, and new Random(42).nextLong()
    random = Random([42])
    assert [int(random.int(10)[0]) for _ in range(2)] == [0, 3]
    assert Random([42]).long().astype(np.int64)[0] == -5025562857975149833


def test_planted_seed_is_found(planted):
    search = find_seed(planted)
    assert not search.doubts
    assert search.candidates[0].structure_seed == WORLD
    assert all(search.candidates[0].variants)


def test_igloos_find_the_seed(plant):
    mixed = [plant("igloo", (0, 0)), plant("igloo", (1, -2))]
    mixed += [plant(s, (0, 1)) for s in ("ruined_portal", "shipwreck", "village")]
    search = find_seed(mixed)
    assert not search.doubts
    assert search.candidates[0].structure_seed == WORLD


def test_page_finds_the_seed_with_camps(plant, data):
    kinds = ("abandoned_camp", "abandoned_camp", "ruined_portal", "shipwreck", "shipwreck")
    listed = [as_request(plant(s, (i, 1 - i))) for i, s in enumerate(kinds)]
    for item in listed[:2]:
        item["template"] = f"abandoned_camp/tent/forest/{item['template'].split('/')[-1]}"
    reply = create_app(data).test_client().post("/api/seed", json={"structures": listed}).get_json()
    assert reply["certain"], reply
    assert reply["candidates"][0]["structure_seed"] == str(WORLD)
    assert all(reply["candidates"][0]["variants"])


def test_page_finds_the_seed_with_cities(plant, data):
    kinds = ("ancient_city", "ancient_city", "ruined_portal", "shipwreck", "shipwreck")
    listed = [as_request(plant(s, (i, 1 - i))) for i, s in enumerate(kinds)]
    for item in listed[:2]:
        item["template"] = f"ancient_city/city_center/{item['template'].split('/')[-1]}"
    reply = create_app(data).test_client().post("/api/seed", json={"structures": listed}).get_json()
    assert reply["certain"], reply
    assert reply["candidates"][0]["structure_seed"] == str(WORLD)
    assert all(reply["candidates"][0]["variants"])


def test_page_finds_the_seed_with_bastions(plant, data):
    # In these two regions the seed gives a bastion, not a fortress.
    regions = [
        (i, 0) for i in range(30) if chunk_fits(plant("bastion", (i, 0)), [WORLD])[0]
    ]
    bastions = [plant("bastion", region) for region in regions]
    treasure = next(b for b in bastions if b.template == "treasure")
    other = next(b for b in bastions if b.template != "treasure")
    others = ("ruined_portal", "shipwreck", "shipwreck")
    listed = [as_request(plant(s, (i, 1 - i))) for i, s in enumerate(others)]
    for bastion in (treasure, other):
        item = as_request(bastion) | {"template": f"bastion/{BASTIONS[bastion.template]}"}
        if bastion is treasure:
            item["rotation"] = (item["rotation"] + 90) % 360
        listed.append(item)
    reply = create_app(data).test_client().post("/api/seed", json={"structures": listed}).get_json()
    assert reply["certain"], reply
    assert reply["candidates"][0]["structure_seed"] == str(WORLD)
    assert all(reply["candidates"][0]["variants"])


def test_a_fortress_in_place_of_a_bastion_rules_a_seed_out(plant):
    # The game draws a fortress in two of five cases.
    fits = []
    for i in range(300):
        sighting = plant("bastion", (i, -i))
        in_place = replace(sighting, structure="igloo")  # the same grid without the draw
        assert chunk_fits(in_place, [WORLD])[0]
        fits.append(chunk_fits(sighting, [WORLD])[0])
    assert 0.5 < np.mean(fits) < 0.7


def test_ranges_that_are_a_power_of_two(plant):
    # The city is the second structure here, so it is tested in the fast loop. The search
    # must find the same seeds as with the city only checked afterwards.
    others = [plant("igloo", (0, 0)), plant("shipwreck", (1, 1)), plant("shipwreck", (-1, 2))]
    city = plant("ancient_city", (2, -1))
    seeds = structure_seeds([*others, city])
    without = structure_seeds(others)
    assert WORLD in seeds
    assert seeds.tolist() == without[chunk_fits(city, without)].tolist()


def test_cities_alone_would_take_too_long(plant):
    cities = [plant("ancient_city", (i, 0)) for i in range(4)]
    assert search_steps(cities) == 2**48
    with pytest.raises(ValueError, match="too long"):
        find_seed(cities)


@pytest.mark.parametrize("structure", BUILT_IN_CODE)
def test_structures_built_in_code_help_to_find_the_seed(plant, structure):
    mixed = [plant(structure, (0, 0)), plant(structure, (1, -2))]
    mixed += [plant(s, (0, 1)) for s in ("ruined_portal", "shipwreck", "village")]
    search = find_seed(mixed)
    assert not search.doubts
    assert search.candidates[0].structure_seed == WORLD
    assert all(search.candidates[0].variants)


def test_pyramid_faces_one_of_four_ways(plant):
    # Of the eight turns, the game only uses these.
    sighting = plant("desert_pyramid", (0, 0))
    turns = [(r, m) for r in range(4) for m in (False, True)]
    fits = [variant_fits(replace(sighting, rotation=r, mirror=m), range(1000)) for r, m in turns]
    assert (np.sum(fits, axis=0) == 1).all()
    assert [t for t, f in zip(turns, fits) if f.any()] == [(0, False), (1, False), (2, True), (3, True)]


def test_igloos_alone_are_not_certain(plant):
    # They share one grid range, so thousands of seeds fit all six chunks.
    regions = ((0, 0), (1, -2), (-3, 1), (2, 2), (-1, -1), (3, 0))
    search = find_seed([plant("igloo", region) for region in regions])
    assert search.total > 100
    assert search.doubts
    assert WORLD in [c.structure_seed for c in search.candidates]


def test_progress_reaches_100(planted):
    job = Job()
    find_seed(planted, job=job)
    assert job.percent == 100


def test_seeds_with_line_breaks_in_them_arrive_whole(plant):
    # Windows changes byte 10 in text output, and the search writes the seeds as bytes.
    seed = 0x0A0A0A0A0A0A
    regions = ((0, 0), (1, -2), (-3, 1), (2, 2))
    assert seed in structure_seeds([plant("igloo", region, seed) for region in regions])


@pytest.fixture
def compilers(monkeypatch, tmp_path):
    """Replaces the installed compilers: name to whether it knows -march=native."""

    def install(known):
        monkeypatch.setattr(seed_module, "BUILD", tmp_path / "build")

        def run(command, **options):
            if command[0] not in known:
                raise FileNotFoundError
            if "-march=native" in command and not known[command[0]]:
                raise subprocess.CalledProcessError(1, command, stderr="unknown CPU")
            if known[command[0]] is None:
                raise subprocess.CalledProcessError(1, command, stderr="no stdio.h")
            with open(command[-1], "w") as program:
                program.write(command[0])

        monkeypatch.setattr(subprocess, "run", run)

    return install


@pytest.mark.parametrize(
    "known, used",
    [({"gcc": True, "clang": True}, "gcc"), ({"clang": False}, "clang"), ({"gcc": None, "cc": True}, "cc")],
)
def test_any_compiler_that_works_is_used(compilers, known, used):
    compilers(known)
    assert seed_module._program().read_text() == used


@pytest.mark.parametrize("known, message", [({}, "needs a C compiler"), ({"clang": None}, "no stdio.h")])
def test_why_the_search_could_not_be_built(compilers, known, message):
    compilers(known)
    with pytest.raises(ValueError, match=message):
        seed_module._program()


def test_cancel_before_the_start(planted):
    job = Job()
    job.cancel()
    with pytest.raises(Cancelled):
        find_seed(planted, job=job)


def as_request(sighting):
    """Only for structures whose template lies directly in the structure's folder."""
    return {
        "template": f"{sighting.structure}/{sighting.template}",
        "chunk": sighting.chunk,
        "rotation": sighting.rotation * 90,
        "mirror": sighting.mirror,
    }


def test_cancel_a_running_search(plant, data):
    # One shipwreck and portals: over ten seconds if it is not stopped.
    slow = [plant("shipwreck", (0, -2)), *(plant("ruined_portal", (i, 0)) for i in range(3))]
    app = create_app(data)
    replies = []

    def search():
        body = {"structures": [as_request(s) for s in slow]}
        replies.append(app.test_client().post("/api/seed", json=body).get_json())

    thread = Thread(target=search)
    thread.start()
    client = app.test_client()
    deadline = time.monotonic() + 30
    while not client.get("/api/seed/progress").get_json()["percent"]:
        assert thread.is_alive() and time.monotonic() < deadline
        time.sleep(0.05)
    client.post("/api/seed/cancel")
    thread.join(3)
    assert not thread.is_alive()
    assert replies == [{"cancelled": True}]
    # The next search is not blocked.
    assert not client.get("/api/seed/progress").get_json()["running"]


def test_one_misread_template_does_not_hide_the_seed(planted):
    planted[0] = replace(planted[0], rotation=(planted[0].rotation + 1) % 4)
    best = find_seed(planted).candidates[0]
    assert best.structure_seed == WORLD
    assert best.variants == (False, True, True, True, True)


@pytest.mark.parametrize("wrong", range(5))
def test_a_wrong_chunk_is_never_certain(planted, wrong):
    planted[wrong] = one_chunk_off(planted[wrong])
    assert find_seed(planted).doubts


def test_two_worlds_mixed_are_never_certain(planted, plant):
    mixed = planted[:3] + [plant("ruined_portal", r, WORLD + 987654321) for r in ((-1, 0), (2, 2))]
    assert find_seed(mixed).doubts


def one_chunk_off(sighting):
    x, z = sighting.chunk
    step = 1 if (x + 1) % sighting.grid.spacing < sighting.grid.range else -1
    return replace(sighting, chunk=(x + step, z))


@pytest.fixture
def six(plant):
    """Six structures are enough to tell which one is wrong."""
    kinds = ("ruined_portal", "shipwreck", "shipwreck", "village", "igloo", "swamp_hut")
    return [plant(s, (i, 1 - i)) for i, s in enumerate(kinds)]


@pytest.mark.parametrize("wrong", range(6))
def test_the_wrong_structure_is_named(six, wrong):
    six[wrong] = one_chunk_off(six[wrong])
    assert find_seed(six).doubts
    job = Job()
    assert suspect_structure(six, job) == wrong
    assert job.percent == 100


def test_no_structure_is_named_without_a_clear_reason(six):
    assert suspect_structure(six) is None  # nothing is wrong
    two_wrong = [one_chunk_off(six[0]), one_chunk_off(six[1]), *six[2:]]
    assert suspect_structure(two_wrong) is None
    # Three others are never enough to be sure.
    assert suspect_structure([one_chunk_off(six[0]), *six[1:4]]) is None


def test_page_can_ask_for_the_wrong_structure(plant, data):
    # No village, because its templates lie in other folders.
    kinds = ("ruined_portal", "ruined_portal", "shipwreck", "shipwreck", "igloo", "swamp_hut", "desert_pyramid")
    listed = [plant(s, (i, 1 - i)) for i, s in enumerate(kinds)]
    listed[3] = one_chunk_off(listed[3])
    body = {"structures": [as_request(s) for s in listed]}
    reply = create_app(data).test_client().post("/api/seed/suspect", json=body)
    assert reply.get_json() == {"suspect": 3}


def test_outposts_exist_in_one_of_five_places(plant):
    sighting = plant("pillager_outpost", (0, 0))
    grid = replace(sighting.grid, one_in=1)
    seeds = np.arange(200_000, dtype=np.uint64)
    placed = chunk_fits(replace(sighting, grid=grid), seeds).sum()
    assert 0.1 < chunk_fits(sighting, seeds).sum() / placed < 0.3


def test_bad_lists_are_refused(planted, plant):
    with pytest.raises(ValueError, match="need 3"):
        find_seed(planted[:2])
    with pytest.raises(ValueError, match="too close"):
        find_seed([*planted, planted[0]])
    spacing, limit = planted[0].grid.spacing, planted[0].grid.range
    with pytest.raises(ValueError, match="no seed can put"):
        find_seed([replace(planted[0], chunk=(spacing + limit, 0)), *planted[1:]])
    portals = [plant("ruined_portal", (i, 0)) for i in range(4)]
    assert search_steps(portals) > search_steps(planted)
    with pytest.raises(ValueError, match="too long"):
        find_seed(portals)


def test_full_seed():
    full = int(Random([987654321]).long().astype(np.int64)[0])
    assert full in world_seeds(full % 2**48)
    assert all(w % 2**48 == full % 2**48 for w in world_seeds(full % 2**48))


@pytest.mark.parametrize("seed, typed", [(5, 5), (-5 % 2**48, -5), (WORLD, None), (2**31, None)])
def test_typed_seed(seed, typed):
    assert typed_seed(seed) == typed


def test_real_screenshots_give_the_known_seed(root):
    """Nine structures in the user's own world; the answer stays in truth.json."""
    truth = json.loads(private(root / "truth.json").read_text())
    structures = truth["seed_test"]["structures"]
    client = create_app().test_client()
    reply = client.post("/api/seed", json={"structures": structures}).get_json()
    assert reply["certain"], reply
    assert truth["seed"] in reply["candidates"][0]["random"]
    assert all(reply["candidates"][0]["variants"])
    # Four of them are enough.
    reply = client.post("/api/seed", json={"structures": structures[:4]}).get_json()
    assert reply["certain"] and truth["seed"] in reply["candidates"][0]["random"]


GOOD = {"template": "shipwreck/with_mast", "chunk": [1, 1], "rotation": 90, "mirror": False}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"template": "../../truth"}, "template"),
        ({"chunk": [1.5, 1]}, "chunk"),
        ({"chunk": [10**7, 1]}, "chunk"),
        ({"rotation": 45}, "rotation"),
        ({"mirror": 1}, "mirror"),
        ({}, "need 3"),
    ],
)
def test_bad_requests(data, change, message):
    reply = create_app(data).test_client().post("/api/seed", json={"structures": [GOOD | change]})
    assert reply.status_code == 400
    assert message in reply.get_json()["error"]
