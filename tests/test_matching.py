from itertools import permutations

import numpy as np
import pytest
from conftest import camera_of

from locator import matching
from locator.app import DATA, STRUCTURES, list_templates
from locator.camera import FOV_EFFECTS, Camera, focal_to_fov, fov_to_focal
from locator.matching import TooVague, _assign, block_type, blocks_by_type, match
from locator.nbt import load_template
from locator.placement import Orientation, Spread, load_spread, orientations, rules_for


def templates_of(structure):
    opened = {
        name: load_template(DATA / "structure" / f"{name}.nbt")
        for name, s in list_templates(DATA).items()
        if s == structure
    }
    return {
        name: (rules_for(structure, t.size, name), blocks_by_type(structure, t))
        for name, t in opened.items()
    }


@pytest.fixture(scope="module")
def portals():
    return templates_of("ruined_portal")


def match_case(case, templates, **options):
    structure = case["structure"]
    if "type" in case["points"][0]:
        types = [p["type"] for p in case["points"]]
    else:
        blocks = load_template(DATA.parent / case["template"]).blocks
        types = [
            block_type(structure, blocks[tuple(p["block"])].name) for p in case["points"]
        ]
    return match(
        camera_of(case),
        types,
        [p["pixel"] for p in case["points"]],
        templates,
        load_spread(DATA / "structure_set" / f"{STRUCTURES[structure][0]}.json"),
        **options,
    )


@pytest.mark.parametrize("name, certain", [("portal_9", True), ("portal_7", False)])
def test_portals_are_found_without_naming_the_template(cases, portals, name, certain):
    # portal_7 has seven clicks, but six are obsidian: right, and rightly not certain.
    result = match_case(cases[name], portals)
    best = result.matches[0]
    assert best.template == f"ruined_portal/{name}"
    assert best.candidate.chunk == tuple(cases[name]["expect"]["chunk"])
    assert best.candidate.origin_y == cases[name]["expect"]["origin_y"]
    assert best.blocks == [tuple(p["block"]) for p in cases[name]["points"]]
    assert result.templates[0] == best.template
    assert (not result.doubts) == certain


def test_a_smaller_screenshot_is_as_certain(cases, portals):
    case = cases["portal_9"]
    half = {
        **case,
        "camera": {**case["camera"], "centre": (480, 270)},
        "points": [{**p, "pixel": [v / 2 for v in p["pixel"]]} for p in case["points"]],
    }
    result = match_case(half, portals, frame_height=540)
    assert result.matches[0].candidate.chunk == tuple(case["expect"]["chunk"])
    assert not result.doubts, result.doubts


@pytest.mark.parametrize("name", ["portal_9", "portal_7"])
def test_not_certain_when_the_true_template_is_missing(cases, portals, name):
    others = {k: v for k, v in portals.items() if k != f"ruined_portal/{name}"}
    assert match_case(cases[name], others).doubts


@pytest.mark.parametrize("name", ["ship_view_1", "ship_view_2"])
def test_two_views_of_one_shipwreck_agree(cases, name):
    case = cases[name]
    result = match_case(case, templates_of("shipwreck"), frame_height=1440)
    assert result.matches[0].candidate.chunk == tuple(case["expect"]["chunk"])
    assert (not result.doubts) == case["expect"]["certain"]


BLOCKS = {
    "gold": np.array([(0, 0, 0), (6, 1, 0)]),
    "stone": np.array([(0, 5, 7), (6, 3, 7), (3, 0, 3), (5, 5, 1)]),
}
ANYWHERE = Spread(1, 0)


def view(yaw=-45.0, yaw_error=0.0):
    """Clicks on all BLOCKS, placed at chunk (1, 1) and height 64."""
    rules = rules_for("ruined_portal", (7, 6, 8))
    camera = Camera((24.0 - 20 * np.cos(np.radians(yaw + 90)), 70.0,
                     24.0 - 20 * np.sin(np.radians(yaw + 90))), yaw, 5.0)  # fmt: skip
    turned = Camera(camera.eye, yaw + yaw_error, camera.pitch)
    types = [kind for kind, blocks in BLOCKS.items() for _ in blocks]
    placed = Orientation(1, True, rules.pivot, (0, 0, 0)).apply(
        np.concatenate(list(BLOCKS.values()))
    )
    pixels = turned.project(placed + [16.5, 64.5, 16.5], fov_to_focal(80, 1080))
    assert np.isfinite(pixels).all()
    return camera, types, pixels, {"t": (rules, BLOCKS)}


# -90 and 90 look along the x axis, where bearings jump from 180 to -180 degrees.
@pytest.mark.parametrize("yaw", [-45.0, 90.0, -90.0, 180.0])
@pytest.mark.parametrize("yaw_error", [0.0, 2.4])
def test_synthetic_view_is_recovered(yaw, yaw_error):
    camera, types, pixels, templates = view(yaw, yaw_error)
    best = match(camera, types, pixels, templates, ANYWHERE, radius=4).matches[0]
    assert (best.candidate.chunk, best.candidate.origin_y) == ((1, 1), 64)
    assert best.candidate.rms < 0.1
    assert best.candidate.yaw_error == pytest.approx(yaw_error)
    assert best.blocks == [tuple(b) for blocks in BLOCKS.values() for b in blocks]


def test_few_clicks_are_not_certain():
    camera, types, pixels, templates = view()
    result = match(camera, types[:5], pixels[:5], templates, ANYWHERE, radius=4)
    assert any("need 6" in doubt for doubt in result.doubts)


def test_more_clicks_of_a_type_than_blocks():
    camera, _, pixels, templates = view()
    result = match(camera, ["gold"] * 6, pixels, templates, ANYWHERE, radius=4)
    assert not result.matches and result.doubts


def test_too_much_work_is_refused(monkeypatch):
    monkeypatch.setattr(matching, "MAX_PLACEMENTS", 10)
    camera, types, pixels, templates = view()
    with pytest.raises(TooVague, match="rarer block"):
        match(camera, types, pixels, templates, ANYWHERE, radius=4)


def test_assignment_is_the_cheapest():
    random = np.random.default_rng(1)
    for _ in range(50):
        costs = random.integers(0, 20, (4, 6)).astype(float)
        chosen = _assign(costs)
        assert len(set(chosen)) == 4
        cheapest = min(
            sum(costs[i, c] for i, c in enumerate(p)) for p in permutations(range(6), 4)
        )
        assert costs[np.arange(4), chosen].sum() == cheapest


def test_types_group_what_the_game_swaps():
    assert block_type("ruined_portal", "crying_obsidian") == "obsidian"
    assert block_type("shipwreck", "dark_oak_planks") == "planks"
    assert block_type("pillager_outpost", "dark_oak_planks") == "dark_oak_planks"
    assert block_type("village", "jigsaw") is None
    assert block_type("abandoned_camp", "grass_block") is None
    assert block_type("abandoned_camp", "dirt_path") == "dirt_path"
    assert block_type("ancient_city", "cracked_deepslate_tiles") == "deepslate_tiles"
    assert block_type("ancient_city", "deepslate") is None
    assert block_type("bastion", "cracked_polished_blackstone_bricks") == "polished_blackstone_bricks"
    assert block_type("bastion", "gilded_blackstone") == "blackstone"
    assert block_type("bastion", "lava") is None


@pytest.mark.needs_data
def test_made_up_view_of_a_tent():
    tents = {k: v for k, v in templates_of("abandoned_camp").items() if "/taiga/" in k}
    name = "abandoned_camp/tent/taiga/tent_taiga_10"
    rules, kinds = tents[name]
    placed = Orientation(3, False, (0, 0), (0, 0, 0))  # the chunk is one the game may use
    clicks = [("barrel", 0), ("barrel", 1), ("straw_bed", 0), ("straw_bed", 1)]
    clicks += [("spruce_fence", 0), ("spruce_fence", -1), ("white_wool_stairs", 0), ("white_wool_stairs", -1)]
    blocks = np.array([kinds[kind][i] for kind, i in clicks])
    camera = Camera((12.5, 67.0, 10.5), 125, 12)
    pixels = camera.project(placed.apply(blocks) + [0, 64, 0] + 0.5, fov_to_focal(90, 1080))
    assert np.isfinite(pixels).all()
    spread = load_spread(DATA / "structure_set/abandoned_camp.json")
    result = match(camera, [kind for kind, _ in clicks], pixels, tents, spread)
    assert not result.doubts
    assert result.matches[0].candidate.chunk == (0, 0)
    assert result.matches[0].candidate.orientation.rotation == 3
    assert result.templates == [name]


@pytest.mark.needs_data
def test_made_up_view_of_a_city():
    cities = templates_of("ancient_city")
    rules, kinds = cities["ancient_city/city_center/city_center_2"]
    placed = orientations(rules)[1]  # chunk (0, 0) is one the game may use
    clicks = [("reinforced_deepslate", i) for i in (0, 10, 30, -1)]
    clicks += [("candle", 0), ("candle", -1), ("gray_wool", 0), ("gray_wool", -1)]
    blocks = np.array([kinds[kind][i] for kind, i in clicks])
    camera = Camera((3.5, -35.0, -38.5), 0, 5)
    pixels = camera.project(placed.apply(blocks) + [0, -28, 0] + 0.5, fov_to_focal(90, 1080))
    assert np.isfinite(pixels).all()
    spread = load_spread(DATA / "structure_set/ancient_cities.json")
    result = match(camera, [kind for kind, _ in clicks], pixels, cities, spread)
    assert not result.doubts
    assert result.matches[0].candidate.chunk == (0, 0)
    assert result.matches[0].candidate.origin_y == -28
    assert result.matches[0].candidate.orientation.rotation == 1


@pytest.mark.needs_data
def test_made_up_view_of_a_bastion():
    # The wall unit is a quarter turn from the first piece of the bastion.
    bastions = templates_of("bastion")
    name = "bastion/units/wall_units/edge_0_large"
    rules, kinds = bastions[name]
    placed = orientations(rules)[1]  # chunk (0, 0) is one the game may use
    clicks = [("polished_blackstone_bricks", i) for i in (0, 40, 90, -1)]
    clicks += [("basalt", 0), ("basalt", 12), ("basalt", -1), ("polished_blackstone_brick_stairs", 0)]
    blocks = np.array([kinds[kind][i] for kind, i in clicks])
    world = placed.apply(blocks) + [0, 32, 0] + 0.5
    eye = world.mean(axis=0) + [2, 3, -22]
    camera = Camera(tuple(eye), 0, 8)
    pixels = camera.project(world, fov_to_focal(90, 1080))
    assert np.isfinite(pixels).all()
    spread = load_spread(DATA / "structure_set/nether_complexes.json")
    result = match(camera, [kind for kind, _ in clicks], pixels, bastions, spread)
    assert not result.doubts
    assert result.templates == [name]
    best = result.matches[0].candidate
    assert (best.chunk, best.origin_y, best.orientation.rotation) == ((0, 0), 32, 1)


NEW_VIEWS = ["giant_portal", "sea_portal", "desert_village", "sideways_ship", "desert_pyramid",
             "bastion"]  # fmt: skip


@pytest.mark.parametrize("name", NEW_VIEWS)
def test_labelled_game_screenshots(cases, name):
    case = cases[name]
    result = match_case(case, templates_of(case["structure"]), frame_height=1440)
    best = result.matches[0].candidate
    assert not result.doubts
    assert best.chunk == tuple(case["expect"]["chunk"])
    assert case["template"] in [f"data/structure/{t}.nbt" for t in result.templates]
    # The FOV was searched, so this also checks what the game does to the setting.
    fov = case["fov_setting"] * np.prod([FOV_EFFECTS[e] for e in case["fov_effects"]])
    assert focal_to_fov(best.focal, 1440) == pytest.approx(fov, abs=1)


def test_igloo_screenshot(cases):
    # Apart from the others: the picture is about 10 px higher than F3 says, which
    # throws the searched FOV off by 3 degrees.
    result = match_case(
        cases["igloo"], templates_of("igloo"), frame_height=1440, fov_range=(95, 99)
    )
    assert not result.doubts
    assert result.matches[0].candidate.chunk == tuple(cases["igloo"]["expect"]["chunk"])
    assert result.matches[0].candidate.orientation.rotation == 0


def test_ancient_city_screenshot(cases):
    # Apart from the others: the clicked candles and fire are the same in all three city
    # centres, so the chunk is certain and the template is not.
    case = cases["ancient_city"]
    result = match_case(case, templates_of("ancient_city"), frame_height=1440)
    best = result.matches[0].candidate
    assert not result.doubts
    assert best.chunk == tuple(case["expect"]["chunk"])
    assert best.orientation.rotation == case["expect"]["rotation"]
    assert len(result.templates) == 3


@pytest.mark.parametrize("name", NEW_VIEWS)
def test_game_screenshots_without_the_true_template(cases, name):
    case = cases[name]
    # Whole, degraded and zombie versions share their blocks, so all of them go.
    base = case["template"].split("/")[-1].removesuffix(".nbt").removesuffix("_degraded")
    others = {k: v for k, v in templates_of(case["structure"]).items() if base not in k}
    assert match_case(case, others, frame_height=1440).doubts


@pytest.mark.needs_data
def test_positions_of_thin_blocks_round_to_their_cell():
    template = load_template(DATA / "structure/shipwreck/sideways_full.nbt")
    found = blocks_by_type("shipwreck", template)["trapdoor"]
    assert np.abs(found - np.rint(found)).max() == pytest.approx(0.405)
    for position in np.rint(found).astype(int):
        assert template.blocks[tuple(position)].name.endswith("trapdoor")
