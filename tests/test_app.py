import io

import numpy as np
import pytest
from conftest import f3_of, private
from PIL import Image

from locator.app import DATA, _read_fov_range, _same_on_other_side, create_app
from locator.camera import EYE_HEIGHT, Camera, fov_to_focal
from locator.matching import TooVague
from locator.nbt import load_template
from locator.placement import orientations, rules_for
from locator.shapes import block_middle
from locator.solver import Candidate

PORTAL = "ruined_portal/portal_9"


@pytest.fixture
def client():
    return create_app().test_client()


@pytest.fixture
def portal_request(cases):
    case = cases["portal_9"]
    return {
        "template": PORTAL,
        **f3_of(case),
        "centre": [960, 540],
        "frame_height": [1080],
        "radius": [16],
        "points": [{"block": p["block"], "pixel": p["pixel"]} for p in case["points"]],
    }


@pytest.mark.needs_data
def test_page_and_template_list(client):
    assert client.get("/").status_code == 200
    templates = client.get("/api/templates").get_json()
    assert {t["structure"] for t in templates} == {
        "ruined_portal",
        "shipwreck",
        "pillager_outpost",
        "village",
        "igloo",
        "desert_pyramid",
        "jungle_temple",
        "swamp_hut",
        "abandoned_camp",
        "ancient_city",
        "bastion",
    }
    assert PORTAL in [t["id"] for t in templates]


@pytest.mark.needs_data
def test_every_listed_template_can_be_opened(client):
    for template in client.get("/api/templates").get_json():
        reply = client.get(f"/api/template/{template['id']}")
        assert reply.status_code == 200, template
        assert reply.get_json()["blocks"], template


@pytest.mark.parametrize("name", ["igloo/bottom", "../../truth", "ruined_portal/nope"])
def test_unlisted_templates_are_not_opened(client, name):
    assert client.get(f"/api/template/{name}").status_code == 404


def test_solving_portal_9(client, cases, portal_request):
    result = client.post("/api/solve", json=portal_request).get_json()
    best = result["candidates"][0]
    assert result["certain"], result["doubts"]
    assert best["chunk"] == cases["portal_9"]["expect"]["chunk"]
    assert (best["rotation"], best["mirror"]) == (180, True)
    assert len(best["points"]) == len(portal_request["points"])
    assert max(p["error"] for p in best["points"]) < 12
    assert best["faces"]
    # The overlay must cover the clicked blocks.
    x = [corner[0] for face in best["faces"] for corner in face]
    clicked = [p["pixel"][0] for p in portal_request["points"]]
    assert min(x) < min(clicked) and max(x) > max(clicked)


# Blocks of the points in truth.json, on the side where they really are.
PYRAMID_BLOCKS = [
    (2, 7, 0), (2, 6, 0), (2, 5, 0), (2, 2, 0), (1, 4, 0), (3, 4, 0), (0, 5, 2),
    (18, 5, 0), (17, 4, 0), (19, 4, 0), (9, 5, 0), (10, 5, 0), (11, 5, 0),
]  # fmt: skip


@pytest.mark.parametrize("other_side", [False, True])
def test_solving_the_pyramid_from_either_side(client, cases, other_side):
    # Its outside is symmetric, so the 3D view doesn't show which side is which.
    case = cases["desert_pyramid"]
    pixels = [p["pixel"] for p in case["points"]]
    clicked = [(20 - x, y, z) if other_side else (x, y, z) for x, y, z in PYRAMID_BLOCKS]
    request = {
        "template": "desert_pyramid/desert_pyramid",
        **f3_of(case),
        "centre": [1280, 720],
        "frame_height": [1440],
        "radius": [16],
        "points": [{"block": b, "pixel": p} for b, p in zip(clicked, pixels)],
    }
    result = client.post("/api/solve", json=request).get_json()
    best = result["candidates"][0]
    assert result["certain"], result["doubts"]
    assert best["chunk"] == case["expect"]["chunk"]
    assert (best["rotation"], best["mirror"]) == (270, True)
    assert max(p["error"] for p in best["points"]) < 12


OUTSIDE = {  # blocks on the front and the right, seen from the front
    "jungle_temple": [(0, 0, 14), (11, 0, 14), (10, 4, 13), (1, 3, 13), (9, 9, 12), (2, 9, 12), (11, 5, 12), (11, 5, 10)],
    "swamp_hut": [(5, 0, 7), (1, 0, 7), (5, 3, 7), (0, 4, 8), (6, 4, 8), (6, 4, 1), (5, 3, 3), (5, 1, 4)],
}


@pytest.mark.parametrize("other_side", [False, True])
@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("structure", OUTSIDE)
@pytest.mark.needs_data
def test_solving_hut_and_temple(client, structure, turn, other_side):
    # Invented views, in all four directions. test_solver.py has the real screenshots.
    template = load_template(DATA / f"structure/{structure}/{structure}.nbt")
    orientation = orientations(rules_for(structure, template.size))[turn]
    placed = Candidate((3, 5), 64, orientation, fov_to_focal(90, 1080), 0, 0)
    blocks = OUTSIDE[structure]
    middles = placed.world_points([b + block_middle(template.blocks[b]) for b in blocks])
    width, height, depth = template.size
    eye = placed.world_points([width + 6, 4, depth + 14])
    ahead = placed.world_points([width / 2, 4, depth / 2]) - eye
    yaw = float(np.degrees(np.arctan2(-ahead[0], ahead[2])))
    pixels = Camera(tuple(eye), yaw, 0, (960, 540)).project(middles, placed.focal)
    if other_side:
        blocks = [(width - 1 - x, y, z) for x, y, z in blocks]
    request = {
        "template": f"{structure}/{structure}",
        "xyz": [float(eye[0]), float(eye[1] - EYE_HEIGHT), float(eye[2])],
        "facing": [yaw, 0],
        "centre": [960, 540],
        "frame_height": [1080],
        "radius": [4],
        "fov": [90],
        "points": [{"block": b, "pixel": p} for b, p in zip(blocks, pixels.tolist())],
    }
    result = client.post("/api/solve", json=request).get_json()
    best = result["candidates"][0]
    assert result["certain"], result["doubts"]
    assert best["chunk"] == [3, 5] and best["rms"] < 0.1
    assert (best["rotation"], best["mirror"]) == (orientation.rotation * 90, orientation.mirror)


@pytest.mark.needs_data
def test_blocks_that_show_the_side():
    # The hut's front has a fence in its left window only.
    template = load_template(DATA / "structure/swamp_hut/swamp_hut.nbt")
    assert _same_on_other_side([(1, 0, 2), (5, 0, 7)], template)
    assert not _same_on_other_side([(1, 0, 2), (2, 3, 2)], template)


@pytest.mark.needs_data
def test_only_what_looks_mirrored_can_be_mirrored(client):
    shown = {
        s: client.get(f"/api/template/{s}/{s}").get_json()["can_mirror"]
        for s in ("desert_pyramid", "jungle_temple", "swamp_hut")
    }
    assert shown == {"desert_pyramid": False, "jungle_temple": False, "swamp_hut": True}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"template": "../../truth"}, "template"),
        ({"matched": 1}, "matched"),
        ({"template": None}, "template"),
        ({"xyz": [1, 2]}, "xyz"),
        ({"xyz": [1, 2, "3"]}, "xyz"),
        ({"facing": [1, float("nan")]}, "facing"),
        ({"points": []}, "points"),
        ({"points": [3]}, "point"),
        ({"points": [{"block": [99, 0, 0], "pixel": [1, 1]}]}, "not in the template"),
        ({"radius": [500]}, "search distance"),
        ({"radius": [0.5]}, "search distance"),
        ({"frame_height": [0]}, "frame height"),
        ({"fov": [5]}, "FOV"),
        ({"fov": "90"}, "fov"),
    ],
)
def test_bad_input_gets_an_explanation(client, portal_request, change, message):
    reply = client.post("/api/solve", json=portal_request | change)
    assert reply.status_code == 400
    assert message in reply.get_json()["error"]


def test_a_given_fov_limits_the_search(client, portal_request):
    for fov, certain in ((90, True), (70, False)):
        request = portal_request | {"fov": [fov]}
        result = client.post("/api/solve", json=request).get_json()
        assert all(abs(c["fov"] - fov) <= 2.001 for c in result["candidates"])
        assert result["certain"] == certain


@pytest.fixture
def match_request(portal_request):
    types = ["chest", "obsidian", "obsidian", "gold_block", "gold_block", "obsidian", "obsidian"]
    pixels = [p["pixel"] for p in portal_request.pop("points")]
    del portal_request["template"]
    points = [{"type": t, "pixel": p} for t, p in zip(types, pixels)]
    return portal_request | {"structure": "ruined_portal", "points": points}


@pytest.mark.needs_data
def test_every_structure_has_block_types(client):
    for structure in ("ruined_portal", "shipwreck", "pillager_outpost", "village"):
        assert "chest" in client.get(f"/api/types/{structure}").get_json() or (
            structure == "village"
        )
    igloo = client.get("/api/types/igloo").get_json()
    assert "ice" in igloo and "oak_trapdoor" not in igloo
    pyramid = client.get("/api/types/desert_pyramid").get_json()
    assert "orange_terracotta" in pyramid and "sand" not in pyramid
    assert client.get("/api/types/jungle_temple").get_json() == ["cobblestone", "cobblestone_stairs"]
    assert "cauldron" in client.get("/api/types/swamp_hut").get_json()
    city = client.get("/api/types/ancient_city").get_json()
    assert "reinforced_deepslate" in city and "deepslate_bricks" in city
    assert "cracked_deepslate_bricks" not in city and "deepslate" not in city
    bastion = client.get("/api/types/bastion").get_json()
    assert "polished_blackstone_bricks" in bastion and "blackstone" in bastion
    assert not {"cracked_polished_blackstone_bricks", "gilded_blackstone", "lava"} & set(bastion)
    assert client.get("/api/types/mineshaft").status_code == 404


@pytest.mark.needs_data
def test_camps_are_grouped_by_biome(client):
    groups = [t["group"] for t in client.get("/api/templates").get_json()]
    assert groups.count("abandoned_camp/taiga") == 10
    taiga = client.get("/api/types/abandoned_camp/taiga").get_json()
    assert "straw_bed" in taiga and "spruce_fence" in taiga
    assert "grass_block" not in taiga and "cherry_fence" not in taiga
    assert client.get("/api/types/abandoned_camp").status_code == 404


def test_matching_portal_9(client, cases, match_request):
    result = client.post("/api/match", json=match_request).get_json()
    best = result["candidates"][0]
    assert result["certain"], result["doubts"]
    assert (best["template"], result["templates"]) == (PORTAL, [PORTAL])
    assert best["chunk"] == cases["portal_9"]["expect"]["chunk"]
    assert [p["block"] for p in best["points"]] == [
        p["block"] for p in cases["portal_9"]["points"]
    ]
    assert best["faces"]


@pytest.fixture
def portal_7_request(cases):
    case = cases["portal_7"]
    return {
        "template": "ruined_portal/portal_7",
        **f3_of(case),
        "centre": [960, 540],
        "frame_height": [1080],
        "radius": [16],
        "points": [{"block": p["block"], "pixel": p["pixel"]} for p in case["points"]],
    }


def test_a_matched_template_keeps_the_doubts_of_the_matcher(client, cases, portal_7_request):
    # Alone, this template looks certain. Compared with the others it is not.
    chosen = client.post("/api/solve", json=portal_7_request).get_json()
    assert chosen["certain"], chosen["doubts"]
    matched = client.post("/api/solve", json=portal_7_request | {"matched": True}).get_json()
    assert not matched["certain"]
    assert all("all templates" in doubt for doubt in matched["doubts"])
    assert matched["candidates"] == chosen["candidates"]
    assert matched["candidates"][0]["chunk"] == cases["portal_7"]["expect"]["chunk"]


def test_a_matched_template_can_be_certain(client, portal_request):
    # The same block twice must not make the matcher look for two of them.
    portal_request["points"].append(portal_request["points"][0])
    result = client.post("/api/solve", json=portal_request | {"matched": True}).get_json()
    assert result["certain"], result["doubts"]


def test_a_failed_comparison_is_a_doubt(client, portal_7_request, monkeypatch):
    def too_vague(**options):
        raise TooVague()

    monkeypatch.setattr("locator.app.match", too_vague)
    result = client.post("/api/solve", json=portal_7_request | {"matched": True}).get_json()
    assert not result["certain"]
    assert "too common" in result["doubts"][0]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"structure": "mineshaft"}, "structure"),
        ({"structure": None}, "structure"),
        ({"points": []}, "points"),
        ({"points": [3]}, "point"),
        ({"points": [{"type": "bell", "pixel": [1, 1]}]}, "block type"),
        ({"points": [{"type": ["chest"], "pixel": [1, 1]}]}, "block type"),
        ({"points": [{"type": "chest", "pixel": [1]}]}, "pixel"),
        ({"points": [{"type": "chest", "pixel": [1, 1]}] * 31}, "points"),
        ({"radius": [500]}, "search distance"),
    ],
)
def test_bad_match_input_gets_an_explanation(client, match_request, change, message):
    reply = client.post("/api/match", json=match_request | change)
    assert reply.status_code == 400
    assert message in reply.get_json()["error"]


@pytest.fixture
def outline_request(cases):
    return {
        **f3_of(cases["fov_block"]),
        "centre": [960, 540],
        "frame_height": [1080],
        "corners": [c["pixel"] for c in cases["fov_block"]["world_corners"]],
    }


def test_calibrating_screenshot_05(client, cases, outline_request):
    result = client.post("/api/calibrate", json=outline_request).get_json()
    assert result["doubts"] == []
    assert result["fov"] == pytest.approx(90, abs=1.5)
    x, y, z = cases["fov_block"]["world_corners"][1]["world"]
    assert result["block"] == [x, int(y), z]
    assert len(result["outline"]) == 4


@pytest.mark.parametrize("corners", [None, [], [[1, 2]] * 3, [[1, 2]] * 3 + [["a", 2]]])
def test_bad_corners_get_an_explanation(client, outline_request, corners):
    reply = client.post("/api/calibrate", json=outline_request | {"corners": corners})
    assert reply.status_code == 400
    assert "corner" in reply.get_json()["error"]


def test_reading_the_f3_text(client, root, cases):
    image = (root / "screenshots/10.png").read_bytes()
    result = client.post("/api/read", data=image).get_json()
    expected = f3_of(cases["portal_9"])
    assert result["problems"] == []
    assert result["xyz"] == pytest.approx(expected["xyz"], abs=0.002)
    assert result["facing"] == expected["facing"]


def test_reading_a_cropped_screenshot(client, root):
    image = Image.open(private(root / "screenshots/05.png")).crop((0, 0, 1920, 900))
    file = io.BytesIO()
    image.save(file, "PNG")
    result = client.post("/api/read", data=file.getvalue()).get_json()
    assert result["frame"]["size"] == [1920, 1080] and result["frame"]["problem"] is None
    assert result["frame"]["centre"] == pytest.approx([960, 540], abs=2)


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n broken"])
def test_unreadable_image_gets_an_explanation(client, data):
    reply = client.post("/api/read", data=data)
    assert reply.status_code == 400
    assert "image" in reply.get_json()["error"]


def test_other_host_names_are_refused(client):
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400


def test_fov_effects_change_the_searched_fov(client, portal_request):
    # The picture has FOV 90, which is a setting of 105 seen underwater.
    request = portal_request | {"fov": [105]}
    assert not client.post("/api/solve", json=request).get_json()["certain"]
    request["fov_effects"] = ["underwater"]
    assert client.post("/api/solve", json=request).get_json()["certain"]


@pytest.mark.parametrize(
    "effects, limits",
    [([], (60, 110)), (["sprinting"], (69, 126.5)), (["sprinting", "flying"], (75.9, 139.15))],
)
def test_fov_effects_count_without_a_fov(effects, limits):
    assert _read_fov_range({"fov_effects": effects}) == pytest.approx(limits)


@pytest.mark.parametrize(
    "fov, effects, limits",
    [
        (110, ["sprinting"], (124.5, 128.5)),
        (100, ["sprinting", "flying"], (124.5, 128.5)),
        # 26.4 stops at 135, older versions go on to 139.15.
        (110, ["sprinting", "flying"], (133, 141.15)),
        (110, ["sprinting", "flying", "underwater"], (135 * 6 / 7 - 2, 139.15 * 6 / 7 + 2)),
        # A measured FOV can be above the highest setting. Nothing raised it, so no cap.
        (130, [], (128, 132)),
    ],
)
def test_fast_fov_is_searched_with_and_without_the_cap(fov, effects, limits):
    body = {"fov": [fov], "fov_effects": effects}
    assert _read_fov_range(body) == pytest.approx(limits)


@pytest.mark.parametrize("effects", ["flying", ["swimming"], [["flying"]]])
def test_unknown_fov_effects_are_refused(client, portal_request, effects):
    reply = client.post("/api/solve", json=portal_request | {"fov_effects": effects})
    assert reply.status_code == 400 and "fov_effects" in reply.get_json()["error"]


def move_click(request, index, by):
    x, y = request["points"][index]["pixel"]
    request["points"][index] = request["points"][index] | {"pixel": [x + by, y]}


@pytest.mark.parametrize("matched", [False, True])
def test_a_misplaced_click_is_named(client, portal_request, matched):
    request = portal_request | {"matched": matched}
    move_click(request, 4, 60)
    assert not client.post("/api/solve", json=request).get_json()["certain"]
    # Only the click: the check must not hand out an answer.
    assert client.post("/api/check", json=request).get_json() == {"suspect": 4}


def test_two_misplaced_clicks_are_not_narrowed_down_to_one(client, portal_request):
    move_click(portal_request, 3, 90)
    move_click(portal_request, 0, -90)
    assert client.post("/api/check", json=portal_request).get_json() == {"suspect": None}


def test_the_bad_click_of_a_real_screenshot_is_named(client, cases):
    # Without click 4 the error nearly halves too, but the chunk is then wrong.
    case = cases["ship_view_2"]
    request = {
        "structure": "shipwreck",
        **f3_of(case),
        "centre": case["camera"]["centre"],
        "frame_height": [1440],
        "radius": [16],
        "points": [{"type": p["type"], "pixel": p["pixel"]} for p in case["points"]],
    }
    assert client.post("/api/check", json=request).get_json() == {"suspect": 6}


@pytest.mark.parametrize("count", [4, 21])
def test_too_few_or_too_many_clicks_are_not_checked(
    client, portal_request, count, monkeypatch
):
    monkeypatch.setattr("locator.app.solve", None)  # it would fail if it were used
    points = (portal_request["points"] * 3)[:count]
    reply = client.post("/api/check", json=portal_request | {"points": points})
    assert reply.get_json() == {"suspect": None}


@pytest.mark.parametrize(
    "change, message",
    [({"template": None}, "template"), ({"structure": "mineshaft"}, "structure")],
)
def test_bad_check_input_gets_an_explanation(client, portal_request, change, message):
    reply = client.post("/api/check", json=portal_request | change)
    assert reply.status_code == 400 and message in reply.get_json()["error"]


@pytest.mark.parametrize("other_side", [False, True])
@pytest.mark.needs_data
def test_solving_the_temple_from_faces_and_corners(client, other_side):
    template = load_template(DATA / "structure/jungle_temple/jungle_temple.nbt")
    width = template.size[0]
    placed = Candidate(
        (3, 5), 64, orientations(rules_for("jungle_temple", template.size))[1],
        fov_to_focal(90, 1080), 0, 0,
    )  # fmt: skip
    clicked = [
        ((0, 0, 14), (0, 1, 1)), ((11, 0, 14), (1, 1, 1)), ((10, 4, 13), (0.5, 0.5, 1)),
        ((9, 9, 12), (1, 1, 1)), ((2, 9, 12), (0, 1, 1)), ((11, 5, 10), (1, 0.5, 0.5)),
    ]  # fmt: skip
    eye = placed.world_points([width + 6, 4, 29])
    ahead = placed.world_points([width / 2, 4, 7.5]) - eye
    yaw = float(np.degrees(np.arctan2(-ahead[0], ahead[2])))
    camera = Camera(tuple(eye), yaw, 0, (960, 540))
    pixels = camera.project(
        placed.world_points([np.array(b) + s for b, s in clicked]), placed.focal
    )
    if other_side:
        clicked = [((width - 1 - x, y, z), (1 - a, b, c)) for (x, y, z), (a, b, c) in clicked]
    request = {
        "template": "jungle_temple/jungle_temple",
        "xyz": [float(eye[0]), float(eye[1] - EYE_HEIGHT), float(eye[2])],
        "facing": [yaw, 0],
        "centre": [960, 540],
        "frame_height": [1080],
        "radius": [4],
        "points": [
            {"block": b, "spot": s, "pixel": p} for (b, s), p in zip(clicked, pixels.tolist())
        ],
    }
    result = client.post("/api/solve", json=request).get_json()
    best = result["candidates"][0]
    assert result["certain"], result["doubts"]
    assert best["chunk"] == [3, 5] and best["rms"] < 0.1
    assert max(p["error"] for p in best["points"]) < 0.1


def test_the_matcher_ignores_corners(client, portal_request):
    # It would take the corner for a middle. Without it, 6 middles are left.
    points = portal_request["points"]
    index = next(i for i, p in enumerate(points) if p["block"] != [4, 1, 0])
    points[index] = points[index] | {"spot": [0, 0, 0]}
    result = client.post("/api/solve", json=portal_request | {"matched": True}).get_json()
    assert not any("different blocks" in doubt for doubt in result["doubts"])
    other = next(i for i, p in enumerate(points) if i != index and p["block"] != [4, 1, 0])
    points[other] = points[other] | {"spot": [0, 0, 0]}
    result = client.post("/api/solve", json=portal_request | {"matched": True}).get_json()
    assert any("only 5 different blocks, need 6" in doubt for doubt in result["doubts"])


@pytest.mark.parametrize("spot", [None, [0, 0], [0.3, 0, 0], [0, 0.5, 0], [0, 0, 0]])
def test_spots_that_a_block_lacks_are_refused(client, portal_request, spot):
    portal_request["points"][0]["spot"] = spot  # a chest, which has only a middle
    reply = client.post("/api/solve", json=portal_request)
    assert reply.status_code == 400 and "spot" in reply.get_json()["error"]
