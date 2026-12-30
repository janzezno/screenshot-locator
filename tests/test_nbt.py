import struct

import pytest

from locator.nbt import Block, load_template, parse_nbt


def _nbt(value):
    """Tag number and bytes of a value: int, str, list or dict."""
    if isinstance(value, int):
        return 3, struct.pack(">i", value)
    if isinstance(value, str):
        return 8, struct.pack(">H", len(value)) + value.encode()
    if isinstance(value, list):
        items = [_nbt(item) for item in value]
        return 9, struct.pack(">bi", items[0][0], len(items)) + b"".join(raw for _, raw in items)
    parts = []
    for name, item in value.items():
        tag, raw = _nbt(item)
        parts.append(struct.pack(">b", tag) + _nbt(name)[1] + raw)
    return 10, b"".join(parts) + b"\0"


@pytest.mark.parametrize("name, properties", [("Name", "Properties"), ("id", "properties")])
@pytest.mark.parametrize("several", [False, True])
def test_palettes_from_before_and_after_26_3(tmp_path, name, properties, several):
    palette = [{name: "minecraft:stone"}, {name: "minecraft:oak_stairs", properties: {"facing": "east"}}]
    root = {
        "size": [2, 1, 1],
        "blocks": [{"pos": [0, 0, 0], "state": 0}, {"pos": [1, 0, 0], "state": 1}],
    }
    root |= {"palettes": [palette, palette[::-1]]} if several else {"palette": palette}
    path = tmp_path / "made_up.nbt"
    path.write_bytes(b"\x0a\0\0" + _nbt(root)[1])
    assert load_template(path).blocks == {
        (0, 0, 0): Block((0, 0, 0), "stone"),
        (1, 0, 0): Block((1, 0, 0), "oak_stairs", {"facing": "east"}),
    }


def test_portal_9_has_the_blocks_labelled_in_the_screenshot(root, cases):
    case = cases["portal_9"]
    template = load_template(root / case["template"])
    names = {p["what"]: template.blocks[tuple(p["block"])].name for p in case["points"]}
    assert names["chest"] == "chest"
    assert names["lower gold block"] == names["upper gold block"] == "gold_block"
    obsidian = {"obsidian", "crying_obsidian"}
    for what in ("obsidian stub", "crying obsidian", "end of the arm", "pillar"):
        assert names[what] in obsidian


def test_village_bell(root, cases):
    case = cases["savanna_village"]
    template = load_template(root / case["template"])
    bells = [pos for pos, block in template.blocks.items() if block.name == "bell"]
    assert bells == [tuple(case["points"][0]["block"])]


@pytest.mark.needs_data
def test_every_template_loads_with_blocks_inside_its_size(root):
    paths = sorted((root / "data/structure").rglob("*.nbt"))
    assert paths
    for path in paths:
        template = load_template(path)
        for pos in template.blocks:
            assert all(0 <= p < s for p, s in zip(pos, template.size)), (path, pos)


@pytest.mark.parametrize("data", [b"", b"\x0a\x00", b"\x08\x00\x00"])
def test_bad_data_is_a_value_error(data):
    with pytest.raises(ValueError):
        parse_nbt(data)
