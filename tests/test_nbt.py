import pytest

from locator.nbt import load_template, parse_nbt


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
