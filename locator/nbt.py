"""Read Minecraft structure templates (.nbt files)."""

import gzip
import struct
from dataclasses import dataclass, field
from pathlib import Path

_NUMBERS = {1: ">b", 2: ">h", 3: ">i", 4: ">q", 5: ">f", 6: ">d"}
_ARRAYS = {7: "b", 11: "i", 12: "q"}
_STRING, _LIST, _COMPOUND = 8, 9, 10


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def unpack(self, fmt):
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return values

    def number(self, fmt):
        return self.unpack(fmt)[0]

    def string(self):
        length = self.number(">H")
        raw = self.unpack(f">{length}s")[0]
        return raw.decode("utf-8", "replace")

    def payload(self, tag):
        if tag in _NUMBERS:
            return self.number(_NUMBERS[tag])
        if tag in _ARRAYS:
            length = self.number(">i")
            return list(self.unpack(f">{length}{_ARRAYS[tag]}"))
        if tag == _STRING:
            return self.string()
        if tag == _LIST:
            item_tag = self.number(">b")
            length = self.number(">i")
            return [self.payload(item_tag) for _ in range(length)]
        if tag == _COMPOUND:
            result = {}
            while item_tag := self.number(">b"):
                name = self.string()
                result[name] = self.payload(item_tag)
            return result
        raise ValueError(f"unknown NBT tag {tag} at byte {self.pos}")


def parse_nbt(data):
    """Parse NBT bytes, gzipped or not, and return the root compound as a dict."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    reader = _Reader(data)
    try:
        if reader.number(">b") != _COMPOUND:
            raise ValueError("not an NBT file: the root is not a compound")
        reader.string()  # root name, always empty in templates
        return reader.payload(_COMPOUND)
    except struct.error as error:
        raise ValueError(f"NBT data is cut short: {error}") from error


@dataclass(frozen=True)
class Block:
    pos: tuple[int, int, int]
    name: str  # without the "minecraft:" prefix
    properties: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Template:
    size: tuple[int, int, int]
    blocks: dict[tuple[int, int, int], Block]  # keyed by position; includes air


def load_template(path):
    """Load a template. If it has several palettes (wood variants), use the first."""
    root = parse_nbt(Path(path).read_bytes())
    palette = root["palette"] if "palette" in root else root["palettes"][0]
    blocks = {}
    for entry in root["blocks"]:
        state = palette[entry["state"]]
        pos = tuple(entry["pos"])
        # Minecraft 26.3 renamed "Name" to "id" and "Properties" to "properties".
        name = state["id"] if "id" in state else state["Name"]
        properties = state.get("properties", state.get("Properties", {}))
        blocks[pos] = Block(pos, name.removeprefix("minecraft:"), properties)
    return Template(tuple(root["size"]), blocks)
