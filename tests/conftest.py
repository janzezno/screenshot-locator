import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator.camera import EYE_HEIGHT, Camera  # noqa: E402


def camera_of(case):
    c = case["camera"]
    centre = tuple(c.get("centre", (960, 540)))
    return Camera((c["x"], c["eye_y"], c["z"]), c["yaw"], c["pitch"], centre)


def f3_of(case):
    """The F3 values of a case. They stay in truth.json, which is not committed."""
    c = case["camera"]
    return {
        "xyz": [c["x"], round(c["eye_y"] - EYE_HEIGHT, 5), c["z"]],
        "facing": [c["yaw"], c["pitch"]],
    }


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_data: uses Mojang's files in data/")


def pytest_collection_modifyitems(items):
    if not (ROOT / "data/structure_set").exists():
        skip = pytest.mark.skip(reason="data/ is missing: run tools/get_data.py")
        for item in items:
            if item.get_closest_marker("needs_data"):
                item.add_marker(skip)


def private(path):
    """A file with real coordinates. Those are not published, so their tests are skipped."""
    if not path.exists():
        pytest.skip(f"{path.name} is not published")
    return path


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def cases():
    data = json.loads(private(ROOT / "truth.json").read_text())
    return {case["id"]: case for case in data["cases"]}
