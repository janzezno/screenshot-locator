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


def pytest_sessionstart(session):
    if not (ROOT / "data/structure_set").exists():
        pytest.exit("data/ is missing: run python3 tools/get_data.py first", returncode=1)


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
