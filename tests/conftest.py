import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator.camera import Camera  # noqa: E402


def camera_of(case):
    c = case["camera"]
    return Camera((c["x"], c["eye_y"], c["z"]), c["yaw"], c["pitch"])


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def cases():
    data = json.loads((ROOT / "truth.json").read_text())
    return {case["id"]: case for case in data["cases"]}
