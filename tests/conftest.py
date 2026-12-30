import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def cases():
    data = json.loads((ROOT / "truth.json").read_text())
    return {case["id"]: case for case in data["cases"]}
