import os
import subprocess
import sys
import zipfile

import pytest


@pytest.fixture
def get_data(root, tmp_path):
    """Run tools/get_data.py on a made-up game folder without Java."""
    game, output = tmp_path / "game", tmp_path / "data"
    for version in ("1.21.11", "26.2", "26.9.1", "26.10", "26.11-snapshot-2"):
        folder = game / "versions" / version
        folder.mkdir(parents=True)
        with zipfile.ZipFile(folder / f"{version}.jar", "w") as jar:
            jar.writestr("data/minecraft/structure/from.nbt", version)
    (game / "versions/27.1").mkdir()  # never started, so without a jar

    def run(*args):
        env = {**os.environ, "MINECRAFT_DIR": str(game), "GAME_JAVA": "false"}
        command = [sys.executable, root / "tools/get_data.py", output, *args]
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        return result, output

    return run


@pytest.mark.parametrize(
    "args, version",
    [
        ([], "26.10"),
        (["--version", "26.2"], "26.2"),
        (["--version", "26.11-snapshot-2"], "26.11-snapshot-2"),
    ],
)
def test_version_that_is_used(get_data, args, version):
    result, output = get_data(*args)
    assert (output / "structure/from.nbt").read_text() == version
    assert (output / "version.txt").read_text() == version + "\n"
    assert "The rest works" in result.stderr  # Java is missing here


def test_version_that_is_not_installed(get_data):
    result, output = get_data("--version", "27.1")
    assert result.returncode == 1
    assert "Install Minecraft 27.1" in result.stderr
    assert not output.exists()
