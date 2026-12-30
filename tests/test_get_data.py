import json
import os
import subprocess
import sys
import zipfile

import pytest

from tools import get_data as tool

JAVA = "java-runtime-epsilon"


@pytest.fixture
def get_data(root, tmp_path):
    """Run tools/get_data.py on a made-up game folder without Java."""
    game, output = tmp_path / "game", tmp_path / "data"
    for version in ("1.21.11", "26.2", "26.9.1", "26.10", "26.11-snapshot-2"):
        folder = game / "versions" / version
        folder.mkdir(parents=True)
        with zipfile.ZipFile(folder / f"{version}.jar", "w") as jar:
            jar.writestr("data/minecraft/structure/from.nbt", version)
        about = {"javaVersion": {"component": JAVA, "majorVersion": 25}, "libraries": []}
        (folder / f"{version}.json").write_text(json.dumps(about))
    (game / "versions/27.1").mkdir()  # never started, so without a jar

    def run(*args):
        env = {**os.environ, "MINECRAFT_DIR": str(game), "LOCALAPPDATA": str(tmp_path)}
        env.pop("GAME_JAVA", None)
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
    assert result.returncode == 1  # Java is missing here
    assert f"Start Minecraft {version} once" in result.stderr
    assert "The rest works" in result.stderr


def test_version_that_is_not_installed(get_data):
    result, output = get_data("--version", "27.1")
    assert result.returncode == 1
    assert "Install Minecraft 27.1" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    "system, folder",
    [
        ("linux", "home/.minecraft"),
        ("win32", "roaming/.minecraft"),
        ("darwin", "home/Library/Application Support/minecraft"),
    ],
)
def test_game_folder(monkeypatch, tmp_path, system, folder):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(tool.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.delenv("MINECRAFT_DIR", raising=False)
    assert tool.game_folder() == tmp_path / folder
    monkeypatch.setenv("MINECRAFT_DIR", str(tmp_path / "other"))
    assert tool.game_folder() == tmp_path / "other"


STORE = "local/Packages/Microsoft.4297127D64EC6_8wekyb3d8bbwe/LocalCache/Local/runtime"


@pytest.mark.parametrize(
    "system, path",
    [
        ("linux", f"game/runtime/{JAVA}/linux/{JAVA}/bin/java"),
        ("win32", f"game/runtime/{JAVA}/windows-x64/{JAVA}/bin/java.exe"),
        ("win32", f"{STORE}/{JAVA}/windows-x64/{JAVA}/bin/java.exe"),
        ("darwin", f"game/runtime/{JAVA}/mac-os-arm64/{JAVA}/jre.bundle/Contents/Home/bin/java"),
    ],
)
def test_game_java(monkeypatch, tmp_path, system, path):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    # Another version's Java, which comes last in the alphabet
    for name in (path, path.replace(JAVA, "java-runtime-zeta")):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).touch()
    assert tool.game_java(tmp_path / "game", JAVA) == tmp_path / path
    assert tool.game_java(tmp_path / "game", "java-runtime-alpha") is None


def test_only_installed_libraries_of_the_version(monkeypatch, tmp_path):
    game = tmp_path / "game"
    (game / "versions/26.2").mkdir(parents=True)
    paths = ["a/1/a-1.jar", "mac/1/mac-1.jar"]
    libraries = [{"downloads": {"artifact": {"path": path}}} for path in paths]
    about = {"javaVersion": {"component": JAVA, "majorVersion": 25}, "libraries": libraries}
    (game / "versions/26.2/26.2.json").write_text(json.dumps(about))
    for name in ("a/1/a-1.jar", "a/2/a-2.jar"):  # version 2 belongs to another release
        (game / "libraries" / name).parent.mkdir(parents=True)
        (game / "libraries" / name).touch()
    monkeypatch.setenv("GAME_JAVA", "my-java")
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, **options: commands.append(command))
    tool.extract_structures(game, "26.2", tmp_path / "structure")
    [[java, _, class_path, _, output]] = commands
    assert java == "my-java"
    jars = [game / "versions/26.2/26.2.jar", game / "libraries/a/1/a-1.jar"]
    assert class_path.split(os.pathsep) == [str(jar) for jar in jars]
    assert output == tmp_path / "structure"
