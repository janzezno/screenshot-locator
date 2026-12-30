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

    def run(*args, folder=game):
        env = {**os.environ, "MINECRAFT_DIR": str(folder), "LOCALAPPDATA": str(tmp_path)}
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


FLATPAK = "home/.var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher"
MAC = "home/Library/Application Support"


@pytest.mark.parametrize(
    "system, folders",
    [
        ("linux", ["home/.minecraft", "home/.local/share/PrismLauncher", FLATPAK]),
        ("win32", ["roaming/.minecraft", "roaming/PrismLauncher"]),
        ("darwin", [f"{MAC}/minecraft", f"{MAC}/PrismLauncher"]),
    ],
)
def test_game_folders(monkeypatch, tmp_path, system, folders):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(tool.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.delenv("MINECRAFT_DIR", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert tool.game_folders() == [tmp_path / folder for folder in folders]
    monkeypatch.setenv("MINECRAFT_DIR", str(tmp_path / "other"))
    assert tool.game_folders() == [tmp_path / "other"]


def add_prism_version(folder, version, libraries=()):
    """A made-up version as Prism Launcher stores it. Returns its jar."""
    jar = folder / f"libraries/com/mojang/minecraft/{version}/minecraft-{version}-client.jar"
    jar.parent.mkdir(parents=True)
    with zipfile.ZipFile(jar, "w") as files:
        files.writestr("data/minecraft/structure/from.nbt", f"prism {version}")
    about = {
        "compatibleJavaName": JAVA,
        "compatibleJavaMajors": [25],
        "libraries": [{"name": name} for name in libraries],
    }
    (folder / "meta/net.minecraft").mkdir(parents=True, exist_ok=True)
    (folder / f"meta/net.minecraft/{version}.json").write_text(json.dumps(about))
    return jar


def test_only_prism_launcher(get_data, tmp_path):
    for version in ("1.21.11", "26.3", "26.12"):
        add_prism_version(tmp_path / "prism", version)
    result, output = get_data(folder=tmp_path / "prism")
    assert (output / "structure/from.nbt").read_text() == "prism 26.12"
    assert "JDK 25" in result.stderr  # read from Prism's own description
    assert "The rest works" in result.stderr


def test_newest_release_of_both_launchers(tmp_path):
    official, prism = tmp_path / "official", tmp_path / "prism"
    (official / "versions/26.10").mkdir(parents=True)
    (official / "versions/26.10/26.10.jar").touch()
    add_prism_version(prism, "26.9")
    assert tool.newest_release(tool.installed([official, prism])) == "26.10"
    jar = add_prism_version(prism, "26.11")
    games = tool.installed([official, prism, tmp_path / "missing"])
    assert tool.newest_release(games) == "26.11"
    assert ("26.11", prism, jar) in games


STORE = "local/Packages/Microsoft.4297127D64EC6_8wekyb3d8bbwe/LocalCache/Local/runtime"


@pytest.mark.parametrize(
    "system, path",
    [
        ("linux", f"game/runtime/{JAVA}/linux/{JAVA}/bin/java"),
        ("win32", f"game/runtime/{JAVA}/windows-x64/{JAVA}/bin/java.exe"),
        ("win32", f"{STORE}/{JAVA}/windows-x64/{JAVA}/bin/java.exe"),
        ("darwin", f"game/runtime/{JAVA}/mac-os-arm64/{JAVA}/jre.bundle/Contents/Home/bin/java"),
        ("linux", f"prism/java/{JAVA}/bin/java"),
        ("win32", f"prism/java/{JAVA}/bin/java.exe"),
    ],
)
def test_game_java(monkeypatch, tmp_path, system, path):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    # Another version's Java, which comes last in the alphabet
    for name in (path, path.replace(JAVA, "java-runtime-zeta")):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).touch()
    folders = [tmp_path / "game", tmp_path / "prism"]
    assert tool.game_java(folders, JAVA) == tmp_path / path
    assert tool.game_java(folders, "java-runtime-alpha") is None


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
    jar = game / "versions/26.2/26.2.jar"
    tool.extract_structures([game], "26.2", game, jar, tmp_path / "structure")
    [[java, _, class_path, _, output]] = commands
    assert java == "my-java"
    jars = [game / "versions/26.2/26.2.jar", game / "libraries/a/1/a-1.jar"]
    assert class_path.split(os.pathsep) == [str(jar) for jar in jars]
    assert output == tmp_path / "structure"


def test_libraries_of_prism_launcher(monkeypatch, tmp_path):
    names = ["org.a.b:lib:1.0", "org.a.b:lib:1.0:linux-x86_64", "mac:mac:1"]
    jar = add_prism_version(tmp_path, "26.2", names)
    folder = tmp_path / "libraries/org/a/b/lib/1.0"
    folder.mkdir(parents=True)
    libraries = [folder / "lib-1.0.jar", folder / "lib-1.0-linux-x86_64.jar"]
    for library in libraries:
        library.touch()
    monkeypatch.setenv("GAME_JAVA", "my-java")
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, **options: commands.append(command))
    tool.extract_structures([tmp_path], "26.2", tmp_path, jar, tmp_path / "structure")
    assert commands[0][2].split(os.pathsep) == [str(path) for path in (jar, *libraries)]
