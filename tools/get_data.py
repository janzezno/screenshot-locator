"""Fill data/ from your own copy of Minecraft: structure templates and placement rules.

Needs version 26.1 or newer, installed by the official launcher. Takes the newest installed
release, or the one named with --version. Set MINECRAFT_DIR if the game is not in its usual
folder, and GAME_JAVA if its Java is not found. These are Mojang's files, so don't publish them.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Folder in the jar: folder in data/.
FOLDERS = {
    "data/minecraft/structure/": "structure",
    "data/minecraft/worldgen/structure_set/": "structure_set",
    "data/minecraft/worldgen/template_pool/": "template_pool",
}
# Older jars have obfuscated code names, which ExtractStructure.java can't use.
OLDEST = (26, 1)


def game_folder():
    """Where the official launcher keeps the game on this system."""
    if folder := os.environ.get("MINECRAFT_DIR"):
        return Path(folder).absolute()
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / ".minecraft"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/minecraft"
    return Path.home() / ".minecraft"


def game_java(game, component):
    """The Java that the launcher downloaded under this name, or None."""
    folders = [game / "runtime"]
    if sys.platform == "win32":
        # The launcher from the Microsoft Store has its own place.
        store = "Packages/Microsoft.4297127D64EC6_8wekyb3d8bbwe/LocalCache/Local/runtime"
        folders.append(Path(os.environ["LOCALAPPDATA"]) / store)
    program = "java.exe" if sys.platform == "win32" else "java"
    for folder in folders:
        # The middle folder is the system. On a Mac with both, the last one is arm64.
        if found := sorted(folder.glob(f"{component}/*/{component}/**/bin/{program}")):
            return found[-1]
    return None


def extract_structures(game, version, output):
    """Make the templates of the structures that the game builds in code.

    Runs ExtractStructure.java with the game's own Java and libraries.
    """
    folder = game / "versions" / version
    about = json.loads((folder / f"{version}.json").read_text(encoding="utf-8"))
    java = os.environ.get("GAME_JAVA") or game_java(game, about["javaVersion"]["component"])
    if not java:
        needed = about["javaVersion"]["majorVersion"]
        raise FileNotFoundError(
            f"The game's Java was not found. Start Minecraft {version} once, "
            f"or set GAME_JAVA to the java program of a JDK {needed}."
        )
    # The list has the libraries of every system. Only those for this one are installed.
    paths = [library["downloads"]["artifact"]["path"] for library in about["libraries"]]
    jars = [jar for path in paths if (jar := game / "libraries" / path).exists()]
    class_path = os.pathsep.join(map(str, [folder / f"{version}.jar", *jars]))
    source = ROOT / "tools/ExtractStructure.java"
    # The game writes a log folder where it runs.
    with tempfile.TemporaryDirectory() as work:
        command = [java, "-cp", class_path, source, output.absolute()]
        subprocess.run(command, cwd=work, check=True)


def newest_release(game):
    """The newest installed release from OLDEST on, or None. Snapshots don't count."""
    releases = []
    for jar in game.glob("versions/*/*.jar"):
        name = jar.stem
        if name == jar.parent.name and re.fullmatch(r"\d+(\.\d+)+", name):
            number = tuple(int(part) for part in name.split("."))
            if number >= OLDEST:
                releases.append((number, name))
    return max(releases)[1] if releases else None


def main():
    parser = argparse.ArgumentParser(description="Fill data/ from your own copy of Minecraft.")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "data")
    parser.add_argument("--version", help="for example 26.2; default: the newest installed release")
    args = parser.parse_args()
    output = args.output
    game = game_folder()
    version = args.version or newest_release(game)
    if not version:
        sys.exit(f"No release from 26.1 on in {game}. Install one, or set MINECRAFT_DIR.")
    jar = game / "versions" / version / f"{version}.jar"
    if not jar.exists():
        sys.exit(f"{jar} not found. Install Minecraft {version}, or set MINECRAFT_DIR.")
    print(f"Minecraft {version}", flush=True)
    count = 0
    with zipfile.ZipFile(jar) as files:
        for name in files.namelist():
            for source, folder in FOLDERS.items():
                if name.startswith(source) and not name.endswith("/"):
                    path = output / folder / name.removeprefix(source)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(files.read(name))
                    count += 1
    if not count:
        sys.exit(f"{jar} has no structure files in the expected folders.")
    (output / "version.txt").write_text(version + "\n")
    print(f"{count} files copied to {output}", flush=True)
    # The game builds these in code, so they are not in the jar.
    try:
        extract_structures(game, version, output / "structure")
    except (OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit("The desert pyramid, jungle temple and swamp hut could not be made. The rest works.")


if __name__ == "__main__":
    main()
