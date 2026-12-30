"""Fill data/ from your own copy of Minecraft: structure templates and placement rules.

Needs version 26.1 or newer, installed by the official launcher or Prism Launcher. Takes the
newest installed release, or the one named with --version. Set MINECRAFT_DIR if the launcher's
folder is not in its usual place, and GAME_JAVA if the game's Java is not found. These are
Mojang's files, so don't publish them.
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


def game_folders():
    """Where the official launcher and Prism Launcher keep the game on this system."""
    if folder := os.environ.get("MINECRAFT_DIR"):
        return [Path(folder).absolute()]
    if sys.platform == "win32":
        roaming = Path(os.environ["APPDATA"])
        return [roaming / ".minecraft", roaming / "PrismLauncher"]
    if sys.platform == "darwin":
        support = Path.home() / "Library/Application Support"
        return [support / "minecraft", support / "PrismLauncher"]
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    flatpak = ".var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher"
    return [Path.home() / ".minecraft", data / "PrismLauncher", Path.home() / flatpak]


def installed(folders):
    """(version, launcher folder, jar) of each installed version, snapshots included."""
    found = []
    for folder in folders:
        for jar in folder.glob("versions/*/*.jar"):
            if jar.stem == jar.parent.name:
                found.append((jar.stem, folder, jar))
        for jar in folder.glob("libraries/com/mojang/minecraft/*/minecraft-*-client.jar"):
            if jar.name == f"minecraft-{jar.parent.name}-client.jar":  # Prism Launcher
                found.append((jar.parent.name, folder, jar))
    return found


def newest_release(games):
    """The newest release from OLDEST on in the `installed` list, or None."""
    releases = []
    for name, *_ in games:
        if re.fullmatch(r"\d+(\.\d+)+", name):
            number = tuple(int(part) for part in name.split("."))
            if number >= OLDEST:
                releases.append((number, name))
    return max(releases)[1] if releases else None


def game_java(folders, component):
    """The Java that a launcher downloaded under this name, or None."""
    program = "java.exe" if sys.platform == "win32" else "java"
    # The middle folder is the system. On a Mac with both, the last one is arm64.
    official = f"{component}/*/{component}/**/bin/{program}"
    places = []
    for folder in folders:
        places.append((folder / "runtime", official))
        places.append((folder / "java", f"{component}/**/bin/{program}"))  # Prism Launcher
    if sys.platform == "win32":
        # The launcher from the Microsoft Store has its own place.
        store = "Packages/Microsoft.4297127D64EC6_8wekyb3d8bbwe/LocalCache/Local/runtime"
        places.append((Path(os.environ["LOCALAPPDATA"]) / store, official))
    for folder, pattern in places:
        if found := sorted(folder.glob(pattern)):
            return found[-1]
    return None


def library_path(name):
    """Path of a library from its name, such as org.joml:joml:1.10.9 or a:b:1:linux."""
    group, artifact, version, *classifier = name.split(":")
    file = "-".join([artifact, version, *classifier])
    return f"{group.replace('.', '/')}/{artifact}/{version}/{file}.jar"


def read_about(folder, version):
    """The Java name, Java version and library paths that a launcher lists for a version."""
    official = folder / "versions" / version / f"{version}.json"
    if official.exists():
        about = json.loads(official.read_text(encoding="utf-8"))
        java = about["javaVersion"]
        paths = [library["downloads"]["artifact"]["path"] for library in about["libraries"]]
        return java["component"], java["majorVersion"], paths
    prism = folder / "meta/net.minecraft" / f"{version}.json"
    about = json.loads(prism.read_text(encoding="utf-8"))
    paths = [library_path(library["name"]) for library in about["libraries"]]
    return about["compatibleJavaName"], about["compatibleJavaMajors"][0], paths


def extract_structures(folders, version, folder, jar, output):
    """Make the templates of the structures that the game builds in code.

    Runs ExtractStructure.java with the game's own Java and libraries. The Java may come
    from any launcher in `folders`.
    """
    component, needed, paths = read_about(folder, version)
    java = os.environ.get("GAME_JAVA") or game_java(folders, component)
    if not java:
        raise FileNotFoundError(
            f"The game's Java was not found. Start Minecraft {version} once, "
            f"or set GAME_JAVA to the java program of a JDK {needed}."
        )
    # The list has the libraries of every system. Only those for this one are installed.
    libraries = [path for name in paths if (path := folder / "libraries" / name).exists()]
    class_path = os.pathsep.join(map(str, [jar, *libraries]))
    source = ROOT / "tools/ExtractStructure.java"
    # The game writes a log folder where it runs.
    with tempfile.TemporaryDirectory() as work:
        command = [java, "-cp", class_path, source, output.absolute()]
        subprocess.run(command, cwd=work, check=True)


def main():
    parser = argparse.ArgumentParser(description="Fill data/ from your own copy of Minecraft.")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "data")
    parser.add_argument("--version", help="for example 26.2; default: the newest installed release")
    args = parser.parse_args()
    output = args.output
    folders = game_folders()
    games = installed(folders)
    version = args.version or newest_release(games)
    looked = "\n".join(f"  {folder}" for folder in folders)
    if not version:
        sys.exit(f"No release from 26.1 on in:\n{looked}\nInstall one, or set MINECRAFT_DIR.")
    # The same version in both launchers is the same file, so the first one will do.
    match = next((game for game in games if game[0] == version), None)
    if not match:
        sys.exit(
            f"Minecraft {version} not found in:\n{looked}\n"
            f"Install Minecraft {version}, or set MINECRAFT_DIR."
        )
    _, folder, jar = match
    print(f"Minecraft {version} from {folder}", flush=True)
    count = 0
    with zipfile.ZipFile(jar) as files:
        for name in files.namelist():
            for source, target in FOLDERS.items():
                if name.startswith(source) and not name.endswith("/"):
                    path = output / target / name.removeprefix(source)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(files.read(name))
                    count += 1
    if not count:
        sys.exit(f"{jar} has no structure files in the expected folders.")
    (output / "version.txt").write_text(version + "\n")
    print(f"{count} files copied to {output}", flush=True)
    # The game builds these in code, so they are not in the jar.
    try:
        extract_structures(folders, version, folder, jar, output / "structure")
    except (OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit("The desert pyramid, jungle temple and swamp hut could not be made. The rest works.")


if __name__ == "__main__":
    main()
