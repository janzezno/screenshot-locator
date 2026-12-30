"""Fill data/ from your own copy of Minecraft: structure templates and placement rules.

Needs version 26.1 or newer, installed by the official launcher. Takes the newest installed
release, or the one named with --version. Set MINECRAFT_DIR if the game is not in
~/.minecraft. These are Mojang's files, so don't publish them.
"""

import argparse
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Folder in the jar: folder in data/.
FOLDERS = {
    "data/minecraft/structure/": "structure",
    "data/minecraft/worldgen/structure_set/": "structure_set",
    "data/minecraft/worldgen/template_pool/": "template_pool",
}
# Older jars have obfuscated code names, which extract_structures.sh can't use.
OLDEST = (26, 1)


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
    game = Path(os.environ.get("MINECRAFT_DIR") or Path.home() / ".minecraft")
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
    script = ROOT / "tools/extract_structures.sh"
    try:
        subprocess.run(["bash", script, version, output / "structure"], check=True)
    except (OSError, subprocess.CalledProcessError):
        sys.exit("The desert pyramid, jungle temple and swamp hut could not be made. The rest works.")


if __name__ == "__main__":
    main()
