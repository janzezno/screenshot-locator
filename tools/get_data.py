"""Fill data/ from your own copy of Minecraft: structure templates and placement rules.

Needs version 26.2 installed by the official launcher. Set MINECRAFT_DIR if the game is
not in ~/.minecraft. These are Mojang's files, so don't publish them.
"""

import os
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


def main():
    game = Path(os.environ.get("MINECRAFT_DIR") or Path.home() / ".minecraft")
    jar = game / "versions/26.2/26.2.jar"
    if not jar.exists():
        sys.exit(f"{jar} not found. Install Minecraft 26.2, or set MINECRAFT_DIR.")
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    count = 0
    with zipfile.ZipFile(jar) as files:
        for name in files.namelist():
            for source, folder in FOLDERS.items():
                if name.startswith(source) and not name.endswith("/"):
                    path = output / folder / name.removeprefix(source)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(files.read(name))
                    count += 1
    print(f"{count} files copied to {output}", flush=True)
    # The game builds these in code, so they are not in the jar.
    script = ROOT / "tools/extract_structures.sh"
    try:
        subprocess.run(["bash", script, output / "structure"], check=True)
    except (OSError, subprocess.CalledProcessError):
        sys.exit("The desert pyramid, jungle temple and swamp hut could not be made. The rest works.")


if __name__ == "__main__":
    main()
