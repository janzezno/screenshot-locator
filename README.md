# Screenshot Locator

Find the exact chunk of a Minecraft structure from one screenshot with the F3 screen open.

You click a few blocks of the structure in the screenshot and say which blocks they are. The tool then tries every chunk, rotation and height that the game allows and shows the ones that fit. If another place fits almost as well, it says "not certain" instead of guessing. With several structures from the same world, it can also find the world seed.

![A ruined portal in a screenshot, with the clicked corners, the outlines of the solved structure and its chunk drawn over it](docs/solved.png)

*Eight clicked corners were enough here. The player stands in chunk 20, -20; the portal starts in chunk 21, -19.*

It runs as a web page on your own computer, on Windows, macOS and Linux. Screenshots are not uploaded anywhere.

**Supported structures:** ruined portals, shipwrecks, villages (the town centre), pillager outposts, igloos, desert pyramids, jungle temples, swamp huts, abandoned camps (the tent), ancient cities (the city centre with the big frame) and bastions (a few fixed pieces, see [Limits](#limits)).

## Setup

Whatever your system, you need Minecraft Java **26.1 or newer**, installed by the official launcher or [Prism Launcher](https://prismlauncher.org) and started once. The tool copies the structure files from it. Your screenshots can come from [older versions](#minecraft-versions) and from any launcher.

Then follow the steps for your system: [Linux/macOS](#linuxmacos) or [Windows](#windows).

### Linux/macOS

1. Install Python 3.12 or newer, `git` and a C compiler:

   | System | What to do |
   |---|---|
   | Debian, Ubuntu, Mint | `sudo apt install python3 python3-venv git gcc` |
   | Fedora | `sudo dnf install python3 git gcc` |
   | Arch | `sudo pacman -S --needed python git gcc` |
   | macOS | Install [Python](https://www.python.org/downloads/), then run `xcode-select --install` and wait until it is finished |

   `python3 --version` shows your version. Older Linux releases can have an older Python, and the one that comes with Apple's tools is too old.

2. Download and set up the tool:

   ```sh
   git clone https://github.com/janzezno/screenshot-locator.git
   cd screenshot-locator
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python tools/get_data.py
   ```

3. Start it:

   ```sh
   .venv/bin/python -m locator.app
   ```

4. Open http://127.0.0.1:5000 in your browser.

The automatic tests pass on macOS, but nobody has tried it there with a real game yet.

### Windows

1. Install [Python](https://www.python.org/downloads/) 3.12 or newer. If the installer shows **Add python.exe to PATH**, tick it.
2. [Download this project as a ZIP](https://github.com/janzezno/screenshot-locator/archive/refs/heads/main.zip) and extract it.
3. Open the extracted folder, the one that contains `requirements.txt`. Right-click an empty spot in it and choose **Open in Terminal**.
4. Run these commands one by one:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\python tools\get_data.py
   ```

5. Start the tool:

   ```powershell
   .venv\Scripts\python -m locator.app
   ```

6. Open http://127.0.0.1:5000 in your browser.

### Stop it and start it again

Keep the terminal open while you use the page. To stop the tool, press Ctrl+C in the terminal.

Next time, open a terminal in the project folder and run only the start command:

Linux/macOS:

```sh
.venv/bin/python -m locator.app
```

Windows:

```powershell
.venv\Scripts\python -m locator.app
```

### C compiler for the seed search

Only the [seed search](#world-seed) needs a C compiler. Linux/macOS: the setup steps already install one.

Windows: run this, then open a new terminal and start the tool again:

```powershell
winget install BrechtSanders.WinLibs.POSIX.UCRT
```

### If setup fails

| Problem | What to do |
|---|---|
| Windows: `python` is not found or opens the Microsoft Store | Run the Python installer again with **Add python.exe to PATH** ticked, then open a new terminal. |
| `No release from 26.1 on in: ...` | Install Minecraft 26.1 or newer in your launcher and start it once. If you have it, [set the game folder](#game-in-another-folder). |
| `The game's Java was not found` | Start the Minecraft version named in the message once, or set `GAME_JAVA` to the `java` program of the JDK named there. Only the desert pyramid, jungle temple and swamp hut need this; the rest works without it. |
| `No structure templates found` | The `get_data.py` step is missing or failed. Run it again. |
| Port 5000 is in use, on a Mac often by AirPlay Receiver | Add `--port 5001` to the start command and open http://127.0.0.1:5001. |
| `the seed search needs a C compiler` | See [C compiler for the seed search](#c-compiler-for-the-seed-search). |

#### Game in another folder

If your launcher keeps the game in an unusual place, as the portable Prism Launcher does, set `MINECRAFT_DIR` to that folder. In Prism, **Folders > Launcher Root** opens it.

Linux/macOS:

```sh
MINECRAFT_DIR="/path/to/PrismLauncher" .venv/bin/python tools/get_data.py
```

Windows:

```powershell
$env:MINECRAFT_DIR = "D:\Games\PrismLauncher"
.venv\Scripts\python tools\get_data.py
```

`GAME_JAVA` is set the same way.

#### Data from another version

`get_data.py` uses the newest release you have installed. For another one, add for example `--version 26.2` to the command. It copies the files into `data/`. They belong to Mojang, so they are not in this repository.

## Use

1. Load a screenshot. Position and facing are read from the F3 text; type them in if that fails. If the screenshot was cropped, the page also looks for the crosshair and the full height, and says what it found.
2. Enter the FOV from the game settings, and tick underwater, flying or sprinting if they apply. If you don't know the FOV, leave it empty.
3. Choose the structure and its template, from the list or with the search field above it (for example `village plains`). If you don't know the template, choose "template unknown". Abandoned camps are listed by biome; near a border, try the neighbouring biome too.
4. Click a block in the screenshot, then the same block in the 3D view. With an unknown template, pick the block's type instead. You need at least 4 blocks, or 6 for a certain answer with an unknown template.

   Scroll or press **+** to zoom into the screenshot; that makes the clicks more exact. **Undo** or Ctrl+Z takes back the last step.
5. Press **Solve**. The page shows the chunk and draws the structure over your screenshot, so you can check it.

For a good result:

- Click the middle of the whole block, not of the side you see. This is the main source of error, mostly for near blocks.
- If you chose a template, you can click corners or the middles of faces instead: switch above the 3D view. A dot there shows which one you picked.
- Choose blocks at different distances.
- If the answer is not certain, the page may name a block to check. Drag its marker to the right place and solve again.
- If it names none, click one more block, far from your other clicks in the picture. That helps more than a block close to them.

Both views also work from the keyboard. Tab to one, move the crosshair with the arrow keys (with Shift in small steps) and press Enter. **+** and **-** zoom, and W, A, S and D turn the 3D view.

To continue later, press **Save clicks**. It downloads a small file with your clicks and the values you entered. Load the same screenshot again, then press **Load clicks**, or drop both files on the page. The file contains the coordinates from the screenshot, so share it only if you would share those.

### World seed

After solving, add the structure to the seed search. This part needs a [C compiler](#c-compiler-for-the-seed-search).

The search needs at least 3 structures from one world. Five usually give one answer if a ruined portal, a shipwreck and a village are among them. A bastion, an ancient city or an abandoned camp helps too, but only worlds generated in 1.19 or newer have cities, and only 26.3 or newer has camps. A bastion counts for the same seed although it is in the Nether. The other types share a grid size, so together they tell less.

If no seed is certain, the tool checks whether one structure is wrong, for example solved a chunk off or from another world, and names the one to look at first. That usually needs at least six structures.

## Limits

- Reads the F3 text only in the default font and in English.
- Tested most with screenshots from Java 26.2. See the table below for other versions.
- By default it searches 16 chunks around the player, and 32 at most.
- "Certain" is about the chunk. The rotation can be wrong for buildings that look alike from several sides.
- Abandoned camps need `data/` from 26.3 or newer. If they are missing from the list, install a newer version and run `get_data.py` again. They were compared with six camps in saved worlds and tested on one real screenshot. The wool is made of stairs, whose middle is hard to hit from close by, so fence posts, flowers and the lantern are better to click.
- Ancient cities can only be solved from the city centre, not from the ruins and walls around it. If sculk has grown over a block, click it only if you know which block is under it. Candles are the easiest blocks to click, but they are the same in all three city centres, so they can't tell which one it is. They were compared with twelve cities in saved worlds and tested on one real screenshot.
- Bastions can only be solved from the pieces that are always at the same place. The other walls, ramparts and rooms are not in the list. They were compared with four bastions in a saved 26.3 world, two housing units and two treasure rooms. Only the entrance of a treasure room has been tested on a real screenshot. The pieces are:
  - Bridge: the entrance and its face (the wall in front of it).
  - Hoglin stables: the starting stairs.
  - Treasure room: the lava basin at the bottom, and the entrance.
  - Housing units: the centre piece with the soul sand, and the large wall unit.
- Pillager outposts have only been tested on one real screenshot, which was not certain.

Please don't use this to find players on a live stream, or on servers whose rules forbid it.

### Minecraft versions

The version of your screenshot can differ from the one that filled `data/`. This is what has been checked:

| Version | Real screenshots | Structure files and placement rules | Game code |
|---|---|---|---|
| 26.4.1 | F3 text only, in one screenshot | same as 26.2, plus abandoned camps | same as 26.2, except that flying and sprinting can't raise the field of view above 135 |
| 26.3 | yes | same as 26.2, plus abandoned camps | same as 26.2 |
| 26.2 | yes | yes | yes |
| 26.1.2 | not yet | same as 26.2 | same as 26.2 |
| 1.21.11 | yes | same as 26.2 | only through screenshots |
| 1.21.1 | not yet | same as 26.2 | not checked |
| 1.20.1 | yes | same, except one or two ground blocks in desert village centres | only through screenshots |
| 1.18.2 | yes | as 1.20.1, but without the rule that makes outposts rarer | only through screenshots |

"Yes" for screenshots means that in one world the F3 text was read correctly, the field of view was as expected, structures were found in the right chunk and the seed search gave the right seed.

"Game code" means the parts that decide the field of view, the text of the F3 position lines and where structures go. The structure files don't include the desert pyramid, jungle temple and swamp hut, which are built in code. Versions before 1.18.2 have not been looked at.

## Tests

Linux/macOS:

```sh
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest
```

Windows:

```powershell
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest
```

Tests with real screenshots are skipped, because the screenshots and their coordinates are not published. Without `data/`, the tests that need Mojang's files are skipped too.

## License

[MIT](LICENSE). Not an official Minecraft product. Not approved by or associated with Mojang or Microsoft.
