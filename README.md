# Screenshot Locator

Find the exact chunk of a Minecraft structure from one screenshot with the F3 screen open.

You click a few blocks of the structure in the screenshot and say which blocks they are. The tool then tries every chunk, rotation and height that the game allows and shows the ones that fit. If another place fits almost as well, it says "not certain" instead of guessing. With several structures from the same world, it can also find the world seed.

![A ruined portal in a screenshot, with the clicked corners, the outlines of the solved structure and its chunk drawn over it](docs/solved.png)

*Eight clicked corners were enough here. The player stands in chunk 20, -20; the portal starts in chunk 21, -19.*

It runs as a web page on your own computer. Screenshots are not uploaded anywhere.

**Supported structures:** ruined portals, shipwrecks, villages (the town centre), pillager outposts, igloos, desert pyramids, jungle temples and swamp huts.

## Setup

You need:

- Python 3.12 or newer
- Linux, Windows or macOS. The tests run on all three, but macOS has not been tried with a real game
- Minecraft Java 26.1 or newer, installed by the official launcher or [Prism Launcher](https://prismlauncher.org) and started once. Screenshots can come from any launcher
- A C compiler, only for the seed search: `gcc` or `clang`

```sh
git clone https://github.com/janzezno/screenshot-locator.git
cd screenshot-locator
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/get_data.py
.venv/bin/python -m locator.app
```

On Windows, use `python -m venv .venv`, and `.venv\Scripts\python` in place of `.venv/bin/python`. Install the packages with `.venv\Scripts\python -m pip install -r requirements.txt`.

Then open http://127.0.0.1:5000.

`get_data.py` copies the structure files out of the newest release you have installed into `data/`. To use another one, add for example `--version 26.2`. They belong to Mojang, so they are not in this repository. If your launcher keeps the game in another folder, as the portable Prism Launcher does, set `MINECRAFT_DIR` to that folder. In Prism, **Folders > Launcher Root** opens it.

The desert pyramid, jungle temple and swamp hut need the Java that comes with the game. If it is not found, start that version once, or set `GAME_JAVA` to the `java` program of a JDK 25. The other structures work without it.

## Use

1. Load a screenshot. Position and facing are read from the F3 text; type them in if that fails. If the screenshot was cropped, the page also looks for the crosshair and the full height, and says what it found.
2. Enter the FOV from the game settings, and tick underwater, flying or sprinting if they apply. If you don't know the FOV, leave it empty.
3. Choose the structure and its template. If you don't know the template, choose "template unknown".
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

After solving, add the structure to the seed search. It needs at least 3 structures from one world. Five usually give one answer if a ruined portal, a shipwreck and a village are among them. The other types share a grid size, so together they tell less.

If no seed is certain, the tool checks whether one structure is wrong, for example solved a chunk off or from another world, and names the one to look at first. That usually needs at least six structures.

## Limits

- Reads the F3 text only in the default font and in English.
- Tested most with screenshots from Java 26.2. See the table below for other versions.
- By default it searches 16 chunks around the player, and 32 at most.
- "Certain" is about the chunk. The rotation can be wrong for buildings that look alike from several sides.
- Pillager outposts have only been tested on one real screenshot, which was not certain.

Please don't use this to find players on a live stream, or on servers whose rules forbid it.

### Minecraft versions

The version of your screenshot can differ from the one that filled `data/`. This is what has been checked:

| Version | Real screenshots | Structure files and placement rules | Game code |
|---|---|---|---|
| 26.4.1 | F3 text only, in one screenshot | same as 26.2 | not checked |
| 26.3 | yes | same as 26.2 | same as 26.2 |
| 26.2 | yes | yes | yes |
| 26.1.2 | not yet | same as 26.2 | same as 26.2 |
| 1.21.11 | yes | same as 26.2 | only through screenshots |
| 1.21.1 | not yet | same as 26.2 | not checked |
| 1.20.1 | yes | same, except one or two ground blocks in desert village centres | only through screenshots |
| 1.18.2 | yes | as 1.20.1, but without the rule that makes outposts rarer | only through screenshots |

"Yes" for screenshots means that in one world the F3 text was read correctly, the field of view was as expected, structures were found in the right chunk and the seed search gave the right seed.

"Game code" means the parts that decide the field of view, the text of the F3 position lines and where structures go. The structure files don't include the desert pyramid, jungle temple and swamp hut, which are built in code. Versions before 1.18.2 have not been looked at.

## Tests

```sh
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

Tests with real screenshots are skipped, because the screenshots and their coordinates are not published. Without `data/`, the tests that need Mojang's files are skipped too.

## License

[MIT](LICENSE). Not an official Minecraft product. Not approved by or associated with Mojang or Microsoft.
