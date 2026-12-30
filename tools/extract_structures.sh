#!/bin/bash
# Makes the templates of structures that the game builds in code, from your own copy of
# Minecraft: data/structure/NAME/NAME.nbt for the desert pyramid, jungle temple and swamp hut.
# Needs version 26.2 installed by the official launcher, which also brings the right Java.
# Optional arguments: another output folder, and north, east, south or west.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
game=${MINECRAFT_DIR:-$HOME/.minecraft}
java=${GAME_JAVA:-$(find "$game/runtime" -path '*/bin/java' | sort | tail -n 1)}
libraries=$(find "$game/libraries" -name '*.jar' ! -name '*natives*' -printf '%p:')
output=$(realpath -m "${1:-$here/../data/structure}")

# The game writes a log folder where it runs.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
"$java" -cp "$game/versions/26.2/26.2.jar:$libraries" "$here/ExtractStructure.java" "$output" "${@:2}"
