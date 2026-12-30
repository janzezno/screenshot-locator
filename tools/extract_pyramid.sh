#!/bin/bash
# Makes data/structure/desert_pyramid/desert_pyramid.nbt from your own copy of Minecraft.
# Needs version 26.2 installed by the official launcher, which also brings the right Java.
# Optional arguments: another output file, and north, east, south or west.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
game=${MINECRAFT_DIR:-$HOME/.minecraft}
java=${GAME_JAVA:-$(find "$game/runtime" -path '*/bin/java' | sort | tail -n 1)}
libraries=$(find "$game/libraries" -name '*.jar' ! -name '*natives*' -printf '%p:')
output=$(realpath -m "${1:-$here/../data/structure/desert_pyramid/desert_pyramid.nbt}")

# The game writes a log folder where it runs.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
"$java" -cp "$game/versions/26.2/26.2.jar:$libraries" "$here/ExtractPyramid.java" "$output" "${@:2}"
