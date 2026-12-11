#!/bin/sh
# Build the whole scene from nothing, in order. Run from the film folder: sh scene/build.sh
# TERMINATOR_DRAFT=1 halves the terrain resolution for quick looks.
set -e
python3 scene/10_sky.py > /dev/null
python3 scene/20_terrain.py
python3 scene/22_rock_library.py > /dev/null
python3 scene/23_basalt.py
python3 scene/25_rocks.py
python3 scene/35_ground.py
python3 scene/40_flora.py
python3 scene/45_scatter.py
python3 scene/60_scene.py
