#!/bin/sh
# Generation steps 1 to 7 in order (everything before the render). About 12 minutes on one core.
set -e
cd "$(dirname "$0")/.."
python3 scene/02_flora.py
python3 scene/03_scatter.py --stalks
python3 scene/01_terrain.py
python3 scene/03_scatter.py
python3 scene/04_scene.py
python3 scene/06_sound.py
