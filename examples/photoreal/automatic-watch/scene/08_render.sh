#!/bin/sh
# Render every shot of the film in both formats with vork (std/path, 96 fixed samples,
# 180-degree shutter). usage: scene/08_render.sh [shot_fmt ...]   VORK=path/to/vork
# Frames go to renders/final/<shot>_<h|v>/NNNNNN.png. Each shot and format is independent,
# so they can be handed to separate GPUs; scene/04_shots.py must have run first.
set -e
cd "$(dirname "$0")/.."
VORK=${VORK:-vork}
all=$(python3 -c "
import json
for name, s in json.load(open('generated/film/shots.json')).items():
    for f in s['formats']:
        print(name + '_' + f)
")
for s in ${*:-$all}; do
  shot=${s%_*}
  n=$(python3 -c "import json;print(json.load(open('generated/film/shots.json'))['$shot']['frames'])")
  mkdir -p renders/final/$s
  (cd generated/film && "$VORK" render $s.json --profile profile.json --frame-start 1 --frame-end $n --out ../../renders/final/$s/)
done
