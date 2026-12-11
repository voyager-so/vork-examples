#!/bin/sh
# Step 70: render the take as scene-linear EXR frames (the grade in step 85 does the rest).
# usage: sh scene/70_render.sh [FIRST] [LAST]     (defaults 0 1727; ranges can run on several GPUs at once)
set -e
FIRST=${1:-0}
LAST=${2:-1727}
mkdir -p renders/exr
vork render generated/film/scene.json --profile generated/film/profiles/final.json \
  --frame-start "$FIRST" --frame-end "$LAST" --out 'renders/exr/f_%06d.exr'
