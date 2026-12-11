#!/bin/sh
# Step 8: render the film's 1,440 frames (1920x1080, 96 fixed samples, OIDN, 180-degree shutter).
# Needs vork 0.9.2 or later on a GPU. About 19.1 s a frame on an NVIDIA L4.
#   scene/08_render.sh [first_frame last_frame]
set -e
cd "$(dirname "$0")/.."
VORK="${VORK:-vork}"
FIRST="${1:-0}"
LAST="${2:-1439}"
mkdir -p renders/final/frames
"$VORK" render generated/film/film.json --profile generated/film/final.profile.json \
  --frame-start "$FIRST" --frame-end "$LAST" --no-audio --out renders/final/frames/
