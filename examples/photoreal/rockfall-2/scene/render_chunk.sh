#!/bin/bash
# Render a frame chunk [START, END] (inclusive, 0-based) from generated/play.json.
# Usage (from project root):
#   bash scene/render_chunk.sh 0 47
set -euo pipefail
START=$1
END=$2
PROFILE=${3:-scene/profiles/motion.json}
OUT=${4:-renders/frames}
mkdir -p "$OUT"
t0=$(date +%s.%N)
vork render generated/play.json \
  --profile "$PROFILE" \
  --frame-start "$START" \
  --frame-end "$END" \
  --out "$OUT"
t1=$(date +%s.%N)
sec=$(python3 -c "print(round($t1 - $t0, 2))")
nframes=$((END - START + 1))
per_f=$(python3 -c "print(round(($t1 - $t0) / $nframes, 2))")
echo "render_chunk [${START}..${END}] (${nframes} frames, profile=${PROFILE}) done in ${sec}s (${per_f}s/frame)"
