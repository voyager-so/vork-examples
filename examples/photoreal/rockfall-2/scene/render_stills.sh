#!/bin/bash
# Render 5 full-quality 1920x1080 hero stills at 192 spp into stills/.
# Usage (from project root):
#   bash scene/render_stills.sh 28 74 108 142 268
set -euo pipefail
mkdir -p stills
NAMES=(01_tele_wide 02_fence_smash 03_chute_leap 04_barrier_impact 05_road_aftermath)
FRAMES=("$@")
for i in "${!FRAMES[@]}"; do
  F="${FRAMES[$i]}"
  N="${NAMES[$i]}"
  T=$(python3 -c "print(f'{${F}/24.0:.6f}')")
  t0=$(date +%s.%N)
  vork render generated/play.json --profile scene/profiles/still.json --at "$T" --out "stills/${N}.png"
  t1=$(date +%s.%N)
  sec=$(python3 -c "print(round($t1 - $t0, 2))")
  echo "still ${N}.png (frame ${F}, t=${T}s) done in ${sec}s"
done
