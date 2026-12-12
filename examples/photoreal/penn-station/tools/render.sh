set -eu
mkdir -p renders
vork render generated/flight/hall.json --profile generated/flight/final.json --frame-start 0 --frame-end 479 --png-depth 16 --out renders/frames
