set -eu
mkdir -p renders
vork render generated/shot/scene.json --profile generated/shot/path.json --frame-start 0 --frame-end 479 --png-depth 16 --out renders/frames
