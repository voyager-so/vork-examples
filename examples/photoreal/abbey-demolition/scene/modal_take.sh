#!/bin/bash
# Usage (inside mvork): bash modal_take.sh DIR NAME [preview-cameras...]
# Publishes DIR/live.json as a take on container disk, copies it to /cache/big-cathedral/, extracts a
# motion summary and renders small previs clips from the take.
set -uo pipefail
D=$1; N=$2; shift 2
cd "$D"; ln -sfn ../tex tex
mkdir -p ../../generated renders
t0=$(date +%s.%N)
vork take publish --ticks live.json --output /tmp/$N.vtake > publish.json 2> publish.full.log
rc=$?
t1=$(date +%s.%N)
grep -v '^take publish: tick' publish.full.log > publish.log; tail -3 publish.full.log | grep tick >> publish.log; rm -f publish.full.log
echo "publish_exit $rc publish_seconds $(python3 -c "print(round($t1-$t0,1))") bytes $(stat -c %s /tmp/$N.vtake 2>/dev/null)" | tee -a publish.log
head -c 3000 publish.log; echo; cat publish.json | head -c 600; echo
[ $rc -eq 0 ] || exit $rc
cp /tmp/$N.vtake ../../generated/$N.vtake && sync
python3 ../take_extract.py /tmp/$N.vtake motion.npz | tee -a publish.log
ln -sfn /tmp/$N.vtake take.vtake
python3 ../make_play.py .
for cam in "$@"; do
  t2=$(date +%s.%N)
  vork render play.json --profile std/final --set resolution=640x360 --set camera=$cam --no-audio --out renders/pv_$cam.mp4 2>&1 | grep -v '^\[' | tail -6
  echo "preview $cam seconds $(python3 -c "import time;print(round(time.time()-$t2,1))")"
done
rm -f take.vtake tex
