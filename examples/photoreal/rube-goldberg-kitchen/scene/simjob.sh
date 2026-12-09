#!/bin/bash
# simjob.sh STEM [cam:first:last ...]: publish the take on this GPU, bind a playback scene, draw check frames (6 fps).
set -e
S=$1; shift
t0=$(date +%s)
vork take publish --ticks $S.json --output $S.vtake > $S.gen.json 2> $S.publish.log || { tail -40 $S.publish.log; exit 1; }
t1=$(date +%s)
grep -v 'ETA' $S.publish.log | tail -12
echo "PUBLISH_SECONDS $((t1-t0))"
python3 play.py $S
for spec in "$@"; do
  IFS=: read cam a b <<< "$spec"
  vork render $S.play.json --profile previs.json --set camera=$cam --set fps=6 --frame-start $a --frame-end $b --out renders/dbg_$S/$cam > /dev/null 2> renders_$cam.err || tail -5 renders_$cam.err
done
rm -f renders_*.err
echo "TOTAL_SECONDS $(( $(date +%s)-t0 ))"
