#!/bin/bash
# renderjob.sh STEM PROFILE OUTDIR FIRST LAST [single]
# Re-publishes the take on this L4, proves it is bit-identical to the pinned one (digest of every body's path),
# points play.json at the fresh generation and renders FIRST..LAST. With "single", FIRST LAST is a list of stills.
set -e
S=$1; P=$2; OUT=$3; shift 3
t0=$(date +%s)
mkdir -p $OUT
want=$(python3 -c "import json;print(json.load(open('$S.gen.json'))['generation'])")
vork take publish --ticks $S.json --output $S.vtake > /tmp/gen.json 2> /tmp/publish.log || { tail -30 /tmp/publish.log; exit 1; }
got=$(python3 -c "import json;print(json.load(open('/tmp/gen.json'))['generation'])")
echo "PUBLISH_SECONDS $(( $(date +%s)-t0 )) generation $got (pinned $want)"
python3 digest.py $S /tmp/digest.json
python3 -c "
import json,sys
a=json.load(open('$S.digest.json')); b=json.load(open('/tmp/digest.json'))
same=a['whole']==b['whole']
print('TAKE IDENTICAL' if same else 'TAKE DIFFERS')
if not same: sys.exit(3)
p=open('play.json').read().replace('$want','$got'); open('/tmp/play_local.json','w').write(p)
"
cp /tmp/play_local.json play_job.json
t1=$(date +%s)
if [ "${!#}" = "single" ]; then
  for f in "$@"; do [ "$f" = single ] && continue
    vork render play_job.json --profile $P --frame-start $f --frame-end $f --out $OUT/s$f 2>&1 | grep -E "Rendered|rror" || true
    cp $OUT/s$f/$(printf %06d $f).png $OUT/still_$(printf %04d $f).png; cp $OUT/s$f/*.meta.json $OUT/still_$(printf %04d $f).meta.json; rm -r $OUT/s$f
  done
else
  A=$1; B=$2
  vork render play_job.json --profile $P --frame-start $A --frame-end $B --out $OUT/png_$A 2>&1 | grep -E "Rendered|rror|exposure" || true
  echo "RENDER_SECONDS $(( $(date +%s)-t1 )) frames $((B-A+1))"
  ffmpeg -v error -framerate 24 -start_number $A -i $OUT/png_$A/%06d.png -c:v libx264 -preset medium -crf 6 -pix_fmt yuv444p -colorspace bt709 -color_primaries bt709 -color_trc bt709 $OUT/chunk_$(printf %04d $A).mkv
  cp $OUT/png_$A/*.meta.json $OUT/png_$A/*.timings.json $OUT/ 2>/dev/null || true
  rm -r $OUT/png_$A
fi
rm -f $S.vtake play_job.json
echo "TOTAL_SECONDS $(( $(date +%s)-t0 ))"
