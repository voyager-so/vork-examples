#!/bin/bash
# Usage (inside mvork): bash modal_frames.sh DIR NAME SCENE OUTDIR "extra vork args" — render from the pinned takes
set -uo pipefail
D=$1; N=$2; S=$3; O=$4; shift 4
cd "$D"; ln -sfn ../tex tex
ln -sfn ../../generated/$N.vtake take.vtake
[ -d dust ] && ln -sfn ../../../generated/${N}_dust.vtake dust/dust.vtake
mkdir -p renders
[ -f ../../generated/lilienstein_16k.hdr ] && ln -sfn ../../generated/lilienstein_16k.hdr ../tex/lilienstein_16k.hdr
t0=$(date +%s.%N)
vork render $S "$@" 2>&1 | grep -v '^\[' | tail -25
echo "render seconds $(python3 -c "import time;print(round(time.time()-$t0,1))")"
rm -f take.vtake tex dust/dust.vtake ../tex/lilienstein_16k.hdr
