#!/bin/bash
# Publish the rigid-body take locally.
# Usage (from project root):
#   bash scene/publish_rigid.sh
set -euo pipefail
mkdir -p generated/takes
t0=$(date +%s.%N)
vork take publish --ticks generated/rigid_live.json --output /tmp/rockfall_v4.vtake > generated/takes/publish_rigid.json 2> generated/takes/publish_rigid.stderr
rc=$?
t1=$(date +%s.%N)
sec=$(python3 -c "print(round($t1 - $t0, 2))")
sz=$(stat -c %s /tmp/rockfall_v4.vtake 2>/dev/null || stat -f %z /tmp/rockfall_v4.vtake)
echo "rigid publish rc=$rc seconds=$sec bytes=$sz"
tail -n 30 generated/takes/publish_rigid.stderr
cat generated/takes/publish_rigid.json
cp /tmp/rockfall_v4.vtake generated/takes/rockfall_v4.vtake
sync
