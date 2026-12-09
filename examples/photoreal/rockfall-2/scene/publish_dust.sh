#!/bin/bash
# Publish the impact-driven sim/smoke dust take locally.
# Usage (from project root):
#   bash scene/publish_dust.sh
set -euo pipefail
mkdir -p generated/takes
t0=$(date +%s.%N)
vork take publish generated/dust/producer.json --output /tmp/dust_v4.vtake > generated/takes/publish_dust.json 2> generated/takes/publish_dust.full.log
rc=$?
t1=$(date +%s.%N)
grep -v '^take publish: tick' generated/takes/publish_dust.full.log > generated/takes/publish_dust.stderr || true
tail -n 5 generated/takes/publish_dust.full.log >> generated/takes/publish_dust.stderr || true
rm -f generated/takes/publish_dust.full.log
sec=$(python3 -c "print(round($t1 - $t0, 2))")
sz=$(stat -c %s /tmp/dust_v4.vtake 2>/dev/null || stat -f %z /tmp/dust_v4.vtake)
echo "dust publish rc=$rc seconds=$sec bytes=$sz"
cat generated/takes/publish_dust.stderr
cat generated/takes/publish_dust.json
cp /tmp/dust_v4.vtake generated/takes/dust_v4.vtake
sync
