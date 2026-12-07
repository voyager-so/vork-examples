#!/bin/bash
# Usage (inside mvork): bash modal_dust.sh DIR NAME  — publish DIR/dust/producer.json as NAME_dust.vtake
set -uo pipefail
D=$1; N=$2
cd "$D/dust"; mkdir -p ../../../generated
t0=$(date +%s.%N)
vork take publish producer.json --output /tmp/${N}_dust.vtake > publish.json 2> publish.full.log; rc=$?
t1=$(date +%s.%N)
grep -v '^take publish: tick' publish.full.log > publish.log; tail -2 publish.full.log >> publish.log; rm -f publish.full.log
echo "dust publish_exit $rc seconds $(python3 -c "print(round($t1-$t0,1))") bytes $(stat -c %s /tmp/${N}_dust.vtake 2>/dev/null)" | tee -a publish.log
head -c 2500 publish.log; echo; cat publish.json | head -c 300; echo
[ $rc -eq 0 ] || exit $rc
cp /tmp/${N}_dust.vtake ../../../generated/${N}_dust.vtake && sync
