(cd work/sim_full
set -e
t0=$(date +%s.%N)
vork take publish sim_live.json --output /tmp/big_domino.vtake > take_gen.json
t1=$(date +%s.%N)
python3 -c "print(f\"PUBLISH_WALL_SECONDS={float(\"$t1\")-float(\"$t0\"):.2f}\")"
ls -lh /tmp/big_domino.vtake
mkdir -p ../../cache/big-domino
rm -f ../../cache/big-domino/big_domino.vtake
cp /tmp/big_domino.vtake ../../cache/big-domino/big_domino.vtake
ls -lh ../../cache/big-domino/big_domino.vtake
python3 analyze_take.py /tmp/big_domino.vtake
)
