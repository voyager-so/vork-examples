"""Print how fast each camera moves and turns, from the keys in the generated scene.

    python scene/camcheck.py generated/scene.json

A locked-off camera has no keys and prints zeros. Speeds are in metres of the model, which is built at
tabletop size: 0.15 m/s is a slider's pace.
"""
import json
import math
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
with open(sys.argv[1], encoding="utf-8") as f:
    sc = json.load(f)
tracks = {tuple(t["path"]): t["keys"] for a in sc["animation"] for t in a["tracks"]}


def forward(q):
    """The camera looks along -Z; rotate (0, 0, -1) by the quaternion [x, y, z, w]."""
    x, y, z, w = q
    return (-2 * (x * z + w * y), -2 * (y * z - w * x), -(1 - 2 * (x * x + y * y)))


cuts = tracks[("render", "camera")]
for i, (start, name) in enumerate(cuts):
    end = cuts[i + 1][0] if i + 1 < len(cuts) else sc["render"]["duration"]
    pos = tracks.get(("nodes", name, "translation"), [])
    rot = tracks.get(("nodes", name, "rotation"), [])
    speed = turn = accel = 0.0
    previous = None
    for a, b in zip(pos, pos[1:]):
        speed = max(speed, math.dist(a[1], b[1]) / (b[0] - a[0]))
    for a, b in zip(rot, rot[1:]):
        fa, fb = forward(a[1]), forward(b[1])
        dot = max(-1.0, min(1.0, sum(u * v for u, v in zip(fa, fb))))
        rate = math.degrees(math.acos(dot)) / (b[0] - a[0])
        turn = max(turn, rate)
        if previous is not None:
            accel = max(accel, abs(rate - previous) / (b[0] - a[0]))
        previous = rate
    print(f"{name:11s} {start:5.2f} to {end:5.2f} s: max speed {speed:.4f} m/s, "
          f"max turn {turn:.2f} deg/s, max turn accel {accel:.2f} deg/s^2")
