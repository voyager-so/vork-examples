#!/usr/bin/env python3
"""Build the impact-driven & bouncer-trail sim/smoke producer scene (`generated/dust/producer.json`)
using the abbey-demolition technique:
- Bins the rigid take's biggest collision impulses into timed radial dust puffs (upper chute,
  fence smash, lower ledge bounces, and highway/Jersey barrier smash).
- Adds softer continuous dust-trail pulses along the paths of the fastest leaping boulders.
- Runs `vork sim smoke` at dt = 1/24 (104 x 52 x 58 grid, ~0.62 m voxels, 348 ticks over 14.5 s).

Usage (from project root):
  python3 scene/build_dust.py
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

GEN = Path("generated")
OUT = GEN / "dust"

# Domain with EXACT cubic cells (0.85 m voxels, multiples of 8 tiles: 10 x 4 x 5 = 200 tiles, 102.4k cells)
# Compact ~1.0 GB .vtake (~280 MB packed) for fast parallel Modal chunk uploads; dust_render.slang
# adds 3-octave sub-voxel domain-warped billow detail down to 0.25 m!
CELL   = 0.85
RES    = [80, 32, 40]
SIZE   = [round(r * CELL, 4) for r in RES]   # [68.0, 27.2, 34.0]
ORIGIN = [-37.0, -0.4, -17.0]


def in_box(x, y, z, pad=1.2):
    return (ORIGIN[0] + pad <= x <= ORIGIN[0] + SIZE[0] - pad and
            ORIGIN[1] + 0.1 <= y <= ORIGIN[1] + SIZE[1] - pad and
            ORIGIN[2] + pad <= z <= ORIGIN[2] + SIZE[2] - pad)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((GEN / "impacts.json").read_text())
    duration = min(float(data["duration_s"]), 12.25)
    impacts = data["impacts"]
    trails = data["trails"]

    # 1. Bin discrete collision impulses in (time=0.18s, space=2.0m) buckets
    valid_imp = [e for e in impacts if in_box(*e["pos"])]
    arr_t = np.array([e["t"] for e in valid_imp], dtype=np.float64)
    arr_x = np.array([e["pos"][0] for e in valid_imp], dtype=np.float64)
    arr_y = np.array([e["pos"][1] for e in valid_imp], dtype=np.float64)
    arr_z = np.array([e["pos"][2] for e in valid_imp], dtype=np.float64)
    arr_e = np.array([0.5 * e["mass"] * min(e["dv"], 16.0) ** 2 for e in valid_imp], dtype=np.float64)
    # Boost fence & barrier hits so those signature story moments kick unmistakable billows!
    arr_boost = np.array([
        2.5 if (e["kind"].startswith("fence_") or e["kind"] == "jersey_barrier") else 1.0
        for e in valid_imp
    ], dtype=np.float64)
    arr_ew = arr_e * arr_boost

    TB, CB = 0.18, 2.0
    key = np.stack([
        np.floor(arr_t / TB),
        np.floor(arr_x / CB),
        np.floor(arr_y / CB),
        np.floor(arr_z / CB),
    ], axis=1).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    E = np.bincount(inv, arr_ew)
    cen_t = np.bincount(inv, arr_t * arr_ew) / np.maximum(E, 1e-9)
    cen_x = np.bincount(inv, arr_x * arr_ew) / np.maximum(E, 1e-9)
    cen_y = np.bincount(inv, arr_y * arr_ew) / np.maximum(E, 1e-9)
    cen_z = np.bincount(inv, arr_z * arr_ew) / np.maximum(E, 1e-9)

    # Pick loudest impact bins overall + top 12 per quarter-second so early vanguard & late road impacts all raise dust!
    chosen = set(np.argsort(-E)[:400].tolist())
    tb = np.floor(cen_t / 0.25).astype(np.int64)
    for b_ in np.unique(tb):
        idx = np.flatnonzero(tb == b_)
        chosen.update(idx[np.argsort(-E[idx])[:12]].tolist())
    chosen = sorted(chosen, key=lambda i: -E[i])

    ppos, ppar = [], []
    for i in chosen:
        if E[i] < 180.0:
            continue
        t, x, y, z = float(cen_t[i]), float(cen_x[i]), float(cen_y[i]), float(cen_z[i])
        s = min(1.0, (E[i] / 55000.0) ** 0.5)
        # Road impacts stay slightly tighter & lower so hero boulders & cars stay super crisp,
        # while upper chute/fence impacts kick bold sunlit plumes!
        on_road = (x >= 14.2)
        rad = (1.35 + 1.65 * s) if on_road else (1.75 + 2.60 * s)
        rate = (1.3 + 3.0 * s) if on_road else (2.4 + 6.6 * s)
        dur = (0.28 + 0.32 * s) if on_road else (0.38 + 0.44 * s)
        push = (3.4 + 6.5 * s) if on_road else (4.5 + 9.0 * s)
        ppos.append([round(x, 2), round(y + 0.35, 2), round(z, 2), round(t, 3)])
        ppar.append([round(rad, 2), round(rate, 2), round(dur, 2), round(push, 2)])

    n_imp_pulses = len(ppos)

    # 2. Add softer trailing dust wisps behind the fastest bouncing/leaping boulders!
    rng = np.random.default_rng(77)
    trail_cands = [tr for tr in trails if in_box(*tr["pos"])]
    trail_cands.sort(key=lambda tr: -(tr["mass"] * tr["speed"]))
    # Cap to ~180 spaced bouncer trail pulses so GPU callback stays super fast
    picked_trails = []
    for tr in trail_cands:
        if len(picked_trails) >= 180:
            break
        t, (x, y, z) = tr["t"], tr["pos"]
        if any(abs(t - pt[3]) < 0.22 and (x - pt[0]) ** 2 + (y - pt[1]) ** 2 + (z - pt[2]) ** 2 < 4.0 for pt in picked_trails):
            continue
        s = min(1.0, (tr["mass"] * tr["speed"] / 22000.0) ** 0.5)
        picked_trails.append((x, y, z, t))
        ppos.append([round(x, 2), round(y + 0.20, 2), round(z, 2), round(t, 3)])
        ppar.append([round(1.15 + 0.95 * s, 2), round(0.75 + 1.65 * s, 2), round(0.30 + 0.20 * s, 2), round(1.8 + 2.5 * s, 2)])

    n_total = len(ppos)
    print(f"Dust pulses: {n_total} total ({n_imp_pulses} impact bursts + {len(picked_trails)} bouncer trails) from {len(impacts)} impacts")

    scene = {
        "version": 2,
        "nodes": [
            {"type": "camera", "name": "dust_cam", "translation": [90.0, 20.0, 45.0], "target": [0.0, 10.0, 0.0]},
        ],
        "render": {"duration": duration, "fps": 24},
        "programs": {"dust_law": {"source": Path("scene/shaders/dust_sim.slang").read_text()}},
        "buffers": {
            "ppos": {"type": "vec4", "data": ppos},
            "ppar": {"type": "vec4", "data": ppar},
        },
    }
    inp = {"ppos": {"buffer": "ppos"}, "ppar": {"buffer": "ppar"}, "count": float(n_total),
           "lift": 0.35, "breeze_x": 1.4, "breeze_z": -2.8}
    opts = {
        "name": "dust",
        "dt": "1/24",
        "boundary": "open",
        "domain": {"origin": ORIGIN, "size": SIZE, "resolution": RES},
        "source": {"program": "dust_law"},
        "modifier": {"program": "dust_law"},
        "force": {"program": "dust_law"},
        "extinction": 1.0,
        "emission": [0, 0, 0],
    }
    (OUT / "pulses.json").write_text(json.dumps({"ppos": ppos, "ppar": ppar}))

    r = subprocess.run(["vork", "sim", "smoke", "-", "--output", "reply.json"],
                       cwd=OUT, input=json.dumps({"scene": scene, "options": opts}),
                       text=True, capture_output=True)
    if r.returncode != 0:
        print("vork sim smoke FAILED!\nSTDERR:", r.stderr)
        sys.exit(r.returncode)

    rep = json.loads((OUT / "reply.json").read_text())
    for name in ("dust_source_0", "dust_modifier", "dust_forces"):
        rep["scene"]["materials"][name]["inputs"].update(inp)

    prod_p = OUT / "producer.json"
    prod_p.write_text(json.dumps(rep["scene"], separators=(",", ":")))
    (OUT / "reply.json").unlink(missing_ok=True)

    chk = subprocess.run(["vork", "check", str(prod_p)], capture_output=True, text=True)
    print(f"vork check {prod_p} rc={chk.returncode}: {chk.stdout.strip()}")
    if chk.returncode != 0:
        print("STDERR:", chk.stderr)
        sys.exit(chk.returncode)


if __name__ == "__main__":
    main()
