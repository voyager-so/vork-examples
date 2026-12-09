#!/usr/bin/env python3
"""Extract per-body trajectories, collision impulses, fast-bouncer dust trails, and
avalanche timing telemetry from `generated/takes/rockfall_v4.vtake`.

Usage (from project root):
  python3 scene/extract_motion.py
"""
import json
from pathlib import Path
import numpy as np
import rigid_take

GEN = Path("generated")
VTAKE = GEN / "takes" / "rockfall_v4.vtake"
MANIFEST = GEN / "body_manifest.json"
OUT_JSON = GEN / "impacts.json"
OUT_NPZ = GEN / "motion.npz"


def main():
    mdata = json.loads(MANIFEST.read_text())
    manifest = mdata["bodies"]
    m_by_id = {int(m["id"]): m for m in manifest}
    nbodies = len(manifest)

    raw = VTAKE.read_bytes()
    outputs = rigid_take.footer(raw)["outputs"]
    first_out = next(iter(outputs.values()))
    nticks = len(first_out)
    row_times = np.array([a / b for a, b in (row["time"] for row in first_out)])
    sample_ticks = rigid_take.cadence(row_times, 120)
    times = row_times[sample_ticks]
    nsamp = len(times)

    pos_all, vel_all = rigid_take.body_motion(raw, outputs, sample_ticks, nbodies)

    # Save 24 Hz positions & speeds compactly to motion.npz
    s24 = rigid_take.cadence(times, 24)
    np.savez_compressed(OUT_NPZ, t=times[s24],
                        pos=pos_all[s24], vel=vel_all[s24])

    # Non-gravitational velocity jumps = collision impacts
    dv = np.diff(vel_all, axis=0)
    dv[:, :, 1] += 9.81 * np.diff(times)[:, None]
    dv_mag = np.linalg.norm(dv, axis=2)
    speed = np.linalg.norm(vel_all, axis=2)

    impacts = []
    for bi in range(nbodies):
        m_info = m_by_id.get(bi, {})
        kind = m_info.get("kind", "boulder")
        mass = float(m_info.get("mass", 50.0))
        thresh = 0.65 if kind.startswith("fence_") or kind == "cairn_stone" else (
            0.25 if kind == "jersey_barrier" else 1.25
        )
        last_time = -np.inf
        for si in range(nsamp - 1):
            if times[si + 1] - last_time < 0.055:
                continue
            if float(dv_mag[si, bi]) >= thresh:
                pk = si
                for k in range(si + 1, min(si + 3, nsamp - 1)):
                    if dv_mag[k, bi] > dv_mag[pk, bi]:
                        pk = k
                t = times[pk + 1]
                p = pos_all[pk + 1, bi].tolist()
                dvm_pk = float(dv_mag[pk, bi])
                impacts.append({
                    "t": round(t, 4),
                    "body_id": bi,
                    "kind": kind,
                    "mass": round(mass, 1),
                    "dv": round(dvm_pk, 3),
                    "impulse": round(mass * dvm_pk, 1),
                    "pos": [round(float(x), 3) for x in p],
                })
                last_time = times[pk + 1]
    impacts.sort(key=lambda e: e["t"])

    # Fast-bouncer trajectory dust trail points (sampled every 0.125 s for heavy/medium rocks moving > 8 m/s)
    trails = []
    masses = np.array([m_by_id[i]["mass"] for i in range(nbodies)], dtype=np.float64)
    for si in rigid_take.cadence(times, 8):  # 8 Hz
        t = times[si]
        sp = speed[si]
        fast = np.flatnonzero((sp > 8.0) & (masses >= 80.0))
        # Keep top 8 fastest/heaviest per time slice
        if len(fast) > 8:
            score = masses[fast] * sp[fast]
            fast = fast[np.argsort(-score)[:8]]
        for bi in fast:
            p = pos_all[si, bi]
            if -35.0 <= p[0] <= 26.0 and -0.2 <= p[1] <= 30.0 and -16.0 <= p[2] <= 16.0:
                trails.append({
                    "t": round(float(t), 3),
                    "pos": [round(float(x), 2) for x in p],
                    "speed": round(float(sp[bi]), 2),
                    "mass": round(float(masses[bi]), 1),
                })

    # 24 fps KE & active count curve for continuous scree audio bed
    ke_24 = []
    n_frames = int(round(row_times[-1] * 24.0))
    for f in range(n_frames):
        si = int(rigid_take.nearest(times, f / 24.0))
        sp = speed[si].astype(np.float64)
        moving = sp > 0.35
        ke = float(np.sum(0.5 * masses[moving] * (sp[moving] ** 2)))
        if np.any(moving):
            w = masses[moving] * sp[moving]
            cen = np.sum(pos_all[si, moving] * w[:, None], axis=0) / max(np.sum(w), 1e-6)
        else:
            cen = np.array([0.0, 5.0, 0.0])
        ke_24.append({
            "t": round(f / 24.0, 4),
            "ke": round(ke, 1),
            "n_moving": int(np.sum(moving)),
            "centroid": [round(float(x), 2) for x in cen],
        })

    # Telemetry summary for camera cuts, shake timings, and physics verification
    rock_ids = [i for i, m in m_by_id.items() if m["kind"] not in ("jersey_barrier", "fence_post", "fence_rail_top", "fence_rail_low", "fence_saddle", "cairn_stone")]
    fence_ids = [i for i, m in m_by_id.items() if m["kind"].startswith("fence_")]
    cairn_ids = [i for i, m in m_by_id.items() if m["kind"] == "cairn_stone"]
    jb_ids = [i for i, m in m_by_id.items() if m["kind"] == "jersey_barrier"]

    # First time cairn, fence, road, barriers get hit
    def first_move_time(ids, thresh_disp=0.08):
        p0 = pos_all[0, ids]
        for si in range(nsamp):
            disp = np.linalg.norm(pos_all[si, ids] - p0, axis=1)
            if np.any(disp > thresh_disp):
                return round(times[si], 3)
        return None

    t_cairn = first_move_time(cairn_ids)
    t_fence = first_move_time(fence_ids)
    t_jb = first_move_time(jb_ids, 0.04)

    # Rocks reaching x >= 2.0 (fence), x >= 8.5 (lower lip), x >= 15.2 (road) over time
    print(f"VTAKE ticks={nticks} ({row_times[-1]:.2f} s), bodies={nbodies}, impacts={len(impacts)}, trail_pts={len(trails)}")
    print(f"First move times: cairn={t_cairn}s, fence={t_fence}s, jersey_barrier={t_jb}s")
    print("Timeline (t | n_moving | rocks_past_fence | rocks_on_road | max_speed):")
    for sec in range(0, int(row_times[-1]) + 1):
        si = int(rigid_take.nearest(times, sec))
        rx = pos_all[si, rock_ids, 0]
        ry = pos_all[si, rock_ids, 1]
        rz = pos_all[si, rock_ids, 2]
        n_mov = int(np.sum(speed[si, rock_ids] > 0.35))
        n_fen = int(np.sum(rx >= 2.0))
        n_road = int(np.sum((rx >= 15.0) & (rx <= 23.6) & (ry > -0.5)))
        n_cliff = int(np.sum(rx > 23.6))
        max_sp = float(speed[si, rock_ids].max())
        max_z_road = float(np.max(rz[(rx >= 15.0) & (rx <= 23.6)])) if n_road > 0 else 0.0
        print(f"  t={sec:2d}s: moving={n_mov:3d}, past_fence={n_fen:3d}, on_road={n_road:3d}, over_cliff={n_cliff:3d}, max_sp={max_sp:5.1f} m/s, max_z_road={max_z_road:5.1f}")

    # Jersey barrier displacements at end
    for jid in jb_ids:
        p0 = pos_all[0, jid]
        p1 = pos_all[-1, jid]
        print(f"  Jersey barrier id={jid}: init={[round(float(x),2) for x in p0]} -> end={[round(float(x),2) for x in p1]} disp={np.linalg.norm(p1-p0):.2f}m")

    # Top 15 biggest impacts overall (for camera shake timing!)
    top_imp = sorted(impacts, key=lambda e: -e["impulse"])[:15]
    print("Top 15 biggest impacts (for camera shake):")
    for e in top_imp:
        print(f"  t={e['t']:6.3f}s imp={e['impulse']:8.0f} kg*m/s mass={e['mass']:6.0f} dv={e['dv']:5.1f} kind={e['kind']:14s} pos={e['pos']}")

    # Top 10 biggest hero rocks settled on the road at end
    end_rx = pos_all[-1, rock_ids, 0]
    end_ry = pos_all[-1, rock_ids, 1]
    end_rz = pos_all[-1, rock_ids, 2]
    on_road_ids = [rock_ids[k] for k in range(len(rock_ids)) if 15.0 <= end_rx[k] <= 23.5 and end_ry[k] > -0.3]
    on_road_ids.sort(key=lambda i: -m_by_id[i]["mass"])
    print(f"Settled on road at end: {len(on_road_ids)} rocks; top 8 by mass:")
    for i in on_road_ids[:8]:
        print(f"  id={i:3d} mass={m_by_id[i]['mass']:6.0f} kind={m_by_id[i]['kind']:14s} pos={[round(float(x),2) for x in pos_all[-1, i]]}")

    OUT_JSON.write_text(json.dumps({
        "duration_s": round(row_times[-1], 3),
        "n_bodies": nbodies,
        "t_cairn": t_cairn,
        "t_fence": t_fence,
        "t_jb": t_jb,
        "impacts": impacts,
        "trails": trails,
        "ke_24": ke_24,
    }))
    print(f"Wrote {OUT_JSON} and {OUT_NPZ}")


if __name__ == "__main__":
    main()
