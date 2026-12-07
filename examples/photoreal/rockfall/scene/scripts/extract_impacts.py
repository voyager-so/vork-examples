#!/usr/bin/env python3
"""Extract per-body trajectories, road-arrival telemetry, and collision impulses
directly from a published vork `.vtake` archive.

Usage:
  python3 scripts/extract_impacts.py takes/rockfall_v2.vtake work/body_manifest.json work/impacts_v2.json
"""
import json
import struct
import sys
from pathlib import Path
import numpy as np


def extract(vtake_path: Path, manifest_path: Path, out_json: Path, stride: int = 4):
    """Read `.vtake` at 480/stride Hz (default stride=4 -> 120 Hz, 8.3 ms resolution)
    to extract exact trajectories & collision impulses for all bodies."""
    manifest = json.loads(manifest_path.read_text())
    m_by_id = {int(m["id"]): m for m in manifest}
    nbodies = len(manifest)

    raw = vtake_path.read_bytes()
    if len(raw) < 16 or raw[-8:] != b"VTAKE001":
        raise ValueError(f"Invalid VTAKE file: {vtake_path}")
    foff = struct.unpack("<Q", raw[-16:-8])[0]
    footer = json.loads(raw[foff:-16].decode("utf-8"))

    outputs = footer["outputs"]
    first_out = next(iter(outputs.values()))
    nticks = len(first_out)
    sample_ticks = list(range(0, nticks, stride))
    nsamp = len(sample_ticks)
    dt_sim = 1.0 / 480.0
    dt_samp = dt_sim * stride

    pos_all = np.zeros((nsamp, nbodies, 3), dtype=np.float32)
    vel_all = np.zeros((nsamp, nbodies, 3), dtype=np.float32)

    for oname, frames in outputs.items():
        if not frames:
            continue
        # Discover column indices for POSITION, velocity, id
        col0 = frames[0]["columns"]
        c_pos = next((c for c in col0 if c["array"]["semantic"] == "POSITION"), None)
        c_vel = next((c for c in col0 if c["array"]["semantic"] == "velocity"), None)
        c_id = next((c for c in col0 if c["array"]["semantic"] == "id"), None)
        if not (c_pos and c_vel and c_id):
            continue
        cnt = c_id["array"]["count"]
        # Read IDs from tick 0 (and verify per tick)
        for si, ti in enumerate(sample_ticks):
            cols = frames[ti]["columns"]
            # Map by semantic
            off_pos = off_vel = off_id = None
            for c in cols:
                sem = c["array"]["semantic"]
                if sem == "POSITION":
                    off_pos = c["offset"]
                elif sem == "velocity":
                    off_vel = c["offset"]
                elif sem == "id":
                    off_id = c["offset"]
            ids = np.frombuffer(raw, dtype="<u4", count=cnt, offset=off_id)
            p = np.frombuffer(raw, dtype="<f4", count=cnt * 3, offset=off_pos).reshape(cnt, 3)
            v = np.frombuffer(raw, dtype="<f4", count=cnt * 3, offset=off_vel).reshape(cnt, 3)
            valid = ids < nbodies
            pos_all[si, ids[valid]] = p[valid]
            vel_all[si, ids[valid]] = v[valid]

    # Detect impacts: sudden velocity change beyond gravity (dv_non_grav = v[t] - v[t-1] - g*dt)
    g_step = np.array([0.0, -9.81 * dt_samp, 0.0], dtype=np.float32)
    dv = vel_all[1:] - vel_all[:-1] - g_step[None, None, :]
    dv_mag = np.linalg.norm(dv, axis=2)  # (nsamp-1, nbodies)
    speed = np.linalg.norm(vel_all, axis=2)  # (nsamp, nbodies)

    # Extract discrete impacts with per-body cooldown (50 ms = 6 samples at 120 Hz)
    impacts = []
    cooldown = max(1, int(round(0.055 / dt_samp)))
    for bi in range(nbodies):
        m_info = m_by_id.get(bi, {})
        kind = m_info.get("kind", "boulder")
        mass = float(m_info.get("mass", 50.0))
        thresh = 0.65 if kind in ("fence_post", "fence_rail_top", "fence_rail_low", "fence_saddle", "cairn_stone") else (
            0.25 if kind == "jersey_barrier" else 1.25
        )
        last_s = -999
        for si in range(nsamp - 1):
            if si - last_s < cooldown:
                continue
            dvm = float(dv_mag[si, bi])
            if dvm >= thresh:
                # Local peak within next 2 samples
                pk = si
                for k in range(si + 1, min(si + 3, nsamp - 1)):
                    if dv_mag[k, bi] > dv_mag[pk, bi]:
                        pk = k
                t = (sample_ticks[pk + 1]) * dt_sim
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
                last_s = pk

    impacts.sort(key=lambda e: e["t"])

    # Compute continuous kinetic energy & active sliding envelope at 24 fps for scree cascade bed
    ke_24 = []
    for f in range(int(round(nticks / 20))):
        si = min(nsamp - 1, int(round((f / 24.0) / dt_samp)))
        masses = np.array([m_by_id[i]["mass"] for i in range(nbodies)], dtype=np.float64)
        sp = speed[si].astype(np.float64)
        moving = sp > 0.35
        ke = float(np.sum(0.5 * masses[moving] * (sp[moving] ** 2)))
        # Weighted centroid of moving bodies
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

    # Telemetry report:
    # 1. Fence & cairn first hit times
    fence_hits = [e for e in impacts if e["kind"].startswith("fence_")]
    cairn_hits = [e for e in impacts if e["kind"] == "cairn_stone"]
    barrier_hits = [e for e in impacts if e["kind"] == "jersey_barrier"]

    # 2. Barrier displacement (max movement of dynamic Jersey barriers)
    barrier_disp = []
    for m in manifest:
        if m["kind"] == "jersey_barrier":
            bi = m["id"]
            p0 = pos_all[0, bi]
            p1 = pos_all[-1, bi]
            disp = float(np.linalg.norm(p1 - p0))
            barrier_disp.append({"id": bi, "disp_m": round(disp, 3), "end_pos": [round(float(x), 3) for x in p1]})

    # 3. Boulders reaching the road (x in [14.5, 23.0]) and those stopping on road!
    road_boulders = []
    for m in manifest:
        if m["kind"] in ("keystone_hero", "hero_boulder", "med_boulder", "small_rock", "vanguard_small", "nudger"):
            bi = m["id"]
            xs = pos_all[:, bi, 0]
            in_road = np.where((xs >= 14.5) & (xs <= 23.2))[0]
            if len(in_road) > 0:
                t_arr = sample_ticks[in_road[0]] * dt_sim
                end_p = pos_all[-1, bi]
                end_v = float(speed[-1, bi])
                # Time when speed drops below 0.35 m/s after arriving on road
                after = speed[in_road[0]:, bi]
                slow_idx = np.where(after < 0.35)[0]
                t_stop = sample_ticks[in_road[0] + slow_idx[0]] * dt_sim if len(slow_idx) > 0 else 20.0
                road_boulders.append({
                    "id": bi,
                    "kind": m["kind"],
                    "variant": m.get("variant"),
                    "mass": m["mass"],
                    "t_arrive": round(t_arr, 2),
                    "t_stop": round(t_stop, 2),
                    "end_pos": [round(float(x), 2) for x in end_p],
                    "end_speed": round(end_v, 2),
                    "on_road_at_end": bool(14.5 <= end_p[0] <= 23.2 and abs(end_p[2]) <= 12.0),
                })

    road_boulders.sort(key=lambda r: (-r["mass"] if r["on_road_at_end"] else 0.0, r["t_arrive"]))

    # 4. Mid-slope & low-tripod flyby counts (x in [4, 15], t in [9.5, 14.5])
    s_low0 = int(round(9.5 / dt_samp))
    s_low1 = min(nsamp - 1, int(round(14.5 / dt_samp)))
    low_flybys = 0
    for m in manifest:
        if m["kind"] in ("keystone_hero", "hero_boulder", "med_boulder", "small_rock", "vanguard_small", "nudger"):
            bi = m["id"]
            xs = pos_all[s_low0:s_low1, bi, 0]
            sp = speed[s_low0:s_low1, bi]
            if np.any((xs >= 2.0) & (xs <= 16.0) & (sp > 2.0)):
                low_flybys += 1

    # 5. Top 20 biggest impact zones (for smoke dust plumes!)
    big_impacts = sorted(impacts, key=lambda e: -e["impulse"])[:40]

    summary = {
        "vtake": str(vtake_path),
        "nbodies": nbodies,
        "nticks": nticks,
        "total_impacts": len(impacts),
        "first_cairn_hit_s": cairn_hits[0]["t"] if cairn_hits else None,
        "first_fence_hit_s": fence_hits[0]["t"] if fence_hits else None,
        "n_fence_impacts": len(fence_hits),
        "first_barrier_hit_s": barrier_hits[0]["t"] if barrier_hits else None,
        "n_barrier_impacts": len(barrier_hits),
        "barrier_displacements": barrier_disp,
        "low_tripod_active_boulders_9_5_to_14_5s": low_flybys,
        "n_boulders_reaching_road": len(road_boulders),
        "n_boulders_resting_on_road": sum(1 for r in road_boulders if r["on_road_at_end"]),
        "top_road_boulders": road_boulders[:15],
        "top_impacts": big_impacts[:20],
        "ke_24fps": ke_24,
        "impacts": impacts,
    }
    out_json.write_text(json.dumps(summary, indent=2))

    print(f"=== TAKE ANALYSIS: {vtake_path.name} ===")
    print(f"Total impacts detected: {len(impacts)}")
    print(f"First cairn hit:   {summary['first_cairn_hit_s']} s (count={len(cairn_hits)})")
    print(f"First fence hit:   {summary['first_fence_hit_s']} s (count={len(fence_hits)})")
    print(f"First barrier hit: {summary['first_barrier_hit_s']} s (count={len(barrier_hits)})")
    print(f"Jersey barrier displacements: {[(b['id'], b['disp_m']) for b in barrier_disp]}")
    print(f"Active boulders past cam_low (9.5-14.5s): {low_flybys}")
    print(f"Boulders reaching road: {len(road_boulders)} | resting on road: {summary['n_boulders_resting_on_road']}")
    print("Top road boulders:")
    for r in road_boulders[:10]:
        print(f"  id={r['id']:3d} {r['variant']:18s} mass={r['mass']:6.0f}kg arr={r['t_arrive']:5.2f}s stop={r['t_stop']:5.2f}s end={r['end_pos']} v={r['end_speed']}")


if __name__ == "__main__":
    vtake_p = Path(sys.argv[1])
    man_p = Path(sys.argv[2])
    out_p = Path(sys.argv[3])
    extract(vtake_p, man_p, out_p)
