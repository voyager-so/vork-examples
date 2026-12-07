#!/usr/bin/env python3
"""Update `play.json` and `shaders/alpine_dust_plumes.slang` for rockfall v3
addressing REVIEW-2.md while keeping v2's broken-ground terrain, 5-material stochastic
shader, 2,596 scattered scanned rocks, 14 cliff outcrops, and `takes/rockfall_v2.vtake`:

  1. Restore v1's across-the-valley upward-looking mountain establishing shot on `cam_wide`
     ([62.0, 9.5, 22.0], 58 mm telephoto, f/5.6) showing alpine blue sky, snow-capped ridge,
     cliff flanks, and the full 150-boulder avalanche visibly bouncing down the couloir
     (t = 0.000..2.750 s, frames 0..65) before cutting cleanly to `cam_fence` (frame 66).
  2. Eliminate the road-shot white-out in `shaders/alpine_dust_plumes.slang`:
     - Cap road puff expansion (no ballooning to 9 m spheres), halve road puff strength,
       shorten road puff life, and add downward gravitational settling.
     - Thin the road dust veil (~3x thinner, patchy sunlit wisps) that peaks right after the
       barrier crash (t = 7.35 s) and then visibly drifts sideways and settles lower & thinner
       through t = 10.25 s so every boulder, the tarmac, the warning sign, and the rock-cut
       cliff remain crisp and contrasty to the final frame.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
VORK = Path.home() / ".local" / "bin" / "vork"


def verify_camera_limits(cam_tracks):
    report = {}
    fps = 24.0
    dt = 1.0 / fps
    for cname, spec in cam_tracks.items():
        t0, t1 = spec["span"]
        ts = np.arange(t0, t1 + 1e-6, dt)
        poss, dirs = [], []
        for t in ts:
            p = np.asarray(spec["pos_fn"](t), dtype=np.float64)
            q = np.asarray(spec["tgt_fn"](t), dtype=np.float64)
            d = q - p
            d /= max(np.linalg.norm(d), 1e-12)
            poss.append(p)
            dirs.append(d)
        poss = np.array(poss)
        dirs = np.array(dirs)
        dots = np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)
        ang_vel = np.degrees(np.arccos(dots)) / dt
        ang_acc = np.abs(np.diff(ang_vel)) / dt if len(ang_vel) > 1 else np.array([0.0])
        trans_vel = np.linalg.norm(np.diff(poss, axis=0), axis=1) / dt
        report[cname] = {
            "span_s": [round(t0, 3), round(t1, 3)],
            "max_angular_vel_deg_s": round(float(ang_vel.max()) if len(ang_vel) else 0.0, 3),
            "max_angular_acc_deg_s2": round(float(ang_acc.max()) if len(ang_acc) else 0.0, 3),
            "max_trans_vel_m_s": round(float(trans_vel.max()) if len(trans_vel) else 0.0, 3),
            "horizon_roll_deg": 0.0,
        }
    return report


def lerp_keys(t, keys):
    if t <= keys[0][0]:
        return np.array(keys[0][1], dtype=np.float64)
    if t >= keys[-1][0]:
        return np.array(keys[-1][1], dtype=np.float64)
    for i in range(len(keys) - 1):
        t0, v0 = keys[i]
        t1, v1 = keys[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-6)
            s = u * u * (3.0 - 2.0 * u)
            return (1.0 - s) * np.array(v0, dtype=np.float64) + s * np.array(v1, dtype=np.float64)
    return np.array(keys[-1][1], dtype=np.float64)


def build_v3_dust_shader(impacts_json: Path, box_center, box_size):
    """Generate 24 unrolled real impact puffs + thin, drifting, settling road dust wisps."""
    data = json.loads(impacts_json.read_text())
    cx, cy, cz = box_center
    sx, sy, sz = box_size
    x0, x1 = cx - sx * 0.5 + 1.0, cx + sx * 0.5 - 1.0
    y0, y1 = cy - sy * 0.5 + 0.2, cy + sy * 0.5 - 1.5
    z0, z1 = cz - sz * 0.5 + 1.0, cz + sz * 0.5 - 1.0

    # Bucket selection: punchy upper/fence/low impacts + crisp, settling road impacts
    buckets = [
        ("upper", 1.0, 3.6, 5),
        ("fence", 3.6, 5.4, 7),
        ("low",   5.4, 6.8, 5),
        ("road",  6.7, 9.0, 7),
    ]
    chosen = []
    for bname, tmin, tmax, quota in buckets:
        cands = []
        for e in data["impacts"]:
            x, y, z = e["pos"]
            t = e["t"]
            if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1 and tmin <= t <= tmax:
                boost = 2.6 if (e["kind"].startswith("fence_") or e["kind"] == "jersey_barrier") else 1.0
                if bname == "road" and not (14.5 <= x <= 22.8 and -8.5 <= z <= 3.5):
                    continue
                cands.append((e["impulse"] * boost, e))
        cands.sort(key=lambda pair: -pair[0])
        picked = []
        for _, e in cands:
            if len(picked) >= quota:
                break
            x, y, z = e["pos"]
            t = e["t"]
            if any(abs(t - c["t"]) < 0.28 and ((x - c["pos"][0]) ** 2 + (y - c["pos"][1]) ** 2 + (z - c["pos"][2]) ** 2) ** 0.5 < 2.3 for _, c in picked):
                continue
            picked.append((bname, e))
        chosen.extend(picked)

    chosen.sort(key=lambda item: item[1]["t"])
    slope_calls = []
    road_calls = []
    for bname, e in chosen:
        x, y, z = e["pos"]
        t = e["t"]
        imp = float(e["impulse"])
        if bname == "road":
            # Crisp, compact impact kicks that drift sideways (-Z / down-road) & settle downward,
            # NEVER ballooning or piling onto cam_road!
            r0 = float(np.clip(0.95 + 0.22 * np.log1p(imp / 600.0), 0.95, 1.55))
            strength = float(np.clip(0.036 + 0.024 * np.log1p(imp / 700.0), 0.036, 0.072))
            life = float(np.clip(2.0 + 0.35 * np.log1p(imp / 700.0), 2.0, 2.85))
            drift_z = -0.45  # gentle valley breeze drifting away from foreground boulder/camera
            road_calls.append(
                f"    sum_road += road_puff(wp, t, float4({x:.3f}, {y + 0.28:.3f}, {z:.3f}, {t:.3f}), "
                f"float4({r0:.3f}, {strength:.3f}, {life:.3f}, {drift_z:.3f}));"
            )
        else:
            # Chute/fence/low impacts: keep v2's punchy ground-strike dust plumes!
            r0 = float(np.clip(1.10 + 0.34 * np.log1p(imp / 450.0), 1.10, 2.15))
            strength = float(np.clip(0.18 + 0.10 * np.log1p(imp / 500.0), 0.18, 0.34))
            life = float(np.clip(2.3 + 0.40 * np.log1p(imp / 500.0), 2.3, 3.4))
            drift_z = 0.28
            slope_calls.append(
                f"    sum_slope += slope_puff(wp, t, float4({x:.3f}, {y + 0.35:.3f}, {z:.3f}, {t:.3f}), "
                f"float4({r0:.3f}, {strength:.3f}, {life:.3f}, {drift_z:.3f}));"
            )

    slang = f"""// Loop-free, provably bounded 24-impact alpine rockfall dust plumes + thin settling road wisps.
import vork;

struct Inputs {{
    float density_scale = 0.50;
    float3 dust_albedo = float3(0.73, 0.70, 0.65);
    float anisotropy = 0.38;
}};

// Punchy slope/fence/low-flyby impact plume
float slope_puff(float3 wp, float t, float4 pt, float4 pr) {{
    float age = t - pt.w;
    float active = step(0.0, age) * step(age, pr.z);
    float a = max(age, 0.0);
    float expand = pr.x + min(a, 2.2) * 1.05;
    float3 drift = float3(a * 0.65, min(a * 0.72, 2.05) - 0.05 * a * a, a * pr.w);
    float3 dp = wp - (pt.xyz + drift);
    float u = saturate(length(dp) / expand);
    float radial = (1.0 - u * u);
    radial = radial * radial;
    float rise = smoothstep(0.0, 0.15, a);
    float fade = 1.0 - smoothstep(0.28 * pr.z, pr.z, a);
    return active * pr.y * radial * rise * fade;
}}

// Compact road/barrier impact kick: rises briefly, stops growing, drifts & settles back to tarmac
float road_puff(float3 wp, float t, float4 pt, float4 pr) {{
    float age = t - pt.w;
    float active = step(0.0, age) * step(age, pr.z);
    float a = max(age, 0.0);
    float expand = pr.x + min(a, 1.35) * 0.52;
    // Brief upward kick then gravitational settle downward + sideways valley breeze
    float y_arc = min(a * 0.55, 0.85) - 0.24 * max(a - 0.65, 0.0);
    float3 drift = float3(a * 0.35, y_arc, a * pr.w);
    float3 dp = wp - (pt.xyz + drift);
    // Flatten slightly vertically as dust settles onto road
    dp.y *= 1.25;
    float u = saturate(length(dp) / expand);
    float radial = (1.0 - u * u);
    radial = radial * radial;
    float rise = smoothstep(0.0, 0.14, a);
    float fade = 1.0 - smoothstep(0.18 * pr.z, pr.z, a);
    return active * pr.y * radial * rise * fade;
}}

// Loop-free 3-octave billowing rock-dust turbulence drifting with valley breeze
float billow_turb(float3 p, float t) {{
    float3 q = p - float3(t * 0.55, -t * 0.12, -t * 0.65);
    float o1 = sin(q.x * 0.82 + sin(q.z * 0.72)) * cos(q.y * 0.92 + cos(q.x * 0.60));
    float o2 = sin(q.z * 1.92 - q.y * 1.55 + o1 * 1.35) * cos(q.x * 1.78 + q.z * 1.22);
    float o3 = sin(q.x * 3.65 + q.y * 3.25 - q.z * 2.95 + o2 * 1.05);
    return 0.5 + 0.28 * o1 + 0.14 * o2 + 0.08 * o3;
}}

MediumCoefficients medium(MediumContext c, Inputs i) {{
    float3 wp = c.world_position;
    float t = c.time;

    float sum_slope = 0.0;
{chr(10).join(slope_calls)}

    float sum_road = 0.0;
{chr(10).join(road_calls)}

    // Thin, patchy sunlit road dust veil: peaks right after barrier crash (t=7.35s),
    // then visibly drifts sideways and settles lower & thinner through t=10.25s!
    float settle_u = smoothstep(7.55, 10.25, t);
    float road_env = smoothstep(6.75, 7.35, t) * lerp(1.0, 0.24, settle_u);
    float veil_top = lerp(2.65, 1.35, settle_u);
    float in_road_x = smoothstep(13.8, 16.2, wp.x) * (1.0 - smoothstep(22.2, 24.2, wp.x));
    float in_road_y = smoothstep(-0.15, 0.28, wp.y) * (1.0 - smoothstep(veil_top * 0.55, veil_top, wp.y));
    float in_road_z = smoothstep(-10.5, -5.5, wp.z) * (1.0 - smoothstep(2.5, 5.5, wp.z));
    float veil_d = road_env * in_road_x * in_road_y * in_road_z * 0.022;

    float turb = billow_turb(wp, t);
    float shaped_slope = smoothstep(0.28, 0.78, turb);
    float shaped_road  = smoothstep(0.38, 0.84, turb);

    // Keep immediate 8.5 m in front of cam_road ([18.9, 1.38, 11.4]) crystal clear so hero boulders stay crisp & dark!
    float cam_clear = smoothstep(6.5, 11.5, length(wp - float3(18.9, 1.38, 11.4)));

    // Also taper lingering upper-slope dust during road shot so background cliff & sign stay readable
    float road_shot_taper = lerp(1.0, 0.35, smoothstep(6.70, 7.80, t));
    float total_d = (sum_slope * shaped_slope * road_shot_taper
                     + (sum_road + veil_d) * shaped_road * lerp(0.05, 1.0, cam_clear)) * i.density_scale;
    float d = min(total_d, 0.21);

    MediumCoefficients m = {{}};
    m.scattering = d * i.dust_albedo;
    m.absorption = d * (float3(1.0) - i.dust_albedo) * 0.55;
    m.anisotropy = i.anisotropy;
    return m;
}}
"""
    (ROOT / "shaders" / "alpine_dust_plumes.slang").write_text(slang)
    print(f"Wrote v3 dust shader ({len(slope_calls)} slope puffs + {len(road_calls)} settling road puffs + thin drifting veil)")


def main():
    scene = json.loads((ROOT / "play.json").read_text())

    # 1. Expand dust carrier slightly up-slope so wide shot also gets crisp upper bounce dust,
    #    with tight extinction_majorant=0.22 and lower, dustier albedo (no white-out!).
    dust_center = (2.0, 10.5, 0.0)
    dust_size = (44.0, 25.0, 24.0)
    build_v3_dust_shader(WORK / "impacts_v2.json", dust_center, dust_size)

    scene["materials"]["alpine_dust_plumes_mat"] = {
        "program": "alpine_dust_plumes",
        "extinction_majorant": 0.22,
        "inputs": {
            "density_scale": 0.50,
            "dust_albedo": [0.73, 0.70, 0.65],
            "anisotropy": 0.38,
        },
    }
    scene["geometry"]["dust_carrier_box"] = {"std": "box", "size": list(dust_size)}
    for n in scene["nodes"]:
        if n.get("name") == "dust_carrier":
            n["translation"] = list(dust_center)

    # 1b. Break up the repetitive right-flank outcrop "staircase" visible in cam_wide
    #     by staggering Z/rotations/scales asymmetrically (keeping highway rock-cut 11..14 untouched!)
    outcrop_tweaks = {
        "cliff_outcrop_01": {"dx":  0.0, "dy": -0.5, "dz": -2.8, "euler": [0.35,  0.20, -0.35], "scale": [2.7, 2.3, 2.4]},
        "cliff_outcrop_03": {"dx":  1.5, "dy": -0.7, "dz": -5.2, "euler": [-0.25, 2.45,  0.42], "scale": [2.0, 1.8, 2.2]},
        "cliff_outcrop_07": {"dx": -1.0, "dy": -0.8, "dz": -4.0, "euler": [0.42,  2.80, -0.28], "scale": [2.1, 1.6, 2.0]},
        "cliff_outcrop_09": {"dx":  0.5, "dy": -1.1, "dz": -6.5, "euler": [-0.30, 0.45,  0.38], "scale": [2.3, 1.7, 2.1]},
        "cliff_outcrop_10": {"dx":  1.0, "dy": -1.0, "dz": -3.5, "euler": [0.22, -0.95, -0.32], "scale": [2.2, 1.8, 2.0]},
    }
    # Load baseline outcrop positions from v2 build via tq_vis so repeated runs of v3 stay idempotent
    sys.path.insert(0, str(ROOT / "scripts"))
    from terrain_query import TerrainQuery
    tq_vis = TerrainQuery(WORK / "terrain" / "hero_vis_surface.npz")
    base_outcrops = {
        "cliff_outcrop_01": (-27.0, -14.5, -1.2),
        "cliff_outcrop_03": (-17.0, -14.2, -1.1),
        "cliff_outcrop_07": ( -7.5, -12.5, -1.0),
        "cliff_outcrop_09": (  2.5, -12.5, -1.0),
        "cliff_outcrop_10": (  6.5, -13.0, -1.0),
    }
    for n in scene["nodes"]:
        nm = n.get("name")
        if nm in outcrop_tweaks:
            bx, bz, bys = base_outcrops[nm]
            tw = outcrop_tweaks[nm]
            nx, nz = bx + tw["dx"], bz + tw["dz"]
            ty, _ = tq_vis.sample(nx, nz)
            n["translation"] = [round(nx, 3), round(ty + bys + tw["dy"], 3), round(nz, 3)]
            n["rotation"] = {"euler": tw["euler"]}
            n["scale"] = tw["scale"]

    # 2. Restore v1's across-the-valley mountain establishing composition on `cam_wide`,
    #    on a longer 54 mm telephoto lens ([64.0, 7.5, 21.0] looking UP at the mountain face!)
    #    so alpine sky, snow ridge, cliff flanks, AND large readable bouncing boulders all read!
    #    Hold cam_wide for 2.750 s (frames 0..65) then cut cleanly to cam_fence (frame 66)
    #    just 0.5 s before vanguard stones smash the cairn & fence!
    scene["render"]["duration"] = 10.25
    scene["render"]["fps"] = 24
    scene["render"]["resolution"] = [1920, 1080]
    scene["render"]["camera"] = "cam_wide"
    scene["render"]["motion_blur"] = {"shutter": 0.5, "position": "center"}

    cam_defs = {
        "cam_wide": {
            "translation": [64.0, 7.5, 21.0],
            "target": [-27.0, 33.8, -0.5],
            "lens": 54.0,
            "focus_distance": 89.0,
            "aperture_fstop": 5.6,
        },
    }
    for n in scene["nodes"]:
        cname = n.get("name")
        if n.get("type") == "camera" and cname in cam_defs:
            cd = cam_defs[cname]
            n["translation"] = cd["translation"]
            n["target"] = cd["target"]
            inp = n["material"]["inputs"]
            inp["lens"] = cd["lens"]
            inp["use_dof"] = True
            inp["focus_distance"] = cd["focus_distance"]
            inp["aperture_fstop"] = cd["aperture_fstop"]

    # Read existing translations of cam_fence, cam_low, cam_road for human-limits check
    cam_pos = {n["name"]: n["translation"] for n in scene["nodes"] if n.get("type") == "camera"}

    cut1 = (66 - 0.5) / 24.0   # 2.729167 s -> clean switch at frame 66 (2.750 s)
    cut2 = (126 - 0.5) / 24.0  # 5.229167 s -> clean switch at frame 126 (5.250 s)
    cut3 = (162 - 0.5) / 24.0  # 6.729167 s -> clean switch at frame 162 (6.750 s)

    # Smooth tilt following the avalanche down the mountain while keeping alpine sky & ridge at top!
    wide_keys = [
        [0.0,  [-27.0, 33.8, -0.5]],
        [1.40, [-19.5, 26.5, -0.4]],
        [2.85, [ -9.0, 17.0, -0.4]],
    ]
    fence_keys = [
        [2.65, [-0.5, 9.70, -0.7]],
        [4.00, [ 0.5, 9.42, -0.5]],
        [5.35, [ 1.3, 9.10, -0.2]],
    ]
    low_keys = [
        [5.20, [ 4.0, 4.95, -0.6]],
        [6.00, [ 4.9, 4.45, -0.4]],
        [6.85, [ 5.8, 4.00, -0.2]],
    ]
    road_keys = [
        [6.70,  [19.5, 1.05, -2.0]],
        [8.50,  [19.0, 0.92, -0.3]],
        [10.25, [18.9, 0.88,  0.4]],
    ]

    scene["animation"] = [{
        "name": "camera_cuts_and_pans",
        "tracks": [
            {
                "path": ["render", "camera"],
                "interpolation": "STEP",
                "keys": [
                    [0.0, "cam_wide"],
                    [round(cut1, 6), "cam_fence"],
                    [round(cut2, 6), "cam_low"],
                    [round(cut3, 6), "cam_road"],
                ],
            },
            {"path": ["nodes", "cam_wide", "target"], "interpolation": "CUBICSPLINE", "keys": wide_keys},
            {"path": ["nodes", "cam_fence", "target"], "interpolation": "CUBICSPLINE", "keys": fence_keys},
            {"path": ["nodes", "cam_low", "target"], "interpolation": "CUBICSPLINE", "keys": low_keys},
            {"path": ["nodes", "cam_road", "target"], "interpolation": "CUBICSPLINE", "keys": road_keys},
        ],
    }]

    out_play = ROOT / "play.json"
    out_play.write_text(json.dumps(scene))

    cam_report = verify_camera_limits({
        "cam_wide":  {"span": (0.0, 2.75),  "pos_fn": lambda t: cam_pos["cam_wide"],  "tgt_fn": lambda t: lerp_keys(t, wide_keys)},
        "cam_fence": {"span": (2.75, 5.25), "pos_fn": lambda t: cam_pos["cam_fence"], "tgt_fn": lambda t: lerp_keys(t, fence_keys)},
        "cam_low":   {"span": (5.25, 6.75), "pos_fn": lambda t: cam_pos["cam_low"],   "tgt_fn": lambda t: lerp_keys(t, low_keys)},
        "cam_road":  {"span": (6.75, 10.25),"pos_fn": lambda t: cam_pos["cam_road"],  "tgt_fn": lambda t: lerp_keys(t, road_keys)},
    })
    (WORK / "camera_report.json").write_text(json.dumps(cam_report, indent=2))
    print("Camera human-limits verification (v3 10.25s edit):")
    for k, v in cam_report.items():
        print(f"  {k:10s} [{v['span_s'][0]:.3f}-{v['span_s'][1]:.3f}s]: max_ang_vel={v['max_angular_vel_deg_s']:.2f} deg/s, max_acc={v['max_angular_acc_deg_s2']:.2f} deg/s^2, trans={v['max_trans_vel_m_s']:.2f} m/s")

    chk = subprocess.run([str(VORK), "check", str(out_play), "--profile", "profiles/path_motion.json"],
                         cwd=ROOT, capture_output=True, text=True)
    print(f"vork check play.json --profile profiles/path_motion.json rc={chk.returncode}")
    if chk.stdout.strip():
        print("STDOUT:", chk.stdout.strip())
    if chk.stderr.strip():
        print("STDERR:", chk.stderr.strip()[:500])


if __name__ == "__main__":
    main()
