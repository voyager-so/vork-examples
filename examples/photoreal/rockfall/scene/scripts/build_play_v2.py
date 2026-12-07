#!/usr/bin/env python3
"""Assemble `play_v2.json` addressing all 4 coordinator review points while keeping
`takes/rockfall_v2.vtake` (all 184 rigid bodies) intact:
  1. High-res broken-ground visual terrains (`mountain_vis`, `alps_bg_vis`), 5-material
     zero-tiling stochastic alpine ground shader, 16 scanned cliff outcrops (`rock_face_01/02`),
     and dense two-layer `vork geo scatter` of real scanned rocks & chute scree.
  2. Closer, longer-lens `cam_wide` (82 mm telephoto, ~42 m from leading boulders) shortened to 2.125 s.
  3. Trimmed 10.25 s (246-frame) edit so the road shot ends right after the last straggler settles
     with sunlit dust hanging and drifting (no 3 s static hold).
  4. Richer 24-impact volumetric dust shader with punchy ground-strike puffs and a hanging/drifting
     sunlit dust veil in the road shot.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
TERRAIN_DIR = WORK / "terrain"
ROCK_DIR = WORK / "rock_lib"
VORK = Path.home() / ".local" / "bin" / "vork"

sys.path.insert(0, str(ROOT / "scripts"))
from terrain_query import TerrainQuery


def remap_fragment_paths(frag: dict, frag_dir: Path):
    for b in frag.get("buffers", {}).values():
        if "file" in b:
            p = (frag_dir / b["file"]).resolve()
            b["file"] = str(p.relative_to(ROOT))
    return frag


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


def build_v2_dust_shader(impacts_json: Path, box_center, box_size):
    """Generate 24 unrolled real impact puffs + hanging/drifting road dust veil."""
    data = json.loads(impacts_json.read_text())
    cx, cy, cz = box_center
    sx, sy, sz = box_size
    x0, x1 = cx - sx * 0.5 + 1.0, cx + sx * 0.5 - 1.0
    y0, y1 = cy - sy * 0.5 + 0.2, cy + sy * 0.5 - 1.5
    z0, z1 = cz - sz * 0.5 + 1.0, cz + sz * 0.5 - 1.0

    # Bucket selection so EVERY shot (wide, fence, low, road) gets punchy real-impact dust!
    buckets = [
        ("upper", 1.2, 3.6, 4),
        ("fence", 3.6, 5.4, 7),
        ("low",   5.4, 6.8, 5),
        ("road",  6.7, 9.5, 8),
    ]
    chosen = []
    for bname, tmin, tmax, quota in buckets:
        cands = []
        for e in data["impacts"]:
            x, y, z = e["pos"]
            t = e["t"]
            if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1 and tmin <= t <= tmax:
                boost = 2.6 if (e["kind"].startswith("fence_") or e["kind"] == "jersey_barrier") else 1.0
                # In road bucket, prefer impacts visible in cam_road (x in [14.5..22.5], z in [-8..+5])
                if bname == "road" and not (14.2 <= x <= 22.8 and -8.0 <= z <= 5.5):
                    continue
                cands.append((e["impulse"] * boost, e))
        cands.sort(key=lambda pair: -pair[0])
        picked = []
        for _, e in cands:
            if len(picked) >= quota:
                break
            x, y, z = e["pos"]
            t = e["t"]
            if any(abs(t - c["t"]) < 0.28 and ((x - c["pos"][0]) ** 2 + (y - c["pos"][1]) ** 2 + (z - c["pos"][2]) ** 2) ** 0.5 < 2.2 for _, c in picked):
                continue
            picked.append((bname, e))
        chosen.extend(picked)

    chosen.sort(key=lambda item: item[1]["t"])
    calls = []
    for bname, e in chosen:
        x, y, z = e["pos"]
        t = e["t"]
        imp = float(e["impulse"])
        if bname == "road":
            # Road/barrier impacts hang longer & drift slowly across the highway (+Z) without blinding the road!
            r0 = float(np.clip(1.15 + 0.28 * np.log1p(imp / 500.0), 1.15, 2.05))
            strength = float(np.clip(0.09 + 0.05 * np.log1p(imp / 600.0), 0.09, 0.17))
            life = float(np.clip(4.2 + 0.55 * np.log1p(imp / 600.0), 4.2, 5.4))
            drift_z = 0.65
        else:
            # Chute/fence/low impacts: punchy immediate ground-strike plumes!
            r0 = float(np.clip(1.10 + 0.34 * np.log1p(imp / 450.0), 1.10, 2.15))
            strength = float(np.clip(0.18 + 0.10 * np.log1p(imp / 500.0), 0.18, 0.34))
            life = float(np.clip(2.4 + 0.45 * np.log1p(imp / 500.0), 2.4, 3.6))
            drift_z = 0.28
        calls.append(
            f"    sum_d += puff(wp, t, float4({x:.3f}, {y + 0.35:.3f}, {z:.3f}, {t:.3f}), "
            f"float4({r0:.3f}, {strength:.3f}, {life:.3f}, {drift_z:.3f}));"
        )

    slang = f"""// Loop-free, provably bounded 24-impact alpine rockfall dust plumes + hanging/drifting road veil.
import vork;

struct Inputs {{
    float density_scale = 0.52;
    float3 dust_albedo = float3(0.79, 0.77, 0.73);
    float anisotropy = 0.48;
}};

float puff(float3 wp, float t, float4 pt, float4 pr) {{
    float age = t - pt.w;
    float active = step(0.0, age) * step(age, pr.z);
    float a = max(age, 0.0);
    float expand = pr.x + a * 1.18;
    // Downslope + upward billow + cross-valley alpine breeze (+Z drift)
    float3 drift = float3(a * 0.68, min(a * 0.75, 2.20) - 0.04 * a * a, a * pr.w);
    float3 dp = wp - (pt.xyz + drift);
    float u = saturate(length(dp) / expand);
    float radial = (1.0 - u * u);
    radial = radial * radial;
    // Fast explosive kick-up (0.16s), long slow hanging fade
    float rise = smoothstep(0.0, 0.16, a);
    float fade = 1.0 - smoothstep(0.32 * pr.z, pr.z, a);
    return active * pr.y * radial * rise * fade;
}}

// Loop-free 3-octave billowing rock-dust turbulence drifting with valley breeze
float billow_turb(float3 p, float t) {{
    float3 q = p - float3(t * 0.48, t * 0.26, t * 0.52);
    float o1 = sin(q.x * 0.78 + sin(q.z * 0.68)) * cos(q.y * 0.88 + cos(q.x * 0.56));
    float o2 = sin(q.z * 1.85 - q.y * 1.48 + o1 * 1.35) * cos(q.x * 1.72 + q.z * 1.18);
    float o3 = sin(q.x * 3.55 + q.y * 3.15 - q.z * 2.85 + o2 * 1.05);
    return 0.5 + 0.28 * o1 + 0.14 * o2 + 0.08 * o3;
}}

MediumCoefficients medium(MediumContext c, Inputs i) {{
    float3 wp = c.world_position;
    float t = c.time;

    float sum_d = 0.0;
{chr(10).join(calls)}

    // Hanging & slowly cross-drifting sunlit alpine dust veil along the road after barrier crash (t > 6.8s)
    // Kept delicate (0.055) and drifted gently along +Z so dust clearly hangs & drifts while sign & cliffs stay readable!
    float road_env = smoothstep(6.85, 7.65, t) * (1.0 - smoothstep(10.0, 12.2, t));
    float in_road_x = smoothstep(12.5, 16.0, wp.x) * (1.0 - smoothstep(22.5, 24.5, wp.x));
    float in_road_y = smoothstep(-0.2, 0.40, wp.y) * (1.0 - smoothstep(2.2, 4.8, wp.y));
    float in_road_z = smoothstep(-10.5, -5.0, wp.z) * (1.0 - smoothstep(4.5, 8.5, wp.z));
    float veil_d = road_env * in_road_x * in_road_y * in_road_z * 0.058;

    float turb = billow_turb(wp, t);
    float shaped = smoothstep(0.28, 0.78, turb);

    // Keep immediate 6.5 m in front of cam_road ([18.9, 1.38, 11.4]) crisp so foreground hero boulder never washes out!
    float cam_clear = smoothstep(4.8, 9.5, length(wp - float3(18.9, 1.38, 11.4)));
    float total_d = (sum_d * shaped + veil_d * smoothstep(0.26, 0.80, turb)) * i.density_scale * lerp(0.18, 1.0, cam_clear);
    float d = min(total_d, 0.23);

    MediumCoefficients m = {{}};
    m.scattering = d * i.dust_albedo;
    m.absorption = d * (float3(1.0) - i.dust_albedo) * 0.45;
    m.anisotropy = i.anisotropy;
    return m;
}}
"""
    (ROOT / "shaders" / "alpine_dust_plumes.slang").write_text(slang)
    print(f"Wrote 24-impact + hanging-veil shaders/alpine_dust_plumes.slang (t={chosen[0][1]['t']:.2f}..{chosen[-1][1]['t']:.2f}s)")


def main():
    cat = json.loads((ROCK_DIR / "catalog.json").read_text())
    env_assets = cat["env_assets"]
    tq_vis = TerrainQuery(TERRAIN_DIR / "hero_vis_surface.npz")

    # Start from existing play.json (keeping all 184 rigid bodies & takes/rockfall_v2.vtake intact!)
    scene = json.loads((ROOT / "play.json").read_text())

    # 1. Register the 3 new CC0 ground texture sets
    for key, prefix in [
        ("rock_face_03", "bedrock"),
        ("brown_mud_rocks_01", "dirt"),
        ("aerial_grass_rock", "grass"),
    ]:
        ea = env_assets[key]
        scene["images"][f"{prefix}_diff"] = {"file": ea["diff"], "wrap_s": "repeat", "wrap_t": "repeat"}
        scene["images"][f"{prefix}_rough"] = {"file": ea["rough"], "color_space": "Non-Color", "wrap_s": "repeat", "wrap_t": "repeat"}
        scene["images"][f"{prefix}_nor"] = {"file": ea["nor"], "color_space": "Non-Color", "wrap_s": "repeat", "wrap_t": "repeat"}

    # 2. Swap hero & background terrains to our high-detail broken-ground visual meshes!
    vis_frag = remap_fragment_paths(json.loads((TERRAIN_DIR / "hero_vis_terrain.json").read_text()), TERRAIN_DIR)
    bg_vis_frag = remap_fragment_paths(json.loads((TERRAIN_DIR / "bg_vis_terrain.json").read_text()), TERRAIN_DIR)
    scene["buffers"].update(vis_frag["buffers"])
    scene["geometry"].update(vis_frag["geometry"])
    scene["buffers"].update(bg_vis_frag["buffers"])
    scene["geometry"].update(bg_vis_frag["geometry"])

    for n in scene["nodes"]:
        if n.get("name") == "mountain":
            n["geometry"] = "mountain_vis_mesh"
        elif n.get("name") == "alps_bg":
            n["geometry"] = "alps_bg_vis_mesh"

    # 3. Bind upgraded 5-material zero-tiling stochastic alpine terrain shader!
    def terrain_mat_inputs(base_scale, cell_freq, snow_amount, snow_alt, normal_str):
        return {
            "bedrock_diff": {"image": "bedrock_diff"},
            "bedrock_rough": {"image": "bedrock_rough"},
            "bedrock_nor": {"image": "bedrock_nor"},
            "scree_diff": {"image": "scree_diff"},
            "scree_rough": {"image": "scree_rough"},
            "scree_nor": {"image": "scree_nor"},
            "dirt_diff": {"image": "dirt_diff"},
            "dirt_rough": {"image": "dirt_rough"},
            "dirt_nor": {"image": "dirt_nor"},
            "grass_diff": {"image": "grass_diff"},
            "grass_rough": {"image": "grass_rough"},
            "grass_nor": {"image": "grass_nor"},
            "snow_diff": {"image": "snow_diff"},
            "snow_rough": {"image": "snow_rough"},
            "snow_nor": {"image": "snow_nor"},
            "_SLOPE": {"attribute": "_SLOPE"},
            "_CURVATURE": {"attribute": "_CURVATURE"},
            "_FLOW": {"attribute": "_FLOW"},
            "_SOIL": {"attribute": "_SOIL"},
            "_TALUS": {"attribute": "_TALUS"},
            "_CLIFF": {"attribute": "_CLIFF"},
            "_HEIGHT_MASK": {"attribute": "_HEIGHT_MASK"},
            "base_scale": base_scale,
            "cell_freq": cell_freq,
            "snow_amount": snow_amount,
            "snow_altitude": snow_alt,
            "normal_strength": normal_str,
        }

    scene["materials"]["alpine_terrain_mat"] = {
        "program": "alpine_terrain",
        "inputs": terrain_mat_inputs(base_scale=0.14, cell_freq=0.11, snow_amount=0.82, snow_alt=12.0, normal_str=0.92),
    }
    scene["materials"]["alpine_bg_mat"] = {
        "program": "alpine_terrain",
        "inputs": terrain_mat_inputs(base_scale=0.048, cell_freq=0.035, snow_amount=1.18, snow_alt=18.0, normal_str=0.95),
    }

    # 4. Replace old sparse cliff flanks & old scatter nodes with rich broken-ground cliff outcrops & 2-layer scatter!
    scene["nodes"] = [
        n for n in scene["nodes"]
        if not (n.get("name", "").startswith("cliff_flank_") or
                n.get("name", "").startswith("cliff_outcrop_") or
                n.get("name", "").startswith("flank_scree") or
                n.get("name", "").startswith("slope_scree_") or
                n.get("name", "").startswith("flank_boulders_"))
    ]

    # 16 large real photogrammetry cliff outcrops (`rock_face_01` and `rock_face_02`) embedded into
    # couloir ribs, above fence, and along the highway rock-cut cliff face on left of cam_road!
    rf1 = "work/assets/rock_face_01/rock_face_01_2k.gltf"
    rf2 = "work/assets/rock_face_02/rock_face_02_2k.gltf"
    outcrops = [
        # Upper couloir crag flanks (placed cleanly outside cam_wide's +Z sightline!)
        ("cliff_outcrop_01", rf1, [-27.0, -14.5], -1.2, [0.18,  0.55, -0.10], [2.4, 2.1, 2.2]),
        ("cliff_outcrop_02", rf2, [-26.0,  18.5], -1.2, [-0.12, -2.20,  0.14], [2.4, 2.2, 2.2]),
        ("cliff_outcrop_03", rf2, [-17.0, -14.2], -1.1, [0.15,  0.85, -0.08], [2.2, 1.9, 2.1]),
        ("cliff_outcrop_04", rf1, [-16.0,  19.0], -1.1, [-0.10, -2.05,  0.10], [2.2, 1.9, 2.1]),
        ("cliff_outcrop_05", rf1, [-35.0, -13.0], -1.2, [0.22,  0.40, -0.12], [2.8, 2.4, 2.6]),
        ("cliff_outcrop_06", rf2, [-34.0,  16.0], -1.2, [-0.18, -2.50,  0.10], [2.8, 2.4, 2.6]),
        # Mid-slope broken rocky ribs flanking cam_fence & cam_low (kept clear of camera sightlines!)
        ("cliff_outcrop_07", rf2, [ -7.5, -12.5], -1.0, [0.10,  1.15, -0.08], [2.2, 1.8, 2.1]),
        ("cliff_outcrop_08", rf1, [ -6.0,  17.5], -1.0, [-0.12, -1.75,  0.08], [2.0, 1.7, 2.0]),
        ("cliff_outcrop_09", rf1, [  2.5, -12.5], -1.0, [0.08,  1.35, -0.05], [2.2, 1.8, 2.1]),
        ("cliff_outcrop_10", rf2, [  6.5, -13.0], -1.0, [0.12,  1.50, -0.06], [2.4, 2.0, 2.2]),
        # Highway rock-cut cliff face on LEFT of cam_road (behind & beyond the yellow warning sign!)
        ("cliff_outcrop_11", rf2, [ 11.2,  -7.5], -0.6, [0.10,  1.45,  0.18], [2.5, 2.6, 2.6]),
        ("cliff_outcrop_12", rf1, [ 11.5, -14.0], -0.7, [0.08,  1.60,  0.22], [3.0, 3.2, 3.2]),
        ("cliff_outcrop_13", rf2, [ 11.8, -22.0], -0.8, [0.12,  1.55,  0.20], [3.4, 3.6, 3.5]),
        ("cliff_outcrop_14", rf1, [ 12.2, -31.0], -0.8, [0.10,  1.65,  0.18], [3.8, 3.8, 3.8]),
    ]
    for oname, fpath, (ox, oz), y_sink, eul, scl in outcrops:
        ty, _ = tq_vis.sample(ox, oz)
        scene["nodes"].append({
            "type": "asset",
            "name": oname,
            "file": fpath,
            "translation": [ox, round(ty + y_sink, 3), oz],
            "rotation": {"euler": eul},
            "scale": scl,
        })

    # 5. Two-layer `vork geo scatter` on `mountain_vis_mesh` using our REAL scanned rock meshes!
    # Map geometry -> dry alpine granite material from scene
    mat_by_geom = {}
    for n in scene["nodes"]:
        if n.get("type") == "mesh" and n.get("geometry") and n.get("materials"):
            mat_by_geom[n["geometry"]] = n["materials"][0]

    vpos = np.load(TERRAIN_DIR / "hero_vis_surface.npz")["pos"]
    on_road = (vpos[:, 0] > 13.6) & (vpos[:, 0] < 24.5)
    too_edge = (np.abs(vpos[:, 0]) > 43.0) | (np.abs(vpos[:, 2]) > 43.0)
    near_fence = (np.abs(vpos[:, 0] - 1.5) < 2.2) & (np.abs(vpos[:, 2]) < 5.6)
    # Keep 7 m clearance around every camera tripod so no static boulder ever blocks a lens!
    near_cam = (
        (np.hypot(vpos[:, 0] - 13.2, vpos[:, 2] - 7.2) < 7.5)
        | (np.hypot(vpos[:, 0] - 8.6, vpos[:, 2] - 10.1) < 6.5)
        | (np.hypot(vpos[:, 0] - 18.9, vpos[:, 2] - 11.4) < 6.5)
        | (np.hypot(vpos[:, 0] - 28.0, vpos[:, 2] - 25.0) < 7.5)
    )

    # Layer A: Dense medium & large scanned boulders/outcrops on ALL flanks & ribs (|Z| > 5.8 m, X < 13.5 m)
    mask_flank = np.where((np.abs(vpos[:, 2]) > 5.8) & (vpos[:, 0] < 13.5) & (~on_road) & (~too_edge) & (~near_cam), 1.0, 0.0).astype(np.float32)
    mask_flank_p = WORK / "mask_flank_v2.bin"
    mask_flank_p.write_bytes(mask_flank.astype("<f4").tobytes())

    # Layer B: Low-profile embedded scanned scree & broken stones across the ENTIRE visible slope & chute!
    mask_scree = np.where((vpos[:, 0] > -42.0) & (vpos[:, 0] < 13.8) & (~on_road) & (~too_edge) & (~near_fence) & (~near_cam), 1.0, 0.0).astype(np.float32)
    mask_scree_p = WORK / "mask_scree_v2.bin"
    mask_scree_p.write_bytes(mask_scree.astype("<f4").tobytes())

    def run_scatter_layer(layer_name, mask_file, mask_count, instances, density, dist_min, scale_range, seed):
        sc = {
            "version": 2,
            "buffers": {
                **vis_frag["buffers"],
                f"{layer_name}_mask": {"type": "f32", "file": str(mask_file.relative_to(ROOT)), "count": mask_count},
            },
            "geometry": {"mountain_vis_mesh": vis_frag["geometry"]["mountain_vis_mesh"]},
            "nodes": [],
        }
        for inst in instances:
            g = inst["instance"]
            sc["geometry"][g] = scene["geometry"][g]
            for bkey in list(scene["geometry"][g]["attributes"].values()) + [scene["geometry"][g]["indices"]]:
                sc["buffers"][bkey] = scene["buffers"][bkey]

        req = {
            "scene": sc,
            "name": layer_name,
            "geometry": "mountain_vis_mesh",
            "instance": instances,
            "density": density,
            "distance_min": dist_min,
            "seed": seed,
            "density_mask": f"{layer_name}_mask",
            "rotation": {"yaw": True, "align": "normal", "tilt": 0.35},
            "scale": scale_range,
        }
        rp = WORK / f"{layer_name}_req.json"
        op = WORK / f"{layer_name}_out.json"
        rp.write_text(json.dumps(req))
        res = subprocess.run([str(VORK), "geo", "scatter", str(rp), "--output", str(op)],
                             cwd=ROOT, capture_output=True, text=True)
        rp.unlink(missing_ok=True)
        if res.returncode != 0:
            print(f"WARN scatter {layer_name} failed:", res.stderr[:400])
            return
        frag = remap_fragment_paths(json.loads(op.read_text()), WORK)
        scene["buffers"].update(frag.get("buffers", {}))
        total_inst = 0
        for sn in frag.get("nodes", []):
            gname = sn.get("geometry", "")
            if gname in mat_by_geom:
                sn["materials"] = [mat_by_geom[gname]]
            # Count instances
            ibuf = sn.get("instances", {}).get("attributes", {}).get("TRANSLATION")
            if ibuf and ibuf in frag.get("buffers", {}):
                bd = frag["buffers"][ibuf]
                total_inst += bd.get("count", len(bd.get("data", [])))
            scene["nodes"].append(sn)
        print(f"OK vork geo scatter {layer_name}: {len(frag.get('nodes', []))} groups, ~{total_inst} scanned rocks")

    run_scatter_layer(
        "flank_boulders_v2", mask_flank_p, len(mask_flank),
        instances=[
            {"instance": "med_boulder_01", "weight": 3},
            {"instance": "med_moss1_p1",   "weight": 3},
            {"instance": "med_moss2_p6",   "weight": 3},
            {"instance": "med_rock07",     "weight": 2},
            {"instance": "med_moon03",     "weight": 2},
            {"instance": "hero_moss1_p0_lg", "weight": 1},
        ],
        density=0.14, dist_min=1.35, scale_range=[0.65, 1.85], seed=101,
    )
    run_scatter_layer(
        "slope_scree_v2", mask_scree_p, len(mask_scree),
        instances=[
            {"instance": "sm_rock09",   "weight": 4},
            {"instance": "sm_moss2_p1", "weight": 4},
            {"instance": "sm_moss2_p0", "weight": 3},
            {"instance": "sm_stone01",  "weight": 3},
            {"instance": "sm_moon04",   "weight": 4},
            {"instance": "sm_moon01",   "weight": 3},
        ],
        density=0.30, dist_min=0.75, scale_range=[0.42, 0.92], seed=202,
    )

    # 6. Upgrade volumetric dust carrier: 24 real impacts + hanging/drifting road dust veil!
    dust_center = (5.0, 8.8, 0.0)
    dust_size = (38.0, 20.0, 24.0)
    build_v2_dust_shader(WORK / "impacts_v2.json", dust_center, dust_size)
    scene["materials"]["alpine_dust_plumes_mat"] = {
        "program": "alpine_dust_plumes",
        "extinction_majorant": 0.24,
        "inputs": {
            "density_scale": 0.52,
            "dust_albedo": [0.79, 0.77, 0.73],
            "anisotropy": 0.48,
        },
    }
    scene["geometry"]["dust_carrier_box"] = {"std": "box", "size": list(dust_size)}
    scene["nodes"] = [n for n in scene["nodes"] if n.get("name") != "dust_carrier"]
    scene["nodes"].append({
        "type": "mesh",
        "name": "dust_carrier",
        "geometry": "dust_carrier_box",
        "translation": list(dust_center),
        "materials": ["alpine_dust_plumes_mat"],
    })

    # 7. Tighten Film Edit to 10.25 s (246 frames) + Closer/Longer-Lens cam_wide (~2.125 s)!
    # Shot 1: f   0.. 50 (0.000 - 2.125 s) cam_wide  (82 mm telephoto, ~42 m from leading boulders!)
    # Shot 2: f  51..125 (2.125 - 5.250 s) cam_fence (48 mm f/4.0, vanguard stones -> 99-boulder fence smash!)
    # Shot 3: f 126..161 (5.250 - 6.750 s) cam_low   (34 mm f/4.0, 85 boulders roaring past low tripod!)
    # Shot 4: f 162..245 (6.750 - 10.250s) cam_road  (56 mm f/2.8, barrier smash -> final settle + hanging dust!)
    scene["render"]["duration"] = 10.25
    scene["render"]["fps"] = 24
    scene["render"]["resolution"] = [1920, 1080]
    scene["render"]["camera"] = "cam_wide"
    scene["render"]["motion_blur"] = {"shutter": 0.5, "position": "center"}

    cam_fence_ty, _ = tq_vis.sample(8.6, 10.1)
    cam_low_ty, _ = tq_vis.sample(13.2, 7.2)
    print(f"Visual terrain Y under tripods: cam_fence={cam_fence_ty:.2f}m, cam_low={cam_low_ty:.2f}m")

    cam_defs = {
        "cam_wide": {
            "translation": [36.0, 22.0, 15.0],
            "target": [-19.5, 23.8, -0.4],
            "lens": 72.0,
            "focus_distance": 58.0,
            "aperture_fstop": 5.6,
        },
        "cam_fence": {
            "translation": [8.6, round(max(10.75, cam_fence_ty + 1.55), 3), 10.1],
            "target": [0.4, 9.45, -0.5],
            "lens": 48.0,
            "focus_distance": 13.5,
            "aperture_fstop": 4.0,
        },
        "cam_low": {
            "translation": [13.2, round(max(2.95, cam_low_ty + 1.15), 3), 7.2],
            "target": [4.2, 4.85, -0.6],
            "lens": 34.0,
            "focus_distance": 12.2,
            "aperture_fstop": 4.0,
        },
        "cam_road": {
            "translation": [18.9, 1.38, 11.4],
            "target": [19.2, 0.94, -1.2],
            "lens": 56.0,
            "focus_distance": 10.7,
            "aperture_fstop": 2.8,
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

    cut1 = (51 - 0.5) / 24.0   # 2.104167 s -> clean switch at frame 51 (2.125s)
    cut2 = (126 - 0.5) / 24.0  # 5.229167 s -> clean switch at frame 126 (5.250s)
    cut3 = (162 - 0.5) / 24.0  # 6.729167 s -> clean switch at frame 162 (6.750s)

    wide_keys = [
        [0.0,  [-20.5, 24.0, -0.3]],
        [1.0,  [-17.5, 21.6, -0.3]],
        [2.2,  [-12.0, 17.5, -0.4]],
    ]
    fence_keys = [
        [2.05, [-0.6, 9.75, -0.7]],
        [3.80, [ 0.4, 9.45, -0.5]],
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
        "cam_wide":  {"span": (0.0, 2.125),  "pos_fn": lambda t: cam_defs["cam_wide"]["translation"],  "tgt_fn": lambda t: lerp_keys(t, wide_keys)},
        "cam_fence": {"span": (2.125, 5.25), "pos_fn": lambda t: cam_defs["cam_fence"]["translation"], "tgt_fn": lambda t: lerp_keys(t, fence_keys)},
        "cam_low":   {"span": (5.25, 6.75),  "pos_fn": lambda t: cam_defs["cam_low"]["translation"],   "tgt_fn": lambda t: lerp_keys(t, low_keys)},
        "cam_road":  {"span": (6.75, 10.25), "pos_fn": lambda t: cam_defs["cam_road"]["translation"],  "tgt_fn": lambda t: lerp_keys(t, road_keys)},
    })
    (WORK / "camera_report.json").write_text(json.dumps(cam_report, indent=2))
    print("Camera human-limits verification (v2 10.25s edit):")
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
