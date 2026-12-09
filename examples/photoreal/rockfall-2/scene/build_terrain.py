#!/usr/bin/env python3
"""Build alpine mountainside terrains for rockfall-v4 using `vork geo terrain`:
  1. `mountain` (collider, 121x121, spacing 0.85 m, [-51, +51]^2):
     Steep craggy alpine couloir (~33-38 deg) with two natural rocky bounce steps/lips
     so boulders take long ballistic leaps, a mid-slope trail terrace (x~1.5..3.0),
     a flat mountain pass highway shelf (x in [15.2, 23.2]), and a deep valley drop-off.
  2. `mountain_vis` (high-res broken visual terrain, 171x171, spacing 0.60 m, cliffs=True):
     Matches the collider chute floor closely while carving jagged 2-5 m fractured strata
     ledges, vertical rock ribs, and highway rock-cut crags on the flanks.
  3. `alps_bg` (multi-layered receding alpine massif, 151x151, spacing 5.0 m, 750x750 m):
     Three receding Dolomite/Swiss alpine ridge layers up to 450 m behind the couloir
     and down the highway gorge so aerial haze visibly blues distant ridges on long lenses.

Usage (from project root):
  python3 scene/build_terrain.py
"""
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from terrain_query import TerrainQuery

OUT_DIR = Path("generated/terrain")


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ridged_fbm_2d(X, Z, seed=17, octaves=5, base_freq=0.075):
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X, dtype=np.float64)
    amp = 1.0
    freq = base_freq
    for _ in range(octaves):
        ang = float(rng.uniform(0, 2 * np.pi))
        ca, sa = np.cos(ang), np.sin(ang)
        px = (X * ca - Z * sa) * freq + float(rng.uniform(-60, 60))
        pz = (X * sa + Z * ca) * freq + float(rng.uniform(-60, 60))
        ang2 = ang + float(rng.uniform(0.65, 1.35))
        ca2, sa2 = np.cos(ang2), np.sin(ang2)
        qx = (X * ca2 - Z * sa2) * freq * 1.17 + float(rng.uniform(-60, 60))
        qz = (X * sa2 + Z * ca2) * freq * 1.17 + float(rng.uniform(-60, 60))
        w1 = np.sin(px + 0.65 * np.cos(pz)) * np.cos(pz - 0.55 * np.sin(px))
        w2 = np.sin(qx - 0.70 * np.sin(qz)) * np.cos(qz + 0.60 * np.cos(qx))
        ridge = 1.0 - np.abs(w1 * 0.58 + w2 * 0.42)
        out += amp * (ridge * ridge - 0.34)
        freq *= 1.94
        amp *= 0.52
    return out


def make_collider_heightfield():
    """65x65 collider heightfield (spacing=1.60 m, extent [-51.2, +51.2]^2 -> 8,192 clean tris)."""
    nx, nz = 65, 65
    spacing = 1.60
    ox, oz = -51.2, -51.2
    xs = ox + np.arange(nx) * spacing
    zs = oz + np.arange(nz) * spacing
    X, Z = np.meshgrid(xs, zs)

    # Steep continuous alpine couloir from x=-51 (y~48m) down to road at x=+15.0 (y=0)
    dx_road = np.maximum(0.0, 15.0 - X)
    y = 0.60 * dx_road + 0.0026 * (dx_road ** 2)
    # Steep upper headwall cliff (x < -28)
    y = y + 0.34 * np.maximum(0.0, -28.0 - X)

    # TWO natural rocky bounce ledges / drop-offs in the chute that launch boulders into ballistic arcs!
    # 1. Upper crag lip around x = -15.5 (slight shelf then steeper 2.4 m drop-off)
    step1 = 1.65 * (1.0 - smoothstep(-17.5, -12.5, X))
    # 2. Lower rock-cut lip around x = +8.5 (launches speeding rocks dramatically over the cliff onto the road!)
    step2 = 1.40 * (1.0 - smoothstep(6.2, 11.2, X))
    y = y + (step1 + step2) * (1.0 - smoothstep(13.0, 15.0, X))

    # Smooth landing onto flat road shelf x in [15.0, 23.6]
    road_blend = smoothstep(12.6, 15.0, X) * (1.0 - smoothstep(23.4, 26.8, X))
    y = y * (1.0 - road_blend)

    # Deep alpine gorge drop-off beyond outer road edge (x > 23.4)
    valley_drop = -0.72 * np.maximum(0.0, X - 23.4) - 0.011 * np.maximum(0.0, X - 23.4) ** 2
    y = y + valley_drop

    # Subtle mid-slope hiker's trail shelf around x in [-0.5, +2.8] (gently levels trail, never traps rocks)
    trail_u = (X - 1.1) / 1.9
    trail_env = np.exp(-trail_u ** 2) * (1.0 - smoothstep(16.0, 26.0, np.abs(Z)))
    y_trail_flat = 0.60 * (15.0 - 1.1) + 0.0026 * ((15.0 - 1.1) ** 2) + 1.40 - 0.24 * (X - 1.1)
    y = y * (1.0 - 0.32 * trail_env) + y_trail_flat * (0.32 * trail_env)

    # Rocky couloir channeling along Z (funnels avalanche down |Z| < 8 m with towering crag flanks)
    chute_up = 1.0 - smoothstep(8.5, 15.0, X)
    chute_center = 1.1 * np.sin((X + 18.0) * 0.085) * chute_up
    az = np.abs(Z - chute_center)
    chute_walls = chute_up * (
        0.024 * np.minimum(az, 16.0) ** 2
        + 0.48 * np.maximum(0.0, az - 13.5) ** 1.24
    )
    y = y + chute_walls

    # Craggy rocky ribs & undulations (smooth enough inside chute not to trap, bold on flanks)
    rough_mask = 1.0 - smoothstep(13.0, 15.0, X) * (1.0 - smoothstep(23.5, 26.0, X))
    r_col = ridged_fbm_2d(X, Z, seed=41, octaves=3, base_freq=0.07)
    in_chute = 1.0 - smoothstep(5.5, 10.5, az)
    y = y + rough_mask * (in_chute * 0.45 + (1.0 - in_chute) * 2.2) * r_col

    # Keep road cut [15.0, 23.4] cleanly below road deck (y = -0.12 m; road deck top is +0.20 m)
    road_hard = smoothstep(14.1, 15.0, X) * (1.0 - smoothstep(23.4, 24.6, X))
    y = y * (1.0 - road_hard) + (-0.12) * road_hard

    return y, ox, oz, spacing


def sharp_alpine_peak(X, Z, cx, cz, rx, rz, height, yaw=0.0):
    """Angular faceted pyramidal alpine horn peak with sharp arête ribs (never a smooth Gaussian dune!)."""
    dx = X - cx
    dz = Z - cz
    ca, sa = math.cos(yaw), math.sin(yaw)
    ux = (dx * ca - dz * sa) / rx
    uz = (dx * sa + dz * ca) / rz
    # Sharp diamond / octagonal pyramid distance with knife-edge arêtes along axes & diagonals
    d_arete = 0.55 * (np.abs(ux) + np.abs(uz)) + 0.45 * np.maximum(np.abs(ux), np.abs(uz))
    cone = np.maximum(0.0, 1.0 - d_arete)
    # Concave cirque faces between sharp ribs -> dramatic Dolomite/Chamonix alpine horn silhouette!
    return height * (cone ** 1.45)


def make_bg_heightfield():
    """151x151 receding alpine massif & gorge surround (spacing=5.0 m, x in [-460, +290], z in [-375, +375]).
    Sculpted with sharp pyramidal Dolomite/Chamonix horns, arête ribs, and faulted cliff bands."""
    nx, nz = 151, 151
    spacing = 5.0
    ox, oz = -460.0, -375.0
    xs = ox + np.arange(nx) * spacing
    zs = oz + np.arange(nz) * spacing
    X, Z = np.meshgrid(xs, zs)

    # Layer 1: Near crag massif flanking hero couloir (x ~ -110..-170) — sharp angular peaks with deep V-cols!
    base_rise = np.clip(-48.0 - X, 0.0, 220.0) * 0.13
    ridge1 = (
        sharp_alpine_peak(X, Z, -125.0, -68.0, 74.0, 68.0, 52.0, yaw=0.35)
        + sharp_alpine_peak(X, Z, -145.0,  64.0, 78.0, 72.0, 58.0, yaw=-0.42)
        + sharp_alpine_peak(X, Z,  -98.0, 128.0, 66.0, 68.0, 48.0, yaw=0.22)
    )
    # Layer 2: Mid-distance alpine peaks & cols (x ~ -250..-310) -> distinct cool-blue haze layer!
    ridge2 = (
        sharp_alpine_peak(X, Z, -265.0, -52.0, 96.0, 88.0, 88.0, yaw=-0.28)
        + sharp_alpine_peak(X, Z, -255.0,  75.0, 92.0, 86.0, 96.0, yaw=0.50)
        + sharp_alpine_peak(X, Z, -240.0, -175.0, 92.0, 98.0, 78.0, yaw=0.15)
    )
    # Layer 3: Far towering Dolomite/Swiss horn spires (x ~ -395..-440) -> deep atmospheric blue silhouettes!
    ridge3 = (
        sharp_alpine_peak(X, Z, -410.0, -105.0, 102.0, 102.0, 128.0, yaw=0.40)
        + sharp_alpine_peak(X, Z, -420.0,   95.0, 108.0, 108.0, 138.0, yaw=-0.32)
        + sharp_alpine_peak(X, Z, -405.0,    5.0,  88.0,  82.0, 112.0, yaw=0.18)
    )
    # Receding alpine peaks visible down the mountain pass highway (-Z in cam_tele_road!)
    road_gorge_l = (
        sharp_alpine_peak(X, Z, -35.0, -165.0, 84.0, 84.0, 68.0, yaw=0.30)
        + sharp_alpine_peak(X, Z,   5.0, -295.0, 104.0, 98.0, 110.0, yaw=-0.25)
    )
    road_gorge_r = (
        sharp_alpine_peak(X, Z,  95.0, -190.0, 86.0, 88.0, 64.0, yaw=-0.35)
        + sharp_alpine_peak(X, Z, 110.0, -310.0, 98.0, 104.0, 98.0, yaw=0.45)
    )

    # Deep gorge valley floor along +X (x in [25..135]) rising gently to opposite overlook wall (x > 145)
    valley = -0.38 * np.clip(X - 24.0, 0.0, 85.0) + 0.16 * np.maximum(0.0, X - 145.0)
    flank = np.maximum(0.0, np.abs(Z) - 48.0) * 0.16 * np.clip((40.0 - X) / 110.0, 0.0, 1.0)

    # Bold multi-scale jagged alpine crags (ridged Dolomite spires, arêtes & fault scarps)
    crags = (
        24.0 * ridged_fbm_2d(X * 0.24, Z * 0.24, seed=404, octaves=5)
        + 10.5 * ridged_fbm_2d(X * 0.62, Z * 0.62, seed=505, octaves=4)
    )

    y = 4.0 + base_rise + ridge1 + ridge2 + ridge3 + road_gorge_l + road_gorge_r + flank + valley + crags

    # Depress cleanly beneath hero terrain patch [-51, +51]^2, road corridor [14..25] along Z in [-135, +135],
    # and keep the across-valley telephoto camera sightlines completely unobstructed!
    in_hero = (1.0 - smoothstep(40.0, 54.0, np.abs(X))) * (1.0 - smoothstep(40.0, 54.0, np.abs(Z)))
    in_road = (1.0 - smoothstep(5.5, 16.0, np.abs(X - 19.2))) * (1.0 - smoothstep(118.0, 138.0, np.abs(Z)))
    in_cam_gorge = smoothstep(32.0, 55.0, X) * (1.0 - smoothstep(160.0, 210.0, X)) * smoothstep(-25.0, 10.0, Z) * (1.0 - smoothstep(90.0, 130.0, Z))
    y = y - 48.0 * in_hero - 28.0 * in_road * (1.0 - in_hero)
    y = np.where(in_cam_gorge > 0.01, np.minimum(y, -18.0 * in_cam_gorge + y * (1.0 - in_cam_gorge)), y)

    return y, ox, oz, spacing


def run_geo_terrain(name, height, ox, oz, spacing, erode_steps, cliffs, out_json: Path):
    req = {
        "scene": {"version": 2, "nodes": []},
        "name": name,
        "height": [[round(float(v), 4) for v in row] for row in height],
        "origin": [ox, oz],
        "spacing": spacing,
        "height_mask": [5.0, 42.0],
        "slope_mask": [0.32, 0.96],
        "strata": {
            "datum": 0.0,
            "dip": [0.06, -0.04],
            "warp": {"amplitude": 3.0, "wavelength": 15.0, "seed": 29},
            "beds": [
                {"thickness": 2.3, "erodibility": 0.52},
                {"thickness": 1.2, "erodibility": 1.38},
                {"thickness": 3.6, "erodibility": 0.44},
                {"thickness": 1.7, "erodibility": 1.18},
            ],
        },
        "erode": {
            "steps": erode_steps,
            "rain": 0.015,
            "repose": 0.66,
        },
        "cliffs": {"retreat": 0.72, "seed": 23} if cliffs else False,
    }
    req_path = out_json.with_suffix(".req.json")
    req_path.write_text(json.dumps(req))
    res = subprocess.run(["vork", "geo", "terrain", str(req_path), "--output", str(out_json)],
                         capture_output=True, text=True)
    req_path.unlink(missing_ok=True)
    if res.returncode != 0:
        print("vork geo terrain FAILED:", res.stderr, res.stdout)
        sys.exit(res.returncode)
    print(f"OK vork geo terrain {name} -> {out_json}", flush=True)
    return json.loads(out_json.read_text())


def read_vork_buffer(buf_def: dict, base_dir: Path):
    dt_map = {"f32": (np.float32, 1), "u32": (np.uint32, 1), "vec2": (np.float32, 2), "vec3": (np.float32, 3), "vec4": (np.float32, 4)}
    dt, ncomp = dt_map[buf_def["type"]]
    if "data" in buf_def:
        return np.array(buf_def["data"], dtype=dt)
    p = base_dir / buf_def["file"]
    arr = np.fromfile(p, dtype=dt, count=buf_def["count"] * ncomp, offset=buf_def.get("offset", 0))
    return arr.reshape(buf_def["count"], ncomp) if ncomp > 1 else arr


def main():
    vis_only = "--vis-only" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Physics collider terrain (skip when --vis-only so published rigid take stays bit-identical!)
    if not vis_only:
        h_col, ox, oz, sp = make_collider_heightfield()
        rep_col = run_geo_terrain("mountain", h_col, ox, oz, sp, erode_steps=14, cliffs=False,
                                  out_json=OUT_DIR / "hero_col.json")
        ckey = next(iter(rep_col["geometry"].keys()))
        cpos = read_vork_buffer(rep_col["buffers"][rep_col["geometry"][ckey]["attributes"]["POSITION"]], OUT_DIR)
        cnor = read_vork_buffer(rep_col["buffers"][rep_col["geometry"][ckey]["attributes"]["NORMAL"]], OUT_DIR)
        cidx = read_vork_buffer(rep_col["buffers"][rep_col["geometry"][ckey]["indices"]], OUT_DIR).reshape(-1, 3)
        np.savez_compressed(OUT_DIR / "hero_col_surface.npz", pos=cpos, nor=cnor, idx=cidx)
        print(f"  Collider '{ckey}': verts={len(cpos)} tris={len(cidx)} Y=[{cpos[:,1].min():.2f}, {cpos[:,1].max():.2f}]")

    # 2. High-res broken visual hero terrain (257x257, 0.40 m cells!) matching collider chute floor
    # while carving razor-sharp alpine cliff bands, V-gullies, rock ribs, and a deeply fractured highway rock cut!
    tq_col = TerrainQuery(OUT_DIR / "hero_col_surface.npz")
    nx, nz = 257, 257
    vsp = 0.40
    vox, voz = -51.2, -51.2
    xs = vox + np.arange(nx) * vsp
    zs = voz + np.arange(nz) * vsp
    X, Z = np.meshgrid(xs, zs)

    base_y = np.zeros_like(X, dtype=np.float64)
    for iz in range(nz):
        for ix in range(nx):
            base_y[iz, ix], _ = tq_col.sample(float(xs[ix]), float(zs[iz]))

    r_macro = ridged_fbm_2d(X, Z, seed=101, octaves=5, base_freq=0.075)
    r_med = ridged_fbm_2d(X * 2.1, Z * 2.1, seed=202, octaves=4, base_freq=0.085)
    r_fine = ridged_fbm_2d(X * 4.6, Z * 4.6, seed=303, octaves=3, base_freq=0.095)
    # Sharp vertical fracture ribs & deep V-gullies running down the alpine faces (X direction)!
    r_ribs = ridged_fbm_2d(X * 0.45, Z * 1.95, seed=707, octaves=4, base_freq=0.11)
    r_gully = np.abs(ridged_fbm_2d(X * 0.35 + 11.0, Z * 1.45 - 7.0, seed=808, octaves=3, base_freq=0.09))

    not_road = 1.0 - smoothstep(13.8, 15.0, X) * (1.0 - smoothstep(23.4, 25.0, X))
    chute_core = (1.0 - smoothstep(5.0, 8.8, np.abs(Z))) * (1.0 - smoothstep(13.0, 15.2, X)) * smoothstep(-49.5, -42.0, X)
    flank_weight = (1.0 - chute_core) * not_road

    # Irregular faulted cliff-band benches (warped heavily in X & Z so NEVER regular horizontal stripes!)
    warp_y = base_y + 6.5 * r_macro + 2.8 * r_ribs + 0.14 * Z
    cliff_step = 1.45 * np.tanh(np.sin(warp_y * 0.33 + 1.8 * r_med) * 3.8)
    # Dramatic sharp alpine ribs + deep concave gullies on upper/mid flanks (snow gathers in gullies!)
    flank_relief = flank_weight * (
        4.6 * r_macro
        + 2.4 * r_ribs
        - 2.2 * np.maximum(0.0, 0.45 - r_gully)
        + 1.85 * r_med
        + 0.72 * r_fine
        + 1.30 * cliff_step
    )
    chute_relief = chute_core * not_road * (0.20 * r_med + 0.12 * r_fine - 0.10)
    H_vis = base_y + flank_relief + chute_relief

    # Deeply fractured, blocky highway rock-cut cliff along the ENTIRE left road shoulder (x in [2..14.85])!
    # Keep the lower shoulder stepping back naturally (~45-58 deg) with jagged blast-cut benches & fissures
    # right down to x=14.85 so road_hard NEVER creates a flat 75-deg concrete ramp at x=14.4..15.1!
    shoulder_recess = smoothstep(10.5, 14.7, X) * (1.0 - smoothstep(15.0, 15.6, X)) * (1.0 - chute_core)
    natural_cut_y = 0.35 + 1.15 * np.maximum(0.0, 14.85 - X) + 0.14 * np.maximum(0.0, 14.85 - X) ** 2
    H_vis = H_vis * (1.0 - shoulder_recess * 0.55) + natural_cut_y * (shoulder_recess * 0.55)

    cut_zone = smoothstep(1.5, 6.5, X) * (1.0 - smoothstep(14.65, 15.05, X)) * (1.0 - chute_core * 0.85)
    r_cut_block = ridged_fbm_2d(X * 1.4, Z * 2.8, seed=919, octaves=4, base_freq=0.16)
    r_cut_fissure = ridged_fbm_2d(X * 3.4, Z * 4.8, seed=929, octaves=3, base_freq=0.18)
    H_vis += cut_zone * (2.4 * r_cut_block + 1.15 * r_cut_fissure + 0.90 * np.tanh(np.sin((H_vis + 2.2 * r_cut_block) * 0.95) * 3.6))

    # Taper far outer corners slightly so jagged alpine background horns & sky frame the col cleanly
    outer_high = smoothstep(-22.0, -47.0, X) * smoothstep(26.0, 46.0, np.abs(Z))
    H_vis -= outer_high * 14.0

    road_hard = smoothstep(14.82, 15.12, X) * (1.0 - smoothstep(23.4, 24.4, X))
    H_vis = H_vis * (1.0 - road_hard) + (-0.12) * road_hard

    rep_vis = run_geo_terrain("mountain_vis", H_vis, vox, voz, vsp, erode_steps=30, cliffs=True,
                              out_json=OUT_DIR / "hero_vis.json")
    vkey = next(iter(rep_vis["geometry"].keys()))
    vpos = read_vork_buffer(rep_vis["buffers"][rep_vis["geometry"][vkey]["attributes"]["POSITION"]], OUT_DIR)
    vnor = read_vork_buffer(rep_vis["buffers"][rep_vis["geometry"][vkey]["attributes"]["NORMAL"]], OUT_DIR)
    vidx = read_vork_buffer(rep_vis["buffers"][rep_vis["geometry"][vkey]["indices"]], OUT_DIR).reshape(-1, 3)
    np.savez_compressed(OUT_DIR / "hero_vis_surface.npz", pos=vpos, nor=vnor, idx=vidx)
    print(f"  Visual '{vkey}': verts={len(vpos)} tris={len(vidx)} Y=[{vpos[:,1].min():.2f}, {vpos[:,1].max():.2f}]")

    # 3. Multi-layered receding alpine background ridges
    h_bg, box, boz, bsp = make_bg_heightfield()
    rep_bg = run_geo_terrain("alps_bg", h_bg, box, boz, bsp, erode_steps=16, cliffs=True,
                             out_json=OUT_DIR / "bg_vis.json")
    bkey = next(iter(rep_bg["geometry"].keys()))
    bpos = read_vork_buffer(rep_bg["buffers"][rep_bg["geometry"][bkey]["attributes"]["POSITION"]], OUT_DIR)
    bidx = read_vork_buffer(rep_bg["buffers"][rep_bg["geometry"][bkey]["indices"]], OUT_DIR).reshape(-1, 3)
    print(f"  BG massif '{bkey}': verts={len(bpos)} tris={len(bidx)} Y=[{bpos[:,1].min():.2f}, {bpos[:,1].max():.2f}]")


if __name__ == "__main__":
    main()
