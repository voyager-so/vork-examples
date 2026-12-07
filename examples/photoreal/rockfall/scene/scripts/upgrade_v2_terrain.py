#!/usr/bin/env python3
"""Build high-detail broken-ground visual alpine terrains (`mountain_vis`, `alps_bg_vis`)
compatible with our existing `takes/rockfall_v2.vtake` (zero re-simulation needed!),
and hardlink the 4 new CC0 Poly Haven ground/cliff assets + refresh CREDITS.md.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS_PH = Path(__file__).resolve().parents[2] / "assets" / "polyhaven"
WORK = ROOT / "work"
TEX_DIR = WORK / "tex"
TERRAIN_DIR = WORK / "terrain"
VORK = Path.home() / ".local" / "bin" / "vork"

sys.path.insert(0, str(ROOT / "scripts"))
from terrain_query import TerrainQuery


def hardlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.stat().st_ino == dst.stat().st_ino:
            return
        dst.unlink()
    os.link(src, dst)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ridged_fbm_2d(X, Z, seed=17):
    """Multi-scale deterministic ridged + warped rocky noise in world metres (no stripes!)."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X, dtype=np.float64)
    amp = 1.0
    freq = 0.085
    for oct_i in range(5):
        # Random rotated basis per octave so zero directional alignment or stripes!
        ang = float(rng.uniform(0, 2 * np.pi))
        ca, sa = np.cos(ang), np.sin(ang)
        px = (X * ca - Z * sa) * freq + float(rng.uniform(-50, 50))
        pz = (X * sa + Z * ca) * freq + float(rng.uniform(-50, 50))
        ang2 = ang + float(rng.uniform(0.7, 1.3))
        ca2, sa2 = np.cos(ang2), np.sin(ang2)
        qx = (X * ca2 - Z * sa2) * freq * 1.13 + float(rng.uniform(-50, 50))
        qz = (X * sa2 + Z * ca2) * freq * 1.13 + float(rng.uniform(-50, 50))
        # Ridged craggy interference
        w1 = np.sin(px + 0.65 * np.cos(pz)) * np.cos(pz - 0.55 * np.sin(px))
        w2 = np.sin(qx - 0.70 * np.sin(qz)) * np.cos(qz + 0.60 * np.cos(qx))
        ridge = 1.0 - np.abs(w1 * 0.6 + w2 * 0.4)
        out += amp * (ridge * ridge - 0.35)
        freq *= 1.92
        amp *= 0.52
    return out


def link_new_assets_and_update_credits():
    # Hardlink rock_face_02 GLTF + textures
    rf2_src = ASSETS_PH / "rock_face_02"
    if rf2_src.exists():
        for p in rf2_src.rglob("*"):
            if p.is_file():
                hardlink(p, WORK / "assets" / "rock_face_02" / p.relative_to(rf2_src))
        print("OK hardlinked rock_face_02")

    # Hardlink 3 new ground textures
    cat_p = WORK / "rock_lib" / "catalog.json"
    cat = json.loads(cat_p.read_text())
    env_assets = cat["env_assets"]
    for key in ["brown_mud_rocks_01", "aerial_grass_rock", "rock_face_03"]:
        src_dir = ASSETS_PH / key
        files_out = {}
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                dst = TEX_DIR / f"{key}_{p.name}"
                hardlink(p, dst)
                lname = p.name.lower()
                if "diff" in lname:
                    files_out["diff"] = f"work/tex/{dst.name}"
                elif "nor" in lname:
                    files_out["nor"] = f"work/tex/{dst.name}"
                elif "rough" in lname:
                    files_out["rough"] = f"work/tex/{dst.name}"
        env_assets[key] = files_out
        print(f"OK linked {key}: {list(files_out.keys())}")
    cat_p.write_text(json.dumps(cat, indent=2))

    # Refresh CREDITS.md
    credits = json.loads((ROOT / "assets_credits.json").read_text())
    lines = [
        "# Credits & Asset Licences",
        "",
        "All external 3D models, PBR textures, and HDRIs used in `rockfall` are sourced from Poly Haven under the **CC0 1.0 Universal (Public Domain)** licence. Each licence was verified via the Poly Haven API (`https://api.polyhaven.com/info/<id>`).",
        "",
        "| Asset ID | Type | Name | Authors | Licence | Source |",
        "|---|---|---|---|---|---|",
    ]
    for aid, typ, name, authors, lic, url in credits:
        auth_str = ", ".join(authors) if authors else "Poly Haven"
        lines.append(f"| `{aid}` | {typ} | {name} | {auth_str} | {lic} | {url} |")
    lines.append("")
    lines.append("All terrain meshes, trail fence geometry, road & Jersey barrier geometry, Slang shaders, rigid-body setups, and procedural collision-timed audio were authored directly for this film.")
    (ROOT / "CREDITS.md").write_text("\n".join(lines) + "\n")
    print("OK refreshed CREDITS.md")


def run_geo_terrain(name, height, ox, oz, spacing, erode_steps, cliffs, out_json: Path):
    req = {
        "scene": {"version": 2, "nodes": []},
        "name": name,
        "height": [[round(float(v), 4) for v in row] for row in height],
        "origin": [ox, oz],
        "spacing": spacing,
        "height_mask": [5.0, 36.0],
        "slope_mask": [0.32, 0.96],
        "strata": {
            "datum": 0.0,
            "dip": [0.06, -0.04],
            "warp": {"amplitude": 2.8, "wavelength": 14.0, "seed": 23},
            "beds": [
                {"thickness": 2.2, "erodibility": 0.55},
                {"thickness": 1.1, "erodibility": 1.35},
                {"thickness": 3.4, "erodibility": 0.45},
                {"thickness": 1.6, "erodibility": 1.15},
            ],
        },
        "erode": {
            "steps": erode_steps,
            "rain": 0.015,
            "repose": 0.65,
        },
        "cliffs": {"retreat": 0.68, "seed": 19} if cliffs else False,
    }
    req_path = out_json.with_suffix(".req.json")
    req_path.write_text(json.dumps(req))
    res = subprocess.run([str(VORK), "geo", "terrain", str(req_path), "--output", str(out_json)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print("vork geo terrain FAILED:", res.stderr)
        sys.exit(res.returncode)
    req_path.unlink(missing_ok=True)
    print(f"OK vork geo terrain {name} -> {out_json.name}")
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
    link_new_assets_and_update_credits()

    # Load exact collider surface from v2 so our visual broken-ground terrain matches the
    # active boulder chute floor closely (no floating/sunken rocks!) while breaking up the
    # entire mountainside with dramatic multi-scale ledges, gullies, and fractured crags!
    tq_col = TerrainQuery(TERRAIN_DIR / "hero_surface.npz")

    # 1. High-res 151x151 broken-ground hero visual terrain (spacing = 0.60 m, [-45, +45]^2)
    nx, nz = 151, 151
    spacing = 0.60
    ox, oz = -45.0, -45.0
    xs = ox + np.arange(nx) * spacing
    zs = oz + np.arange(nz) * spacing
    X, Z = np.meshgrid(xs, zs)

    # Sample exact base collider height at every visual grid point
    base_y = np.zeros_like(X, dtype=np.float64)
    for iz in range(nz):
        for ix in range(nx):
            base_y[iz, ix], _ = tq_col.sample(float(xs[ix]), float(zs[iz]))

    # Multi-scale rocky relief: ledges, cross-gullies, ribs, craggy flanks!
    r_macro = ridged_fbm_2d(X, Z, seed=101)
    r_med = ridged_fbm_2d(X * 2.2, Z * 2.2, seed=202)
    r_fine = ridged_fbm_2d(X * 4.8, Z * 4.8, seed=303)

    # Keep the flat road strip [14.8, 23.4] cleanly below road_deck (+0.20 m)
    not_road = 1.0 - smoothstep(13.6, 15.0, X) * (1.0 - smoothstep(23.2, 24.8, X))

    # Distance from active dynamic boulder chute centerline (|Z| < 5.5, X in [-38, +14.5])
    # Inside chute floor: subtle broken rocky relief (mostly recessed slightly -0.22..+0.03 m so rocks
    # never sink into the ground while still breaking the smooth half-pipe!).
    # Outside chute (flanks |Z| > 5.5, upper crag walls, highway cliff cut): BOLD 1.5 - 4.2 m
    # fractured ledges, rocky buttresses, and deep erosion gullies!
    chute_core = (1.0 - smoothstep(4.2, 7.8, np.abs(Z))) * (1.0 - smoothstep(13.0, 15.2, X)) * smoothstep(-43.0, -37.0, X)
    flank_weight = (1.0 - chute_core) * not_road

    # Natural stepped ledges & rocky ribs on flanks and highway cut
    step_ledge = 0.85 * np.tanh(np.sin(base_y * 0.42 + r_macro * 2.4) * 2.5)
    flank_relief = flank_weight * (2.6 * r_macro + 1.15 * r_med + 0.35 * r_fine + 0.65 * step_ledge)
    # Chute floor micro-roughness (biassed slightly below collider height so dynamic boulders sit ON peaks!)
    chute_relief = chute_core * not_road * (0.20 * r_med + 0.12 * r_fine - 0.14)

    H_vis = base_y + flank_relief + chute_relief

    # Extra rocky cliff break-up on the steep highway rock-cut wall left of cam_road (X in [9..14.2], Z in [-25..-4])
    cut_wall = smoothstep(7.0, 10.5, X) * (1.0 - smoothstep(13.2, 14.5, X)) * (1.0 - smoothstep(3.0, 6.5, Z))
    H_vis += cut_wall * (1.4 * r_med + 0.55 * r_fine)

    # Hard clamp road bed strictly below road_deck (+0.20 m)
    road_hard = smoothstep(14.3, 15.1, X) * (1.0 - smoothstep(23.2, 24.2, X))
    H_vis = H_vis * (1.0 - road_hard) + (-0.12) * road_hard

    reply_vis = run_geo_terrain("mountain_vis", H_vis, ox, oz, spacing, erode_steps=26, cliffs=True,
                                out_json=TERRAIN_DIR / "hero_vis_terrain.json")
    vkey = next(iter(reply_vis["geometry"].keys()))
    vpos = read_vork_buffer(reply_vis["buffers"][reply_vis["geometry"][vkey]["attributes"]["POSITION"]], TERRAIN_DIR)
    vnor = read_vork_buffer(reply_vis["buffers"][reply_vis["geometry"][vkey]["attributes"]["NORMAL"]], TERRAIN_DIR)
    vidx = read_vork_buffer(reply_vis["buffers"][reply_vis["geometry"][vkey]["indices"]], TERRAIN_DIR).reshape(-1, 3)
    np.savez_compressed(TERRAIN_DIR / "hero_vis_surface.npz", pos=vpos, nor=vnor, idx=vidx)
    print(f"Visual hero terrain '{vkey}': verts={len(vpos)} tris={len(vidx)} Y=[{vpos[:,1].min():.2f}, {vpos[:,1].max():.2f}]")

    # 2. High-detail rugged background alpine peaks & valley cliff walls (121x121, spacing=3.8 m, cliffs=True!)
    bnx, bnz = 121, 121
    bsp = 3.8
    box, boz = -228.0, -228.0
    bxs = box + np.arange(bnx) * bsp
    bzs = boz + np.arange(bnz) * bsp
    BX, BZ = np.meshgrid(bxs, bzs)

    base_rise = np.clip(-36.0 - BX, 0.0, 140.0) * 0.28
    peak1 = 44.0 * np.exp(-((BX + 115.0) / 48.0) ** 2 - ((BZ + 48.0) / 42.0) ** 2)
    peak2 = 50.0 * np.exp(-((BX + 135.0) / 52.0) ** 2 - ((BZ - 42.0) / 46.0) ** 2)
    peak3 = 36.0 * np.exp(-((BX + 82.0) / 38.0) ** 2 - ((BZ - 98.0) / 42.0) ** 2)
    peak_road = 42.0 * np.exp(-((BX - 5.0) / 55.0) ** 2 - ((BZ + 145.0) / 48.0) ** 2)
    valley = -0.32 * np.clip(BX - 22.0, 0.0, 80.0) + 0.18 * np.maximum(0.0, BX - 115.0)
    flank = np.maximum(0.0, np.abs(BZ) - 42.0) * 0.24 * np.clip((35.0 - BX) / 90.0, 0.0, 1.0)

    # Strong multi-scale ridged Dolomite crags (ZERO smooth sine waves!)
    bg_crags = 16.0 * ridged_fbm_2d(BX * 0.28, BZ * 0.28, seed=404) + 5.5 * ridged_fbm_2d(BX * 0.72, BZ * 0.72, seed=505)
    H_bg = 12.0 + base_rise + peak1 + peak2 + peak3 + peak_road + flank + valley + bg_crags

    in_hero = (1.0 - smoothstep(34.0, 48.0, np.abs(BX))) * (1.0 - smoothstep(34.0, 48.0, np.abs(BZ)))
    in_road = (1.0 - smoothstep(5.0, 14.0, np.abs(BX - 19.0))) * (1.0 - smoothstep(82.0, 98.0, np.abs(BZ)))
    H_bg = H_bg - 42.0 * in_hero - 24.0 * in_road * (1.0 - in_hero)

    reply_bg = run_geo_terrain("alps_bg_vis", H_bg, box, boz, bsp, erode_steps=18, cliffs=True,
                               out_json=TERRAIN_DIR / "bg_vis_terrain.json")
    bkey = next(iter(reply_bg["geometry"].keys()))
    bpos = read_vork_buffer(reply_bg["buffers"][reply_bg["geometry"][bkey]["attributes"]["POSITION"]], TERRAIN_DIR)
    bidx = read_vork_buffer(reply_bg["buffers"][reply_bg["geometry"][bkey]["indices"]], TERRAIN_DIR).reshape(-1, 3)
    print(f"Visual BG terrain '{bkey}': verts={len(bpos)} tris={len(bidx)} Y=[{bpos[:,1].min():.2f}, {bpos[:,1].max():.2f}]")


if __name__ == "__main__":
    main()
