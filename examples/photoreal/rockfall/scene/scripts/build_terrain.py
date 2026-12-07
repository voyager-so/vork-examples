#!/usr/bin/env python3
"""Build the alpine mountainside hero terrain and distant ridge surround using `vork geo terrain`.

v2 tuning:
- Smooth, steep (~31-33 deg) continuous rocky couloir/chute with NO trapping bowls so the
  avalanche carries massive momentum all the way through the cairn, wooden trail fence,
  low-tripod chute, and onto the mountain road & concrete Jersey barriers.
- Dramatic high-alpine twin peaks on `alps_bg` framed cleanly against blue sky in `cam_wide`
  and `cam_road`.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "work" / "terrain"
VORK = Path.home() / ".local" / "bin" / "vork"


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_hero_heightfield():
    """Create 101x101 heightfield (spacing=0.90 m, origin=[-45,-45], extent [-45,+45]^2)."""
    nx, nz = 101, 101
    spacing = 0.90
    ox, oz = -45.0, -45.0
    xs = ox + np.arange(nx) * spacing
    zs = oz + np.arange(nz) * spacing
    X, Z = np.meshgrid(xs, zs)

    # Continuous steep downslope profile from x=-45 down to road at x=+14.5:
    # - Upper headwall (x < -25): ~40 deg (slope 0.85)
    # - Main rockfall chute (x in [-25, +14.5]): steady ~30-32 deg (slope 0.60 -> 0.52)
    #   NO trapping bowl! Monotonically descending down the chute!
    dx_road = np.maximum(0.0, 14.8 - X)
    y = 0.56 * dx_road + 0.0028 * (dx_road ** 2)
    # Extra steepness on upper headwall (x < -26)
    y = y + 0.28 * np.maximum(0.0, -26.0 - X)

    # Smooth landing onto flat road shelf x in [14.8, 23.5]
    road_blend = smoothstep(12.2, 15.0, X) * (1.0 - smoothstep(23.0, 26.5, X))
    y = y * (1.0 - road_blend)

    # Deep alpine valley drop-off beyond outer road edge (x > 23.2)
    valley_drop = -0.68 * np.maximum(0.0, X - 23.2) - 0.012 * np.maximum(0.0, X - 23.2) ** 2
    y = y + valley_drop

    # Subtle hiker's trail shelf around x in [-0.8, +2.6] (gentle 16% flattening, NOT a trap!)
    trail_u = (X - 0.9) / 1.9
    trail_env = np.exp(-trail_u ** 2) * (1.0 - smoothstep(14.0, 24.0, np.abs(Z)))
    y_trail_flat = 0.56 * (14.8 - 0.9) + 0.0028 * ((14.8 - 0.9) ** 2) - 0.24 * (X - 0.9)
    y = y * (1.0 - 0.34 * trail_env) + y_trail_flat * (0.34 * trail_env)

    # Natural rocky couloir / chute channeling along Z (funnels rocks toward |Z| < 6 m!)
    chute_up = 1.0 - smoothstep(8.0, 15.0, X)
    chute_center = 0.85 * np.sin((X + 16.0) * 0.09) * chute_up
    az = np.abs(Z - chute_center)
    chute_walls = chute_up * (
        0.028 * np.minimum(az, 15.0) ** 2
        + 0.42 * np.maximum(0.0, az - 13.0) ** 1.22
    )
    y = y + chute_walls

    # Natural rocky undulations (gentle enough never to trap boulders!)
    rough_mask = 1.0 - smoothstep(12.8, 15.0, X) * (1.0 - smoothstep(23.5, 26.0, X))
    undul = (
        0.38 * np.sin(X * 0.25 + Z * 0.19) * np.cos(Z * 0.31 - X * 0.13)
        + 0.22 * np.sin(X * 0.55 - Z * 0.47)
    )
    y = y + undul * rough_mask

    # Keep road cut [15.0, 23.2] cleanly below road deck (y = -0.10 m; road deck top is +0.20 m)
    road_hard = smoothstep(14.0, 15.0, X) * (1.0 - smoothstep(23.2, 24.4, X))
    y = y * (1.0 - road_hard) + (-0.10) * road_hard

    return y, ox, oz, spacing


def make_bg_heightfield():
    """Create 91x91 distant alpine peaks & valley surround (spacing=5.0 m, extent [-225, +225]^2)."""
    nx, nz = 91, 91
    spacing = 5.0
    ox, oz = -225.0, -225.0
    xs = ox + np.arange(nx) * spacing
    zs = oz + np.arange(nz) * spacing
    X, Z = np.meshgrid(xs, zs)

    # Alpine massif rising behind the hero slope (X < -38) to dramatic jagged Dolomite-like summits
    # Keep peaks sculpted to ~65-95m so crisp blue mountain sky fills the upper 25% of cam_wide & cam_road!
    base_rise = np.clip(-36.0 - X, 0.0, 140.0) * 0.28
    # Twin dramatic summit spires behind the chute & flanking ridges
    peak1 = 42.0 * np.exp(-((X + 115.0) / 48.0) ** 2 - ((Z + 48.0) / 42.0) ** 2)
    peak2 = 48.0 * np.exp(-((X + 135.0) / 52.0) ** 2 - ((Z - 42.0) / 46.0) ** 2)
    peak3 = 34.0 * np.exp(-((X + 82.0) / 38.0) ** 2 - ((Z - 98.0) / 42.0) ** 2)
    # Distant alpine peak down-road (-Z) visible in cam_road against sky!
    peak_road = 38.0 * np.exp(-((X - 5.0) / 55.0) ** 2 - ((Z + 145.0) / 48.0) ** 2)

    # Valley floor sloping away toward +X and -Z
    valley = -0.32 * np.clip(X - 22.0, 0.0, 80.0) + 0.18 * np.maximum(0.0, X - 115.0)
    flank = np.maximum(0.0, np.abs(Z) - 42.0) * 0.24 * np.clip((35.0 - X) / 90.0, 0.0, 1.0)

    # Sharp faceted alpine ridges
    crags = (
        6.5 * np.abs(np.sin(X * 0.033 + Z * 0.025))
        + 4.0 * np.sin(X * 0.071 - Z * 0.057)
        + 2.2 * np.cos(X * 0.12 + Z * 0.10)
    )

    y = 12.0 + base_rise + peak1 + peak2 + peak3 + peak_road + flank + valley + crags

    # Depress cleanly below hero terrain patch [-45, +45]^2 and road corridor [14..24] along Z in [-90, +90]
    in_hero = (1.0 - smoothstep(34.0, 48.0, np.abs(X))) * (1.0 - smoothstep(34.0, 48.0, np.abs(Z)))
    in_road_corridor = (1.0 - smoothstep(5.0, 14.0, np.abs(X - 19.0))) * (1.0 - smoothstep(82.0, 98.0, np.abs(Z)))
    y = y - 40.0 * in_hero - 24.0 * in_road_corridor * (1.0 - in_hero)

    return y, ox, oz, spacing


def run_geo_terrain(name: str, height: np.ndarray, ox: float, oz: float, spacing: float,
                    erode_steps: int, cliffs: bool, out_json: Path):
    req = {
        "scene": {"version": 2, "nodes": []},
        "name": name,
        "height": [[round(float(v), 4) for v in row] for row in height],
        "origin": [ox, oz],
        "spacing": spacing,
        "height_mask": [5.0, 34.0],
        "slope_mask": [0.35, 0.95],
        "strata": {
            "datum": 0.0,
            "dip": [0.08, -0.05],
            "warp": {"amplitude": 1.6, "wavelength": 18.0, "seed": 7},
            "beds": [
                {"thickness": 2.4, "erodibility": 0.65},
                {"thickness": 1.3, "erodibility": 1.25},
                {"thickness": 3.1, "erodibility": 0.50},
                {"thickness": 1.8, "erodibility": 1.05},
            ],
        },
        "erode": {
            "steps": erode_steps,
            "rain": 0.012,
            "repose": 0.66,
        },
    }
    req["cliffs"] = {"retreat": 0.45, "seed": 11} if cliffs else False

    req_path = out_json.with_suffix(".req.json")
    req_path.write_text(json.dumps(req))
    cmd = [str(VORK), "geo", "terrain", str(req_path), "--output", str(out_json)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("vork geo terrain FAILED:", res.stderr, res.stdout)
        sys.exit(res.returncode)
    print(f"OK vork geo terrain {name} -> {out_json.name}")
    req_path.unlink(missing_ok=True)
    return json.loads(out_json.read_text())


def read_vork_buffer(buf_def: dict, base_dir: Path):
    dt_map = {"f32": (np.float32, 1), "u32": (np.uint32, 1), "vec2": (np.float32, 2), "vec3": (np.float32, 3), "vec4": (np.float32, 4)}
    dt, ncomp = dt_map[buf_def["type"]]
    if "data" in buf_def:
        return np.array(buf_def["data"], dtype=dt)
    p = base_dir / buf_def["file"]
    off = buf_def.get("offset", 0)
    cnt = buf_def["count"]
    arr = np.fromfile(p, dtype=dt, count=cnt * ncomp, offset=off)
    return arr.reshape(cnt, ncomp) if ncomp > 1 else arr


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    h_hero, ox, oz, sp = make_hero_heightfield()
    reply_hero = run_geo_terrain("mountain", h_hero, ox, oz, sp, erode_steps=20, cliffs=True, out_json=OUT_DIR / "hero_terrain.json")

    geom_key = next(iter(reply_hero["geometry"].keys()))
    geom = reply_hero["geometry"][geom_key]
    pos = read_vork_buffer(reply_hero["buffers"][geom["attributes"]["POSITION"]], OUT_DIR)
    nor = read_vork_buffer(reply_hero["buffers"][geom["attributes"]["NORMAL"]], OUT_DIR)
    idx = read_vork_buffer(reply_hero["buffers"][geom["indices"]], OUT_DIR).reshape(-1, 3)

    road_pts = pos[(pos[:, 0] >= 15.2) & (pos[:, 0] <= 23.0) & (np.abs(pos[:, 2]) <= 18.0)]
    trail_pts = pos[(pos[:, 0] >= 0.0) & (pos[:, 0] <= 2.5) & (np.abs(pos[:, 2]) <= 5.5)]
    print(f"Hero terrain '{geom_key}': verts={len(pos)} tris={len(idx)} Y=[{pos[:,1].min():.2f}, {pos[:,1].max():.2f}]")
    if len(road_pts):
        print(f"  Road strip Y range: [{road_pts[:,1].min():.3f}, {road_pts[:,1].max():.3f}], median={np.median(road_pts[:,1]):.3f}")
    if len(trail_pts):
        print(f"  Trail bench Y range: [{trail_pts[:,1].min():.3f}, {trail_pts[:,1].max():.3f}], median={np.median(trail_pts[:,1]):.3f}")

    np.savez_compressed(OUT_DIR / "hero_surface.npz", pos=pos, nor=nor, idx=idx)

    h_bg, box, boz, bsp = make_bg_heightfield()
    reply_bg = run_geo_terrain("alps_bg", h_bg, box, boz, bsp, erode_steps=14, cliffs=False, out_json=OUT_DIR / "bg_terrain.json")
    bg_geom_key = next(iter(reply_bg["geometry"].keys()))
    bg_pos = read_vork_buffer(reply_bg["buffers"][reply_bg["geometry"][bg_geom_key]["attributes"]["POSITION"]], OUT_DIR)
    bg_idx = read_vork_buffer(reply_bg["buffers"][reply_bg["geometry"][bg_geom_key]["indices"]], OUT_DIR).reshape(-1, 3)
    print(f"BG terrain '{bg_geom_key}': verts={len(bg_pos)} tris={len(bg_idx)} Y=[{bg_pos[:,1].min():.2f}, {bg_pos[:,1].max():.2f}]")


if __name__ == "__main__":
    main()
