#!/usr/bin/env python3
"""Build the complete `rockfall` v2 scene JSON and invoke `vork sim rigid` (dt=1/480).

v2 improvements over v1:
- Zero initial overlaps: level horizontal wooden fence footings + verified >=6mm clearances.
- Continuous steep 32-deg rocky couloir (from v2 terrain) + realistic tumbling friction (0.38-0.44)
  so dozens of irregular scanned boulders pour all the way through the cairn, fence, low tripod,
  and onto the alpine road & concrete Jersey barriers.
- Upgraded Slang shaders: triplanar normal-mapped alpine terrain + wind-sculpted snow breakup,
  dark charcoal alpine tarmac, weathered yellow diamond "FALLING ROCKS" pictogram warning sign.
- Extended 180m road & barrier line, cinematic sky-framed `cam_wide`, dramatic `cam_low`.
"""
import json
import math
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


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    s = math.sin(angle * 0.5)
    c = math.cos(angle * 0.5)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float64)


def random_quat(rng):
    u1, u2, u3 = rng.random(3)
    s1 = math.sqrt(1.0 - u1)
    s2 = math.sqrt(u1)
    t1 = 2.0 * math.pi * u2
    t2 = 2.0 * math.pi * u3
    return np.array([s1 * math.sin(t1), s1 * math.cos(t1), s2 * math.sin(t2), s2 * math.cos(t2)], dtype=np.float64)


def quat_to_mat3(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def build_closed_prism_mesh(profile_xy, z_len, out_bin: Path):
    pts = np.asarray(profile_xy, dtype=np.float64)
    n = len(pts)
    hz = z_len * 0.5
    verts, norms, uvs, tris = [], [], [], []

    def add_quad(p0, p1, p2, p3, u0, u1, v0, v1):
        nr = np.cross(p1 - p0, p2 - p0)
        nr = nr / max(np.linalg.norm(nr), 1e-12)
        base = len(verts)
        verts.extend([p0, p1, p2, p3])
        norms.extend([nr, nr, nr, nr])
        uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
        tris.append([base, base + 1, base + 2])
        tris.append([base, base + 2, base + 3])

    perim = 0.0
    for i in range(n):
        j = (i + 1) % n
        seg = float(np.linalg.norm(pts[j] - pts[i]))
        p0 = np.array([pts[i, 0], pts[i, 1], -hz])
        p1 = np.array([pts[j, 0], pts[j, 1], -hz])
        p2 = np.array([pts[j, 0], pts[j, 1], +hz])
        p3 = np.array([pts[i, 0], pts[i, 1], +hz])
        add_quad(p0, p1, p2, p3, perim, perim + seg, 0.0, z_len)
        perim += seg

    cx, cy = pts.mean(axis=0)
    for sign_z in (+1.0, -1.0):
        base = len(verts)
        verts.append(np.array([cx, cy, sign_z * hz]))
        norms.append(np.array([0.0, 0.0, sign_z]))
        uvs.append([cx, cy])
        for i in range(n):
            verts.append(np.array([pts[i, 0], pts[i, 1], sign_z * hz]))
            norms.append(np.array([0.0, 0.0, sign_z]))
            uvs.append([pts[i, 0], pts[i, 1]])
        for i in range(n):
            j = (i + 1) % n
            if sign_z > 0:
                tris.append([base, base + 1 + i, base + 1 + j])
            else:
                tris.append([base, base + 1 + j, base + 1 + i])

    pos_arr = np.asarray(verts, dtype=np.float32)
    nor_arr = np.asarray(norms, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    idx_arr = np.asarray(tris, dtype=np.uint32).reshape(-1)
    v0, v1, v2 = pos_arr[idx_arr[0::3]], pos_arr[idx_arr[1::3]], pos_arr[idx_arr[2::3]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    assert vol > 0, f"Prism negative volume {vol}"

    pb = pos_arr.astype("<f4").tobytes()
    nb = nor_arr.astype("<f4").tobytes()
    ub = uv_arr.astype("<f4").tobytes()
    ib = idx_arr.astype("<u4").tobytes()
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(pb + nb + ub + ib)

    hull = [[round(float(px), 5), round(float(py), 5), round(float(z), 5)] for z in (-hz, +hz) for px, py in pts]
    return {
        "bin": str(out_bin.relative_to(ROOT)),
        "vcount": len(pos_arr),
        "icount": len(idx_arr),
        "off_pos": 0,
        "off_nor": len(pb),
        "off_uv": len(pb) + len(nb),
        "off_idx": len(pb) + len(nb) + len(ub),
        "vol": vol,
        "hull": hull,
    }


def make_scaled_rock_bin(cat_entry: dict, scale_xyz, out_bin: Path):
    src_bin = ROOT / cat_entry["bin"]
    raw = src_bin.read_bytes()
    vc = cat_entry["vcount"]
    ic = cat_entry["icount"]
    pos = np.frombuffer(raw, dtype="<f4", count=vc * 3, offset=cat_entry["off_pos"]).reshape(vc, 3).copy()
    nor = np.frombuffer(raw, dtype="<f4", count=vc * 3, offset=cat_entry["off_nor"]).reshape(vc, 3).copy()
    uv = np.frombuffer(raw, dtype="<f4", count=vc * 2, offset=cat_entry["off_uv"]).reshape(vc, 2).copy()
    idx = np.frombuffer(raw, dtype="<u4", count=ic, offset=cat_entry["off_idx"]).copy()

    sx, sy, sz = scale_xyz
    pos[:, 0] *= sx
    pos[:, 1] *= sy
    pos[:, 2] *= sz
    nor[:, 0] /= sx
    nor[:, 1] /= sy
    nor[:, 2] /= sz
    nlen = np.linalg.norm(nor, axis=1, keepdims=True)
    nor = np.where(nlen > 1e-6, nor / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    pb = pos.astype("<f4").tobytes()
    nb = nor.astype("<f4").tobytes()
    ub = uv.astype("<f4").tobytes()
    ib = idx.astype("<u4").tobytes()
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(pb + nb + ub + ib)

    hull = np.asarray(cat_entry["hull_unit"], dtype=np.float64) * np.array([sx, sy, sz])[None, :]
    vol = cat_entry["vol_unit"] * sx * sy * sz
    return {
        "bin": str(out_bin.relative_to(ROOT)),
        "vcount": vc,
        "icount": ic,
        "off_pos": 0,
        "off_nor": len(pb),
        "off_uv": len(pb) + len(nb),
        "off_idx": len(pb) + len(nb) + len(ub),
        "vol": float(vol),
        "hull": hull,
        "radius": float(np.max(np.linalg.norm(hull, axis=1))),
    }


def add_mesh_buffers(scene, name, info):
    scene["buffers"][f"{name}_pos"] = {"type": "vec3", "file": info["bin"], "offset": info["off_pos"], "count": info["vcount"]}
    scene["buffers"][f"{name}_nor"] = {"type": "vec3", "file": info["bin"], "offset": info["off_nor"], "count": info["vcount"]}
    scene["buffers"][f"{name}_uv"] = {"type": "vec2", "file": info["bin"], "offset": info["off_uv"], "count": info["vcount"]}
    scene["buffers"][f"{name}_idx"] = {"type": "u32", "file": info["bin"], "offset": info["off_idx"], "count": info["icount"]}
    scene["geometry"][name] = {
        "attributes": {
            "POSITION": f"{name}_pos",
            "NORMAL": f"{name}_nor",
            "TEXCOORD_0": f"{name}_uv",
        },
        "indices": f"{name}_idx",
    }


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


def main():
    rng = np.random.default_rng(20261208)
    cat_data = json.loads((ROCK_DIR / "catalog.json").read_text())
    rocks_cat = cat_data["rocks"]
    env_assets = cat_data["env_assets"]

    tq = TerrainQuery(TERRAIN_DIR / "hero_surface.npz")
    hero_frag = remap_fragment_paths(json.loads((TERRAIN_DIR / "hero_terrain.json").read_text()), TERRAIN_DIR)
    bg_frag = remap_fragment_paths(json.loads((TERRAIN_DIR / "bg_terrain.json").read_text()), TERRAIN_DIR)

    scene = {
        "version": 2,
        "render": {
            "resolution": [1920, 1080],
            "fps": 24,
            "duration": 20.0,
            "camera": "cam_wide",
            "motion_blur": {"shutter": 0.5, "position": "center"},
        },
        "composition": {
            "space": "3d",
            "view": {
                "program": "std/agx",
                "inputs": {
                    "exposure": -0.30,
                    "look": "medium_high_contrast",
                },
            },
            "compositor": [
                {"material": "film_finish_mat"},
            ],
        },
        "programs": {
            "alpine_terrain": {"file": "shaders/alpine_terrain.slang"},
            "alpine_road": {"file": "shaders/alpine_road.slang"},
            "concrete_barrier": {"file": "shaders/concrete_barrier.slang"},
            "warning_sign": {"file": "shaders/warning_sign.slang"},
            "film_finish": {"file": "shaders/film_finish.slang"},
        },
        "images": {},
        "buffers": {},
        "geometry": {},
        "materials": {},
        "nodes": [],
        "animation": [],
    }

    scene["buffers"].update(hero_frag["buffers"])
    scene["geometry"].update(hero_frag["geometry"])
    scene["buffers"].update(bg_frag["buffers"])
    scene["geometry"].update(bg_frag["geometry"])

    # Register images
    scene["images"]["hdri_alps"] = {"file": env_assets["pizzo_pernice"]["hdr"]}
    for key, prefix in [
        ("cliff_side", "cliff"),
        ("aerial_rocks_02", "scree"),
        ("snow_02", "snow"),
        ("asphalt_05", "asphalt"),
        ("concrete_wall_003", "conc"),
        ("weathered_brown_planks", "wood"),
        ("rust_coarse_01", "rust"),
    ]:
        ea = env_assets[key]
        if "diff" in ea:
            scene["images"][f"{prefix}_diff"] = {"file": ea["diff"], "wrap_s": "repeat", "wrap_t": "repeat"}
        if "rough" in ea:
            scene["images"][f"{prefix}_rough"] = {"file": ea["rough"], "color_space": "Non-Color", "wrap_s": "repeat", "wrap_t": "repeat"}
        if "nor" in ea:
            scene["images"][f"{prefix}_nor"] = {"file": ea["nor"], "color_space": "Non-Color", "wrap_s": "repeat", "wrap_t": "repeat"}

    # Scanned rock materials
    seen_models = set()
    for rkey, rinfo in rocks_cat.items():
        mid = rinfo["model_id"]
        if mid in seen_models:
            continue
        seen_models.add(mid)
        tmap = rinfo["textures"]
        scene["images"][f"rock_{mid}_diff"] = {"file": tmap["diff"]}
        scene["images"][f"rock_{mid}_nor"] = {"file": tmap["nor"], "color_space": "Non-Color"}
        scene["images"][f"rock_{mid}_mr"] = {"file": tmap["mr"], "color_space": "Non-Color"}

        factor = [0.90, 0.91, 0.94]
        if mid.startswith("moon_rock"):
            factor = [0.96, 0.98, 1.0]
        elif mid == "boulder_01":
            factor = [0.96, 0.97, 0.99]

        mr_ch = "g" if rinfo["is_arm"] else "r"
        scene["materials"][f"mat_{mid}"] = {
            "program": "std/openpbr",
            "inputs": {
                "base_color": {"image": f"rock_{mid}_diff", "factor": factor},
                "specular_roughness": {"image": f"rock_{mid}_mr", "channel": mr_ch, "factor": 1.0},
                "geometry_normal": {"image": f"rock_{mid}_nor"},
                "specular_weight": 0.42,
                "specular_ior": 1.50,
            },
        }

    # Scene materials
    scene["materials"]["film_finish_mat"] = {
        "program": "film_finish",
        "inputs": {"vignette_strength": 0.22, "vignette_power": 2.4, "grain_strength": 0.012},
    }
    scene["materials"]["alpine_terrain_mat"] = {
        "program": "alpine_terrain",
        "inputs": {
            "cliff_diff": {"image": "cliff_diff"},
            "cliff_rough": {"image": "cliff_rough"},
            "cliff_nor": {"image": "cliff_nor"},
            "scree_diff": {"image": "scree_diff"},
            "scree_rough": {"image": "scree_rough"},
            "scree_nor": {"image": "scree_nor"},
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
            "rock_scale": 0.16,
            "scree_scale": 0.26,
            "snow_scale": 0.20,
            "snow_amount": 0.72,
            "snow_altitude": 13.0,
            "normal_strength": 0.85,
        },
    }
    scene["materials"]["alpine_bg_mat"] = {
        "program": "alpine_terrain",
        "inputs": {
            "cliff_diff": {"image": "cliff_diff"},
            "cliff_rough": {"image": "cliff_rough"},
            "cliff_nor": {"image": "cliff_nor"},
            "scree_diff": {"image": "scree_diff"},
            "scree_rough": {"image": "scree_rough"},
            "scree_nor": {"image": "scree_nor"},
            "snow_diff": {"image": "snow_diff"},
            "snow_rough": {"image": "snow_rough"},
            "snow_nor": {"image": "snow_nor"},
            "_SLOPE": {"attribute": "_SLOPE"},
            "_CURVATURE": {"attribute": "_CURVATURE"},
            "_FLOW": {"attribute": "_FLOW"},
            "_SOIL": {"attribute": "_SOIL"},
            "_TALUS": {"attribute": "_TALUS"},
            "_CLIFF": {"attribute": "_SLOPE"},
            "_HEIGHT_MASK": {"attribute": "_HEIGHT_MASK"},
            "rock_scale": 0.06,
            "scree_scale": 0.09,
            "snow_scale": 0.055,
            "snow_amount": 1.15,
            "snow_altitude": 18.0,
            "normal_strength": 0.90,
        },
    }
    scene["materials"]["alpine_road_mat"] = {
        "program": "alpine_road",
        "inputs": {
            "asphalt_diff": {"image": "asphalt_diff"},
            "asphalt_rough": {"image": "asphalt_rough"},
            "asphalt_nor": {"image": "asphalt_nor"},
            "road_x_min": 15.2,
            "road_x_max": 23.0,
            "uv_scale": 0.68,
        },
    }
    scene["materials"]["jersey_barrier_mat"] = {
        "program": "concrete_barrier",
        "inputs": {
            "conc_diff": {"image": "conc_diff"},
            "conc_rough": {"image": "conc_rough"},
            "conc_nor": {"image": "conc_nor"},
        },
    }
    scene["materials"]["fence_wood_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "wood_diff", "factor": [0.74, 0.70, 0.64]},
            "specular_roughness": {"image": "wood_rough", "channel": "r", "factor": 1.0},
            "geometry_normal": {"image": "wood_nor"},
            "specular_weight": 0.28,
        },
    }
    # Dark natural alpine fieldstone for buried fence footings & cairn slate pad
    scene["materials"]["stone_footing_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "scree_diff", "factor": [0.46, 0.47, 0.49]},
            "specular_roughness": {"image": "scree_rough", "channel": "r", "factor": 1.0},
            "geometry_normal": {"image": "scree_nor"},
            "specular_weight": 0.25,
        },
    }
    scene["materials"]["rust_steel_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "rust_diff", "factor": [0.72, 0.65, 0.58]},
            "base_metalness": 0.72,
            "specular_roughness": {"image": "rust_rough", "channel": "r", "factor": 0.95},
            "geometry_normal": {"image": "rust_nor"},
        },
    }
    scene["materials"]["warning_sign_mat"] = {
        "program": "warning_sign",
        "inputs": {"grime_amount": 0.32},
    }
    scene["materials"]["alpine_haze_mat"] = {
        "program": "std/height_fog",
        "inputs": {
            "density": 0.0012,
            "falloff": 0.022,
            "base_height": -14.0,
            "color": [0.74, 0.84, 0.97],
            "absorption_color": [0.02, 0.02, 0.03],
            "anisotropy": 0.35,
        },
    }

    # -------------------------------------------------------------------------
    # Build Closed Bevelled Prop Geometries
    # -------------------------------------------------------------------------
    PROP_DIR = WORK / "props"
    PROP_DIR.mkdir(parents=True, exist_ok=True)

    # Extended 180 m alpine pass road deck (z in [-90, +90])
    road_profile = [
        (13.0, -0.85),
        (23.5, -0.85),
        (23.5,  0.14),
        (23.3,  0.20),
        (15.2,  0.20),
        (14.5,  0.16),
        (13.0, -0.25),
    ]
    road_info = build_closed_prism_mesh(road_profile, z_len=180.0, out_bin=PROP_DIR / "road_deck.bin")
    add_mesh_buffers(scene, "road_deck_geom", road_info)

    # Precast concrete Jersey barrier (0.62 m base, 0.90 m tall, 2.96 m long)
    jb_pts = np.array([
        (-0.31, -0.40),
        ( 0.31, -0.40),
        ( 0.31, -0.30),
        ( 0.18, -0.14),
        ( 0.11,  0.46),
        ( 0.09,  0.50),
        (-0.09,  0.50),
        (-0.11,  0.46),
        (-0.18, -0.14),
        (-0.31, -0.30),
    ], dtype=np.float64)
    jb_pts[:, 1] -= np.mean(jb_pts[:, 1])
    jb_min_y = float(jb_pts[:, 1].min())
    jb_info = build_closed_prism_mesh(jb_pts, z_len=2.96, out_bin=PROP_DIR / "jersey_barrier.bin")
    add_mesh_buffers(scene, "jersey_barrier_geom", jb_info)

    # Bevelled wooden fence timbers + deep buried fieldstone footings
    scene["geometry"]["fence_post_geom"] = {"std": "rounded_box", "size": [0.16, 1.20, 0.16], "radius": 0.015, "segments": 4}
    scene["geometry"]["fence_rail_geom"] = {"std": "rounded_box", "size": [0.065, 0.13, 2.34], "radius": 0.010, "segments": 4}
    scene["geometry"]["fence_rail_low_geom"] = {"std": "rounded_box", "size": [0.065, 0.13, 2.20], "radius": 0.010, "segments": 4}
    scene["geometry"]["fence_saddle_geom"] = {"std": "rounded_box", "size": [0.10, 0.44, 0.10], "radius": 0.008, "segments": 4}
    scene["geometry"]["fence_footing_geom"] = {"std": "rounded_box", "size": [0.56, 1.40, 0.56], "radius": 0.04, "segments": 4}
    scene["geometry"]["cairn_plinth_geom"] = {"std": "rounded_box", "size": [1.05, 0.90, 1.05], "radius": 0.06, "segments": 4}
    scene["geometry"]["sign_post_geom"] = {"std": "rounded_box", "size": [0.075, 2.15, 0.075], "radius": 0.008, "segments": 4}
    scene["geometry"]["sign_plate_geom"] = {"std": "rounded_box", "size": [0.62, 0.62, 0.026], "radius": 0.008, "segments": 4}

    # Static world nodes
    scene["nodes"].extend([
        {"type": "mesh", "name": "mountain", "geometry": "mountain_mesh", "materials": ["alpine_terrain_mat"]},
        {"type": "mesh", "name": "alps_bg", "geometry": "alps_bg_mesh", "materials": ["alpine_bg_mat"]},
        {"type": "mesh", "name": "road_deck", "geometry": "road_deck_geom", "materials": ["alpine_road_mat"]},
        {
            "type": "light",
            "name": "env_sky",
            "shape": "environment",
            "material": {"program": "std/environment_image", "inputs": {"image": {"image": "hdri_alps"}}},
            "energy": 1.05,
            "rotation": {"euler": [0.0, 2.05, 0.0]},
            "medium": "alpine_haze_mat",
        },
        {
            "type": "light",
            "name": "alpine_sun",
            "shape": "sun",
            "energy": 4.4,
            "color": [1.0, 0.95, 0.87],
            "angle": 0.011,
            "translation": [32.0, 36.0, -34.0],
            "target": [0.0, 6.0, 0.0],
        },
    ])

    # Static cliff outcrops framing upper chute flanks
    for cname, cpos, ceul, cscl in [
        ("cliff_flank_L1", [-27.0, 0.0, -14.8], [0.15, 0.65, -0.10], [3.4, 3.0, 3.2]),
        ("cliff_flank_R1", [-25.0, 0.0,  15.0], [-0.10, -2.35, 0.12], [3.5, 3.1, 3.3]),
        ("cliff_flank_L2", [-13.0, 0.0, -16.2], [0.10, 0.95, -0.05], [3.0, 2.6, 2.8]),
        ("cliff_flank_R2", [-11.5, 0.0,  16.4], [-0.08, -1.95, 0.08], [3.0, 2.6, 2.9]),
    ]:
        ty, _ = tq.sample(cpos[0], cpos[2])
        scene["nodes"].append({
            "type": "asset",
            "name": cname,
            "file": "work/assets/rock_face_01/rock_face_01_2k.gltf",
            "translation": [cpos[0], round(ty - 0.9, 3), cpos[2]],
            "rotation": {"euler": ceul},
            "scale": cscl,
        })

    # Fixed colliders (mountain & road tuned for authentic steep rocky tumbling!)
    colliders = [
        {"node": "mountain", "shape": {"type": "triangle_mesh"}, "friction": 0.42, "bounciness": 0.26},
        {"node": "road_deck", "shape": {"type": "triangle_mesh"}, "friction": 0.56, "bounciness": 0.20},
    ]

    # Flanking static concrete Jersey barriers extending far along road (-32..+14 m)
    road_top_y = 0.20
    jb_center_y = road_top_y - jb_min_y + 0.004
    static_jb_zs = [-31.85, -28.82, -25.78, -22.75, -19.72, -16.68, -13.65, -10.62, -7.58, 7.58, 10.62, 13.65]
    for idx_b, zb in enumerate(static_jb_zs):
        bname = f"barrier_fixed_{idx_b}"
        scene["nodes"].append({
            "type": "mesh",
            "name": bname,
            "geometry": "jersey_barrier_geom",
            "materials": ["jersey_barrier_mat"],
            "translation": [22.15, round(jb_center_y, 5), zb],
        })
        if abs(zb) <= 15.0:
            colliders.append({
                "node": bname,
                "shape": {"type": "convex_hull", "vertices": jb_info["hull"]},
                "friction": 0.62,
                "bounciness": 0.14,
            })

    # -------------------------------------------------------------------------
    # Dynamic Bodies (100% ZERO Initial Overlap!)
    # -------------------------------------------------------------------------
    bodies = []
    manifest = []
    occupied_spheres = []

    # A. 4 Central Heavy Dynamic Concrete Jersey Road Barriers (1950 kg each)
    for zb in (-4.55, -1.52, 1.52, 4.55):
        bx, by, bz = 22.15, jb_center_y + 0.004, zb
        bodies.append({
            "geometry": "jersey_barrier_geom",
            "materials": ["jersey_barrier_mat"],
            "shape": {"type": "convex_hull", "vertices": jb_info["hull"]},
            "mass": 1950.0,
            "translation": [bx, round(by, 5), bz],
            "friction": 0.62,
            "bounciness": 0.12,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "jersey_barrier", "mass": 1950.0, "init_pos": [bx, by, bz]})
        occupied_spheres.append((bx, by, bz, 1.65))

    # B. Roadside "FALLING ROCKS" Yellow Diamond Warning Sign (facing +Z toward cam_road!)
    # Fixed warning sign at z = -6.2 (crisp foreground/midground context on left road shoulder!)
    scene["nodes"].append({
        "type": "mesh",
        "name": "sign_fixed_post",
        "geometry": "sign_post_geom",
        "materials": ["rust_steel_mat"],
        "translation": [15.55, round(road_top_y + 1.075, 4), -4.2],
    })
    scene["nodes"].append({
        "type": "mesh",
        "name": "sign_fixed_plate",
        "geometry": "sign_plate_geom",
        "materials": ["warning_sign_mat"],
        "translation": [15.55, round(road_top_y + 2.02, 4), -4.14],
        "rotation": {"euler": [0.0, 0.0, math.pi * 0.25]},
    })

    # C. Mid-Slope Weathered Wooden Split-Rail Trail Fence (x = +1.9, z in [-5.0, +5.0])
    # ALL 5 footings share ONE exact horizontal top elevation -> 100% level horizontal rails -> ZERO initial overlaps!
    fence_x = 1.9
    post_zs = [-5.0, -2.5, 0.0, 2.5, 5.0]
    fence_tys = [tq.sample(fence_x, pz)[0] for pz in post_zs]
    fence_level_y = max(fence_tys) + 0.14
    print(f"Trail fence terrain Y at x={fence_x}: {[round(v, 3) for v in fence_tys]} -> level footing top={fence_level_y:.3f}")

    for pi, pz in enumerate(post_zs):
        fname = f"fence_footing_{pi}"
        scene["nodes"].append({
            "type": "mesh",
            "name": fname,
            "geometry": "fence_footing_geom",
            "materials": ["stone_footing_mat"],
            "translation": [fence_x, round(fence_level_y - 0.70, 5), pz],
        })
        colliders.append({
            "node": fname,
            "shape": {"type": "box", "size": [0.56, 1.40, 0.56]},
            "friction": 0.78,
            "bounciness": 0.05,
        })
        # Vertical wooden post: spans Y in [fence_level_y + 0.006, fence_level_y + 1.206]
        post_cy = fence_level_y + 0.606
        bodies.append({
            "geometry": "fence_post_geom",
            "materials": ["fence_wood_mat"],
            "shape": {"type": "box", "size": [0.16, 1.20, 0.16]},
            "mass": 22.0,
            "translation": [fence_x, round(post_cy, 5), pz],
            "friction": 0.80,
            "bounciness": 0.10,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "fence_post", "mass": 22.0, "init_pos": [fence_x, post_cy, pz]})
        occupied_spheres.append((fence_x, post_cy, pz, 0.75))

    # Horizontal split rails across all 4 bays: ZERO tilt, ZERO end-to-end contact, >= 8mm vertical gap!
    # Post X spans [fence_x - 0.08, fence_x + 0.08].
    # Top rail rests strictly ABOVE posts (bottom = fence_level_y + 1.214, center = fence_level_y + 1.279),
    # alternating X offset +-0.042 so neighboring bay rails have 0.019 m lateral gap and 0.16 m Z gap!
    # Lower rail saddles sit at X = fence_x - 0.18 (strictly outside post X <= fence_x - 0.08, on 0.56m wide footing X >= fence_x - 0.28!)
    # and Z = z0 + 0.18 / z1 - 0.18 (strictly on footing Z in [pz - 0.28, pz + 0.28], gap >= 0.26m from adjacent bay's saddle!).
    for bi in range(4):
        z0, z1 = post_zs[bi], post_zs[bi + 1]
        zm = 0.5 * (z0 + z1)
        top_x = fence_x + (0.042 if bi % 2 == 0 else -0.042)
        top_cy = fence_level_y + 1.206 + 0.008 + 0.065  # +8 mm gap above post top
        bodies.append({
            "geometry": "fence_rail_geom",
            "materials": ["fence_wood_mat"],
            "shape": {"type": "box", "size": [0.065, 0.13, 2.34]},
            "mass": 12.0,
            "translation": [round(top_x, 5), round(top_cy, 5), round(zm, 5)],
            "friction": 0.80,
            "bounciness": 0.12,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "fence_rail_top", "mass": 12.0, "init_pos": [top_x, top_cy, zm]})

        low_x = fence_x - 0.18
        sad_cy = fence_level_y + 0.006 + 0.22  # top at fence_level_y + 0.446
        for sz_pos in (z0 + 0.18, z1 - 0.18):
            bodies.append({
                "geometry": "fence_saddle_geom",
                "materials": ["fence_wood_mat"],
                "shape": {"type": "box", "size": [0.10, 0.44, 0.10]},
                "mass": 5.5,
                "translation": [round(low_x, 5), round(sad_cy, 5), round(sz_pos, 5)],
                "friction": 0.80,
                "bounciness": 0.08,
            })
            manifest.append({"id": len(bodies) - 1, "kind": "fence_saddle", "mass": 5.5, "init_pos": [low_x, sad_cy, sz_pos]})

        low_cy = fence_level_y + 0.446 + 0.008 + 0.065  # +8 mm gap above saddle top
        bodies.append({
            "geometry": "fence_rail_low_geom",
            "materials": ["fence_wood_mat"],
            "shape": {"type": "box", "size": [0.065, 0.13, 2.20]},
            "mass": 11.0,
            "translation": [round(low_x, 5), round(low_cy, 5), round(zm, 5)],
            "friction": 0.80,
            "bounciness": 0.12,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "fence_rail_low", "mass": 11.0, "init_pos": [low_x, low_cy, zm]})

    # -------------------------------------------------------------------------
    # Scaled Scanned Rock Geometries (28 distinct scale/shape variants across 19 scans!)
    # -------------------------------------------------------------------------
    SCALED_DIR = WORK / "rock_scaled"
    SCALED_DIR.mkdir(parents=True, exist_ok=True)
    rock_variants = {}

    def get_rock_variant(vname: str, proto_key: str, scale_xyz):
        if vname in rock_variants:
            return rock_variants[vname]
        c_entry = rocks_cat[proto_key]
        info = make_scaled_rock_bin(c_entry, scale_xyz, SCALED_DIR / f"{vname}.bin")
        add_mesh_buffers(scene, vname, info)
        info["proto_key"] = proto_key
        info["mat"] = f"mat_{c_entry['model_id']}"
        info["mass_granite"] = max(8.0, info["vol"] * 2650.0)
        rock_variants[vname] = info
        return info

    # D. Hiker's Stone Cairn (6 real scanned flat/irregular rocks on a buried dark fieldstone plinth)
    cairn_x, cairn_z = -0.7, -1.2
    cairn_ty, _ = tq.sample(cairn_x, cairn_z)
    cairn_pad_top = cairn_ty + 0.12
    scene["nodes"].append({
        "type": "mesh",
        "name": "cairn_plinth",
        "geometry": "cairn_plinth_geom",
        "materials": ["stone_footing_mat"],
        "translation": [cairn_x, round(cairn_pad_top - 0.45, 5), cairn_z],
    })
    colliders.append({
        "node": "cairn_plinth",
        "shape": {"type": "box", "size": [1.05, 0.90, 1.05]},
        "friction": 0.82,
        "bounciness": 0.05,
    })

    cairn_layers = [
        ("cairn_0", "rock_moss_set_02_p4", (0.88, 0.72, 0.88), 0.2),
        ("cairn_1", "rock_moss_set_02_p1", (0.70, 0.65, 0.70), 1.4),
        ("cairn_2", "rock_09",             (0.58, 0.68, 0.58), 2.3),
        ("cairn_3", "moon_rock_04",        (0.46, 0.62, 0.46), 0.9),
        ("cairn_4", "rock_moss_set_02_p0", (0.35, 0.54, 0.35), 2.8),
        ("cairn_5", "stone_01",            (0.24, 0.42, 0.24), 1.7),
    ]
    cur_y = cairn_pad_top
    for vname, pkey, scl, yaw in cairn_layers:
        rv = get_rock_variant(vname, pkey, scl)
        q = quat_from_axis_angle([0, 1, 0], yaw)
        h_rot = (quat_to_mat3(q) @ rv["hull"].T).T
        min_y = float(h_rot[:, 1].min())
        max_y = float(h_rot[:, 1].max())
        cy = cur_y - min_y + 0.008
        bodies.append({
            "geometry": vname,
            "materials": [rv["mat"]],
            "shape": {"type": "convex_hull", "vertices": [[round(float(x), 5) for x in v] for v in rv["hull"]]},
            "mass": round(rv["mass_granite"], 2),
            "translation": [round(cairn_x, 5), round(cy, 5), round(cairn_z, 5)],
            "rotation": [round(float(x), 6) for x in q],
            "friction": 0.82,
            "bounciness": 0.08,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "cairn_stone", "rock_key": pkey, "mass": round(rv["mass_granite"], 2), "init_pos": [cairn_x, cy, cairn_z]})
        occupied_spheres.append((cairn_x, cy, cairn_z, rv["radius"] + 0.15))
        cur_y = cy + max_y

    # -------------------------------------------------------------------------
    # E. The Rockfall Avalanche (~165 Irregular Scanned Boulders!)
    # -------------------------------------------------------------------------
    variant_pool = [
        # Giant hero boulders (1.65 - 2.25 m)
        ("hero_boulder_01_xl",   "boulder_01",          (2.20, 2.10, 2.20), "hero"),
        ("hero_boulder_01_lg",   "boulder_01",          (1.82, 1.75, 1.88), "hero"),
        ("hero_rock07_lg",       "rock_07",             (1.88, 1.78, 1.92), "hero"),
        ("hero_moss1_p4_lg",     "rock_moss_set_01_p4", (1.98, 1.85, 1.98), "hero"),
        ("hero_moss1_p0_lg",     "rock_moss_set_01_p0", (1.88, 1.88, 1.88), "hero"),
        ("hero_moon02_lg",       "moon_rock_02",        (1.65, 1.58, 1.68), "hero"),
        # Medium boulders (0.88 - 1.48 m)
        ("med_boulder_01",       "boulder_01",          (1.34, 1.26, 1.40), "med"),
        ("med_rock07",           "rock_07",             (1.26, 1.22, 1.32), "med"),
        ("med_rock09_slab",      "rock_09",             (1.44, 1.36, 1.40), "med"),
        ("med_stone01",          "stone_01",            (1.20, 1.16, 1.24), "med"),
        ("med_moss1_p1",         "rock_moss_set_01_p1", (1.38, 1.30, 1.32), "med"),
        ("med_moss1_p2",         "rock_moss_set_01_p2", (1.12, 1.08, 1.16), "med"),
        ("med_moss1_p5",         "rock_moss_set_01_p5", (1.30, 1.24, 1.28), "med"),
        ("med_moss2_p3",         "rock_moss_set_02_p3", (1.18, 1.14, 1.22), "med"),
        ("med_moss2_p5",         "rock_moss_set_02_p5", (1.06, 1.04, 1.10), "med"),
        ("med_moss2_p6",         "rock_moss_set_02_p6", (1.36, 1.26, 1.30), "med"),
        ("med_moon01",           "moon_rock_01",        (1.30, 1.20, 1.26), "med"),
        ("med_moon03",           "moon_rock_03",        (1.14, 1.10, 1.16), "med"),
        ("med_moon04",           "moon_rock_04",        (1.24, 1.18, 1.20), "med"),
        # Small cobbles & angular shards (0.38 - 0.78 m)
        ("sm_rock07",            "rock_07",             (0.70, 0.66, 0.72), "small"),
        ("sm_rock09",            "rock_09",             (0.76, 0.70, 0.74), "small"),
        ("sm_stone01",           "stone_01",            (0.58, 0.55, 0.60), "small"),
        ("sm_moss2_p0",          "rock_moss_set_02_p0", (0.64, 0.62, 0.66), "small"),
        ("sm_moss2_p1",          "rock_moss_set_02_p1", (0.60, 0.56, 0.62), "small"),
        ("sm_moon01",            "moon_rock_01",        (0.66, 0.62, 0.64), "small"),
        ("sm_moon02",            "moon_rock_02",        (0.48, 0.46, 0.50), "small"),
        ("sm_moon03",            "moon_rock_03",        (0.54, 0.52, 0.56), "small"),
        ("sm_moon04",            "moon_rock_04",        (0.44, 0.42, 0.46), "small"),
    ]
    by_tier = {"hero": [], "med": [], "small": []}
    for vname, pkey, scl, tier in variant_pool:
        get_rock_variant(vname, pkey, scl)
        by_tier[tier].append(vname)

    def try_place_rock(vname, x, z, y_extra=0.06, q=None, vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0),
                       kind="boulder", friction=0.39, bounciness=0.28):
        rv = rock_variants[vname]
        if q is None:
            q = random_quat(rng)
        h_rot = (quat_to_mat3(q) @ rv["hull"].T).T
        base_cy = tq.max_height_under_hull(x, z, h_rot) + y_extra
        rad = rv["radius"]
        for ox, oy, oz, orad in occupied_spheres:
            dist = math.sqrt((x - ox) ** 2 + (base_cy - oy) ** 2 + (z - oz) ** 2)
            if dist < rad + orad + 0.12:
                return False
        bodies.append({
            "geometry": vname,
            "materials": [rv["mat"]],
            "shape": {"type": "convex_hull", "vertices": [[round(float(v), 5) for v in pt] for pt in rv["hull"]]},
            "mass": round(rv["mass_granite"], 2),
            "translation": [round(float(x), 5), round(float(base_cy), 5), round(float(z), 5)],
            "rotation": [round(float(v), 6) for v in q],
            "velocity": [round(float(v), 4) for v in vel],
            "angular_velocity": [round(float(v), 4) for v in ang_vel],
            "friction": friction,
            "bounciness": bounciness,
        })
        manifest.append({
            "id": len(bodies) - 1,
            "kind": kind,
            "variant": vname,
            "rock_key": rv["proto_key"],
            "mass": round(rv["mass_granite"], 2),
            "init_pos": [round(float(x), 3), round(float(base_cy), 3), round(float(z), 3)],
        })
        occupied_spheres.append((x, base_cy, z, rad))
        return True

    # WAVE 0 (Setup 0.0 - 2.5s):
    # - Keystone hero boulder (`boulder_01`, 2.2m) right at the upper crag lip (x=-23.5, z=-0.6)
    try_place_rock("hero_boulder_01_xl", -23.5, -0.6, y_extra=0.06,
                   vel=(0.35, 0.0, 0.05), ang_vel=(0.0, 0.0, -0.25),
                   kind="keystone_hero", friction=0.38, bounciness=0.28)
    # - Nudger boulder just behind keystone (x=-26.8, z=-0.6) bumping it around t~1.0s!
    try_place_rock("med_rock07", -26.8, -0.6, y_extra=0.08,
                   vel=(2.6, -0.3, 0.05), ang_vel=(0.2, 0.1, -2.0),
                   kind="nudger", friction=0.38, bounciness=0.28)
    # - 14 early vanguard cobbles trickling down x=-20..-11
    vanguard_placed = 0
    for _ in range(120):
        if vanguard_placed >= 14:
            break
        vx = float(rng.uniform(-20.5, -11.0))
        vz = float(rng.uniform(-4.5, 4.5))
        vn = rng.choice(by_tier["small"])
        if try_place_rock(vn, vx, vz, y_extra=0.06,
                          vel=(float(rng.uniform(1.0, 2.8)), 0.0, float(rng.uniform(-0.4, 0.4))),
                          ang_vel=(float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2)), float(rng.uniform(-3, -0.5))),
                          kind="vanguard_small", friction=0.39, bounciness=0.30):
            vanguard_placed += 1

    # WAVE 1 & WAVE 2 Hero Boulders (staggered down the chute so heavy heroes hit fence, roar past low tripod,
    # slam into Jersey barriers, and roll to a dramatic stop on the asphalt road!)
    hero_specs = [
        ("hero_rock07_lg",     -25.5, -1.2, 2.0),
        ("hero_moss1_p4_lg",   -27.8,  1.4, 1.6),
        ("hero_moon02_lg",     -30.2, -2.0, 1.3),
        ("hero_moss1_p0_lg",   -32.5,  0.6, 1.0),
        ("hero_boulder_01_lg", -35.2, -0.4, 0.7),
        ("hero_rock07_lg",     -38.0,  1.2, 0.4),
        ("hero_moss1_p4_lg",   -40.8, -0.8, 0.2),
    ]
    for vn, hx, hz, hvx in hero_specs:
        for jitter in range(30):
            jx = hx + (0.0 if jitter == 0 else float(rng.uniform(-1.2, 1.2)))
            jz = hz + (0.0 if jitter == 0 else float(rng.uniform(-1.2, 1.2)))
            ye = 0.08 if jitter < 10 else 0.08 + float(rng.uniform(1.5, 3.2))
            if try_place_rock(vn, jx, jz, y_extra=ye,
                              vel=(hvx, 0.0, float(rng.uniform(-0.3, 0.3))),
                              ang_vel=(float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-1.4, -0.2))),
                              kind="hero_boulder", friction=0.38, bounciness=0.28):
                break

    # Medium boulders (~50) spanning x in [-42.5, -20.0], z in [-6.5, +6.5]
    med_placed = 0
    for _ in range(900):
        if med_placed >= 50:
            break
        mx = float(rng.uniform(-42.5, -20.0))
        mz = float(rng.uniform(-6.5, 6.5))
        ye = float(rng.uniform(0.06, 0.25)) if mx > -32.0 else float(rng.uniform(0.08, 3.2))
        vn = rng.choice(by_tier["med"])
        ivx = float(rng.uniform(0.6, 2.2)) if mx > -31.0 else float(rng.uniform(0.0, 1.2))
        if try_place_rock(vn, mx, mz, y_extra=ye,
                          vel=(ivx, 0.0, float(rng.uniform(-0.5, 0.5))),
                          ang_vel=(float(rng.uniform(-1.6, 1.6)), float(rng.uniform(-1.6, 1.6)), float(rng.uniform(-2.2, 0.0))),
                          kind="med_boulder", friction=0.39, bounciness=0.29):
            med_placed += 1

    # Small cobbles & angular shards (~80) spanning x in [-43.5, -18.5], z in [-7.5, +7.5]
    sm_placed = 0
    for _ in range(1200):
        if sm_placed >= 80:
            break
        sx_r = float(rng.uniform(-43.5, -18.5))
        sz_r = float(rng.uniform(-7.5, 7.5))
        ye = float(rng.uniform(0.06, 0.25)) if rng.random() < 0.60 else float(rng.uniform(0.9, 3.8))
        vn = rng.choice(by_tier["small"])
        ivx = float(rng.uniform(0.4, 2.4)) if sx_r > -31.0 else float(rng.uniform(0.0, 1.1))
        if try_place_rock(vn, sx_r, sz_r, y_extra=ye,
                          vel=(ivx, 0.0, float(rng.uniform(-0.6, 0.6))),
                          ang_vel=(float(rng.uniform(-2.6, 2.6)), float(rng.uniform(-2.6, 2.6)), float(rng.uniform(-3.2, 0.4))),
                          kind="small_rock", friction=0.40, bounciness=0.31):
            sm_placed += 1

    print(f"Dynamic bodies total: {len(bodies)} (vanguard={vanguard_placed}, med={med_placed}, small={sm_placed})")

    # -------------------------------------------------------------------------
    # Four Real-World Camera Setups (Human Limits Verified!)
    # -------------------------------------------------------------------------
    cam_fence_y, _ = tq.sample(8.8, 10.2)
    cam_low_y, _ = tq.sample(11.8, 7.2)
    trail_mid_y = fence_level_y + 0.55

    scene["nodes"].extend([
        {
            "type": "camera",
            "name": "cam_wide",
            "translation": [66.0, 11.5, 25.0],
            "target": [-24.0, 25.0, -1.0],
            "material": {
                "program": "std/camera",
                "inputs": {
                    "lens": 52.0,
                    "use_dof": True,
                    "focus_distance": 92.0,
                    "aperture_fstop": 5.6,
                    "clip_start": 0.2,
                    "clip_end": 1500.0,
                },
            },
        },
        {
            "type": "camera",
            "name": "cam_fence",
            "translation": [8.8, round(cam_fence_y + 1.55, 3), 10.2],
            "target": [0.2, round(trail_mid_y + 0.35, 3), -0.6],
            "material": {
                "program": "std/camera",
                "inputs": {
                    "lens": 50.0,
                    "use_dof": True,
                    "focus_distance": 13.8,
                    "aperture_fstop": 4.0,
                    "clip_start": 0.1,
                    "clip_end": 1500.0,
                },
            },
        },
        {
            "type": "camera",
            "name": "cam_low",
            "translation": [11.8, round(max(cam_low_y, 0.40) + 0.80, 3), 7.2],
            "target": [-1.2, round(trail_mid_y - 0.8, 3), -0.6],
            "material": {
                "program": "std/camera",
                "inputs": {
                    "lens": 38.0,
                    "use_dof": True,
                    "focus_distance": 14.0,
                    "aperture_fstop": 4.0,
                    "clip_start": 0.1,
                    "clip_end": 1500.0,
                },
            },
        },
        {
            "type": "camera",
            "name": "cam_road",
            "translation": [18.8, 1.38, 11.2],
            "target": [19.4, 0.92, -1.5],
            "material": {
                "program": "std/camera",
                "inputs": {
                    "lens": 60.0,
                    "use_dof": True,
                    "focus_distance": 12.6,
                    "aperture_fstop": 2.8,
                    "clip_start": 0.1,
                    "clip_end": 1500.0,
                },
            },
        },
    ])

    cut1 = (108 - 0.5) / 24.0  # 4.5s
    cut2 = (228 - 0.5) / 24.0  # 9.5s
    cut3 = (348 - 0.5) / 24.0  # 14.5s

    scene["animation"].append({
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
            {
                "path": ["nodes", "cam_wide", "target"],
                "interpolation": "CUBICSPLINE",
                "keys": [
                    [0.0, [-24.0, 26.0, -1.0]],
                    [1.6, [-22.0, 24.5, -0.8]],
                    [4.6, [-6.0,  15.5, -0.2]],
                ],
            },
            {
                "path": ["nodes", "cam_fence", "target"],
                "interpolation": "CUBICSPLINE",
                "keys": [
                    [4.4, [-0.5, round(trail_mid_y + 0.45, 3), -0.8]],
                    [7.2, [ 0.6, round(trail_mid_y + 0.25, 3), -0.4]],
                    [9.6, [ 2.2, round(trail_mid_y - 0.20, 3),  0.0]],
                ],
            },
            {
                "path": ["nodes", "cam_low", "target"],
                "interpolation": "CUBICSPLINE",
                "keys": [
                    [9.4,  [-1.2, round(trail_mid_y - 0.8, 3), -0.8]],
                    [12.0, [ 3.2, 4.2, -0.4]],
                    [14.6, [ 7.2, 2.2,  0.2]],
                ],
            },
            {
                "path": ["nodes", "cam_road", "target"],
                "interpolation": "CUBICSPLINE",
                "keys": [
                    [14.4, [19.6, 1.05, -2.0]],
                    [17.5, [19.2, 0.85, -0.5]],
                    [20.0, [19.1, 0.78,  0.2]],
                ],
            },
        ],
    })

    def lerp_vec(t, k0, k1):
        u = np.clip((t - k0[0]) / max(k1[0] - k0[0], 1e-6), 0.0, 1.0)
        s = u * u * (3.0 - 2.0 * u)
        return (1.0 - s) * np.array(k0[1]) + s * np.array(k1[1])

    cam_report = verify_camera_limits({
        "cam_wide": {
            "span": (0.0, 4.5),
            "pos_fn": lambda t: [66.0, 11.5, 25.0],
            "tgt_fn": lambda t: lerp_vec(t, (0.0, [-24.0, 26.0, -1.0]), (1.6, [-22.0, 24.5, -0.8])) if t < 1.6 else lerp_vec(t, (1.6, [-22.0, 24.5, -0.8]), (4.6, [-6.0, 15.5, -0.2])),
        },
        "cam_fence": {
            "span": (4.5, 9.5),
            "pos_fn": lambda t: [8.8, cam_fence_y + 1.55, 10.2],
            "tgt_fn": lambda t: lerp_vec(t, (4.4, [-0.5, trail_mid_y + 0.45, -0.8]), (7.2, [0.6, trail_mid_y + 0.25, -0.4])) if t < 7.2 else lerp_vec(t, (7.2, [0.6, trail_mid_y + 0.25, -0.4]), (9.6, [2.2, trail_mid_y - 0.20, 0.0])),
        },
        "cam_low": {
            "span": (9.5, 14.5),
            "pos_fn": lambda t: [11.8, max(cam_low_y, 0.40) + 0.80, 7.2],
            "tgt_fn": lambda t: lerp_vec(t, (9.4, [-1.2, trail_mid_y - 0.8, -0.8]), (12.0, [3.2, 4.2, -0.4])) if t < 12.0 else lerp_vec(t, (12.0, [3.2, 4.2, -0.4]), (14.6, [7.2, 2.2, 0.2])),
        },
        "cam_road": {
            "span": (14.5, 20.0),
            "pos_fn": lambda t: [18.8, 1.38, 11.2],
            "tgt_fn": lambda t: lerp_vec(t, (14.4, [19.6, 1.05, -2.0]), (17.5, [19.2, 0.85, -0.5])) if t < 17.5 else lerp_vec(t, (17.5, [19.2, 0.85, -0.5]), (20.0, [19.1, 0.78, 0.2])),
        },
    })
    (WORK / "camera_report.json").write_text(json.dumps(cam_report, indent=2))
    print("Camera human-limits verification:")
    for k, v in cam_report.items():
        print(f"  {k:10s}: max_ang_vel={v['max_angular_vel_deg_s']:.2f} deg/s, max_ang_acc={v['max_angular_acc_deg_s2']:.2f} deg/s^2, trans={v['max_trans_vel_m_s']:.2f} m/s")

    # Static `vork geo scatter` flanking alpine scree & boulders outside chute!
    m_pos = np.load(TERRAIN_DIR / "hero_surface.npz")["pos"]
    in_chute_or_road = ((np.abs(m_pos[:, 2]) < 11.2) & (m_pos[:, 0] > -43.0) & (m_pos[:, 0] < 24.5)) | (m_pos[:, 0] > 13.8)
    too_edge = (np.abs(m_pos[:, 0]) > 42.5) | (np.abs(m_pos[:, 2]) > 42.5)
    mask = np.where(in_chute_or_road | too_edge, 0.0, 1.0).astype(np.float32)
    mask_bin = WORK / "scree_scatter_mask.bin"
    mask_bin.write_bytes(mask.astype("<f4").tobytes())

    scatter_scene = {
        "version": 2,
        "buffers": {
            **hero_frag["buffers"],
            "scree_mask": {"type": "f32", "file": str(mask_bin.relative_to(ROOT)), "count": len(mask)},
        },
        "geometry": {"mountain_mesh": hero_frag["geometry"]["mountain_mesh"]},
        "nodes": [],
    }
    for sname in ("sm_rock07", "sm_moss2_p0", "sm_moon03", "med_moss2_p3", "med_boulder_01"):
        add_mesh_buffers(scatter_scene, sname, rock_variants[sname])

    scatter_req = {
        "scene": scatter_scene,
        "name": "flank_scree",
        "geometry": "mountain_mesh",
        "instance": [
            {"instance": "sm_rock07", "weight": 4},
            {"instance": "sm_moss2_p0", "weight": 4},
            {"instance": "sm_moon03", "weight": 3},
            {"instance": "med_moss2_p3", "weight": 2},
            {"instance": "med_boulder_01", "weight": 1},
        ],
        "density": 0.09,
        "distance_min": 1.6,
        "seed": 42,
        "density_mask": "scree_mask",
        "rotation": {"yaw": True, "align": "normal", "tilt": 0.35},
        "scale": [0.65, 1.95],
    }
    scatter_req_p = WORK / "scatter_req.json"
    scatter_out_p = WORK / "scatter_out.json"
    scatter_req_p.write_text(json.dumps(scatter_req))
    sres = subprocess.run([str(VORK), "geo", "scatter", str(scatter_req_p), "--output", str(scatter_out_p)],
                          cwd=ROOT, capture_output=True, text=True)
    if sres.returncode == 0:
        sfrag = remap_fragment_paths(json.loads(scatter_out_p.read_text()), WORK)
        scene["buffers"].update(sfrag.get("buffers", {}))
        for sn in sfrag.get("nodes", []):
            gname = sn.get("geometry", "")
            if gname in rock_variants:
                sn["materials"] = [rock_variants[gname]["mat"]]
            scene["nodes"].append(sn)
        print(f"OK vork geo scatter added {len(sfrag.get('nodes', []))} flank scree instance groups")
    else:
        print("WARN vork geo scatter failed:", sres.stderr[:400])

    base_path = WORK / "scene_base.json"
    base_path.write_text(json.dumps(scene))
    (WORK / "body_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Run `vork sim rigid` with dt = 1/480
    rigid_req = {
        "scene": scene,
        "options": {
            "name": "rockfall",
            "dt": "1/480",
            "seed": 42,
            "gravity": [0.0, -9.81, 0.0],
            "sleep": True,
            "body": bodies,
            "collider": colliders,
        },
    }
    rigid_req_p = WORK / "rigid_req.json"
    rigid_reply_p = ROOT / "rigid_reply.json"
    rigid_req_p.write_text(json.dumps(rigid_req))
    print(f"Running vork sim rigid with {len(bodies)} bodies and {len(colliders)} colliders (dt=1/480)...")
    rres = subprocess.run([str(VORK), "sim", "rigid", str(rigid_req_p), "--output", str(rigid_reply_p)],
                          cwd=ROOT, capture_output=True, text=True)
    if rres.returncode != 0:
        print("vork sim rigid FAILED!\nSTDERR:", rres.stderr)
        sys.exit(rres.returncode)

    reply = json.loads(rigid_reply_p.read_text())
    live_scene = reply["scene"]
    live_path = ROOT / "scene_live.json"
    live_path.write_text(json.dumps(live_scene))
    (WORK / "rigid_result.json").write_text(json.dumps(reply.get("result", {}), indent=2))
    rigid_reply_p.unlink(missing_ok=True)
    rigid_req_p.unlink(missing_ok=True)

    chk = subprocess.run([str(VORK), "check", str(live_path), "--profile", "std/path"], cwd=ROOT, capture_output=True, text=True)
    print(f"vork check scene_live.json --profile std/path rc={chk.returncode}")
    if chk.stdout.strip():
        print("CHECK STDOUT:", chk.stdout.strip())
    if chk.stderr.strip():
        print("CHECK STDERR:", chk.stderr.strip()[:500])


if __name__ == "__main__":
    main()
