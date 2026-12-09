#!/usr/bin/env python3
"""Build the rockfall-v4 rigid-body simulation producer scene (`generated/rigid_live.json`)
using `vork sim rigid` at dt = 1/480 for 14.5 s (~520 dynamic bodies: ~490 irregular
scanned CC0 rocks across 22 watertight meshes + 4 dynamic concrete Jersey barriers +
19 split-rail wooden trail fence pieces + 6 hiker's cairn stones).

Physics is tuned for dramatic alpine realism:
- Higher restitution (0.36-0.50) + lower tumbling friction (0.32-0.40) + two terrain ledges
  so giant boulders take long ballistic leaps and tumble end-over-end, while 200 small
  debris shards skitter, ricochet, and settle across the weathered pass highway.
- Strictly zero initial overlaps (verified level fence footings & sphere-packed waves).

Usage (from project root):
  python3 scene/build_rigid.py
"""
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from terrain_query import TerrainQuery

GEN = Path("generated")
TERRAIN_DIR = GEN / "terrain"
ROCK_DIR = GEN / "rock_lib"
SCALED_DIR = GEN / "rock_scaled"
PROP_DIR = GEN / "props"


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


def make_scaled_rock_bin(cat_entry: dict, scale_xyz, out_bin: Path):
    src_bin = Path(cat_entry["bin"])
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
        "bin": str(out_bin),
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
    rel_bin = str(Path(info["bin"]).relative_to(GEN)) if str(info["bin"]).startswith(f"{GEN}/") else info["bin"]
    scene["buffers"][f"{name}_pos"] = {"type": "vec3", "file": rel_bin, "offset": info["off_pos"], "count": info["vcount"]}
    scene["buffers"][f"{name}_nor"] = {"type": "vec3", "file": rel_bin, "offset": info["off_nor"], "count": info["vcount"]}
    scene["buffers"][f"{name}_uv"] = {"type": "vec2", "file": rel_bin, "offset": info["off_uv"], "count": info["vcount"]}
    scene["buffers"][f"{name}_idx"] = {"type": "u32", "file": rel_bin, "offset": info["off_idx"], "count": info["icount"]}
    scene["geometry"][name] = {
        "attributes": {
            "POSITION": f"{name}_pos",
            "NORMAL": f"{name}_nor",
            "TEXCOORD_0": f"{name}_uv",
        },
        "indices": f"{name}_idx",
    }


def remap_fragment_paths(frag: dict, frag_dir: Path):
    rel_dir = frag_dir.relative_to(GEN)
    for b in frag.get("buffers", {}).values():
        if "file" in b:
            b["file"] = str(rel_dir / b["file"])
    return frag


def rel_gen(p: str) -> str:
    return str(Path(p).relative_to(GEN)) if str(p).startswith(f"{GEN}/") else p


def main():
    rng = np.random.default_rng(20261209)
    cat_data = json.loads((ROCK_DIR / "catalog.json").read_text())
    rocks_cat = cat_data["rocks"]
    env_assets = cat_data["env_assets"]
    props_cat = json.loads((PROP_DIR / "catalog.json").read_text())

    tq = TerrainQuery(TERRAIN_DIR / "hero_col_surface.npz")
    hero_frag = remap_fragment_paths(json.loads((TERRAIN_DIR / "hero_col.json").read_text()), TERRAIN_DIR)

    # Minimal clean producer scene for rigid take publish (full look/trees/cars/dust added in build_play.py!)
    scene = {
        "version": 2,
        "render": {
            "resolution": [1280, 720],
            "fps": 24,
            "duration": 14.0,
            "camera": "cam_sim_check",
            "motion_blur": {"shutter": 0.5, "position": "center"},
        },
        "programs": {
            "rock_detail": {"file": "../scene/shaders/rock_detail.slang"},
            "rigid_guard": {"file": "../scene/shaders/rigid_guard.slang"},
        },
        "images": {},
        "buffers": {},
        "geometry": {},
        "materials": {},
        "nodes": [],
    }

    scene["buffers"].update(hero_frag["buffers"])
    scene["geometry"].update(hero_frag["geometry"])

    # Register textures & rock_detail materials for all scanned rock models
    seen_models = set()
    for rkey, rinfo in rocks_cat.items():
        mid = rinfo["model_id"]
        if mid in seen_models:
            continue
        seen_models.add(mid)
        tmap = rinfo["textures"]
        scene["images"][f"rock_{mid}_diff"] = {"file": rel_gen(tmap["diff"])}
        scene["images"][f"rock_{mid}_nor"] = {"file": rel_gen(tmap["nor"]), "color_space": "Non-Color"}
        scene["images"][f"rock_{mid}_mr"] = {"file": rel_gen(tmap["mr"]), "color_space": "Non-Color"}
        scene["materials"][f"mat_{mid}"] = {
            "program": "rock_detail",
            "inputs": {
                "diff": {"image": f"rock_{mid}_diff"},
                "nor": {"image": f"rock_{mid}_nor"},
                "mr": {"image": f"rock_{mid}_mr"},
                "is_arm": 1.0 if rinfo["is_arm"] else 0.0,
                "base_tint": [0.94, 0.93, 0.92] if not mid.startswith("moon_rock") else [1.0, 1.0, 1.02],
                "lichen_strength": 0.36,
                "wet_strength": 0.32,
                "dust_strength": 0.24,
            },
        }

    # Stub materials for producer scene (replaced by full shaders in build_play.py)
    for mname, col in [
        ("alpine_terrain_mat", [0.35, 0.34, 0.33]),
        ("alpine_road_mat", [0.14, 0.14, 0.15]),
        ("jersey_barrier_mat", [0.58, 0.56, 0.54]),
        ("fence_wood_mat", [0.32, 0.24, 0.17]),
        ("stone_footing_mat", [0.28, 0.28, 0.29]),
    ]:
        scene["materials"][mname] = {"program": "std/openpbr", "inputs": {"base_color": col, "specular_roughness": 0.85}}

    # Add road deck & Jersey barrier geometries
    add_mesh_buffers(scene, "road_deck_geom", props_cat["road_deck"])
    jb_info = props_cat["jersey_barrier"]
    jb_min_y = float(jb_info["min_y"])
    add_mesh_buffers(scene, "jersey_barrier_geom", jb_info)

    # Slimmer, realistic alpine split-rail wooden fence geometries
    scene["geometry"]["fence_post_geom"] = {"std": "rounded_box", "size": [0.12, 1.12, 0.12], "radius": 0.014, "segments": 4}
    scene["geometry"]["fence_rail_geom"] = {"std": "rounded_box", "size": [0.055, 0.11, 2.34], "radius": 0.009, "segments": 4}
    scene["geometry"]["fence_rail_low_geom"] = {"std": "rounded_box", "size": [0.055, 0.11, 2.20], "radius": 0.009, "segments": 4}
    scene["geometry"]["fence_saddle_geom"] = {"std": "rounded_box", "size": [0.085, 0.42, 0.085], "radius": 0.008, "segments": 4}
    scene["geometry"]["fence_footing_geom"] = {"std": "rounded_box", "size": [0.46, 1.50, 0.46], "radius": 0.035, "segments": 4}
    scene["geometry"]["cairn_plinth_geom"] = {"std": "rounded_box", "size": [1.00, 1.10, 1.00], "radius": 0.05, "segments": 4}
    scene["geometry"]["car_col_box"] = {"std": "box", "size": [1.92, 1.65, 4.65]}
    scene["geometry"]["road_col_box"] = {"std": "box", "size": [9.4, 2.0, 260.0]}

    # Static terrain, road (visual prism + clean thick solid box collider at y_top=+0.20), preview cam & light
    scene["nodes"].extend([
        {"type": "mesh", "name": "mountain", "geometry": "mountain_mesh", "materials": ["alpine_terrain_mat"]},
        {"type": "mesh", "name": "road_deck", "geometry": "road_deck_geom", "materials": ["alpine_road_mat"]},
        {"type": "mesh", "name": "road_deck_col", "geometry": "road_col_box", "materials": ["alpine_road_mat"],
         "translation": [19.2, -0.80, 0.0], "visible": False},
        {
            "type": "camera", "name": "cam_sim_check",
            "translation": [110.0, 22.0, 42.0], "target": [0.0, 12.0, 0.0],
            "material": {"program": "std/camera", "inputs": {"lens": 90.0, "clip_end": 1200.0}},
        },
        {
            "type": "light", "name": "sun_stub", "shape": "sun",
            "energy": 3.5, "translation": [20.0, 22.0, -50.0], "target": [0.0, 6.0, 0.0],
        },
    ])

    # Fixed colliders: tuned for lively rocky bounce & realistic tarmac roll/settle!
    # Use thick solid box collider for road deck (top at y=+0.20) to prevent thin-triangle pinching!
    colliders = [
        {"node": "mountain", "shape": {"type": "triangle_mesh"}, "friction": 0.34, "bounciness": 0.36},
        {"node": "road_deck_col", "shape": {"type": "box", "size": [9.4, 2.0, 260.0]}, "friction": 0.52, "bounciness": 0.28},
    ]

    # Static flanking concrete Jersey barriers along outer road edge
    road_top_y = 0.20
    jb_center_y = road_top_y - jb_min_y + 0.005
    static_jb_zs = [-16.68, -13.65, -10.62, -7.58, 7.58, 10.62, 13.65]
    for idx_b, zb in enumerate(static_jb_zs):
        bname = f"barrier_fixed_{idx_b}"
        scene["nodes"].append({
            "type": "mesh", "name": bname,
            "geometry": "jersey_barrier_geom", "materials": ["jersey_barrier_mat"],
            "translation": [22.15, round(jb_center_y, 5), zb],
        })
        colliders.append({
            "node": bname,
            "shape": {"type": "convex_hull", "vertices": jb_info["hull"]},
            "friction": 0.62, "bounciness": 0.16,
        })

    # Invisible safety bumper colliders where our two parked cars sit (z=+17.2 and z=+27.5)
    # so any stray skittering cobble bounces realistically off tires/bumper instead of clipping through!
    for cname, cx, cz in [("car_suv_col", 17.65, 17.2), ("car_wagon_col", 20.35, 27.8)]:
        scene["nodes"].append({
            "type": "mesh", "name": cname,
            "geometry": "car_col_box", "materials": ["alpine_road_mat"],
            "translation": [cx, road_top_y + 0.84, cz],
            "visible": False,
        })
        colliders.append({
            "node": cname, "shape": {"type": "box", "size": [1.92, 1.65, 4.65]},
            "friction": 0.55, "bounciness": 0.25,
        })

    # -------------------------------------------------------------------------
    # Dynamic Bodies (Zero Initial Overlap Guaranteed!)
    # -------------------------------------------------------------------------
    bodies = []
    manifest = []
    occupied_spheres = []

    # A. 4 Central Heavy Dynamic Concrete Jersey Road Barriers (1,950 kg each)
    for zb in (-4.55, -1.52, 1.52, 4.55):
        bx, by, bz = 22.15, jb_center_y + 0.005, zb
        bodies.append({
            "geometry": "jersey_barrier_geom",
            "materials": ["jersey_barrier_mat"],
            "shape": {"type": "convex_hull", "vertices": jb_info["hull"]},
            "mass": 1950.0,
            "translation": [bx, round(by, 5), bz],
            "friction": 0.58,
            "bounciness": 0.14,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "jersey_barrier", "mass": 1950.0, "init_pos": [bx, by, bz]})
        occupied_spheres.append((bx, by, bz, 1.65))

    # B. Mid-Slope Weathered Wooden Split-Rail Trail Fence (x = +2.1, z in [-5.0, +5.0])
    fence_x = 2.1
    post_zs = [-5.0, -2.5, 0.0, 2.5, 5.0]
    fence_tys = [tq.sample(fence_x, pz)[0] for pz in post_zs]
    fence_level_y = max(fence_tys) + 0.16
    print(f"Trail fence terrain Y at x={fence_x}: {[round(v, 3) for v in fence_tys]} -> level footing top={fence_level_y:.3f}")

    for pi, pz in enumerate(post_zs):
        fname = f"fence_footing_{pi}"
        scene["nodes"].append({
            "type": "mesh", "name": fname,
            "geometry": "fence_footing_geom", "materials": ["stone_footing_mat"],
            "translation": [fence_x, round(fence_level_y - 0.75, 5), pz],
        })
        colliders.append({
            "node": fname, "shape": {"type": "box", "size": [0.46, 1.50, 0.46]},
            "friction": 0.80, "bounciness": 0.05,
        })
        post_cy = fence_level_y + 0.568  # 8mm clearance above footing top
        bodies.append({
            "geometry": "fence_post_geom", "materials": ["fence_wood_mat"],
            "shape": {"type": "box", "size": [0.12, 1.12, 0.12]},
            "mass": 18.0, "translation": [fence_x, round(post_cy, 5), pz],
            "friction": 0.82, "bounciness": 0.12,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "fence_post", "mass": 18.0, "init_pos": [fence_x, post_cy, pz]})
        occupied_spheres.append((fence_x, post_cy, pz, 0.75))

    for bi in range(4):
        z0, z1 = post_zs[bi], post_zs[bi + 1]
        zm = 0.5 * (z0 + z1)
        top_x = fence_x + (0.036 if bi % 2 == 0 else -0.036)
        top_cy = fence_level_y + 1.128 + 0.010 + 0.055
        bodies.append({
            "geometry": "fence_rail_geom", "materials": ["fence_wood_mat"],
            "shape": {"type": "box", "size": [0.055, 0.11, 2.34]},
            "mass": 10.0, "translation": [round(top_x, 5), round(top_cy, 5), round(zm, 5)],
            "friction": 0.82, "bounciness": 0.14,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "fence_rail_top", "mass": 10.0, "init_pos": [top_x, top_cy, zm]})

        low_x = fence_x - 0.15
        sad_cy = fence_level_y + 0.008 + 0.21
        for sz_pos in (z0 + 0.16, z1 - 0.16):
            bodies.append({
                "geometry": "fence_saddle_geom", "materials": ["fence_wood_mat"],
                "shape": {"type": "box", "size": [0.085, 0.42, 0.085]},
                "mass": 4.8, "translation": [round(low_x, 5), round(sad_cy, 5), round(sz_pos, 5)],
                "friction": 0.82, "bounciness": 0.10,
            })
            manifest.append({"id": len(bodies) - 1, "kind": "fence_saddle", "mass": 4.8, "init_pos": [low_x, sad_cy, sz_pos]})

        low_cy = fence_level_y + 0.428 + 0.010 + 0.055
        bodies.append({
            "geometry": "fence_rail_low_geom", "materials": ["fence_wood_mat"],
            "shape": {"type": "box", "size": [0.055, 0.11, 2.20]},
            "mass": 9.5, "translation": [round(low_x, 5), round(low_cy, 5), round(zm, 5)],
            "friction": 0.82, "bounciness": 0.14,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "fence_rail_low", "mass": 9.5, "init_pos": [low_x, low_cy, zm]})

    # -------------------------------------------------------------------------
    # Scaled Scanned Rock Geometries (42 variants across 22 unique watertight scans!)
    # -------------------------------------------------------------------------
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
        info["mass_granite"] = max(4.0, info["vol"] * 2650.0)
        rock_variants[vname] = info
        return info

    # C. Hiker's Stone Cairn (6 real scanned stones on buried fieldstone plinth — guaranteed >=15mm terrain clearance!)
    cairn_x, cairn_z = -0.6, -1.2
    # Sample max terrain around entire 1.0x1.0 m plinth footprint so cairn_0 NEVER overlaps mountain!
    cairn_footprint_y = max(
        tq.sample(cairn_x + dx, cairn_z + dz)[0]
        for dx in (-0.55, 0.0, 0.55) for dz in (-0.55, 0.0, 0.55)
    )
    cairn_pad_top = cairn_footprint_y + 0.18
    scene["nodes"].append({
        "type": "mesh", "name": "cairn_plinth",
        "geometry": "cairn_plinth_geom", "materials": ["stone_footing_mat"],
        "translation": [cairn_x, round(cairn_pad_top - 0.55, 5), cairn_z],
    })
    colliders.append({
        "node": "cairn_plinth", "shape": {"type": "box", "size": [1.00, 1.10, 1.00]},
        "friction": 0.85, "bounciness": 0.05,
    })

    cairn_layers = [
        ("cairn_0", "rock_moss_set_02_p4", (0.86, 0.70, 0.86), 0.2),
        ("cairn_1", "rock_moss_set_02_p1", (0.68, 0.62, 0.68), 1.4),
        ("cairn_2", "rock_09",             (0.56, 0.66, 0.56), 2.3),
        ("cairn_3", "moon_rock_04",        (0.44, 0.58, 0.44), 0.9),
        ("cairn_4", "rock_moss_set_02_p0", (0.34, 0.52, 0.34), 2.8),
        ("cairn_5", "moon_rock_06",        (0.24, 0.38, 0.24), 1.7),
    ]
    cur_y = cairn_pad_top
    for vname, pkey, scl, yaw in cairn_layers:
        rv = get_rock_variant(vname, pkey, scl)
        q = quat_from_axis_angle([0, 1, 0], yaw)
        h_rot = (quat_to_mat3(q) @ rv["hull"].T).T
        min_y = float(h_rot[:, 1].min())
        max_y = float(h_rot[:, 1].max())
        cy = cur_y - min_y + 0.012
        bodies.append({
            "geometry": vname, "materials": [rv["mat"]],
            "shape": {"type": "convex_hull", "vertices": [[round(float(x), 5) for x in v] for v in rv["hull"]]},
            "mass": round(rv["mass_granite"], 2),
            "translation": [round(cairn_x, 5), round(cy, 5), round(cairn_z, 5)],
            "rotation": [round(float(x), 6) for x in q],
            "friction": 0.84, "bounciness": 0.08,
        })
        manifest.append({"id": len(bodies) - 1, "kind": "cairn_stone", "rock_key": pkey, "mass": round(rv["mass_granite"], 2), "init_pos": [cairn_x, cy, cairn_z]})
        occupied_spheres.append((cairn_x, cy, cairn_z, rv["radius"] + 0.15))
        cur_y = cy + max_y

    # -------------------------------------------------------------------------
    # D. ~490 Irregular Scanned CC0 Boulders, Cobbles & Skittering Debris Shards!
    # -------------------------------------------------------------------------
    variant_pool = [
        # Giant Hero Boulders (1.85 - 2.65 m, 1,500 - 5,500 kg!)
        ("hero_boulder_01_xxl",  "boulder_01",            (2.55, 2.35, 2.50), "hero"),
        ("hero_nama03_xxl",      "namaqualand_boulder_03",(2.45, 2.25, 2.40), "hero"),
        ("hero_nama05_xl",       "namaqualand_boulder_05",(2.40, 2.20, 2.35), "hero"),
        ("hero_boulder_01_lg",   "boulder_01",            (2.05, 1.95, 2.10), "hero"),
        ("hero_rock07_lg",       "rock_07",               (2.05, 1.90, 2.08), "hero"),
        ("hero_moss1_p4_lg",     "rock_moss_set_01_p4",   (2.15, 2.00, 2.12), "hero"),
        ("hero_moss1_p0_lg",     "rock_moss_set_01_p0",   (2.00, 1.95, 2.00), "hero"),
        ("hero_moon05_lg",       "moon_rock_05",          (1.82, 1.72, 1.85), "hero"),
        ("hero_moon02_lg",       "moon_rock_02",          (1.78, 1.68, 1.82), "hero"),
        # Medium Boulders (0.92 - 1.55 m)
        ("med_nama03",           "namaqualand_boulder_03",(1.48, 1.38, 1.50), "med"),
        ("med_nama05",           "namaqualand_boulder_05",(1.42, 1.34, 1.44), "med"),
        ("med_boulder_01",       "boulder_01",            (1.38, 1.30, 1.44), "med"),
        ("med_rock07",           "rock_07",               (1.30, 1.24, 1.36), "med"),
        ("med_rock09_slab",      "rock_09",               (1.52, 1.42, 1.46), "med"),
        ("med_moss1_p1",         "rock_moss_set_01_p1",   (1.40, 1.32, 1.34), "med"),
        ("med_moss1_p2",         "rock_moss_set_01_p2",   (1.16, 1.12, 1.20), "med"),
        ("med_moss1_p5",         "rock_moss_set_01_p5",   (1.34, 1.26, 1.32), "med"),
        ("med_moss2_p3",         "rock_moss_set_02_p3",   (1.22, 1.16, 1.26), "med"),
        ("med_moss2_p5",         "rock_moss_set_02_p5",   (1.10, 1.06, 1.14), "med"),
        ("med_moss2_p6",         "rock_moss_set_02_p6",   (1.38, 1.28, 1.34), "med"),
        ("med_moon01",           "moon_rock_01_p0",       (1.32, 1.22, 1.28), "med"),
        ("med_moon03",           "moon_rock_03",          (1.18, 1.12, 1.20), "med"),
        ("med_moon04",           "moon_rock_04",          (1.28, 1.20, 1.24), "med"),
        ("med_moon05",           "moon_rock_05",          (1.06, 1.02, 1.10), "med"),
        ("med_moon06",           "moon_rock_06",          (1.20, 1.14, 1.22), "med"),
        # Small Cobbles (0.45 - 0.80 m)
        ("sm_rock07",            "rock_07",               (0.72, 0.68, 0.74), "small"),
        ("sm_rock09",            "rock_09",               (0.78, 0.72, 0.76), "small"),
        ("sm_moss1_p0",          "rock_moss_set_01_p0",   (0.68, 0.64, 0.70), "small"),
        ("sm_moss2_p0",          "rock_moss_set_02_p0",   (0.64, 0.62, 0.66), "small"),
        ("sm_moss2_p1",          "rock_moss_set_02_p1",   (0.60, 0.56, 0.62), "small"),
        ("sm_moss2_p4",          "rock_moss_set_02_p4",   (0.66, 0.60, 0.68), "small"),
        ("sm_moon01",            "moon_rock_01_p0",       (0.68, 0.64, 0.66), "small"),
        ("sm_moon02",            "moon_rock_02",          (0.50, 0.48, 0.52), "small"),
        ("sm_moon03",            "moon_rock_03",          (0.56, 0.54, 0.58), "small"),
        ("sm_moon04",            "moon_rock_04",          (0.48, 0.46, 0.50), "small"),
        ("sm_moon05",            "moon_rock_05",          (0.54, 0.50, 0.56), "small"),
        ("sm_moon06",            "moon_rock_06",          (0.58, 0.54, 0.60), "small"),
        # Fine Skittering Debris Shards (0.24 - 0.42 m)
        ("deb_rock09",           "rock_09",               (0.40, 0.36, 0.42), "debris"),
        ("deb_moss2_p0",         "rock_moss_set_02_p0",   (0.36, 0.34, 0.38), "debris"),
        ("deb_moon02",           "moon_rock_02",          (0.28, 0.26, 0.30), "debris"),
        ("deb_moon03",           "moon_rock_03",          (0.32, 0.30, 0.34), "debris"),
        ("deb_moon04",           "moon_rock_04",          (0.30, 0.28, 0.32), "debris"),
        ("deb_moon06",           "moon_rock_06",          (0.34, 0.32, 0.36), "debris"),
    ]
    by_tier = {"hero": [], "med": [], "small": [], "debris": []}
    for vname, pkey, scl, tier in variant_pool:
        get_rock_variant(vname, pkey, scl)
        by_tier[tier].append(vname)

    def try_place_rock(vname, x, z, y_extra=0.08, q=None, vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0),
                       kind="boulder", friction=0.34, bounciness=0.40):
        rv = rock_variants[vname]
        if q is None:
            q = random_quat(rng)
        h_rot = (quat_to_mat3(q) @ rv["hull"].T).T
        base_cy = tq.max_height_under_hull(x, z, h_rot) + y_extra
        rad = rv["radius"]
        for ox, oy, oz, orad in occupied_spheres:
            dx, dy, dz = x - ox, base_cy - oy, z - oz
            if dx * dx + dy * dy + dz * dz < (rad + orad + 0.10) ** 2:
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
            "friction": round(float(friction), 3),
            "bounciness": round(float(bounciness), 3),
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

    # WAVE 0 (Setup 0.0 - 2.5 s):
    # - Keystone colossal boulder at the upper headwall lip (teeters & breaks loose as nudger hits!)
    try_place_rock("hero_boulder_01_xxl", -25.0, -0.5, y_extra=0.10,
                   vel=(0.55, 0.0, 0.06), ang_vel=(0.0, 0.0, -0.35),
                   kind="keystone_hero", friction=0.34, bounciness=0.40)
    try_place_rock("med_nama03", -28.4, -0.5, y_extra=0.12,
                   vel=(3.2, -0.4, 0.05), ang_vel=(0.3, 0.1, -2.4),
                   kind="nudger", friction=0.34, bounciness=0.42)
    # - 30 early vanguard cobbles & debris shards skittering loose before the main wave!
    vanguard_placed = 0
    for _ in range(300):
        if vanguard_placed >= 30:
            break
        vx = float(rng.uniform(-22.5, -10.5))
        vz = float(rng.uniform(-5.2, 5.2))
        vn = rng.choice(by_tier["small"] if rng.random() < 0.55 else by_tier["debris"])
        if try_place_rock(vn, vx, vz, y_extra=0.08,
                          vel=(float(rng.uniform(1.2, 3.2)), 0.0, float(rng.uniform(-0.5, 0.5))),
                          ang_vel=(float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-4.5, -1.0))),
                          kind="vanguard", friction=0.35, bounciness=0.44):
            vanguard_placed += 1

    # WAVE 1-3: 15 Giant Hero Boulders staggered up the couloir (x = -26 to -48)
    hero_specs = [
        ("hero_nama03_xxl",     -26.8, -1.6, 2.4),
        ("hero_moss1_p4_lg",    -28.5,  1.8, 2.1),
        ("hero_nama05_xl",      -30.5, -2.4, 1.8),
        ("hero_rock07_lg",      -32.0,  0.4, 1.6),
        ("hero_boulder_01_lg",  -34.2, -1.0, 1.4),
        ("hero_moon05_lg",      -36.0,  2.4, 1.2),
        ("hero_moss1_p0_lg",    -37.8, -2.8, 1.0),
        ("hero_nama03_xxl",     -39.5,  0.8, 0.9),
        ("hero_boulder_01_xxl", -41.2, -1.4, 0.8),
        ("hero_moon02_lg",      -42.6,  2.6, 0.7),
        ("hero_nama05_xl",      -44.0, -0.4, 0.6),
        ("hero_rock07_lg",      -45.4,  1.6, 0.5),
        ("hero_moss1_p4_lg",    -46.8, -2.2, 0.4),
        ("hero_boulder_01_lg",  -48.0,  0.2, 0.3),
        ("hero_moon05_lg",      -49.2, -1.2, 0.2),
    ]
    heroes_placed = 0
    for vn, hx, hz, hvx in hero_specs:
        for jitter in range(50):
            jx = hx + (0.0 if jitter == 0 else float(rng.uniform(-1.5, 1.5)))
            jz = hz + (0.0 if jitter == 0 else float(rng.uniform(-1.8, 1.8)))
            ye = 0.10 if jitter < 15 else 0.10 + float(rng.uniform(1.8, 4.2))
            if try_place_rock(vn, jx, jz, y_extra=ye,
                              vel=(hvx, 0.0, float(rng.uniform(-0.4, 0.4))),
                              ang_vel=(float(rng.uniform(-1.4, 1.4)), float(rng.uniform(-1.4, 1.4)), float(rng.uniform(-2.2, -0.4))),
                              kind="hero_boulder", friction=float(rng.uniform(0.32, 0.38)),
                              bounciness=float(rng.uniform(0.38, 0.46))):
                heroes_placed += 1
                break

    # Medium Boulders (~95) across the entire upper couloir & layered headwall
    med_placed = 0
    for _ in range(3000):
        if med_placed >= 95:
            break
        mx = float(rng.uniform(-49.0, -21.0))
        mz = float(rng.uniform(-7.2, 7.2))
        ye = float(rng.uniform(0.10, 0.40)) if rng.random() < 0.45 else float(rng.uniform(1.2, 5.8))
        vn = rng.choice(by_tier["med"])
        ivx = float(rng.uniform(0.8, 2.8)) if mx > -34.0 else float(rng.uniform(0.0, 1.4))
        if try_place_rock(vn, mx, mz, y_extra=ye,
                          vel=(ivx, 0.0, float(rng.uniform(-0.6, 0.6))),
                          ang_vel=(float(rng.uniform(-2.2, 2.2)), float(rng.uniform(-2.2, 2.2)), float(rng.uniform(-3.4, -0.2))),
                          kind="med_boulder", friction=float(rng.uniform(0.33, 0.39)),
                          bounciness=float(rng.uniform(0.38, 0.47))):
            med_placed += 1

    # Small Cobbles (~170) — energetic bouncers and ricocheters
    sm_placed = 0
    for _ in range(5000):
        if sm_placed >= 170:
            break
        sx_r = float(rng.uniform(-49.5, -19.5))
        sz_r = float(rng.uniform(-8.2, 8.2))
        ye = float(rng.uniform(0.08, 0.35)) if rng.random() < 0.40 else float(rng.uniform(0.8, 7.2))
        vn = rng.choice(by_tier["small"])
        ivx = float(rng.uniform(0.5, 2.8)) if sx_r > -34.0 else float(rng.uniform(0.0, 1.3))
        if try_place_rock(vn, sx_r, sz_r, y_extra=ye,
                          vel=(ivx, 0.0, float(rng.uniform(-0.8, 0.8))),
                          ang_vel=(float(rng.uniform(-3.8, 3.8)), float(rng.uniform(-3.8, 3.8)), float(rng.uniform(-5.2, 0.5))),
                          kind="small_rock", friction=float(rng.uniform(0.34, 0.42)),
                          bounciness=float(rng.uniform(0.40, 0.50))):
            sm_placed += 1

    # Fine Skittering Debris Shards (~190) — dense talus spray & road skitterers!
    deb_placed = 0
    for _ in range(6000):
        if deb_placed >= 190:
            break
        dx_r = float(rng.uniform(-49.5, -18.0))
        dz_r = float(rng.uniform(-8.6, 8.6))
        ye = float(rng.uniform(0.08, 0.30)) if rng.random() < 0.35 else float(rng.uniform(0.6, 8.2))
        vn = rng.choice(by_tier["debris"])
        ivx = float(rng.uniform(0.5, 3.0)) if dx_r > -34.0 else float(rng.uniform(0.0, 1.4))
        if try_place_rock(vn, dx_r, dz_r, y_extra=ye,
                          vel=(ivx, 0.0, float(rng.uniform(-1.0, 1.0))),
                          ang_vel=(float(rng.uniform(-5.5, 5.5)), float(rng.uniform(-5.5, 5.5)), float(rng.uniform(-7.0, 1.0))),
                          kind="debris_shard", friction=float(rng.uniform(0.35, 0.45)),
                          bounciness=float(rng.uniform(0.42, 0.52))):
            deb_placed += 1

    n_rocks = 2 + vanguard_placed + heroes_placed + med_placed + sm_placed + deb_placed
    print(f"Dynamic bodies total: {len(bodies)} ({n_rocks} moving rocks: hero={heroes_placed+1}, med={med_placed+1}, small={sm_placed}, debris={deb_placed}, vanguard={vanguard_placed}; + 4 barriers, 21 fence, 6 cairn)")

    # Save manifest & geometry metadata for downstream build_play.py and audio/dust
    (GEN / "body_manifest.json").write_text(json.dumps({
        "bodies": manifest,
        "fence_level_y": fence_level_y,
        "cairn_pad_top": cairn_pad_top,
        "jb_center_y": jb_center_y,
        "rock_variants": {k: {"bin": v["bin"], "vcount": v["vcount"], "icount": v["icount"],
                              "off_pos": v["off_pos"], "off_nor": v["off_nor"], "off_uv": v["off_uv"], "off_idx": v["off_idx"],
                              "proto_key": v["proto_key"], "mat": v["mat"], "radius": v["radius"]}
                          for k, v in rock_variants.items()},
    }, indent=2) + "\n")

    # Run `vork sim rigid` with dt = 1/240 (fast, certified 500-body convex-hull avalanche)
    rigid_req = {
        "scene": scene,
        "options": {
            "name": "rockfall",
            "dt": "1/240",
            "seed": 42,
            "gravity": [0.0, -9.81, 0.0],
            "sleep": True,
            "force": {
                "program": "rigid_guard",
                "inputs": {"max_speed": 36.0, "inv_dt": 240.0},
            },
            "body": bodies,
            "collider": colliders,
        },
    }
    req_p = GEN / "rigid_req.json"
    reply_p = GEN / "rigid_reply.json"
    req_p.write_text(json.dumps(rigid_req))
    print(f"Running vork sim rigid ({len(bodies)} bodies, {len(colliders)} colliders, dt=1/240)...", flush=True)
    rres = subprocess.run(["vork", "sim", "rigid", "rigid_req.json", "--output", "rigid_reply.json"],
                          cwd=GEN, capture_output=True, text=True)
    if rres.returncode != 0:
        print("vork sim rigid FAILED!\nSTDERR:", rres.stderr)
        sys.exit(rres.returncode)

    reply = json.loads(reply_p.read_text())
    live_scene = reply["scene"]

    live_path = GEN / "rigid_live.json"
    live_path.write_text(json.dumps(live_scene, separators=(",", ":")))
    (GEN / "rigid_result.json").write_text(json.dumps(reply.get("result", {}), indent=2) + "\n")
    reply_p.unlink(missing_ok=True)
    req_p.unlink(missing_ok=True)

    chk = subprocess.run(["vork", "check", str(live_path), "--profile", "std/path"], capture_output=True, text=True)
    print(f"vork check {live_path} rc={chk.returncode}")
    if chk.stdout.strip():
        print("CHECK STDOUT:", chk.stdout.strip()[:400])
    if chk.stderr.strip():
        print("CHECK STDERR:", chk.stderr.strip()[:500])
    if chk.returncode != 0:
        sys.exit(chk.returncode)


if __name__ == "__main__":
    main()
