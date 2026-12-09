#!/usr/bin/env python3
"""Assemble the photorealistic playback scene (`generated/play.json`) from:
  - Published rigid take (`generated/takes/rockfall_v4.vtake`)
  - Published impact-driven sim/smoke dust take (`generated/takes/dust_v4.vtake`, unless --no-dust)
  - High-res broken visual alpine terrain (`mountain_vis`) + 3-layer receding Dolomite peaks (`alps_bg`)
  - Scanned CC0 cliff outcrops, alpine conifer trees (`fir_sapling`, `pine_sapling_small`), shrubs,
    and ~2,800 scattered scanned scree rocks (`vork geo scatter`)
  - Human-scale mountain pass cues: 260 m asphalt highway, two stopped cars with glowing brake lights,
    corrugated steel W-beam guardrails, delineator posts, wooden utility power poles + sagging catenary
    power lines, and weathered "FALLING ROCKS" warning signs
  - Low raking alpine sun (~14.5 deg), bounded cool-blue aerial haze box, and 4 long-lens documentary
    cameras (125-210 mm) with animated `focus_object` focus breathing and impact-timed tripod shake.

Usage (from project root):
  python3 scene/build_play.py [--no-dust] [--hdri drakensberg|kiara|pizzo] [--dust-ext 0.085]
"""
import argparse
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
PROP_DIR = GEN / "props"


def rel_gen(p: str) -> str:
    return str(Path(p).relative_to(GEN)) if str(p).startswith(f"{GEN}/") else p


def add_mesh_buffers(scene, name, info):
    rb = rel_gen(info["bin"])
    scene["buffers"][f"{name}_pos"] = {"type": "vec3", "file": rb, "offset": info["off_pos"], "count": info["vcount"]}
    scene["buffers"][f"{name}_nor"] = {"type": "vec3", "file": rb, "offset": info["off_nor"], "count": info["vcount"]}
    scene["buffers"][f"{name}_uv"] = {"type": "vec2", "file": rb, "offset": info["off_uv"], "count": info["vcount"]}
    scene["buffers"][f"{name}_idx"] = {"type": "u32", "file": rb, "offset": info["off_idx"], "count": info["icount"]}
    scene["geometry"][name] = {
        "attributes": {"POSITION": f"{name}_pos", "NORMAL": f"{name}_nor", "TEXCOORD_0": f"{name}_uv"},
        "indices": f"{name}_idx",
    }


def remap_frag(frag: dict, frag_dir: Path):
    rdir = frag_dir.relative_to(GEN)
    for b in frag.get("buffers", {}).values():
        if "file" in b:
            b["file"] = str(rdir / b["file"])
    return frag


def smooth_eval(t, keys):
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


def make_shaken_target_keys(t0, t1, base_keys, pos_xyz, impact_shakes, fps=24.0):
    """Sample smooth tripod pan/tilt + tiny damped low-frequency impact shake (0.10-0.25 deg)
    at 12 Hz (every 2 frames) so CUBICSPLINE keys stay smooth and human-limit compliant."""
    pos = np.asarray(pos_xyz, dtype=np.float64)
    ts = np.linspace(t0, t1, max(3, int(round((t1 - t0) * 12.0)) + 1))
    out = []
    for t in ts:
        tgt = smooth_eval(t, base_keys)
        dist = float(np.linalg.norm(tgt - pos))
        # Add subtle damped tripod vibration on major impacts
        shake_y = 0.0
        shake_side = 0.0
        for t_imp, amp_deg, freq_hz, decay in impact_shakes:
            dt = t - t_imp
            if 0.0 <= dt <= 0.65:
                env = math.exp(-dt * decay) * math.sin(2.0 * math.pi * freq_hz * dt)
                rad = math.radians(amp_deg) * env
                shake_y += dist * rad
                shake_side += dist * rad * 0.45 * math.cos(2.0 * math.pi * (freq_hz * 0.72) * dt)
        # Apply perpendicular lateral + vertical shake
        fwd = (tgt - pos) / max(dist, 1e-6)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= max(np.linalg.norm(right), 1e-6)
        tgt_s = tgt + np.array([0.0, shake_y, 0.0]) + right * shake_side
        out.append([round(float(t), 4), [round(float(c), 3) for c in tgt_s]])
    return out


def verify_camera_limits(cam_specs):
    report = {}
    dt = 1.0 / 24.0
    for cname, sp in cam_specs.items():
        t0, t1 = sp["span"]
        ts = np.arange(t0, t1 + 1e-6, dt)
        pos = np.asarray(sp["pos"], dtype=np.float64)
        dirs = []
        for t in ts:
            tgt = smooth_eval(t, sp["keys"])
            d = tgt - pos
            d /= max(np.linalg.norm(d), 1e-12)
            dirs.append(d)
        dirs = np.asarray(dirs)
        dots = np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)
        ang_vel = np.degrees(np.arccos(dots)) / dt
        ang_acc = np.abs(np.diff(ang_vel)) / dt if len(ang_vel) > 1 else np.array([0.0])
        report[cname] = {
            "span_s": [round(t0, 3), round(t1, 3)],
            "lens_mm": sp["lens"],
            "fstop": sp["fstop"],
            "max_angular_vel_deg_s": round(float(ang_vel.max()) if len(ang_vel) else 0.0, 3),
            "max_angular_acc_deg_s2": round(float(ang_acc.max()) if len(ang_acc) else 0.0, 3),
            "max_trans_vel_m_s": 0.0,
            "horizon_roll_deg": 0.0,
        }
    return report


def add_dust_volume(scene, extinction=0.085, cap=3.0):
    prod_p = GEN / "dust" / "producer.json"
    pub_p = GEN / "takes" / "publish_dust.json"
    if not prod_p.exists() or not pub_p.exists():
        print("WARN dust take not published yet; skipping dust volume.")
        return False
    src = json.loads(prod_p.read_text())
    gen = json.loads(pub_p.read_text())["generation"]
    vol = "dust_volume"
    node = next(n for n in src["nodes"] if n.get("name") == vol)
    density = src["materials"][node["materials"][0]]["inputs"]["density"]

    scene["programs"]["dust_render"] = {"file": "../scene/shaders/dust_render.slang"}
    scene["materials"]["dust_render_mat"] = {
        "program": "dust_render",
        "inputs": {"density": density, "extinction": extinction, "cap": cap, "anisotropy": 0.28},
        "extinction_majorant": round(extinction * cap, 5),
    }
    node["materials"] = ["dust_render_mat"]
    for name, buf in src.get("buffers", {}).items():
        if "file" in buf:
            buf["file"] = str(Path("dust") / buf["file"])
        scene.setdefault("buffers", {})[name] = buf
    geo = src["geometry"][vol]
    geo.pop("tile_grid", None)
    geo.update(take="takes/dust_v4.vtake", generation=gen, output=vol)
    scene["geometry"][vol] = geo
    scene["nodes"].append(node)
    print(f"OK attached sim/smoke take takes/dust_v4.vtake (gen={gen}, extinction={extinction}, majorant={round(extinction*cap,5)})")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dust", action="store_true")
    ap.add_argument("--hdri", choices=("drakensberg", "kiara", "pizzo"), default="drakensberg")
    ap.add_argument("--dust-ext", type=float, default=0.026)
    ap.add_argument("--haze", type=float, default=0.0028)
    ap.add_argument("--exposure", type=float, default=-0.08)
    ap.add_argument("--duration", type=float, default=12.0)
    args = ap.parse_args()

    cat = json.loads((ROCK_DIR / "catalog.json").read_text())
    env_assets = cat["env_assets"]
    props_cat = json.loads((PROP_DIR / "catalog.json").read_text())
    mdata = json.loads((GEN / "body_manifest.json").read_text())
    fence_level_y = float(mdata["fence_level_y"])
    jb_center_y = float(mdata["jb_center_y"])
    rock_variants = mdata["rock_variants"]

    # Load rigid producer & published generation
    scene = json.loads((GEN / "rigid_live.json").read_text())
    rigid_pub = json.loads((GEN / "takes" / "publish_rigid.json").read_text())
    rigid_gen = rigid_pub["generation"]

    # Convert to playback-only take scene
    scene.pop("simulation", None)
    sched = {n for n, p in scene["programs"].items() if p.get("schedule") == "simulation"}
    scene["programs"] = {k: v for k, v in scene["programs"].items() if k not in sched}
    scene["materials"] = {k: v for k, v in scene["materials"].items() if v.get("program") not in sched}

    for node in scene["nodes"]:
        nm = node.get("name", "")
        if nm.startswith("rockfall_pieces_"):
            node["instances"].update(take="takes/rockfall_v4.vtake", generation=rigid_gen, output=nm)

    # Remove stub camera, stub light, invisible car/road colliders, and swap collider terrain for broken visual terrain!
    scene["nodes"] = [
        n for n in scene["nodes"]
        if n.get("name") not in ("cam_sim_check", "sun_stub", "car_suv_col", "car_wagon_col", "road_deck_col", "mountain")
    ]

    # Render & Color-Management settings (AgX medium_high_contrast + lens finish)
    scene["render"] = {
        "resolution": [1920, 1080],
        "fps": 24,
        "duration": args.duration,
        "camera": "cam_tele_wide",
        "motion_blur": {"shutter": 0.5, "position": "center"},
    }
    scene["composition"] = {
        "space": "3d",
        "view": {"program": "std/agx", "inputs": {"exposure": args.exposure, "look": "medium_high_contrast"}},
        "compositor": [{"material": "film_finish_mat"}],
    }

    # Add v4 photoreal Slang programs (removed fake CG warning_sign shader under Ravi's photoreal rule)
    scene["programs"].update({
        "alpine_terrain": {"file": "../scene/shaders/alpine_terrain.slang"},
        "alpine_road": {"file": "../scene/shaders/alpine_road.slang"},
        "concrete_barrier": {"file": "../scene/shaders/concrete_barrier.slang"},
        "aerial_haze": {"file": "../scene/shaders/aerial_haze.slang"},
        "film_finish": {"file": "../scene/shaders/film_finish.slang"},
    })

    # Create slope-matched dark-granite rock materials (`slope_match = 1.0`) for all static
    # scattered & road-cut embedded rocks so they blend seamlessly into the dark alpine slope!
    for mkey, mval in list(scene["materials"].items()):
        if mval.get("program") == "rock_detail":
            flank_in = dict(mval["inputs"])
            flank_in["slope_match"] = 1.0
            flank_in["lichen_strength"] = 0.42
            flank_in["wet_strength"] = 0.24
            flank_in["dust_strength"] = 0.34
            scene["materials"][f"flank_{mkey}"] = {"program": "rock_detail", "inputs": flank_in}

    # Register high-res visual hero terrain & 3-layer receding alpine background massif
    vis_frag = remap_frag(json.loads((TERRAIN_DIR / "hero_vis.json").read_text()), TERRAIN_DIR)
    bg_frag = remap_frag(json.loads((TERRAIN_DIR / "bg_vis.json").read_text()), TERRAIN_DIR)
    scene["buffers"].update(vis_frag["buffers"])
    scene["geometry"].update(vis_frag["geometry"])
    scene["buffers"].update(bg_frag["buffers"])
    scene["geometry"].update(bg_frag["geometry"])
    tq_vis = TerrainQuery(TERRAIN_DIR / "hero_vis_surface.npz")

    # Register environment HDRI & 2k PBR textures
    hdri_map = {
        "drakensberg": ("drakensberg_solitary_mountain", 1.85),
        "kiara": ("kiara_7_late-afternoon", 0.45),
        "pizzo": ("pizzo_pernice", 2.05),
    }
    hdri_id, hdri_yaw = hdri_map[args.hdri]
    scene["images"]["hdri_alps"] = {"file": rel_gen(env_assets[hdri_id]["hdr"])}

    for aid, pref in [
        ("rock_face_03", "bedrock"),
        ("aerial_rocks_02", "scree"),
        ("brown_mud_rocks_01", "dirt"),
        ("aerial_grass_rock", "grass"),
        ("snow_02", "snow"),
        ("asphalt_02", "asphalt"),
        ("gravel_road", "gravel"),
        ("concrete_wall_003", "conc"),
        ("weathered_brown_planks", "wood"),
        ("rust_coarse_01", "rust"),
    ]:
        ea = env_assets[aid]
        if "diff" in ea:
            scene["images"][f"{pref}_diff"] = {"file": rel_gen(ea["diff"]), "wrap_s": "repeat", "wrap_t": "repeat"}
        if "rough" in ea:
            scene["images"][f"{pref}_rough"] = {"file": rel_gen(ea["rough"]), "color_space": "Non-Color", "wrap_s": "repeat", "wrap_t": "repeat"}
        if "nor" in ea:
            scene["images"][f"{pref}_nor"] = {"file": rel_gen(ea["nor"]), "color_space": "Non-Color", "wrap_s": "repeat", "wrap_t": "repeat"}

    # Full Photoreal Materials
    scene["materials"]["film_finish_mat"] = {
        "program": "film_finish",
        "inputs": {"vignette": 0.20, "grain": 0.009},
    }
    terrain_base_inputs = {
        "bedrock_diff": {"image": "bedrock_diff"}, "bedrock_rough": {"image": "bedrock_rough"}, "bedrock_nor": {"image": "bedrock_nor"},
        "scree_diff": {"image": "scree_diff"}, "scree_rough": {"image": "scree_rough"}, "scree_nor": {"image": "scree_nor"},
        "dirt_diff": {"image": "dirt_diff"}, "dirt_rough": {"image": "dirt_rough"}, "dirt_nor": {"image": "dirt_nor"},
        "grass_diff": {"image": "grass_diff"}, "grass_rough": {"image": "grass_rough"}, "grass_nor": {"image": "grass_nor"},
        "snow_diff": {"image": "snow_diff"}, "snow_rough": {"image": "snow_rough"}, "snow_nor": {"image": "snow_nor"},
        "_SLOPE": {"attribute": "_SLOPE"}, "_CURVATURE": {"attribute": "_CURVATURE"},
        "_FLOW": {"attribute": "_FLOW"}, "_SOIL": {"attribute": "_SOIL"},
        "_TALUS": {"attribute": "_TALUS"}, "_CLIFF": {"attribute": "_CLIFF"},
        "_HEIGHT_MASK": {"attribute": "_HEIGHT_MASK"},
    }
    scene["materials"]["alpine_terrain_mat"] = {
        "program": "alpine_terrain",
        "inputs": {**terrain_base_inputs, "base_scale": 0.24, "cell_freq": 0.14, "snow_amount": 0.78, "snow_altitude": 18.0, "normal_strength": 1.24, "wetness": 0.90},
    }
    scene["materials"]["alpine_bg_mat"] = {
        "program": "alpine_terrain",
        "inputs": {**terrain_base_inputs, "base_scale": 0.055, "cell_freq": 0.045, "snow_amount": 1.15, "snow_altitude": 34.0, "normal_strength": 1.08, "wetness": 0.65},
    }
    scene["materials"]["alpine_road_mat"] = {
        "program": "alpine_road",
        "inputs": {
            "asphalt_diff": {"image": "asphalt_diff"}, "asphalt_rough": {"image": "asphalt_rough"}, "asphalt_nor": {"image": "asphalt_nor"},
            "gravel_diff": {"image": "gravel_diff"}, "gravel_rough": {"image": "gravel_rough"}, "gravel_nor": {"image": "gravel_nor"},
            "road_x_min": 15.2, "road_x_max": 23.2, "uv_scale": 0.55,
        },
    }
    scene["materials"]["jersey_barrier_mat"] = {
        "program": "concrete_barrier",
        "inputs": {"conc_diff": {"image": "conc_diff"}, "conc_rough": {"image": "conc_rough"}, "conc_nor": {"image": "conc_nor"}},
    }
    scene["materials"]["fence_wood_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "wood_diff", "factor": [0.64, 0.60, 0.54]},
            "specular_roughness": {"image": "wood_rough", "channel": "r", "factor": 1.0},
            "geometry_normal": {"image": "wood_nor"},
            "specular_weight": 0.25,
        },
    }
    scene["materials"]["pole_wood_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "wood_diff", "factor": [0.40, 0.34, 0.28]},
            "specular_roughness": {"image": "wood_rough", "channel": "r", "factor": 0.95},
            "geometry_normal": {"image": "wood_nor"},
            "specular_weight": 0.22,
        },
    }
    scene["materials"]["stone_footing_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "scree_diff", "factor": [0.44, 0.45, 0.47]},
            "specular_roughness": {"image": "scree_rough", "channel": "r", "factor": 1.0},
            "geometry_normal": {"image": "scree_nor"},
            "specular_weight": 0.24,
        },
    }
    scene["materials"]["galv_steel_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "rust_diff", "factor": [0.56, 0.56, 0.54]},
            "base_metalness": 0.56,
            "specular_roughness": {"image": "rust_rough", "channel": "r", "factor": 0.84},
            "geometry_normal": {"image": "rust_nor"},
        },
    }
    scene["materials"]["rust_steel_mat"] = {
        "program": "std/openpbr",
        "inputs": {
            "base_color": {"image": "rust_diff", "factor": [0.52, 0.48, 0.44]},
            "base_metalness": 0.60,
            "specular_roughness": {"image": "rust_rough", "channel": "r", "factor": 0.94},
            "geometry_normal": {"image": "rust_nor"},
        },
    }
    scene["materials"]["cable_mat"] = {
        "program": "std/openpbr",
        "inputs": {"base_color": [0.05, 0.05, 0.055], "base_metalness": 0.65, "specular_roughness": 0.42},
    }
    scene["materials"]["ceramic_mat"] = {
        "program": "std/openpbr",
        "inputs": {"base_color": [0.18, 0.09, 0.05], "specular_roughness": 0.18, "coat_weight": 0.7, "coat_roughness": 0.10},
    }

    # Bounded Aerial Perspective Haze & Light-Shaft Box (Rayleigh cool blue + Mie forward scatter)
    scene["materials"]["aerial_haze_mat"] = {
        "program": "aerial_haze",
        "inputs": {
            "density": args.haze,
            "falloff": 0.012,
            "base_height": -22.0,
            "anisotropy": 0.42,
            "scatter_tint": [0.56, 0.75, 1.00],
        },
        "extinction_majorant": round(args.haze * 1.12, 6),
    }

    # Add Prop Geometries (ONLY photographic real-world infrastructure: guardrails, wooden utility poles & power cables!
    # Procedural cars, flat warning signs, and delineator posts removed strictly under Ravi's photorealism rule.)
    for gname in ("wbeam_rail", "wbeam_post",
                  "utility_pole_wood", "utility_pole_steel", "utility_pole_ceramic", "power_cables"):
        add_mesh_buffers(scene, gname, props_cat[gname])
    scene["geometry"]["haze_box_geom"] = {"std": "box", "size": [720.0, 230.0, 620.0]}
    # Trim visual fence footings slightly slimmer so trail fence sits on natural low alpine stones
    scene["geometry"]["fence_footing_geom"] = {"std": "rounded_box", "size": [0.34, 1.48, 0.34], "radius": 0.04, "segments": 4}

    # -------------------------------------------------------------------------
    # Static Visual World, Low Raking Sun, Aerial Haze, & Scale-Cue Props
    # -------------------------------------------------------------------------
    road_top_y = 0.20

    # Classic cross-raking low golden alpine sun (21.5 deg elevation, -34 deg azimuth):
    # - Sweeps warm raking golden sunlight across the upper couloir & boulders in Shot 1 AND Shot 2
    # - 56 deg off-axis from cam_tele_road -> crisp diagonal golden light shafts & shadowed dust bellies!
    sun_el = math.radians(21.5)
    sun_az = math.radians(-34.0)
    sun_dir = [math.cos(sun_el) * math.cos(sun_az), math.sin(sun_el), math.cos(sun_el) * math.sin(sun_az)]

    scene["nodes"].extend([
        {"type": "mesh", "name": "mountain_vis", "geometry": "mountain_vis_mesh", "materials": ["alpine_terrain_mat"]},
        {"type": "mesh", "name": "alps_bg", "geometry": "alps_bg_mesh", "materials": ["alpine_bg_mat"]},
        {
            "type": "light", "name": "env_sky", "shape": "environment",
            "material": {"program": "std/environment_image", "inputs": {"image": {"image": "hdri_alps"}}},
            "energy": 0.95,
            "rotation": {"euler": [0.0, hdri_yaw, 0.0]},
        },
        {
            "type": "light", "name": "alpine_sun", "shape": "sun",
            "energy": 5.8,
            "color": [1.0, 0.85, 0.64],
            "angle": 0.0096,
            "translation": [round(300.0 * c, 2) for c in sun_dir],
            "target": [0.0, 8.0, 0.0],
        },
        {
            "type": "mesh", "name": "aerial_haze_carrier",
            "geometry": "haze_box_geom", "materials": ["aerial_haze_mat"],
            "translation": [-110.0, 82.0, -75.0],
            "visible_shadow": False,
        },
    ])

    # Extended static concrete Jersey barriers (outside the central 4 dynamic barriers)
    for zb in (-31.85, -28.82, -25.78, -22.75, -19.72, 16.68, 19.72):
        scene["nodes"].append({
            "type": "mesh", "name": f"barrier_ext_{zb:+.1f}".replace(".", "_"),
            "geometry": "jersey_barrier_geom", "materials": ["jersey_barrier_mat"],
            "translation": [22.15, round(jb_center_y, 5), zb],
        })

    # Corrugated galvanized steel W-beam highway guardrails along outer cliff edge
    # Running from Z = -100 to -34 (down-pass) and Z = +22 to +96 (approach past the stopped cars!)
    guardrail_spans = [-94.0, -82.0, -70.0, -58.0, -46.0, -39.5, 27.5, 39.5, 51.5, 63.5, 75.5, 87.5]
    for gi, gz in enumerate(guardrail_spans):
        scene["nodes"].append({
            "type": "mesh", "name": f"wbeam_rail_{gi}",
            "geometry": "wbeam_rail", "materials": ["galv_steel_mat"],
            "translation": [22.92, round(road_top_y + 0.68, 3), gz],
        })
        for pz in np.arange(gz - 4.5, gz + 5.0, 3.0):
            scene["nodes"].append({
                "type": "mesh", "name": f"wbeam_post_{gi}_{int(round(pz))}",
                "geometry": "wbeam_post", "materials": ["galv_steel_mat"],
                "translation": [23.06, round(road_top_y + 0.42, 3), round(float(pz), 2)],
            })

    # Wooden Utility Power Poles (6 poles along outer road verge + sagging catenary cables!)
    # (Procedural vehicles, flat CG warning signs, and delineator posts removed under Ravi's rule.)
    pole_zs = [-85.0, -51.0, -17.0, 17.0, 51.0, 85.0]
    for pi, pz in enumerate(pole_zs):
        for ppart, pmat in [("utility_pole_wood", "pole_wood_mat"),
                            ("utility_pole_steel", "galv_steel_mat"),
                            ("utility_pole_ceramic", "ceramic_mat")]:
            scene["nodes"].append({
                "type": "mesh", "name": f"pole_{pi}_{ppart}",
                "geometry": ppart, "materials": [pmat],
                "translation": [23.85, road_top_y, pz],
            })
    scene["nodes"].append({
        "type": "mesh", "name": "power_cables_mesh",
        "geometry": "power_cables", "materials": ["cable_mat"],
    })

    # Real Scanned CC0 Fractured Alpine Rock-Cut Outcrops (`rock_face_01`, `mountainside`)!
    # Buried cleanly (-2.2..-2.8 m) into the steep highway rock cut so zero thin underside ever peeks out!
    outcrops = [
        ("cliff_road_s1", "assets/rock_face_01/rock_face_01_2k.gltf",  13.0,  14.8, -2.2, [ 0.06, 1.56, -0.05], [2.4, 2.5, 2.0]),
        ("cliff_road_s2", "assets/rock_face_01/rock_face_01_2k.gltf",  13.1,  20.8, -2.4, [-0.08, 1.62,  0.06], [2.5, 2.6, 2.1]),
        ("cliff_road_s3", "assets/rock_face_01/rock_face_01_2k.gltf",  13.2,  27.2, -2.6, [ 0.08, 1.50, -0.05], [2.5, 2.6, 2.1]),
        ("cliff_road_s4", "assets/rock_face_01/rock_face_01_2k.gltf",  13.0,  34.0, -2.8, [-0.06, 1.60,  0.06], [2.4, 2.5, 2.0]),
        ("cliff_road_n1", "assets/rock_face_01/rock_face_01_2k.gltf",  13.0, -13.0, -2.2, [-0.08, 1.64,  0.06], [2.5, 2.6, 2.1]),
        ("cliff_road_n2", "assets/rock_face_01/rock_face_01_2k.gltf",  12.8, -20.5, -2.4, [ 0.08, 1.48, -0.08], [2.7, 2.8, 2.3]),
        ("cliff_road_n3", "assets/rock_face_01/rock_face_01_2k.gltf",  12.6, -28.5, -2.5, [-0.10, 1.68,  0.10], [2.8, 2.9, 2.4]),
        ("cliff_road_n4", "assets/mountainside/mountainside_2k.gltf",   8.5, -28.0, -3.8, [ 0.06, 1.56, -0.06], [2.0, 1.9, 1.9]),
        ("cliff_road_n5", "assets/mountainside/mountainside_2k.gltf",   8.5, -41.0, -3.8, [ 0.05, 1.54, -0.08], [2.1, 2.0, 2.0]),
    ]
    for cname, cfile, cx, cz, dy, ceul, cscl in outcrops:
        ty, _ = tq_vis.sample(cx, cz)
        scene["nodes"].append({
            "type": "asset", "name": cname, "file": cfile,
            "translation": [cx, round(ty + dy, 3), cz],
            "rotation": {"euler": ceul}, "scale": cscl,
        })

    # Embedded foreground road-cut talus boulders using slope-matched dark-granite `flank_mat_*`
    # and sunk deeply into the embankment so they read as emerging bedrock & scree!
    roadcut_boulders = [
        ("med_boulder_01",    14.0, 11.2, -0.45, [0.4, 0.9, 0.2], 1.25),
        ("med_nama03",        14.3, 14.5, -0.35, [0.2, 2.1, -0.3], 1.15),
        ("hero_rock07_lg",    13.4, 16.0, -0.60, [-0.2, 1.4, 0.3], 1.25),
        ("med_moss1_p1",      14.3, 18.2, -0.40, [0.3, 0.4, 0.1], 1.25),
        ("hero_boulder_01_lg",13.2, 21.2, -0.65, [0.1, 2.8, -0.2], 1.25),
        ("med_rock09_slab",   14.4, 23.6, -0.35, [-0.3, 1.7, 0.2], 1.20),
        ("med_nama05",        13.6, 26.8, -0.50, [0.2, 0.6, -0.3], 1.30),
        ("med_moss2_p6",      14.4, 29.6, -0.35, [0.4, 2.4, 0.1], 1.20),
        ("hero_moss1_p0_lg",  13.2, 33.2, -0.65, [-0.1, 1.1, 0.2], 1.25),
        ("med_boulder_01",    14.3, 36.8, -0.40, [0.3, 2.9, -0.2], 1.25),
        ("sm_rock07",         14.75, 16.0, -0.08, [0.1, 0.8, 0.3], 1.10),
        ("sm_moss2_p0",       14.75, 20.4, -0.08, [-0.2, 1.9, 0.1], 1.15),
        ("sm_moon03",         14.75, 25.0, -0.08, [0.3, 0.3, -0.2], 1.15),
        ("sm_rock09",         14.75, 31.6, -0.08, [-0.1, 2.5, 0.2], 1.15),
        ("med_rock09_slab",   14.65, 16.5, -0.50, [0.15, 1.55, -0.25], 1.45),
        ("med_boulder_01",    14.55, 20.0, -0.48, [-0.20, 0.80, 0.20], 1.55),
        ("med_nama03",        14.60, 23.5, -0.48, [0.10, 2.25, -0.15], 1.50),
        ("med_moss2_p6",      14.55, 27.2, -0.48, [-0.15, 1.40, 0.25], 1.55),
        ("med_rock07",        14.60, 31.0, -0.48, [0.25, 0.55, -0.20], 1.55),
        ("sm_rock07",         15.10, 15.0, -0.35, [0.3, 1.1, 0.2], 1.30),
        ("sm_moss2_p0",       15.05, 19.2, -0.35, [-0.2, 2.3, 0.1], 1.40),
        ("sm_rock09",         15.12, 23.0, -0.35, [0.1, 0.5, -0.2], 1.35),
        ("sm_moon03",         15.08, 27.0, -0.35, [-0.3, 1.8, 0.3], 1.40),
        ("sm_moss1_p0",       15.10, 31.2, -0.35, [0.2, 2.9, -0.1], 1.35),
        ("hero_rock07_lg",    13.2, -11.5, -0.55, [0.2, 1.8, -0.2], 1.25),
        ("med_nama03",        14.2, -15.5, -0.35, [-0.2, 0.7, 0.2], 1.25),
        ("hero_boulder_01_lg",13.0, -21.0, -0.55, [0.1, 2.3, 0.1], 1.30),
    ]
    for bi, (rv_name, bx, bz, bdy, beul, bscl) in enumerate(roadcut_boulders):
        if rv_name in rock_variants:
            ty, _ = tq_vis.sample(bx, bz)
            scene["nodes"].append({
                "type": "mesh", "name": f"roadcut_rock_{bi:02d}",
                "geometry": rv_name, "materials": [f"flank_{rock_variants[rv_name]['mat']}"],
                "translation": [bx, round(max(0.28, ty + bdy), 3), bz],
                "rotation": {"euler": beul},
                "scale": [bscl, bscl, bscl],
            })

    # Real Scanned CC0 Alpine Conifer Trees (`fir_sapling`, `pine_sapling_small`) & Shrubs (`shrub_02`)!
    # Hide offset sibling meshes (_b/_c and _a/_c/_d) via asset `nodes` overrides so EVERY tree & shrub
    # is rooted 100% at its exact local [0,0,0] (ZERO floating shrubs or road-clipping siblings!).
    rng = np.random.default_rng(909)
    tree_spots = [
        # Left flank above highway & trail (z < -12)
        (-13.0, -16.5, 4.8), (-6.0, -19.0, 5.5), (-1.0, -15.5, 4.5), (4.5, -18.5, 5.2),
        (7.0, -14.5, 4.1), (9.0, -21.5, 5.6), (9.5, -30.0, 5.5), (8.0, -36.0, 6.2),
        (-17.0, -25.0, 4.8), (-4.0, -27.0, 5.9), (3.0, -25.5, 5.2), (10.0, -42.0, 5.8),
        # Right flank framing fence & approach (keeping x in [2..15], z in [8..26] clear of road & cam_tele_fence!)
        (-15.0, 17.5, 4.6), (-8.5, 20.5, 5.2), (-2.5, 17.5, 4.4),
        (7.5, 26.5, 5.2), (9.0, 33.5, 5.6), (7.5, 38.5, 6.0),
        (-19.0, 26.0, 4.8), (-5.0, 28.5, 5.6), (2.5, 26.5, 5.0), (10.0, 42.5, 5.5),
        # Outer highway valley slope (keeping z in [12..40] clear for cam_tele_wide_end sightline!)
        (28.0, -37.0, 6.0), (29.0, -25.0, 6.4), (27.5, -12.0, 5.6),
        (29.5, 44.0, 6.0), (34.0, -31.0, 6.8), (35.5, -17.0, 6.5), (36.5, 42.0, 6.6),
    ]
    for ti, (tx, tz, sc) in enumerate(tree_spots):
        ty, _ = tq_vis.sample(tx, tz)
        is_fir = (ti % 3 != 0)
        tfile = "assets/fir_sapling/fir_sapling_2k.gltf" if is_fir else "assets/pine_sapling_small/pine_sapling_small_2k.gltf"
        hide_nodes = (
            {"fir_sapling_b": {"visible": False}, "fir_sapling_c": {"visible": False}}
            if is_fir else
            {"pine_sapling_small_b": {"visible": False}, "pine_sapling_small_c": {"visible": False}}
        )
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        s_var = sc * float(rng.uniform(0.88, 1.15))
        scene["nodes"].append({
            "type": "asset", "name": f"alpine_tree_{ti:02d}", "file": tfile,
            "nodes": hide_nodes,
            "translation": [tx, round(ty - 0.85, 3), tz],
            "rotation": {"euler": [float(rng.uniform(-0.04, 0.04)), round(yaw, 3), float(rng.uniform(-0.04, 0.04))]},
            "scale": [round(s_var, 2), round(s_var * float(rng.uniform(0.95, 1.12)), 2), round(s_var, 2)],
        })

    # Low alpine shrubs (keep only central shrub_02_b at [0,0,0]; hide offset siblings _a/_c/_d!)
    shrub_spots = [
        (4.5, -12.5, 1.05), (5.5, 13.5, 1.00), (-2.5, -13.0, 1.10), (-1.5, 13.5, 1.05),
        (26.8, -18.0, 1.15), (27.0, 32.0, 1.15),
    ]
    for shi, (sx, sz, sc) in enumerate(shrub_spots):
        ty, _ = tq_vis.sample(sx, sz)
        scene["nodes"].append({
            "type": "asset", "name": f"alpine_shrub_{shi:02d}",
            "file": "assets/shrub_02/shrub_02_2k.gltf",
            "nodes": {
                "shrub_02_a": {"visible": False},
                "shrub_02_c": {"visible": False},
                "shrub_02_d": {"visible": False},
            },
            "translation": [sx, round(ty - 0.35, 3), sz],
            "rotation": {"euler": [0.0, round(float(rng.uniform(0, 6.28)), 3), 0.0]},
            "scale": [sc, sc * 0.85, sc],
        })

    # Static `vork geo scatter` flanking alpine scree & road-cut talus boulders on mountain_vis_mesh
    vpos = np.load(TERRAIN_DIR / "hero_vis_surface.npz")["pos"]
    in_chute = (np.abs(vpos[:, 2]) < 9.2) & (vpos[:, 0] > -48.0) & (vpos[:, 0] < 15.0)
    on_road = (vpos[:, 0] >= 14.5) & (vpos[:, 0] <= 24.8)
    too_edge = (np.abs(vpos[:, 0]) > 48.0) | (np.abs(vpos[:, 2]) > 48.0)
    mask = np.where(in_chute | on_road | too_edge, 0.0, 1.0).astype(np.float32)
    mask_bin = GEN / "scree_mask_v4.bin"
    mask_bin.write_bytes(mask.astype("<f4").tobytes())

    scatter_scene = {
        "version": 2,
        "buffers": {
            **vis_frag["buffers"],
            "scree_mask": {"type": "f32", "file": mask_bin.name, "count": len(mask)},
        },
        "geometry": {"mountain_vis_mesh": vis_frag["geometry"]["mountain_vis_mesh"]},
        "nodes": [],
    }
    sc_names = ("sm_rock07", "sm_moss2_p0", "sm_moon03", "sm_moon06", "med_moss2_p3", "med_boulder_01", "med_nama03")
    for sn in sc_names:
        add_mesh_buffers(scatter_scene, sn, rock_variants[sn])
    scatter_req = {
        "scene": scatter_scene,
        "name": "flank_scree_v4",
        "geometry": "mountain_vis_mesh",
        "instance": [
            {"instance": "sm_rock07", "weight": 4},
            {"instance": "sm_moss2_p0", "weight": 4},
            {"instance": "sm_moon03", "weight": 3},
            {"instance": "sm_moon06", "weight": 3},
            {"instance": "med_moss2_p3", "weight": 3},
            {"instance": "med_boulder_01", "weight": 2},
            {"instance": "med_nama03", "weight": 2},
        ],
        "density": 0.22,
        "distance_min": 1.05,
        "seed": 42,
        "density_mask": "scree_mask",
        "rotation": {"yaw": True, "align": "normal", "tilt": 0.35},
        "scale": [0.55, 1.95],
    }
    for old_sc in GEN.glob("scatter_out.json*"):
        old_sc.unlink(missing_ok=True)
    (GEN / "scatter_req.json").write_text(json.dumps(scatter_req))
    sres = subprocess.run(["vork", "geo", "scatter", "scatter_req.json", "--output", "scatter_out.json"],
                          cwd=GEN, capture_output=True, text=True)
    if sres.returncode == 0:
        sfrag = json.loads((GEN / "scatter_out.json").read_text())
        sbufs = sfrag.get("buffers", {})
        # Write embedded translations into a separate binary file so scatter_out's content-hashed sidecar stays untouched
        emb_chunks = bytearray()
        total_inst = 0
        for sn in sfrag.get("nodes", []):
            gname = sn.get("geometry", "")
            if gname in rock_variants:
                sn["materials"] = [f"flank_{rock_variants[gname]['mat']}"]
                rad = float(rock_variants[gname].get("radius", 0.5))
                attrs = sn.get("instances", {}).get("attributes", {})
                tbuf_name = attrs.get("TRANSLATION")
                sbuf_name = attrs.get("SCALE")
                if tbuf_name and tbuf_name in sbufs and "file" in sbufs[tbuf_name]:
                    tb = sbufs[tbuf_name]
                    tpath = GEN / tb["file"]
                    cnt = int(tb["count"])
                    off = int(tb.get("offset", 0))
                    tr = np.frombuffer(tpath.read_bytes(), dtype="<f4", count=cnt * 3, offset=off).reshape(cnt, 3).copy()
                    sc_y = np.ones(cnt, dtype=np.float32)
                    if sbuf_name and sbuf_name in sbufs and "file" in sbufs[sbuf_name]:
                        sb = sbufs[sbuf_name]
                        sraw = (GEN / sb["file"]).read_bytes()
                        sc_arr = np.frombuffer(sraw, dtype="<f4", count=int(sb["count"]) * 3, offset=int(sb.get("offset", 0))).reshape(-1, 3)
                        sc_y = sc_arr[:cnt, 1]
                    tr[:, 1] -= (0.42 * rad) * sc_y
                    new_off = len(emb_chunks)
                    emb_chunks.extend(tr.astype("<f4").tobytes())
                    sbufs[tbuf_name] = {"type": "vec3", "file": "scatter_embedded_tr.bin", "offset": new_off, "count": cnt}
                    total_inst += cnt
            scene["nodes"].append(sn)
        (GEN / "scatter_embedded_tr.bin").write_bytes(bytes(emb_chunks))
        scene["buffers"].update(sbufs)
        print(f"OK vork geo scatter placed & embedded {len(sfrag.get('nodes', []))} rock groups ({total_inst} slope-matched flank rocks)")
    else:
        print("WARN scatter failed:", sres.stderr[:300])
    (GEN / "scatter_req.json").unlink(missing_ok=True)

    # Attach real impact-driven sim/smoke volumetric dust take!
    if not args.no_dust:
        add_dust_volume(scene, extinction=args.dust_ext, cap=3.0)

    # -------------------------------------------------------------------------
    # Five-Beat Long-Lens Documentary Coverage (105-160 mm) Synced to Real Physics Beats!
    # Rendered over f10..f287 (t=0.417..12.00 s, 11.58 s) so Shot 1 opens straight into active rockfall!
    #   - Beat 1 (cam_tele_wide, 145mm, f10..f50): tight craggy couloir release, 5-ton boulders already roaring & leaping
    #   - Beat 2 (cam_tele_fence, 150mm, f51..f94): PRESERVED AS IS — trail fence smash, flying rails, sunlit dust puffs
    #   - Beat 3 (cam_tele_chute, 160mm, f95..f118): ballistic leaps past utility poles, sagging power lines & road sign
    #   - Beat 4 (cam_tele_road, 110mm, f119..f198): cut tighter (ZERO static tail!) — barriers smashed, keystone stops 1.1m from SUV, car hazards kick on!
    #   - Beat 5 (cam_tele_wide_end, 105mm, f199..f287): elevated telephoto aftermath payoff — buried highway, stopped cars with blinking hazards, late tumbling rocks, sunlit dust drifting across gorge!
    f_cut1 = 51   # 2.125 s: cam_tele_wide -> cam_tele_fence (preserved exact!)
    f_cut2 = 95   # 3.958 s: cam_tele_fence -> cam_tele_chute
    f_cut3 = 119  # 4.958 s: cam_tele_chute -> cam_tele_road
    f_cut4 = 199  # 8.292 s: cam_tele_road -> cam_tele_wide_end (tight cut right while dust surges & rocks still roll!)
    t_c1 = (f_cut1 - 0.5) / 24.0
    t_c2 = (f_cut2 - 0.5) / 24.0
    t_c3 = (f_cut3 - 0.5) / 24.0
    t_c4 = (f_cut4 - 0.5) / 24.0
    t_fence = 2.42
    t_jb = 5.21
    print(f"5-beat edit (v2): cuts at f{f_cut1} ({t_c1:.2f}s), f{f_cut2} ({t_c2:.2f}s), f{f_cut3} ({t_c3:.2f}s), f{f_cut4} ({t_c4:.2f}s), dur={args.duration}s")

    trail_y = fence_level_y + 0.55

    # Camera specs: authentic long telephoto lenses (105-160 mm) from far away, calm tripod, subtle focus breathing, impact shake!
    cams = {
        "cam_tele_wide": {
            "pos": [146.0, 30.0, 30.0],
            "lens": 102.0,
            "fstop": 5.6,
            "span": (0.0, t_c1),
            "base_keys": [
                [0.0,        [-32.0, 50.0, -1.5]],
                [0.45,       [-28.0, 44.0, -1.0]],
                [1.30,       [-17.0, 31.5, -0.4]],
                [t_c1 + 0.1, [ -6.0, 20.0,  0.0]],
            ],
            "shakes": [(1.15, 0.08, 7.8, 5.5), (1.75, 0.11, 8.2, 5.8)],
            "focus_keys": [
                [0.0,        [-28.0, 42.0, -1.0]],
                [1.25,       [-16.0, 29.0, -0.4]],
                [t_c1 + 0.1, [ -6.0, 18.0,  0.0]],
            ],
        },
        "cam_tele_fence": {
            "pos": [56.0, 18.0, 36.0],
            "lens": 150.0,
            "fstop": 4.5,
            "span": (t_c1, t_c2),
            "base_keys": [
                [t_c1 - 0.05, [0.4, round(trail_y + 0.6, 2), -0.8]],
                [t_fence + 0.65, [1.5, round(trail_y + 0.3, 2), -0.4]],
                [t_c2 + 0.05, [2.8, round(trail_y - 0.4, 2), 0.1]],
            ],
            "shakes": [(t_fence + 0.08, 0.16, 9.0, 6.2), (3.84, 0.22, 8.4, 5.8)],
            "focus_keys": [
                [t_c1 - 0.05, [0.8, round(trail_y, 2), -0.5]],
                [t_fence + 0.28, [3.6, round(trail_y, 2), 1.6]],
                [t_fence + 0.90, [1.8, round(trail_y, 2), -0.2]],
                [t_c2 + 0.05, [2.6, round(trail_y - 0.4, 2), 0.0]],
            ],
        },
        "cam_tele_chute": {
            "pos": [105.0, 17.5, 56.0],
            "lens": 160.0,
            "fstop": 5.6,
            "span": (t_c2, t_c3),
            "base_keys": [
                [t_c2 - 0.05, [6.0, 8.5, -0.5]],
                [0.5 * (t_c2 + t_c3), [11.5, 5.5, 0.2]],
                [t_c3 + 0.05, [16.5, 3.2, 0.8]],
            ],
            "shakes": [(4.32, 0.12, 8.2, 6.0), (4.88, 0.14, 8.6, 6.0)],
            "focus_keys": [
                [t_c2 - 0.05, [7.0, 7.5, -0.5]],
                [0.5 * (t_c2 + t_c3), [12.5, 4.8, 0.5]],
                [t_c3 + 0.05, [17.0, 2.8, 1.0]],
            ],
        },
        "cam_tele_road": {
            "pos": [20.25, 2.45, 36.5],
            "lens": 118.0,
            "fstop": 4.5,
            "span": (t_c3, t_c4),
            "base_keys": [
                [t_c3 - 0.05, [19.4, 2.45, -2.5]],
                [6.40,        [19.4, 2.15,  1.5]],
                [7.45,        [19.3, 1.90,  5.5]],
                [t_c4 + 0.05, [19.3, 1.85,  8.5]],
            ],
            "shakes": [
                (5.39, 0.24, 9.5, 5.8),
                (6.08, 0.20, 8.8, 5.5),
                (7.72, 0.20, 8.4, 5.8),
                (7.88, 0.16, 7.8, 6.2),
            ],
            "focus_keys": [
                [t_c3 - 0.05, [19.4, 1.8, -1.0]],
                [5.60,        [19.4, 1.6,  4.0]],
                [6.50,        [19.4, 1.5,  1.0]],
                [7.55,        [19.2, 1.3, 11.0]],
                [t_c4 + 0.05, [19.2, 1.2, 12.5]],
            ],
        },
        "cam_tele_wide_end": {
            "pos": [47.0, 22.0, 48.0],
            "lens": 100.0,
            "fstop": 5.6,
            "span": (t_c4, args.duration),
            "base_keys": [
                [t_c4 - 0.05,   [19.2, 1.5,  3.5]],
                [10.2,          [19.2, 1.4,  7.5]],
                [args.duration, [19.2, 1.3, 10.5]],
            ],
            "shakes": [],
            "focus_keys": [
                [t_c4 - 0.05,   [19.2, 1.4,  5.0]],
                [args.duration, [19.2, 1.3, 11.0]],
            ],
        },
    }

    tracks = [
        {
            "path": ["render", "camera"],
            "interpolation": "STEP",
            "keys": [
                [0.0, "cam_tele_wide"],
                [round(t_c1, 6), "cam_tele_fence"],
                [round(t_c2, 6), "cam_tele_chute"],
                [round(t_c3, 6), "cam_tele_road"],
                [round(t_c4, 6), "cam_tele_wide_end"],
            ],
        }
    ]

    verify_specs = {}
    for cname, sp in cams.items():
        fname = f"focus_{cname}"
        scene["nodes"].append({
            "type": "node", "name": fname,
            "translation": sp["focus_keys"][0][1],
        })
        scene["nodes"].append({
            "type": "camera", "name": cname,
            "translation": sp["pos"],
            "target": sp["base_keys"][0][1],
            "focus_object": fname,
            "material": {
                "program": "std/camera",
                "inputs": {
                    "lens": sp["lens"],
                    "use_dof": True,
                    "aperture_fstop": sp["fstop"],
                    "aperture_blades": 7,
                    "clip_start": 0.2,
                    "clip_end": 2000.0,
                },
            },
        })
        shaken_keys = make_shaken_target_keys(sp["span"][0], sp["span"][1], sp["base_keys"], sp["pos"], sp["shakes"])
        tracks.append({
            "path": ["nodes", cname, "target"],
            "interpolation": "CUBICSPLINE",
            "keys": shaken_keys,
        })
        tracks.append({
            "path": ["nodes", fname, "translation"],
            "interpolation": "CUBICSPLINE",
            "keys": sp["focus_keys"],
        })
        verify_specs[cname] = {"pos": sp["pos"], "span": sp["span"], "keys": shaken_keys, "lens": sp["lens"], "fstop": sp["fstop"]}

    scene["animation"] = [{"name": "long_lens_doc_coverage", "tracks": tracks}]

    # Verify camera human limits & save report
    cam_rep = verify_camera_limits(verify_specs)
    cam_rep["edit"] = {"f_cut1": f_cut1, "f_cut2": f_cut2, "f_cut3": f_cut3, "f_cut4": f_cut4,
                       "t_c1": round(t_c1, 4), "t_c2": round(t_c2, 4), "t_c3": round(t_c3, 4), "t_c4": round(t_c4, 4),
                       "duration_s": args.duration, "fps": 24}
    (GEN / "camera_report.json").write_text(json.dumps(cam_rep, indent=2) + "\n")
    print("Camera human-limits verification:")
    for k, v in cam_rep.items():
        if k == "edit":
            continue
        print(f"  {k:16s} ({v['lens_mm']:5.0f}mm f/{v['fstop']}): max_ang_vel={v['max_angular_vel_deg_s']:5.2f} deg/s, max_ang_acc={v['max_angular_acc_deg_s2']:5.2f} deg/s^2, trans={v['max_trans_vel_m_s']:.2f} m/s")

    play_p = GEN / "play.json"
    play_p.write_text(json.dumps(scene, separators=(",", ":")))
    chk = subprocess.run(["vork", "check", str(play_p), "--profile", "scene/profiles/motion.json"],
                         capture_output=True, text=True)
    print(f"vork check {play_p} rc={chk.returncode}: {chk.stdout.strip()}")
    if chk.returncode != 0:
        print("STDERR:", chk.stderr)
        sys.exit(chk.returncode)


if __name__ == "__main__":
    main()
