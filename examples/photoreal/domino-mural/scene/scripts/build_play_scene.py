"""Build production play.json referencing a published .vtake, with full hall, shaders, and 5 human-limited cameras."""
import json
import math
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_hall import build_hall_resources
from check_cameras import analyze_shot


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ]


def build_cameras_and_tracks(cuts_frames=(0, 72, 132, 204, 348), total_duration=21.0, fps=24):
    """
    Build 5 human-limited cinematic cameras and their animation tracks.
    cuts_frames: start frame index for [cam_spiral, cam_race, cam_wall, cam_gallery, cam_topdown].
    """
    f0, f1, f2, f3, f4 = cuts_frames
    t0 = f0 / float(fps)
    t1 = f1 / float(fps)
    t2 = f2 / float(fps)
    t3 = f3 / float(fps)
    t4 = f4 / float(fps)
    t_end = total_duration

    # Exact shutter-safe STEP cut times for center shutter (0.5 frames): (f - 0.5) / fps = (2f - 1) / (2*fps)
    cut_times = [
        [0, "cam_spiral"],
        [f"{2*f1 - 1}/{2*fps}", "cam_race"],
        [f"{2*f2 - 1}/{2*fps}", "cam_wall"],
        [f"{2*f3 - 1}/{2*fps}", "cam_gallery"],
        [f"{2*f4 - 1}/{2*fps}", "cam_topdown"],
    ]

    # Top-down quaternion: look straight down (-Y) with camera +Y (frame top) = -Z and camera +X (frame right) = +X!
    # Matches cam_gallery (which sits on +Z looking toward -Z) with ZERO 180-deg axis flip on the cut!
    # Verify rx(-pi/2) = [-s2, 0, 0, s2]:
    #   Col 0 (+X) = (+1, 0, 0), Col 1 (+Y) = (0, 0, -1) [-Z up!], Col 2 (+Z) = (0, +1, 0) [-Z look = (0, -1, 0) down!]
    s2 = math.sqrt(0.5)
    q_topdown = [round(-s2, 6), 0.0, 0.0, round(s2, 6)]

    # Shot 1: Low floor slider on opening spiral (42mm prime, f/3.5, calm 0.23 m/s glide)
    s1_pos = [
        [round(t0, 4), [-1.42, 0.35, -2.92]],
        [round(t1, 4), [-1.18, 0.39, -2.54]],
    ]
    s1_tgt = [
        [round(t0, 4), [-0.72, 0.03, -2.18]],
        [round(t1, 4), [-0.46, 0.03, -1.96]],
    ]

    # Shot 2: Calm slow slider tracking 4 parallel racing lanes & 15-step staircase climb (35mm, f/5.0)
    s2_pos = [
        [round(t1, 4), [0.58, 0.34, -1.62]],
        [round(t2, 4), [0.50, 0.42, -1.26]],
    ]
    s2_tgt = [
        [round(t1, 4), [-0.40, 0.05, -1.42]],
        [round(t2, 4), [-0.34, 0.13, -0.96]],
    ]

    # Shot 3: Calm tripod / micro-slider framing 5-story domino wall collapse from +Z side (zero mural spoiler!)
    s3_pos = [
        [round(t2, 4), [0.84, 0.42, -0.24]],
        [round(t3, 4), [0.74, 0.46, -0.36]],
    ]
    s3_tgt = [
        [round(t2, 4), [-0.06, 0.14, -0.66]],
        [round(t3, 4), [-0.12, 0.10, -0.64]],
    ]

    # Shot 4: High close gallery crane on +Z side looking south (-Z) so standing tiles show ONLY plain neutral +Z fronts!
    # 35mm lens fills ~74% of the 16:9 frame while keeping all 4 mural corners cleanly framed!
    s4_pos = [
        [round(t3, 4), [-0.72, 4.42, 4.02]],
        [round(t4, 4), [-0.24, 4.66, 3.82]],
    ]
    s4_tgt = [
        [round(t3, 4), [0.00, 0.04, 1.44]],
        [round(t4, 4), [0.00, 0.04, 1.50]],
    ]

    # Shot 5: Tight overhead top-down reveal & crisp ~2.1s final hold after last tile lands at 16.35s (30mm, f/8.0)
    # Slow gentle pull-out during final corner wave (14.5 -> 16.4s), then DEAD-STILL hold (16.4 -> 18.5s)!
    t_hold = min(t_end - 0.5, 16.40)
    s5_pos = [
        [round(t4, 4),     [0.0, 4.52, 1.48]],
        [round(t_hold, 4), [0.0, 4.72, 1.48]],
        [round(t_end, 4),  [0.0, 4.72, 1.48]],
    ]

    cam_nodes = [
        # Focus target nodes (animated along with targets so cinema DOF tracks smoothly!)
        {"type": "node", "name": "focus_spiral", "translation": s1_tgt[0][1]},
        {"type": "node", "name": "focus_race",   "translation": s2_tgt[0][1]},
        {"type": "node", "name": "focus_wall",   "translation": s3_tgt[0][1]},
        {"type": "node", "name": "focus_gallery","translation": s4_tgt[0][1]},

        {
            "type": "camera", "name": "cam_spiral",
            "translation": s1_pos[0][1], "target": s1_tgt[0][1],
            "focus_object": "focus_spiral",
            "material": {"program": "std/camera", "inputs": {
                "lens": 42.0, "use_dof": True, "aperture_fstop": 3.5, "aperture_blades": 7, "clip_start": 0.05
            }}
        },
        {
            "type": "camera", "name": "cam_race",
            "translation": s2_pos[0][1], "target": s2_tgt[0][1],
            "focus_object": "focus_race",
            "material": {"program": "std/camera", "inputs": {
                "lens": 35.0, "use_dof": True, "aperture_fstop": 5.0, "aperture_blades": 7, "clip_start": 0.05
            }}
        },
        {
            "type": "camera", "name": "cam_wall",
            "translation": s3_pos[0][1], "target": s3_tgt[0][1],
            "focus_object": "focus_wall",
            "material": {"program": "std/camera", "inputs": {
                "lens": 35.0, "use_dof": True, "aperture_fstop": 4.0, "aperture_blades": 7, "clip_start": 0.05
            }}
        },
        {
            "type": "camera", "name": "cam_gallery",
            "translation": s4_pos[0][1], "target": s4_tgt[0][1],
            "focus_object": "focus_gallery",
            "material": {"program": "std/camera", "inputs": {
                "lens": 35.0, "use_dof": True, "aperture_fstop": 5.6, "aperture_blades": 7, "clip_start": 0.1
            }}
        },
        {
            "type": "camera", "name": "cam_topdown",
            "translation": s5_pos[0][1], "rotation": q_topdown,
            "material": {"program": "std/camera", "inputs": {
                "lens": 30.0, "use_dof": True, "focus_distance": 4.65, "aperture_fstop": 8.0, "clip_start": 0.1
            }}
        },
    ]

    tracks = [
        {"path": ["render", "camera"], "interpolation": "STEP", "keys": cut_times},
        {"path": ["nodes", "cam_spiral", "translation"],   "interpolation": "CUBICSPLINE", "keys": s1_pos},
        {"path": ["nodes", "cam_spiral", "target"],        "interpolation": "CUBICSPLINE", "keys": s1_tgt},
        {"path": ["nodes", "focus_spiral", "translation"], "interpolation": "CUBICSPLINE", "keys": s1_tgt},

        {"path": ["nodes", "cam_race", "translation"],     "interpolation": "CUBICSPLINE", "keys": s2_pos},
        {"path": ["nodes", "cam_race", "target"],          "interpolation": "CUBICSPLINE", "keys": s2_tgt},
        {"path": ["nodes", "focus_race", "translation"],   "interpolation": "CUBICSPLINE", "keys": s2_tgt},

        {"path": ["nodes", "cam_wall", "translation"],     "interpolation": "CUBICSPLINE", "keys": s3_pos},
        {"path": ["nodes", "cam_wall", "target"],          "interpolation": "CUBICSPLINE", "keys": s3_tgt},
        {"path": ["nodes", "focus_wall", "translation"],   "interpolation": "CUBICSPLINE", "keys": s3_tgt},

        {"path": ["nodes", "cam_gallery", "translation"],  "interpolation": "CUBICSPLINE", "keys": s4_pos},
        {"path": ["nodes", "cam_gallery", "target"],       "interpolation": "CUBICSPLINE", "keys": s4_tgt},
        {"path": ["nodes", "focus_gallery", "translation"],"interpolation": "CUBICSPLINE", "keys": s4_tgt},

        {"path": ["nodes", "cam_topdown", "translation"],  "interpolation": "CUBICSPLINE", "keys": s5_pos},
    ]

    # Check human camera limits in code!
    stats = [
        analyze_shot("cam_spiral",  t0, t1, s1_pos, s1_tgt),
        analyze_shot("cam_race",    t1, t2, s2_pos, s2_tgt),
        analyze_shot("cam_wall",    t2, t3, s3_pos, s3_tgt),
        analyze_shot("cam_gallery", t3, t4, s4_pos, s4_tgt),
        analyze_shot("cam_topdown", t4, t_end, s5_pos, fixed_q=q_topdown),
    ]
    return cam_nodes, tracks, stats


def assemble_play_scene(
    sim_live_path,
    take_rel_path,
    generation,
    tile_colors_rel_path,
    tile_count,
    out_path,
    asset_prefix="scene_assets",
    resolution=(1920, 1080),
    duration=21.0,
    cuts_frames=(0, 72, 132, 204, 348),
    exposure=-0.45,
    agx_look="medium_high_contrast",
):
    live = json.loads(pathlib.Path(sim_live_path).read_text())

    # Strip simulation block, simulation programs & their materials, and unused solver buffers
    live.pop("simulation", None)
    sim_progs = {k for k, v in live.get("programs", {}).items() if v.get("schedule") == "simulation"}
    for k in list(live.get("programs", {}).keys()):
        if k in sim_progs:
            del live["programs"][k]
    for k in list(live.get("materials", {}).keys()):
        if live["materials"][k].get("program") in sim_progs:
            del live["materials"][k]

    # Keep ONLY buffers referenced by dom geometry or doms_pieces_0 instances!
    pieces_node = None
    stair_nodes = []
    for n in live["nodes"]:
        if n.get("name") == "doms_pieces_0":
            pieces_node = n
        elif n.get("name", "").startswith("stair_"):
            stair_nodes.append(n)
    assert pieces_node is not None, "doms_pieces_0 not found in sim_live.json"

    keep_bufs = set()
    dom_geo = live["geometry"]["dom"]
    for bname in dom_geo.get("attributes", {}).values():
        keep_bufs.add(bname)
    if "indices" in dom_geo:
        keep_bufs.add(dom_geo["indices"])
    keep_bufs.add(pieces_node["instances"]["ids"])
    for bname in pieces_node["instances"]["attributes"].values():
        keep_bufs.add(bname)

    # Keep a tiny unit-quaternion binary for ROTATION (install validates unit quaternions even with take!)
    unit_rot_path = pathlib.Path(out_path).with_name("init_unit_rot.bin")
    rot_arr = np.zeros((tile_count, 4), dtype=np.float32)
    rot_arr[:, 3] = 1.0
    rot_arr.tofile(unit_rot_path)

    kept_buffers = {}
    for k in keep_bufs:
        if k in live["buffers"]:
            b = dict(live["buffers"][k])
            if k.startswith("doms_"):
                cnt = b.get("count") or (b["dims"][0] if "dims" in b else tile_count)
                if k == pieces_node["instances"]["attributes"].get("ROTATION"):
                    kept_buffers[k] = {"type": "vec4", "file": unit_rot_path.name, "count": cnt}
                else:
                    kept_buffers[k] = {"type": b["type"], "dims": [cnt, 1, 1]}
            else:
                kept_buffers[k] = b

    # Add per-tile linear color buffer (vec4: r, g, b, mode)
    kept_buffers["tile_colors"] = {
        "type": "vec4",
        "file": tile_colors_rel_path,
        "count": tile_count
    }

    # Bind take on doms_pieces_0
    pieces_node["instances"]["take"] = take_rel_path
    pieces_node["instances"]["generation"] = generation
    pieces_node["instances"]["output"] = "doms_pieces_0"

    # Build hall environment
    images, programs, materials, hall_nodes = build_hall_resources(asset_prefix=asset_prefix)
    materials["dom_mat"] = {
        "program": "domino_surf",
        "inputs": {
            "tile_colors": {"buffer": "tile_colors"},
            "rough_base": 0.34,
            "coat_w": 0.16,
            "coat_r": 0.28
        }
    }

    cam_nodes, tracks, cam_stats = build_cameras_and_tracks(
        cuts_frames=cuts_frames, total_duration=duration, fps=24
    )

    floor_node = {
        "type": "mesh", "name": "floor",
        "geometry": {"std": "box", "size": [16.0, 0.2, 16.0]},
        "materials": ["floor_mat"],
        "translation": [0.0, -0.1, 0.5]
    }

    play = {
        "version": 2,
        "render": {
            "resolution": list(resolution),
            "fps": 24,
            "duration": duration,
            "camera": "cam_spiral",
            "motion_blur": {"shutter": 0.5, "position": "center"}
        },
        "composition": {
            "space": "3d",
            "view": {
                "program": "std/agx",
                "inputs": {
                    "exposure": exposure,
                    "gamma": 1.0,
                    "look": agx_look
                }
            },
            "compositor": [
                {
                    "name": "film_finish",
                    "material": {
                        "program": "film_finish",
                        "inputs": {"vignette": 0.18, "grain": 0.006}
                    }
                }
            ]
        },
        "images": images,
        "programs": programs,
        "buffers": kept_buffers,
        "geometry": {"dom": dom_geo},
        "materials": materials,
        "nodes": [
            floor_node,
            *stair_nodes,
            pieces_node,
            *hall_nodes,
            *cam_nodes
        ],
        "animation": [
            {"name": "cameras", "tracks": tracks}
        ]
    }

    pathlib.Path(out_path).write_text(json.dumps(play, indent=1))
    return cam_stats


if __name__ == "__main__":
    # Quick dry-run build against dummy take path to verify vork check and camera limits!
    stats = assemble_play_scene(
        sim_live_path="work/sim_full/sim_live.json",
        take_rel_path="../cache/big-domino/big_domino.vtake",
        generation="00000000000000000000000000000000",
        tile_colors_rel_path="work/sim_full/tile_colors.bin",
        tile_count=12847,
        out_path="work/play_dryrun.json",
        asset_prefix="scene_assets",
    )
    print("=== CAMERA HUMAN LIMITS CHECK ===")
    for s in stats:
        print(f"  {s['shot']:12s} {s['span_s']} | lin={s['max_linear_m_s']:.3f} m/s | ang_vel={s['max_ang_vel_deg_s']:.2f} deg/s | ang_acc={s['max_ang_acc_deg_s2']:.2f} deg/s^2 | roll={s['max_roll_deg']:.3f} deg")
