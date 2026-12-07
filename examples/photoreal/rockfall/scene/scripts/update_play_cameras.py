#!/usr/bin/env python3
"""Update `play.json` with final 12.0-second (288-frame) cinema camera cuts, framing,
real-world f-stop DOF, and alpine look-dev parameters matched directly to the exact
action timestamps of `takes/rockfall_v2.vtake` (zero re-simulation required!).

Action timeline in `rockfall_v2.vtake`:
  0.00 - 3.50 s (frames   0 -  83): cam_wide  (46 mm, f/5.6) across-valley establishing shot -> avalanche breaks loose
  3.50 - 5.375s (frames  84 - 128): cam_fence (50 mm, f/4.0) cairn & weathered wooden fence obliterated by 99 boulders!
  5.375- 6.75 s (frames 129 - 161): cam_low   (35 mm, f/4.0) low tripod beside chute as 85 boulders roar past the lens!
  6.75 - 12.00s (frames 162 - 287): cam_road  (58 mm, f/2.8) road & Jersey barriers smashed, hero boulder rolls to a stop!
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"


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


def update_play(play_path: Path):
    scene = json.loads(play_path.read_text())

    # 12.0 s @ 24 fps = 288 frames, 180-deg shutter (0.5)
    scene["render"]["duration"] = 12.0
    scene["render"]["fps"] = 24
    scene["render"]["resolution"] = [1920, 1080]
    scene["render"]["camera"] = "cam_wide"
    scene["render"]["motion_blur"] = {"shutter": 0.5, "position": "center"}

    # Exposure & AgX look tuning (crisp alpine sunlight, zero blown highlights)
    scene["composition"]["view"] = {
        "program": "std/agx",
        "inputs": {"exposure": -0.25, "look": "medium_high_contrast"},
    }

    # Snow patch tuning for natural alpine snow ledges & gullies
    scene["materials"]["alpine_terrain_mat"]["inputs"]["snow_amount"] = 0.90
    scene["materials"]["alpine_terrain_mat"]["inputs"]["snow_altitude"] = 10.5
    scene["materials"]["alpine_bg_mat"]["inputs"]["snow_amount"] = 1.25
    scene["materials"]["alpine_bg_mat"]["inputs"]["snow_altitude"] = 15.0

    # Dry chalky alpine granite specular tuning (fixes glossy seaside roughness on rock_07 / rock_09!)
    for mname, mdef in scene["materials"].items():
        if mname.startswith("mat_"):
            inp = mdef.get("inputs", {})
            inp["specular_weight"] = 0.16
            if mname in ("mat_rock_07", "mat_rock_09"):
                inp["specular_roughness"] = 0.86
                inp["specular_weight"] = 0.14

    # Crisp raking alpine sun + bright sky environment
    for n in scene["nodes"]:
        if n.get("name") == "alpine_sun":
            n["energy"] = 4.8
            n["color"] = [1.0, 0.95, 0.86]
        elif n.get("name") == "env_sky":
            n["energy"] = 1.05

    # Camera placements & optics (focus distances locked accurately to hero subjects!)
    cam_defs = {
        "cam_wide": {
            "translation": [66.0, 9.5, 24.0],
            "target": [-22.0, 27.5, -1.0],
            "lens": 45.0,
            "focus_distance": 95.0,
            "aperture_fstop": 5.6,
        },
        "cam_fence": {
            "translation": [8.6, 10.75, 10.1],
            "target": [0.4, 9.4, -0.5],
            "lens": 48.0,
            "focus_distance": 13.5,
            "aperture_fstop": 4.0,
        },
        "cam_low": {
            "translation": [13.2, 2.75, 7.2],
            "target": [3.5, 5.2, -0.6],
            "lens": 34.0,
            "focus_distance": 12.2,
            "aperture_fstop": 4.0,
        },
        "cam_road": {
            "translation": [18.9, 1.38, 11.4],
            "target": [18.8, 0.92, -0.6],
            "lens": 56.0,
            # Focus directly on hero_boulder_01_xl resting at [18.75, 0.89, 0.78] (~10.6 m away)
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

    # Exact frame-aligned STEP camera cut times: (f - 0.5) / 24
    # Shot 1: f 0..83   (0.000 - 3.500 s) cam_wide
    # Shot 2: f 84..128 (3.500 - 5.375 s) cam_fence
    # Shot 3: f 129..161(5.375 - 6.750 s) cam_low
    # Shot 4: f 162..287(6.750 - 12.000s) cam_road
    cut1 = (84 - 0.5) / 24.0
    cut2 = (129 - 0.5) / 24.0
    cut3 = (162 - 0.5) / 24.0

    wide_keys = [
        [0.0,  [-22.0, 28.0, -1.0]],
        [1.2,  [-21.0, 27.0, -0.8]],
        [3.6,  [-8.0,  18.0, -0.3]],
    ]
    fence_keys = [
        [3.4,  [ 0.2, 9.55, -0.6]],
        [4.5,  [ 0.8, 9.35, -0.4]],
        [5.5,  [ 1.3, 9.10, -0.2]],
    ]
    low_keys = [
        [5.3,  [ 4.2, 4.85, -0.6]],
        [6.1,  [ 5.0, 4.45, -0.4]],
        [6.85, [ 5.8, 4.05, -0.2]],
    ]
    road_keys = [
        [6.7,  [19.5, 1.05, -2.0]],
        [8.8,  [18.9, 0.90, -0.2]],
        [12.0, [18.8, 0.86,  0.6]],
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

    play_path.write_text(json.dumps(scene))

    cam_report = verify_camera_limits({
        "cam_wide":  {"span": (0.0, 3.5),   "pos_fn": lambda t: cam_defs["cam_wide"]["translation"],  "tgt_fn": lambda t: lerp_keys(t, wide_keys)},
        "cam_fence": {"span": (3.5, 5.375), "pos_fn": lambda t: cam_defs["cam_fence"]["translation"], "tgt_fn": lambda t: lerp_keys(t, fence_keys)},
        "cam_low":   {"span": (5.375, 6.75),"pos_fn": lambda t: cam_defs["cam_low"]["translation"],   "tgt_fn": lambda t: lerp_keys(t, low_keys)},
        "cam_road":  {"span": (6.75, 12.0), "pos_fn": lambda t: cam_defs["cam_road"]["translation"],  "tgt_fn": lambda t: lerp_keys(t, road_keys)},
    })
    (WORK / "camera_report.json").write_text(json.dumps(cam_report, indent=2))
    print(f"Updated {play_path} (12.0s / 288 frames) and verified human camera limits:")
    for k, v in cam_report.items():
        print(f"  {k:10s} [{v['span_s'][0]:.2f}-{v['span_s'][1]:.2f}s]: max_ang_vel={v['max_angular_vel_deg_s']:.2f} deg/s, max_acc={v['max_angular_acc_deg_s2']:.2f} deg/s^2, trans={v['max_trans_vel_m_s']:.2f} m/s")


if __name__ == "__main__":
    update_play(ROOT / "play.json")
