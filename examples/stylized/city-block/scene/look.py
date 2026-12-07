"""The look and the cameras, applied to the playback scene: final material colours and luminances, the
lights, the fog box, the skyline pushed back out of focus, the grade, three cameras cut on one clock, and
the three neon bounce lights keyed to go out when their signs break.

The neon cue times below (2.79 s, 5.54 s and 10.18 s) were read from the recorded take. With a take you
simulate yourself the signs break at other times; the shaders follow the bodies, these three lights don't.
"""
from block import FPS, PLAYBACK_SPEED, check_camera_limits, quat_from_lookat, smoothstep_pose

DURATION = 11.50  # 276 frames; plays the first 3.22 s of the 3.30 s take
CUTS = [0.0, 3.90, 7.60, DURATION]


def sample_move(t0, t1, p0, p1, g0, g1, n_steps=30):
    pos_keys, rot_keys = [], []
    ps, gs = [], []
    dt = (t1 - t0) / n_steps
    for i in range(n_steps + 1):
        t = t0 + i * dt
        p = smoothstep_pose(t, t0, t1, p0, p1)
        g = smoothstep_pose(t, t0, t1, g0, g1)
        q = quat_from_lookat(p, g)
        pos_keys.append([round(t, 4), [round(v, 5) for v in p]])
        rot_keys.append([round(t, 4), [round(v, 6) for v in q]])
        ps.append(p)
        gs.append(g)
    return pos_keys, rot_keys, ps, gs, dt


def apply(sc):
    """Change the playback scene in place; return the measured camera speeds."""
    sc["render"]["duration"] = DURATION
    sc["render"]["fps"] = FPS
    sc["render"]["resolution"] = [1920, 1080]
    sc["render"]["motion_blur"] = {"shutter": 0.5, "position": "center"}

    # Every pieces node plays the take at PLAYBACK_SPEED
    for n in sc["nodes"]:
        if n.get("name", "").startswith("cb_pieces_"):
            n["time"] = {"speed": PLAYBACK_SPEED}

    # Background skyline: soft horizontal bands of lit floors
    sc["programs"]["bg_skyline"] = {"file": "shaders/bg_skyline.slang"}
    sc["materials"]["mat_bg_building"] = {
        "program": "bg_skyline",
        "inputs": {
            "wall_color": [0.011, 0.017, 0.032],
            "floor_freq": 14.5,
            "bay_freq": 6.5,
            "lit_floor_prob": 0.40,
            "lum": 0.30,
        },
    }

    # Blue street haze in the closed fog box
    sc["materials"]["mat_fog_carrier"] = {
        "program": "std/height_fog",
        "inputs": {
            "density": 0.048,
            "falloff": 1.85,
            "base_height": 0.0,
            "color": [0.50, 0.72, 1.00],
            "absorption_color": [0.02, 0.02, 0.03],
            "anisotropy": 0.68,
        },
    }

    # AgX view
    sc["composition"]["view"]["inputs"] = {
        "exposure": 0.62,
        "look": "medium_high_contrast",
    }

    # Bloom around the neon, lamps and windows
    for step in sc["composition"]["compositor"]:
        if step.get("name") == "b0":
            step["material"]["inputs"]["threshold"] = 1.00
            step["material"]["inputs"]["smoothness"] = 0.30
        elif step.get("name") == "bloomed":
            step["material"]["inputs"]["strength"] = 0.28
            step["material"]["inputs"]["saturation"] = 1.14

    sc["materials"]["mat_film_finish"]["inputs"] = {
        "vignette_strength": 0.26,
        "grain_strength": 0.0055,
        "frame_seed": 0.0,
    }

    # Wet street and puddles
    sc["materials"]["mat_wet_street"]["inputs"]["tile_scale"] = 2.35
    sc["materials"]["mat_wet_street"]["inputs"]["puddle_level"] = 0.52

    # Building colours: red brick, grey concrete, cream stucco, slate blue
    sc["materials"]["mat_brick_red"]["inputs"]["base_tint"] = [0.56, 0.14, 0.10]
    sc["materials"]["mat_concrete_grey"]["inputs"]["base_tint"] = [0.46, 0.50, 0.57]
    sc["materials"]["mat_cream_stucco"]["inputs"]["base_tint"] = [0.76, 0.68, 0.54]
    sc["materials"]["mat_slate_blue"]["inputs"]["base_tint"] = [0.18, 0.24, 0.36]
    sc["materials"]["mat_crane_yellow"]["inputs"]["base_tint"] = [1.0, 0.74, 0.06]
    sc["materials"]["mat_crane_yellow"]["inputs"]["metalness"] = 0.12
    sc["materials"]["mat_crane_yellow"]["inputs"]["rough_scale"] = 0.36
    sc["materials"]["mat_crane_yellow"]["inputs"]["coat_weight"] = 0.64

    # Neon and window luminances
    for mname, lum in (
        ("mat_neon_magenta_b1", 32.0),
        ("mat_neon_cyan", 36.0),
        ("mat_neon_magenta_b3", 30.0),
        ("mat_neon_emerald", 32.0),
    ):
        if mname in sc["materials"]:
            sc["materials"][mname]["inputs"]["neon_luminance"] = lum

    for mname, lum in (
        ("mat_b1_win_g", 16.0), ("mat_b1_win_u", 13.5),
        ("mat_crane_cab", 15.0),
        ("mat_b2_win_g", 16.5), ("mat_b2_win_u", 14.0),
        ("mat_b3_win_g", 15.5), ("mat_b3_win_u", 13.5),
        ("mat_b4_win_g", 15.5), ("mat_b4_win_u", 13.5),
        ("mat_b4_lantern", 20.0),
    ):
        if mname in sc["materials"]:
            sc["materials"][mname]["inputs"]["win_luminance"] = lum

    # Drop nodes this function adds again below, so it can be applied twice
    drop_names = {
        "cam_setup", "cam_turn", "cam_payoff",
        "worklight_cool_l", "worklight_cool_r", "sky_blue_fill",
    }
    sc["nodes"] = [n for n in sc["nodes"] if n.get("name") not in drop_names]

    # Tune the lights and push the skyline back to Z = -3.1 .. -4.3 at 1.55x scale, far outside the depth of field
    for n in sc["nodes"]:
        name = n.get("name", "")
        if name.startswith("bg_bldg_") or name.startswith("bg_spire_"):
            # Only if not already moved
            if n["translation"][2] > -2.6:
                n["translation"][0] *= 1.55
                n["translation"][1] *= 1.50
                n["translation"][2] = n["translation"][2] * 1.65 - 0.15
                if "scale" not in n:
                    n["scale"] = [1.55, 1.50, 1.40]
        elif name == "fog_carrier":
            n["geometry"]["size"] = [8.5, 2.2, 6.2]
            n["translation"] = [0.0, 1.05, -1.20]
        elif name == "moon_rim":
            n["energy"] = 0.50
            n["color"] = [0.38, 0.62, 1.00]
        elif name == "sky_blue_fill":
            n["energy"] = 1.40
            n["color"] = [0.30, 0.56, 1.00]
        elif name == "night_env":
            n["color"] = [0.012, 0.024, 0.056]
            n["energy"] = 1.0
            n.pop("medium", None)
        elif name == "neon_cyan_fill":
            n["energy"] = 1.10
            n["color"] = [0.06, 0.90, 1.0]
        elif name == "neon_magenta_fill":
            n["energy"] = 0.85
            n["color"] = [1.0, 0.12, 0.56]
        elif name == "neon_emerald_fill":
            n["energy"] = 0.78
            n["color"] = [0.08, 1.0, 0.44]
        elif name.startswith("lamp_s") and name.endswith("_spot"):
            is_cool = name in ("lamp_s2_spot", "lamp_s4_spot")
            n["energy"] = 3.2 if is_cool else 2.6
            n["color"] = [0.64, 0.86, 1.0] if is_cool else [1.0, 0.68, 0.30]
            n["spot_size"] = 2.15
            n["spot_blend"] = 0.64
        elif name.startswith("lamp_n") and name.endswith("_spot"):
            is_cool = name in ("lamp_n1_spot",)
            n["energy"] = 2.6 if is_cool else 2.2
            n["color"] = [0.64, 0.86, 1.0] if is_cool else [1.0, 0.68, 0.30]

    # A blue sky fill from above the street and two small cool lights low on the street side
    sc["nodes"].extend([
        {
            "type": "light", "name": "sky_blue_fill",
            "shape": "rectangle",
            "translation": [-0.10, 1.05, 0.92],
            "target": [0.05, 0.16, -0.32],
            "energy": 1.35,
            "color": [0.30, 0.56, 1.00],
            "size": 1.8, "size_y": 0.6,
            "visible_camera": False, "visible_glossy": False,
        },
        {
            "type": "light", "name": "worklight_cool_l",
            "shape": "rectangle",
            "translation": [-0.88, 0.24, 0.52],
            "target": [-0.52, 0.20, -0.34],
            "energy": 1.25,
            "color": [0.74, 0.86, 1.00],
            "temperature": 5400,
            "size": 0.10, "size_y": 0.06, "spread": 1.75,
            "visible_camera": False,
        },
        {
            "type": "light", "name": "worklight_cool_r",
            "shape": "rectangle",
            "translation": [0.78, 0.24, 0.54],
            "target": [0.46, 0.18, -0.26],
            "energy": 1.20,
            "color": [0.74, 0.86, 1.00],
            "temperature": 5400,
            "size": 0.10, "size_y": 0.06, "spread": 1.75,
            "visible_camera": False,
        },
    ])

    # Three cameras at f/2.0 to f/2.2
    # Shot 1 (0.00 to 3.90 s): a low slider following the ball into building 1 and the crane
    s1_t0, s1_t1 = 0.0, 3.90
    s1_p0, s1_p1 = [-1.08, 0.128, 0.64], [-0.70, 0.125, 0.66]
    s1_g0, s1_g1 = [-0.74, 0.215, -0.35], [-0.36, 0.188, -0.34]

    # Shot 2 (3.90 to 7.60 s): locked off, low: the crane falls on building 2, which goes over into building 3
    s2_pos = [-0.02, 0.112, 0.80]
    s2_tgt = [0.16, 0.198, -0.32]

    # Shot 3 (7.60 to 11.50 s): a slow pull back down the street as building 4 hesitates and falls
    s3_t0, s3_t1 = 7.60, DURATION
    s3_p0, s3_p1 = [1.28, 0.142, 0.60], [1.44, 0.162, 0.70]
    s3_g0, s3_g1 = [0.42, 0.208, -0.22], [0.24, 0.140, -0.18]

    s1_pk, s1_rk, s1_ps, s1_gs, s1_dt = sample_move(s1_t0, s1_t1, s1_p0, s1_p1, s1_g0, s1_g1, 30)
    s3_pk, s3_rk, s3_ps, s3_gs, s3_dt = sample_move(s3_t0, s3_t1, s3_p0, s3_p1, s3_g0, s3_g1, 30)

    cam_metrics = {
        "cam_setup": check_camera_limits("cam_setup", s1_ps, s1_gs, s1_dt),
        "cam_turn": check_camera_limits("cam_turn", [s2_pos, s2_pos], [s2_tgt, s2_tgt], 1.0),
        "cam_payoff": check_camera_limits("cam_payoff", s3_ps, s3_gs, s3_dt),
    }

    def make_cam(name, pos, tgt, lens, fdist, fstop):
        return {
            "type": "camera", "name": name,
            "translation": pos,
            "rotation": quat_from_lookat(pos, tgt),
            "material": {
                "program": "std/camera",
                "inputs": {
                    "lens": lens, "sensor_width": 36.0, "clip_start": 0.02, "clip_end": 25.0,
                    "use_dof": True, "focus_distance": fdist, "aperture_fstop": fstop, "aperture_blades": 7,
                },
            },
        }

    sc["nodes"].extend([
        make_cam("cam_setup",  s1_p0, s1_g0, 28.0, 1.06, 2.0),
        make_cam("cam_turn",   s2_pos, s2_tgt, 31.0, 1.14, 2.2),
        make_cam("cam_payoff", s3_p0, s3_g0, 30.0, 1.18, 2.2),
    ])

    # Camera cuts and moves, the grain seed, and the three neon bounce lights, which flicker and go out
    # when their signs break in the recorded take (t_sim / 0.28):
    #   b1_neon (magenta): 0.78 / 0.28 = 2.79 s
    #   b2_neon (cyan):    1.55 / 0.28 = 5.54 s
    #   b4_neon (emerald): 2.85 / 0.28 = 10.18 s
    sc["animation"] = [
        {
            "name": "camera_and_neon_rig",
            "tracks": [
                {"path": ["render", "camera"], "interpolation": "STEP",
                 "keys": [[0.0, "cam_setup"], [3.90, "cam_turn"], [7.60, "cam_payoff"]]},
                {"path": ["nodes", "cam_setup", "translation"], "interpolation": "LINEAR", "keys": s1_pk},
                {"path": ["nodes", "cam_setup", "rotation"], "interpolation": "LINEAR", "keys": s1_rk},
                {"path": ["nodes", "cam_payoff", "translation"], "interpolation": "LINEAR", "keys": s3_pk},
                {"path": ["nodes", "cam_payoff", "rotation"], "interpolation": "LINEAR", "keys": s3_rk},
                {"path": ["materials", "mat_film_finish", "inputs", "frame_seed"], "interpolation": "LINEAR",
                 "keys": [[0.0, 0.0], [DURATION, DURATION * FPS]]},
                {"path": ["nodes", "neon_magenta_fill", "energy"], "interpolation": "LINEAR",
                 "keys": [[0.0, 0.85], [2.68, 0.85], [2.76, 0.20], [2.82, 0.90], [2.92, 0.0], [DURATION, 0.0]]},
                {"path": ["nodes", "neon_cyan_fill", "energy"], "interpolation": "LINEAR",
                 "keys": [[0.0, 1.10], [5.42, 1.10], [5.50, 0.25], [5.56, 1.05], [5.68, 0.0], [DURATION, 0.0]]},
                {"path": ["nodes", "neon_emerald_fill", "energy"], "interpolation": "LINEAR",
                 "keys": [[0.0, 0.78], [10.05, 0.78], [10.14, 0.22], [10.20, 0.80], [10.32, 0.0], [DURATION, 0.0]]},
            ],
        }
    ]

    return cam_metrics
