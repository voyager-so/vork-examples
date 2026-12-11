"""Step 4: assemble the vork scene from the generated parts.

Reads generated/terrain.json, generated/flora.json and generated/scatter.json (when
present), copies shaders and the textures the materials use into generated/film/, bakes
the camera take into key buffers and writes generated/film/film.json plus the render
profiles.
  python scene/04_scene.py [--name film] [--no-flora] [--no-fog]
"""
import json
import shutil
import sys

import numpy as np
from PIL import Image

from common import ASSETS, FILM, GEN, Pack, dir_from_az_el, look_quaternion, write_json
import camera as C
import layout as L
import terrain as T
import world as W

Image.MAX_IMAGE_PIXELS = None

# material input name -> (asset file, colour space)
TEXTURES = {
    "lava_c": ("dark_rock/dark_rock_diff_2k.jpg", "sRGB"),
    "lava_n": ("dark_rock/dark_rock_nor_gl_2k.png", "Non-Color"),
    "pit_c": ("seaside_rock/seaside_rock_diff_2k.jpg", "sRGB"),
    "pit_n": ("seaside_rock/seaside_rock_nor_gl_2k.png", "Non-Color"),
    "gravel_c": ("gravel_stones/gravel_stones_diff_2k.jpg", "sRGB"),
    "gravel_n": ("gravel_stones/gravel_stones_nor_gl_2k.png", "Non-Color"),
    "moss_c": ("Moss003/Moss003_2K-PNG_Color.png", "sRGB"),
    "moss_n": ("Moss003/Moss003_2K-PNG_NormalGL.png", "Non-Color"),
    "mossfine_c": ("Moss001/Moss001_2K-PNG_Color.png", "sRGB"),
    "mossfine_n": ("Moss001/Moss001_2K-PNG_NormalGL.png", "Non-Color"),
    "sinter_c": ("coral_mud_01/coral_mud_01_diff_2k.jpg", "sRGB"),
    "sinter_n": ("coral_mud_01/coral_mud_01_nor_gl_2k.png", "Non-Color"),
    "smooth_c": ("marble_rock_02/marble_rock_02_diff_2k.jpg", "sRGB"),
    "crust_c": ("dry_ground_01/dry_ground_01_diff_2k.jpg", "sRGB"),
    "crust_n": ("dry_ground_01/dry_ground_01_nor_gl_2k.png", "Non-Color"),
    "litter_c": ("bark_willow/bark_willow_diff_2k.jpg", "sRGB"),
    "litter_n": ("bark_willow/bark_willow_nor_gl_2k.png", "Non-Color"),
}


def copy_textures():
    """Colour maps are copied as they are; normal maps are rewritten as 8-bit RGB PNG
    (the 16-bit RGBA originals would load as half-float and cost four times the memory)."""
    out = {}
    (FILM / "tex").mkdir(parents=True, exist_ok=True)
    for key, (rel, space) in TEXTURES.items():
        src = ASSETS / "textures" / rel
        if space == "Non-Color":
            dst = FILM / "tex" / (src.stem + ".png")
            if not dst.exists():
                im = Image.open(src)
                a = np.asarray(im)
                if a.dtype == np.uint16:
                    a = (a.astype(np.float32) / 257.0 + 0.5).astype(np.uint8)
                Image.fromarray(a[..., :3]).save(dst)
        else:
            dst = FILM / "tex" / src.name
            if not dst.exists():
                shutil.copy(src, dst)
        out[key] = {"file": f"tex/{dst.name}", "color_space": space}
    return out


def f3(v):
    return [float(x) for x in v]


def steam_maps():
    """Ground height and hot-water maps for the steam pass, one texel per metre."""
    rect = (-250.0, -360.0, 470.0, 420.0)
    xs = rect[0] + np.arange(int(rect[2])) + 0.5
    zs = rect[1] + np.arange(int(rect[3])) + 0.5
    X, Z = np.meshgrid(xs, zs)
    e = T.evaluate(X, Z, 1.0)
    hmin, hrange = -5.0, 60.0
    h = np.where(np.isnan(e["water"]), e["h"], np.maximum(e["h"], e["water"]))
    g16 = (np.clip((h - hmin) / hrange, 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(g16).save(FILM / "tex" / "steam_ground.png")
    from common import fbm2, smoothstep
    wet = ~np.isnan(e["water"])
    spots = smoothstep(-0.25, 0.35, fbm2(X / 38.0, Z / 38.0, 3, seed=401))
    heat = np.where(e["trav"] > 0.5, e["active"] * (0.25 + 0.75 * spots) * (0.5 + 0.5 * wet), 0.0)
    heat = np.maximum(heat, np.where(wet & (e["trav"] < 0.5) & (e["thermal"] > 0.5), 1.0, 0.0))
    heat = np.maximum(heat, 0.6 * e["chan_water"])
    # soften: steam does not know where a pool's edge is
    k = np.array([1, 4, 6, 4, 1], float); k /= k.sum()
    for axis in (0, 1):
        heat = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), axis, heat)
    Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8)).save(FILM / "tex" / "steam_heat.png")
    return "tex/steam_ground.png", "tex/steam_heat.png", rect, hmin, hrange


def build(name="film", flora=True, fog=1, exposure=-0.55, look="medium_high_contrast", steam=True, fps=None):
    FILM.mkdir(parents=True, exist_ok=True)
    shutil.copytree(GEN.parent / "scene" / "shaders", FILM / "shaders", dirs_exist_ok=True)
    terrain = json.load(open(GEN / "terrain.json"))
    images = copy_textures()
    take = C.Take()

    ground_inputs = {"m0": {"attribute": "_M0"}, "m1": {"attribute": "_M1"}, "m2": {"attribute": "_M2"}}
    ground_inputs.update({k: {"image": k} for k in TEXTURES})
    materials = {
        "sky": {"program": "sky", "inputs": dict(W.sky_inputs(), sky_gain=1.0)},
        "view": {"program": "std/agx", "inputs": {"exposure": exposure, "look": look}},
        "ground": {"program": "ground", "inputs": dict(ground_inputs, detail=1.0)},
        "ground_far": {"program": "ground", "inputs": dict(ground_inputs, detail=0.0)},
        "water": {"program": "water", "inputs": {"wd": {"attribute": "_WD"}}},
        "lens": {"program": "std/camera", "inputs": {"lens": C.LENS, "sensor_width": 36.0, "clip_start": 0.03, "clip_end": 16000.0,
                                                     "use_dof": True, "focus_distance": 1.0, "aperture_fstop": 2.8, "aperture_blades": 9}},
        # The air: a deep thin haze over everything, and the ground mist that pools on the
        # forest floor (the lowest ground) and thins out within a few metres of height.
        "haze": {"program": "std/height_fog", "inputs": {
            "density": 0.00042, "falloff": 0.0016, "base_height": 0.0, "color": [1.0, 1.0, 1.0],
            "density2": 0.019, "falloff2": 0.15, "base_height2": 0.6, "color2": [1.0, 1.0, 1.0],
            "anisotropy": 0.68}},
    }
    programs = {
        "sky": {"file": "shaders/sky.slang"},
        "ground": {"file": "shaders/ground.slang"},
        "water": {"file": "shaders/water.slang"},
    }
    geometry = {}
    nodes = []

    # ---- ground and water
    for tile, g in terrain["tiles"].items():
        geometry[f"terrain_{tile}"] = g
        nodes.append({"type": "mesh", "name": f"terrain_{tile}", "geometry": f"terrain_{tile}",
                      "materials": ["ground" if tile in ("corridor", "head", "bench", "front", "fan") else "ground_far"]})
    for wname, g in terrain["water"].items():
        geometry[f"water_{wname}"] = g
        nodes.append({"type": "mesh", "name": f"water_{wname}", "geometry": f"water_{wname}", "materials": ["water"]})

    # ---- flora and scatter (written by 02_flora.py and 03_scatter.py)
    for part in ("flora", "scatter"):
        p = GEN / f"{part}.json"
        if flora and p.exists():
            d = json.load(open(p))
            geometry.update(d.get("geometry", {}))
            materials.update(d.get("materials", {}))
            programs.update(d.get("programs", {}))
            images.update(d.get("images", {}))
            nodes.extend(d.get("nodes", []))

    # ---- air: mist in the forest, steam over hot water
    def carrier(name, lo, hi, program, majorant, **inputs):
        lo = np.array(lo, float); hi = np.array(hi, float)
        if program == "steam":
            majorant = inputs["density"] * 1.65          # layer plus column terms of steam.slang
        materials[name] = {"program": program, "inputs": inputs, "extinction_majorant": majorant}
        nodes.append({"type": "mesh", "name": name, "geometry": {"std": "box", "size": [2, 2, 2]},
                      "translation": f3((lo + hi) / 2), "scale": f3((hi - lo) / 2), "materials": [name]})
    # (finite carriers are optional for comparison: adding one anywhere in this scene
    # makes every frame several times slower, so the film's air is the world height fog)
    if fog >= 2:
        programs["mist"] = {"file": "shaders/mist.slang"}
        programs["steam"] = {"file": "shaders/steam.slang"}
        mlo, mhi = [-140.0, -4.0, -36.0], [140.0, 52.0, 135.0]
        carrier("forest_mist", mlo, mhi, "mist", 0.085, box_min=mlo, box_max=mhi)
    if fog >= 3:
        for pi, (px, pz, pr, pd) in enumerate(L.POOLS):
            lvl = T._pool_level(px, pz, pr)
            carrier(f"pool_steam{pi}", [px - pr * 2.4, lvl - 0.2, pz - pr * 2.4], [px + pr * 2.4 + 2.0, lvl + 9.0, pz + pr * 2.4], "steam", 0.5,
                    density=0.5, floor_y=lvl, layer=0.45, rise=7.5, scale=0.8, centre=[px, lvl, pz], radius=pr * 1.35, seed=float(pi))

    # ---- light
    sky = {"type": "light", "shape": "environment", "name": "sky", "energy": 1.0, "material": "sky"}
    if fog:
        sky["medium"] = "haze"
    nodes.append(sky)
    nodes.append({"type": "light", "shape": "sun", "name": "sun", "energy": W.SUN_ENERGY, "color": list(W.SUN_COLOR),
                  "angle": W.SUN_ANGLE, "rotation": f3(look_quaternion(-W.SUN_DIR))})

    # ---- the take
    sub = 4                                               # keys per frame, for clean motion blur
    n = int(W.DURATION * W.FPS * sub) + 1
    t = np.arange(n) / (W.FPS * sub)
    pos, quat = take.pose(t)
    # keep neighbouring quaternions in the same hemisphere
    for i in range(1, n):
        if np.dot(quat[i], quat[i - 1]) < 0:
            quat[i] = -quat[i]
    pack = Pack(FILM / "anim.bin", rel="anim.bin")
    times = pack.add("f32", t)
    tracks = [
        {"path": ["nodes", "cam", "translation"], "keys": {"times": times, "values": pack.add("vec3", pos)}},
        {"path": ["nodes", "cam", "rotation"], "keys": {"times": times, "values": pack.add("vec4", quat)}},
    ]
    tk = np.arange(0, W.DURATION + 0.01, 0.25)
    tracks.append({"path": ["materials", "lens", "inputs", "focus_distance"], "keys": [[float(a), float(b)] for a, b in zip(tk, take.focus(tk))]})
    tracks.append({"path": ["materials", "lens", "inputs", "aperture_fstop"], "keys": [[float(a), float(b)] for a, b in zip(tk, take.fstop(tk))]})
    # the operator's exposure: open in the forest, closing down as the take walks out under the sky
    tracks.append({"path": ["materials", "view", "inputs", "exposure"],
                   "keys": [[float(a), float(exposure + b)] for a, b in zip(tk, take.exposure(tk))]})
    # ---- steam and the camera's own marks, in the world's compositor (see steam_comp.slang)
    compositor = None
    if steam:
        from common import quat_rotate
        ground_img, heat_img, rect, hmin, hrange = steam_maps()
        images["steam_ground"] = {"file": ground_img, "color_space": "Non-Color"}
        images["steam_heat"] = {"file": heat_img, "color_space": "Non-Color"}
        programs["steam_comp"] = {"file": "shaders/steam_comp.slang"}
        programs["finish"] = {"file": "shaders/finish.slang"}
        tf = np.arange(int(W.DURATION * W.FPS) + 1) / W.FPS
        pf, qf = take.pose(tf)
        tbuf = pack.add("f32", tf)
        basis = {"cam_pos": pf, "cam_fwd": quat_rotate(qf, np.array([0.0, 0.0, -1.0])),
                 "cam_right": quat_rotate(qf, np.array([1.0, 0.0, 0.0])), "cam_up": quat_rotate(qf, np.array([0.0, 1.0, 0.0]))}
        for key, val in basis.items():
            tracks.append({"path": ["materials", "steam_comp", "inputs", key], "interpolation": "LINEAR",
                           "keys": {"times": tbuf, "values": pack.add("vec3", val)}})
        haze_t = float(np.exp(-0.25 / max(W.SUN_DIR[1], 0.1)))
        materials["steam_comp"] = {"program": "steam_comp", "inputs": {
            "depth": {"channel": "depth"},
            "ground": {"image": "steam_ground"}, "heat": {"image": "steam_heat"},
            "cam_pos": f3(pf[0]), "cam_fwd": f3(basis["cam_fwd"][0]), "cam_right": f3(basis["cam_right"][0]), "cam_up": f3(basis["cam_up"][0]),
            "tan_half": 18.0 / C.LENS, "map_rect": [float(v) for v in rect], "height_min": hmin, "height_range": hrange,
            "sun_dir": f3(W.SUN_DIR), "sun_radiance": [W.SUN_ENERGY * c * haze_t for c in W.SUN_COLOR],
            "sky_radiance": [0.42, 0.44, 0.47], "vent": [T.SOURCE[0], T.SOURCE_Y, T.SOURCE[1]]}}
        programs["steam_apply"] = {"file": "shaders/steam_apply.slang"}
        materials["steam_apply"] = {"program": "steam_apply", "inputs": {
            "beauty": {"channel": "color"}, "depth": {"channel": "depth"}, "steam": {"step": "steam"}}}
        materials["finish"] = {"program": "finish", "inputs": {"source": {"step": "steamed"}}}
        compositor = [{"material": "steam_comp", "name": "steam", "resolution": 0.5},
                      {"material": "steam_apply", "name": "steamed"}, {"material": "finish", "name": "finish"}]
    pack.close()
    nodes.append({"type": "camera", "name": "cam", "translation": f3(pos[0]), "rotation": f3(quat[0]), "material": "lens"})

    # ---- look-development cameras (render with --set camera=NAME)
    def cam(name, eye, target, lens=24.0, fstop=None, focus=None):
        inputs = {"lens": lens, "clip_start": 0.03, "clip_end": 16000.0}
        if fstop:
            inputs.update(use_dof=True, aperture_fstop=fstop, focus_distance=focus or float(np.linalg.norm(np.subtract(target, eye))))
        nodes.append({"type": "camera", "name": name, "translation": f3(eye), "target": f3(target),
                      "material": {"program": "std/camera", "inputs": inputs}})
    g0 = float(T._hills(np.array([0.0]), np.array([L.SPRING_Z + 3]))[0])
    cam("dbg_reveal", (0.5, g0 + 11.0, -30.0), (-8.0, g0 + 13.0, -130.0), lens=20.0)
    cam("dbg_terrace", (3.0, g0 + 2.2, -17.0), (-2.0, g0 - 4.0, -40.0), lens=24.0)
    cam("dbg_top", (0.0, 160.0, -60.0), (0.0, 0.0, -61.0), lens=28.0)
    p5, _ = take.pose([5.0])
    cam("dbg_floor", (p5[0][0] - 0.2, p5[0][1] + 0.15, p5[0][2] + 0.3), (p5[0][0] + 1.6, p5[0][1] - 0.5, p5[0][2] - 2.0), lens=28.0)
    cam("dbg_pool", (L.POOLS[0][0] - 4.5, 1.7, L.POOLS[0][1] + 5.0), (L.POOLS[0][0], -0.2, L.POOLS[0][1]), lens=24.0)
    p12, _ = take.pose([12.0])
    sun_h = np.array([W.SUN_DIR[0], 0.0, W.SUN_DIR[2]]); sun_h /= np.linalg.norm(sun_h)
    cam("dbg_backlit", f3(p12[0] + [0, 0.6, 0]), f3(p12[0] + sun_h * 10 + [0, 2.5, 0]), lens=24.0)
    cam("dbg_up", f3(p12[0] + [0, 0.5, 0]), f3(p12[0] + sun_h * 3 + [0, 12.0, 0]), lens=18.0)
    cam("dbg_giant", (0.0, g0 + 14.0, -40.0), f3(np.array([0.0, g0 + 14.0, -40.0]) + 1000 * W.GIANT_DIR), lens=35.0)

    scene = {
        "version": 2,
        # (a preview at a lower frame rate keeps the same 1/48 s exposure)
        "render": {"resolution": list(W.RES), "duration": W.DURATION, "fps": fps or W.FPS, "camera": "cam",
                   "motion_blur": {"shutter": 0.5 * (fps or W.FPS) / W.FPS}},
        "composition": dict({"space": "3d", "view": "view"}, **({"compositor": compositor} if compositor else {})),
        "programs": programs,
        "images": images,
        "materials": materials,
        "geometry": geometry,
        "nodes": nodes,
        "animation": [{"name": "take", "tracks": tracks}],
    }
    write_json(FILM / f"{name}.json", scene)
    # delivery profile: fixed sampling (adaptive sampling flickers in motion)
    write_json(FILM / "final.profile.json", {"version": 1, "base": "std/path", "sampling": {"samples": 96, "noise_target": None}})
    write_json(FILM / "look.profile.json", {"version": 1, "base": "std/path", "sampling": {"samples": 32, "noise_target": None}})
    print("wrote", FILM / f"{name}.json", "nodes", len(nodes), "geometry", len(geometry))


if __name__ == "__main__":
    a = sys.argv[1:]
    name = a[a.index("--name") + 1] if "--name" in a else "film"
    build(name, fps=float(a[a.index("--fps") + 1]) if "--fps" in a else None, flora="--no-flora" not in a, fog=int(a[a.index("--fog") + 1]) if "--fog" in a else 1, steam="--no-steam" not in a)
