"""Scene parts: the detailed town, model cars and people, the materials, the tilt lens and the graded view.

timeline.py keys everything that depends on the time of day."""
import math
import numpy as np
import town as TW
import props
from mesh import Packer
from common import sky, sun_at, quat_from_basis, axis_angle, yaw_quat

SC = TW.SCALE
CLOTH = ["#2F4E7A", "#C23A30", "#F2EEE6", "#2B2B30", "#E0A63A", "#3F7A5A", "#8C4A7A", "#C7B79B", "#E86A9A", "#4FA0C8", "#F2D24A"]
TROUSERS = ["#2B3550", "#2B2B30", "#5A5048", "#3A4A6A", "#C7B79B", "#6A5A4A", "#1F2A3A"]
SKIN = ["#E8B892", "#C68B62", "#8D5A3B", "#F0C8A8", "#5B3A2A"]
HAIR = ["#2A1E16", "#5A3A22", "#B08A50", "#1A1A1A", "#8A8A88", "#A0522D"]
CAR_COLOURS = ["#C23A30", "#F2EEE6", "#24578A", "#E0A63A", "#2F7056", "#C7C2B8", "#7A2F2A", "#9FB3B8", "#1F1F22",
               "#E86A2A", "#5FA8C8", "#F2D24A", "#3A3A44", "#E8E8E8"]
CAR_KINDS = ["hatch", "sedan", "estate", "van"]


def c(h):
    return [float(v) for v in TW.srgb(h)]


def add_props(pk, geom, name, built, slots_to_mats):
    P, N, I, ranges = built
    gm = {"attributes": {"POSITION": pk.add(f"{name}_P", P, "vec3"), "NORMAL": pk.add(f"{name}_N", N, "vec3")},
          "indices": pk.add(f"{name}_I", I, "u32"),
          "material_ranges": [{"start": int(s), "count": int(n), "material_index": k} for k, (s, n) in enumerate(ranges) if n > 0]}
    geom[name] = gm
    return [m for (s, n), m in zip(ranges, slots_to_mats)]


def build_parts(seed=7):
    T = TW.build(seed)
    rng = np.random.default_rng(3)
    pk = Packer("town.bin")
    geom, kids = {}, []
    for nm, mesh, mat, extra in (("solid", T.solid, "paint", {}), ("win", T.win, "windows", {}),
                                  ("lampglass", T.lampglass, "lampglass", {"visible_shadow": False}), ("water", T.water, "water", {})):
        g, n = pk.mesh(nm, mesh)
        geom[nm] = g
        kids.append(dict({"type": "mesh", "name": nm, "geometry": nm, "materials": [mat]}, **extra))
        if nm == "solid":
            T.ntri = n
    # trees by species
    species = sorted({t[3] or "round" for t in T.trees})
    for si, sp in enumerate(species):
        sel = [t for t in T.trees if (t[3] or "round") == sp]
        mats = add_props(pk, geom, f"tree_{sp}", props.tree(sp, 20 + si), ["foliage", "birchbark" if sp == "birch" else "bark"])
        tr = np.array([[x, 0.16, z] for x, z, s, _ in sel])
        sc = np.array([[s, s * rng.uniform(0.85, 1.15), s] for x, z, s, _ in sel])
        ang = rng.uniform(0, 2 * math.pi, len(sel))
        rot = np.stack([np.zeros_like(ang), np.sin(ang / 2), np.zeros_like(ang), np.cos(ang / 2)], 1)
        tint = []
        for _ in sel:
            base = TW.TREE_ACCENT[rng.integers(2)] if rng.random() < 0.06 else TW.TREE[rng.integers(len(TW.TREE))]
            if sp == "fir":
                base = ["#24502A", "#2C5A2E", "#1F4626"][rng.integers(3)]
            if sp == "birch":
                base = ["#7FAE3A", "#8FBA44"][rng.integers(2)]
            tint.append(np.clip(TW.srgb(base) * rng.uniform(0.85, 1.12), 0, 1))
        kids.append({"type": "mesh", "name": f"trees_{sp}", "geometry": f"tree_{sp}", "materials": mats,
                     "instances": {"attributes": {"TRANSLATION": pk.add(f"ti_{sp}_T", tr, "vec3"), "ROTATION": pk.add(f"ti_{sp}_R", rot, "vec4"),
                                                  "SCALE": pk.add(f"ti_{sp}_S", sc, "vec3"), "tint": pk.add(f"ti_{sp}_C", np.array(tint), "vec3")}}})
    # car shapes (shared by parked instances and moving nodes)
    car_slots = ["carpaint", "carglass", "rubber", "cartrim", "headlight", "taillight"]
    T.car_mats = {}
    for k in CAR_KINDS:
        T.car_mats[k] = add_props(pk, geom, f"car_{k}", props.car(k), car_slots)
    for k in CAR_KINDS:
        sel = [p for p in T.parked if p[3] == k]
        if not sel:
            continue
        tr = np.array([[x, 0.0, z] for x, z, yaw, _, _ in sel])
        rot = np.array([[0, math.sin(y / 2), 0, math.cos(y / 2)] for _, _, y, _, _ in sel])
        tint = np.array([TW.srgb(CAR_COLOURS[ci % len(CAR_COLOURS)]) for *_, ci in sel])
        mats = ["parkedpaint" if m == "carpaint" else ("lamp_off" if m in ("headlight", "taillight") else m) for m in T.car_mats[k]]
        kids.append({"type": "mesh", "name": f"parked_{k}", "geometry": f"car_{k}", "materials": mats,
                     "instances": {"attributes": {"TRANSLATION": pk.add(f"pc_{k}_T", tr, "vec3"), "ROTATION": pk.add(f"pc_{k}_R", rot, "vec4"),
                                                  "tint": pk.add(f"pc_{k}_C", tint, "vec3")}}})
    # people
    T.person_mats = {}
    for pose in ("stand", "walk"):
        T.person_mats[pose] = add_props(pk, geom, f"person_{pose}", props.person(pose), ["cloth_bottom", "cloth_top", "skin", "hair"])
    T.pk, T.geom = pk, geom
    return T, pk, geom, kids


def person_colours(rng):
    """Two-colour clothes, skin and hair for one figure, fixed for the whole film."""
    top = TW.srgb(CLOTH[rng.integers(len(CLOTH))])
    bot = TW.srgb(TROUSERS[rng.integers(len(TROUSERS))]) if rng.random() < 0.8 else TW.srgb(CLOTH[rng.integers(len(CLOTH))])
    return (bot, top, TW.srgb(SKIN[rng.integers(len(SKIN))]), TW.srgb(HAIR[rng.integers(len(HAIR))]))


def people_instances(pk, name, pts, pose="stand", T=None):
    """pts: list of (x, z, yaw, colours).  Returns an instanced mesh node of figures in two-colour clothes."""
    tr = np.array([[x, 0.15, z] for x, z, _, _ in pts])
    rot = np.array([[0, math.sin(y / 2), 0, math.cos(y / 2)] for _, _, y, _ in pts])
    cols = [np.array([p[3][k] for p in pts]) for k in range(4)]
    return {"type": "mesh", "name": name, "geometry": f"person_{pose}", "materials": T.person_mats[pose],
            "instances": {"attributes": {"TRANSLATION": pk.add(f"{name}_T", tr, "vec3"), "ROTATION": pk.add(f"{name}_R", rot, "vec4"),
                                         "bottom": pk.add(f"{name}_B", cols[0], "vec3"), "top": pk.add(f"{name}_U", cols[1], "vec3"),
                                         "skin": pk.add(f"{name}_K", cols[2], "vec3"), "hair": pk.add(f"{name}_H", cols[3], "vec3")}}}


def materials():
    return {
        "paint": {"program": "paint", "inputs": {"color": {"attribute": "COLOR_0"}, "rough": {"attribute": "rough"},
                                                "fuzz": {"attribute": "fuzz"}, "pattern": {"attribute": "pattern"}}},
        "windows": {"program": "windows", "inputs": {"on_at": {"attribute": "on_at"}, "glow": {"attribute": "glow"},
                                                    "curtain": {"attribute": "curtain"}, "night": 0.0, "lum": 6.0}},
        "lampglass": {"inputs": {"base_color": [0.9, 0.85, 0.7], "specular_roughness": 0.2, "emission_color": [1.0, 0.72, 0.42],
                                 "emission_luminance": 0.0}},
        "water": {"inputs": {"base_color": [0.01, 0.025, 0.024], "specular_roughness": 0.02, "specular_weight": 1.0}},
        "foliage": {"program": "leaf", "inputs": {"tint": {"attribute": "tint"}}},
        "bark": {"inputs": {"base_color": [0.12, 0.085, 0.06], "specular_roughness": 0.85}},
        "birchbark": {"inputs": {"base_color": [0.75, 0.73, 0.68], "specular_roughness": 0.7}},
        "cloth_bottom": {"inputs": {"base_color": {"attribute": "bottom"}, "specular_roughness": 0.8, "specular_weight": 0.3}},
        "cloth_top": {"inputs": {"base_color": {"attribute": "top"}, "specular_roughness": 0.75, "specular_weight": 0.3}},
        "skin": {"inputs": {"base_color": {"attribute": "skin"}, "specular_roughness": 0.55, "specular_weight": 0.3}},
        "hair": {"inputs": {"base_color": {"attribute": "hair"}, "specular_roughness": 0.5}},
        "parkedpaint": {"inputs": {"base_color": {"attribute": "tint"}, "specular_roughness": 0.3, "coat_weight": 0.8, "coat_roughness": 0.06}},
        "carglass": {"inputs": {"base_color": [0.015, 0.02, 0.025], "specular_roughness": 0.04, "specular_weight": 1.0}},
        "rubber": {"inputs": {"base_color": [0.025, 0.025, 0.025], "specular_roughness": 0.75}},
        "cartrim": {"inputs": {"base_color": [0.32, 0.32, 0.32], "specular_roughness": 0.35, "base_metalness": 0.5}},
        "lamp_off": {"inputs": {"base_color": [0.7, 0.68, 0.62], "specular_roughness": 0.15}},
        "headlight": {"inputs": {"base_color": [0.9, 0.9, 0.85], "emission_color": [1.0, 0.9, 0.75], "emission_luminance": 0.0}},
        "taillight": {"inputs": {"base_color": [0.5, 0.05, 0.03], "emission_color": [1.0, 0.08, 0.03], "emission_luminance": 0.0}},
        "clock_hand": {"inputs": {"base_color": [0.03, 0.03, 0.03], "specular_roughness": 0.4}},
    }


def car_material(i):
    return {"inputs": {"base_color": c(CAR_COLOURS[i % len(CAR_COLOURS)]), "specular_roughness": 0.3,
                       "coat_weight": 0.8, "coat_roughness": 0.06}}


def camera_node(cam):
    inputs = {"lens": cam["lens"], "aperture_fstop": cam["fstop"], "tilt": cam.get("tilt", 0.0), "clip_start": 0.01, "clip_end": 30.0,
              "aperture_blades": 7}
    return {"type": "camera", "name": "cam", "translation": cam["pos"], "target": "cam_aim", "focus_object": "focus_pt",
            "material": {"program": "tiltcam", "inputs": inputs}}


def base_scene(T, kids, res=(1920, 1080), duration=1.0, fps=24):
    mats = materials()
    sc = {
        "version": 2,
        "render": {"resolution": list(res), "duration": duration, "fps": fps, "aovs": [{"name": "unused", "type": "value"}]},
        "programs": {"windows": {"file": "windows.slang"}, "paint": {"file": "paint.slang"}, "leaf": {"file": "leaf.slang"},
                     "tiltcam": {"file": "tiltcam.slang"}, "grade": {"file": "grade.slang"}},
        "images": {"agxlut": {"file": "agx.exr", "color_space": "Non-Color", "mag_filter": "linear", "min_filter": "linear",
                              "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}},
        "materials": mats, "geometry": T.geom, "buffers": T.pk.buffers,
        "nodes": [{"type": "node", "name": "town", "scale": [SC, SC, SC], "children": kids}],
        "composition": {"space": "3d", "view": "view"},
    }
    mats["view"] = {"program": "grade", "inputs": {"exposure": 0.0, "saturation": 1.2, "look": 1, "lut": {"image": "agxlut"}}}
    return sc
