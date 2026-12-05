"""The fishing boat as scene nodes: hull, bulwarks, deck, rails, a framed wheelhouse with glass and a lit
interior, mast and rigging, gallows, winch, tyres, buoys, nets and fish boxes. Everything is in the boat frame
(bow +X, up +Y, starboard +Z); build.py animates the "boat" node from the sea.

Scanned textures and props (Poly Haven, ambientCG, CC0) are fetched into assets/ and copied to generated/assets;
see CREDITS.md.
"""
import math

import numpy as np

import boat

TEX = "assets/textures"
MOD = "assets/models"

XW = -1.5                 # wheelhouse centre
WH_L, WH_H, WH_W = 2.3, 1.95, 2.0
XM = 1.3                  # mast
XG = -4.05                # stern gallows


def r4(v):
    return [round(float(x), 4) for x in v]


def circle(r, n):
    pts = [[r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)] for i in range(n)]
    return pts + [pts[0]]


def rect(w, h, cx=0.0, cy=0.0):
    return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]


def half_round(r, n=8):
    pts = [[r * math.cos(math.pi * i / n), r * math.sin(math.pi * i / n)] for i in range(n + 1)]
    return pts + [pts[0]]


def wire(name, a, b, radius=0.007, sag=0.0, n=12, mat="wire"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pts = []
    for i in range(n + 1):
        t = i / n
        p = a + (b - a) * t
        p[1] -= sag * 4 * t * (1 - t)
        pts.append(r4(p))
    return {"type": "mesh", "name": name, "geometry": {"std": "sweep", "profile": circle(radius, 6), "path": pts},
            "materials": [mat]}


def build(S):
    """S: dict with mesh, write_buf, materials, programs, images, program (callables/dicts from build.py)."""
    mesh, materials, images, program = S["mesh"], S["materials"], S["images"], S["program"]

    def img(name, file, data=False):
        images[name] = {"file": file}
        if data:
            images[name]["color_space"] = "Non-Color"
        return {"image": name}

    # ------------------------------------------------------------ materials
    program("hull")
    program("worn")
    pl = f"{TEX}/blue_painted_planks/blue_painted_planks"
    materials["hull"] = {"program": "hull", "inputs": {
        "planks": img("planks", pl + "_diff_2k.jpg"), "planks_n": img("planks_n", pl + "_nor_gl_2k.jpg", True),
        "planks_r": img("planks_r", pl + "_rough_2k.jpg", True),
        "antifoul": img("antifoul", f"{TEX}/rusty_painted_metal/rusty_painted_metal_diff_2k.jpg"),
        "white": img("whitepaint", f"{TEX}/rusty_metal_02/rusty_metal_02_diff_2k.jpg"),
        "white_r": img("whitepaint_r", f"{TEX}/rusty_metal_02/rusty_metal_02_rough_2k.jpg", True)}}
    img("wood", f"{TEX}/old_wood_floor/old_wood_floor_diff_2k.jpg")
    img("wood_r", f"{TEX}/old_wood_floor/old_wood_floor_rough_2k.jpg", True)
    img("greenmetal", f"{TEX}/green_metal_rust/green_metal_rust_diff_2k.jpg")
    img("greenmetal_r", f"{TEX}/green_metal_rust/green_metal_rust_rough_2k.jpg", True)

    def worn(name, color, rough, tint=(1, 1, 1), scale=1.0, streaks=0.0, top=1.0, lo=0.35, hi=0.8, metal=0.0, wet=1.0,
             rust=1.0, paint=(0.6, 0.62, 0.6)):
        materials[name] = {"program": "worn", "inputs": {"color": {"image": color}, "rough": {"image": rough},
                                                          "tint": list(tint), "scale": scale, "streaks": streaks,
                                                          "top": top, "rough_lo": lo, "rough_hi": hi,
                                                          "metal": metal, "wet": wet, "rust": rust,
                                                          "paint": list(paint)}}

    worn("deck", "wood", "wood_r", tint=(0.55, 0.5, 0.45), scale=0.6, lo=0.4, hi=0.85)
    worn("caprail", "wood", "wood_r", tint=(0.75, 0.6, 0.45), scale=1.5, lo=0.3, hi=0.7)
    worn("bulwark_in", "whitepaint", "whitepaint_r", scale=0.9, streaks=0.6, top=1.5, rust=0.3, paint=(0.42, 0.44, 0.42))
    worn("wh_white", "whitepaint", "whitepaint_r", scale=0.8, streaks=0.9, top=1.2, rust=0.3, paint=(0.66, 0.67, 0.64))
    worn("mast_paint", "whitepaint", "whitepaint_r", scale=2.0, streaks=0.5, top=6.0, rust=0.4, paint=(0.6, 0.6, 0.57))
    worn("green", "greenmetal", "greenmetal_r", tint=(0.8, 0.85, 0.8), scale=1.2, streaks=1.0, top=2.6, lo=0.3, hi=0.75)
    worn("roof", "greenmetal", "greenmetal_r", tint=(0.35, 0.38, 0.36), scale=0.8, lo=0.3, hi=0.7)
    materials["frame"] = {"inputs": {"base_color": [0.025, 0.028, 0.03], "specular_roughness": 0.35,
                                     "coat_weight": 0.8, "coat_roughness": 0.08}}
    materials["rubrail"] = {"inputs": {"base_color": [0.03, 0.032, 0.034], "specular_roughness": 0.3,
                                       "base_metalness": 0.5, "coat_weight": 0.7, "coat_roughness": 0.08}}
    materials["wire"] = {"inputs": {"base_color": [0.08, 0.08, 0.08], "specular_roughness": 0.35, "base_metalness": 0.8}}
    materials["rope"] = {"inputs": {"base_color": [0.32, 0.26, 0.16], "specular_roughness": 0.8, "coat_weight": 0.4,
                                    "coat_roughness": 0.2}}
    materials["wh_glass"] = {"inputs": {"base_weight": 0.0, "transmission_weight": 1.0, "transmission_color": [0.92, 0.95, 0.9],
                                     "specular_roughness": 0.0, "geometry_thin_walled": True}}
    materials["interior"] = {"inputs": {"base_color": [0.45, 0.36, 0.25], "specular_roughness": 0.6}}
    materials["console"] = {"inputs": {"base_color": [0.12, 0.1, 0.08], "specular_roughness": 0.5}}
    materials["cabin_lamp"] = {"inputs": {"base_color": [0.9, 0.85, 0.7], "emission_luminance": 120.0,
                                          "emission_color": [1.0, 0.72, 0.42]}}
    materials["flood_lens"] = {"inputs": {"base_color": [0.9, 0.9, 0.9], "emission_luminance": 900.0,
                                          "emission_color": [1.0, 0.9, 0.75]}}
    materials["mast_lamp"] = {"inputs": {"base_color": [0.9, 0.9, 0.9], "emission_luminance": 4000.0,
                                         "emission_color": [1.0, 0.85, 0.65]}}
    materials["side_red"] = {"inputs": {"base_color": [0.5, 0.0, 0.0], "emission_luminance": 150.0,
                                        "emission_color": [1.0, 0.04, 0.02]}}
    materials["side_green"] = {"inputs": {"base_color": [0.0, 0.5, 0.0], "emission_luminance": 150.0,
                                          "emission_color": [0.05, 1.0, 0.25]}}
    materials["orange"] = {"inputs": {"base_color": [0.62, 0.16, 0.02], "specular_roughness": 0.35,
                                      "coat_weight": 0.7, "coat_roughness": 0.1}}
    materials["net"] = {"inputs": {"base_color": {"image": "net_c", "factor": [0.35, 0.42, 0.3]},
                                   "specular_roughness": 0.75, "coat_weight": 0.5, "coat_roughness": 0.2}}
    img("net_c", f"{TEX}/Net004A/Net004A_2K-JPG_Color.jpg")
    materials["capsule"] = {"inputs": {"base_color": [0.62, 0.62, 0.6], "specular_roughness": 0.3,
                                       "coat_weight": 0.8, "coat_roughness": 0.06}}
    materials["black_rubber"] = {"inputs": {"base_color": [0.02, 0.02, 0.02], "specular_roughness": 0.5,
                                            "coat_weight": 0.6, "coat_roughness": 0.1}}

    kids = []

    # ------------------------------------------------------------ hull, bulwarks, deck, transom
    I, P, UV = boat.skin()
    mesh("hull", P, I, extra={"TEXCOORD_0": (UV, "vec2")})
    kids.append({"type": "mesh", "name": "hull", "geometry": "hull", "materials": ["hull"]})
    P, I = boat.inner()
    mesh("bulwark_in", P, I)
    kids.append({"type": "mesh", "name": "bulwark_in", "geometry": "bulwark_in", "materials": ["bulwark_in"]})
    P, I, UV = boat.deck()
    mesh("deck", P, I, extra={"TEXCOORD_0": (UV, "vec2")})
    kids.append({"type": "mesh", "name": "deck", "geometry": "deck", "materials": ["deck"]})
    P, I, UV = boat.transom()
    mesh("transom", P, I, extra={"TEXCOORD_0": (UV, "vec2")})
    kids.append({"type": "mesh", "name": "transom", "geometry": "transom", "materials": ["hull"]})

    # cap rails, rubbing strakes, stem band
    cap = [[-0.06, -0.025], [0.06, -0.025], [0.065, 0.015], [0.04, 0.03], [-0.04, 0.03], [-0.065, 0.015], [-0.06, -0.025]]
    for side, tag in ((1.0, "s"), (-1.0, "p")):
        kids.append({"type": "mesh", "name": f"caprail_{tag}", "geometry": {"std": "sweep", "profile": cap,
                     "path": boat.cap_line(side)}, "materials": ["caprail"]})
        for k, s in enumerate((0.13, 0.33)):
            kids.append({"type": "mesh", "name": f"rubrail{k}_{tag}", "geometry": {"std": "sweep",
                         "profile": half_round(0.032), "path": boat.rail_line(s, side, out=0.0, u0=0.02, u1=0.97)},
                         "materials": ["rubrail"]})
    kids.append({"type": "mesh", "name": "stem_band", "geometry": {"std": "sweep", "profile": rect(0.05, 0.05) + [rect(0.05, 0.05)[0]],
                 "path": boat.stem_line()}, "materials": ["rubrail"]})

    # ------------------------------------------------------------ wheelhouse
    dy = boat.deck_y(XW)
    x0, x1 = XW - WH_L / 2, XW + WH_L / 2
    t = 0.05
    win_y = (1.1, 1.62)
    front_w = [(-0.62, 0.52), (0.0, 0.52), (0.62, 0.52)]
    side_w = [(-0.45, 0.62), (0.42, 0.52)]
    wh = []
    # side walls (outline X = boat x, Y = height above deck), extruded along Z
    for side, tag in ((1.0, "s"), (-1.0, "p")):
        holes = [rect(w, win_y[1] - win_y[0], XW + cx, (win_y[0] + win_y[1]) / 2) for cx, w in side_w]
        wh.append({"type": "mesh", "name": f"wh_side_{tag}", "translation": [0, dy, side * (WH_W / 2 - t / 2)],
                   "geometry": {"std": "extrude", "outline": rect(WH_L, WH_H, XW, WH_H / 2), "holes": holes, "depth": t,
                                "bevel_depth": 0.008, "bevel_resolution": 2}, "materials": ["wh_white"]})
        for k, (cx, w) in enumerate(side_w):
            wy = (win_y[0] + win_y[1]) / 2
            wh.append({"type": "mesh", "name": f"wh_sframe{k}_{tag}", "translation": [0, dy, side * (WH_W / 2)],
                       "geometry": {"std": "extrude", "outline": rect(w + 0.09, win_y[1] - win_y[0] + 0.09, XW + cx, wy),
                                    "holes": [rect(w, win_y[1] - win_y[0], XW + cx, wy)], "depth": 0.075,
                                    "bevel_depth": 0.012, "bevel_resolution": 2}, "materials": ["frame"]})
            wh.append({"type": "mesh", "name": f"wh_sglass{k}_{tag}", "translation": [XW + cx, dy + wy, side * (WH_W / 2 - t / 2)],
                       "geometry": {"std": "box", "size": [w, win_y[1] - win_y[0], 0.008]}, "materials": ["wh_glass"]})
    # front and back walls (outline X = -z after rotation), extruded along X
    rot_y = {"euler": [0.0, math.pi / 2, 0.0]}
    holes = [rect(w, win_y[1] - win_y[0], -cz, (win_y[0] + win_y[1]) / 2) for cz, w in front_w]
    wh.append({"type": "mesh", "name": "wh_front", "translation": [x1 - t / 2, dy, 0], "rotation": rot_y,
               "geometry": {"std": "extrude", "outline": rect(WH_W - 2 * t, WH_H, 0, WH_H / 2), "holes": holes, "depth": t},
               "materials": ["wh_white"]})
    for k, (cz, w) in enumerate(front_w):
        wy = (win_y[0] + win_y[1]) / 2
        wh.append({"type": "mesh", "name": f"wh_fframe{k}", "translation": [x1, dy, 0], "rotation": rot_y,
                   "geometry": {"std": "extrude", "outline": rect(w + 0.09, win_y[1] - win_y[0] + 0.09, -cz, wy),
                                "holes": [rect(w, win_y[1] - win_y[0], -cz, wy)], "depth": 0.075,
                                "bevel_depth": 0.012, "bevel_resolution": 2}, "materials": ["frame"]})
        wh.append({"type": "mesh", "name": f"wh_fglass{k}", "translation": [x1 - t / 2, dy + wy, cz],
                   "geometry": {"std": "box", "size": [0.008, win_y[1] - win_y[0], w]}, "materials": ["wh_glass"]})
    # back wall with a door (a lit porthole in it) and a small window
    door = rect(0.62, 1.62, -0.35, 0.86)
    bwin = rect(0.42, 0.4, 0.5, 1.4)
    wh.append({"type": "mesh", "name": "wh_back", "translation": [x0 + t / 2, dy, 0], "rotation": rot_y,
               "geometry": {"std": "extrude", "outline": rect(WH_W - 2 * t, WH_H, 0, WH_H / 2), "holes": [door, bwin], "depth": t},
               "materials": ["wh_white"]})
    wh.append({"type": "mesh", "name": "wh_door", "translation": [x0 + t / 2 + 0.01, dy, 0], "rotation": rot_y,
               "geometry": {"std": "extrude", "outline": rect(0.6, 1.6, -0.35, 0.86), "holes": [[[-0.35 + 0.11 * math.cos(a), 1.25 + 0.11 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]],
                            "depth": 0.04, "bevel_depth": 0.006, "bevel_resolution": 2},
               "materials": ["green"]})
    wh.append({"type": "mesh", "name": "wh_porthole", "translation": [x0 + t / 2 + 0.01, dy + 1.25, 0.35], "rotation": rot_y,
               "geometry": {"std": "torus", "radius": 0.12, "tube": 0.018, "segments": 24, "rings": 8}, "materials": ["frame"]})
    wh.append({"type": "mesh", "name": "wh_doorglass", "translation": [x0 + t / 2 + 0.01, dy + 1.25, 0.35],
               "geometry": {"std": "box", "size": [0.006, 0.22, 0.22]}, "materials": ["wh_glass"]})
    wh.append({"type": "mesh", "name": "wh_bframe", "translation": [x0, dy, 0], "rotation": rot_y,
               "geometry": {"std": "extrude", "outline": rect(0.51, 0.49, 0.5, 1.4), "holes": [bwin], "depth": 0.075,
                            "bevel_depth": 0.012, "bevel_resolution": 2}, "materials": ["frame"]})
    wh.append({"type": "mesh", "name": "wh_bglass", "translation": [x0 + t / 2, dy + 1.4, -0.5],
               "geometry": {"std": "box", "size": [0.008, 0.4, 0.42]}, "materials": ["wh_glass"]})
    # corner posts, roof with an overhang and a sun visor over the front windows, gutter strip
    for cx in (x0, x1):
        for cz in (-WH_W / 2, WH_W / 2):
            wh.append({"type": "mesh", "name": f"wh_post_{cx:.1f}_{cz:.1f}", "translation": [cx, dy + WH_H / 2, cz],
                       "geometry": {"std": "rounded_box", "size": [0.09, WH_H, 0.09], "radius": 0.025, "segments": 2},
                       "materials": ["wh_white"]})
    wh.append({"type": "mesh", "name": "wh_roof", "translation": [XW + 0.08, dy + WH_H + 0.05, 0],
               "geometry": {"std": "rounded_box", "size": [WH_L + 0.35, 0.1, WH_W + 0.22], "radius": 0.03, "segments": 2},
               "materials": ["roof"]})
    wh.append({"type": "mesh", "name": "wh_visor", "translation": [x1 + 0.22, dy + WH_H - 0.08, 0], "rotation": {"euler": [0, 0, -0.35]},
               "geometry": {"std": "rounded_box", "size": [0.4, 0.035, WH_W + 0.1], "radius": 0.012, "segments": 2},
               "materials": ["roof"]})
    wh.append({"type": "mesh", "name": "wh_grabrail_s", "geometry": {"std": "sweep", "profile": circle(0.016, 8),
               "path": [[x0 + 0.2, dy + 1.85, WH_W / 2 + 0.06], [x0 + 0.25, dy + 1.85, WH_W / 2 + 0.06]]},
               "materials": ["frame"]})
    for side in (1.0, -1.0):
        wh.append(wire(f"wh_grab_{side:+.0f}", [x0 + 0.25, dy + 1.8, side * (WH_W / 2 + 0.07)],
                       [x1 - 0.25, dy + 1.8, side * (WH_W / 2 + 0.07)], radius=0.016, mat="frame", n=2))
    # interior: floor, console with wheel and compass, bench, the lamp that lights the windows
    wh.append({"type": "mesh", "name": "wh_floor", "translation": [XW, dy + 0.02, 0],
               "geometry": {"std": "box", "size": [WH_L - 0.1, 0.04, WH_W - 0.1]}, "materials": ["interior"]})
    wh.append({"type": "mesh", "name": "wh_ceiling", "translation": [XW, dy + WH_H - 0.03, 0],
               "geometry": {"std": "box", "size": [WH_L - 0.1, 0.02, WH_W - 0.1]}, "materials": ["interior"]})
    wh.append({"type": "mesh", "name": "wh_console", "translation": [x1 - 0.32, dy + 0.5, 0],
               "geometry": {"std": "rounded_box", "size": [0.5, 1.0, WH_W - 0.2], "radius": 0.03, "segments": 2},
               "materials": ["console"]})
    wh.append({"type": "mesh", "name": "wh_wheel", "translation": [x1 - 0.62, dy + 1.12, 0.25], "rotation": {"euler": [0, math.pi / 2, 0]},
               "geometry": {"std": "torus", "radius": 0.24, "tube": 0.02, "segments": 32, "rings": 8}, "materials": ["console"]})
    for k in range(6):
        a = k * math.pi / 3
        wh.append(wire(f"wh_spoke{k}", [x1 - 0.62, dy + 1.12, 0.25],
                       [x1 - 0.62, dy + 1.12 + 0.3 * math.sin(a), 0.25 + 0.3 * math.cos(a)], radius=0.012, mat="console", n=1))
    wh.append({"type": "mesh", "name": "wh_bench", "translation": [x0 + 0.35, dy + 0.25, -0.4],
               "geometry": {"std": "rounded_box", "size": [0.5, 0.5, 1.0], "radius": 0.03, "segments": 2},
               "materials": ["interior"]})
    wh.append({"type": "mesh", "name": "wh_lamp", "translation": [XW + 0.1, dy + WH_H - 0.08, 0],
               "geometry": {"std": "cylinder", "radius": 0.11, "height": 0.05, "segments": 16},
               "materials": ["cabin_lamp"], "visible_shadow": False})
    wh.append({"type": "light", "name": "cabin_light", "shape": "point", "translation": [XW + 0.1, dy + WH_H - 0.2, 0],
               "energy": 450.0, "color": [1.0, 0.74, 0.45], "radius": 0.06})
    # roof gear: liferaft canister, radar scanner, antennas, side light boxes
    wh.append({"type": "mesh", "name": "liferaft", "translation": [XW - 0.4, dy + WH_H + 0.32, 0.25], "rotation": {"euler": [math.pi / 2, 0, 0]},
               "geometry": {"std": "capsule", "radius": 0.22, "height": 0.95, "segments": 20, "rings": 10}, "materials": ["capsule"]})
    for cz in (-0.05, 0.55):
        wh.append({"type": "mesh", "name": f"liferaft_band{cz:.2f}", "translation": [XW - 0.4, dy + WH_H + 0.32, cz], "rotation": {"euler": [0, 0, 0]},
                   "geometry": {"std": "torus", "radius": 0.225, "tube": 0.012, "segments": 24, "rings": 6}, "materials": ["frame"]})
    wh.append({"type": "mesh", "name": "radar_post", "translation": [XW + 0.55, dy + WH_H + 0.3, -0.3],
               "geometry": {"std": "cylinder", "radius": 0.05, "height": 0.5, "segments": 12}, "materials": ["wh_white"]})
    wh.append({"type": "mesh", "name": "radar", "translation": [XW + 0.55, dy + WH_H + 0.6, -0.3], "rotation": {"euler": [0, 0.6, 0]},
               "geometry": {"std": "rounded_box", "size": [0.16, 0.12, 0.95], "radius": 0.03, "segments": 2}, "materials": ["capsule"]})
    for k, (ax, az, h) in enumerate(((XW - 1.0, -0.8, 2.6), (XW - 1.0, 0.8, 2.0), (XW + 0.9, 0.7, 1.4))):
        wh.append({"type": "mesh", "name": f"antenna{k}", "translation": [ax, dy + WH_H + 0.1 + h / 2, az],
                   "geometry": {"std": "cone", "radius": 0.012, "height": h, "segments": 6}, "materials": ["capsule"]})
    for side, mat in ((1.0, "side_green"), (-1.0, "side_red")):
        wh.append({"type": "mesh", "name": f"navbox_{mat}", "translation": [x1 - 0.25, dy + 1.75, side * (WH_W / 2 + 0.07)],
                   "geometry": {"std": "box", "size": [0.26, 0.14, 0.04]}, "materials": ["frame"]})
        wh.append({"type": "mesh", "name": mat, "translation": [x1 - 0.17, dy + 1.75, side * (WH_W / 2 + 0.13)],
                   "geometry": {"std": "sphere", "radius": 0.05, "segments": 10, "rings": 6}, "materials": [mat]})
    # deck floodlight on the back of the wheelhouse roof, aimed down over the working deck
    wh.append({"type": "mesh", "name": "flood_housing", "translation": [x0 - 0.08, dy + WH_H + 0.02, 0.0],
               "rotation": {"euler": [0.0, 0.0, 0.5]},
               "geometry": {"std": "rounded_box", "size": [0.14, 0.12, 0.22], "radius": 0.02, "segments": 2}, "materials": ["frame"]})
    wh.append({"type": "mesh", "name": "flood_lens", "translation": [x0 - 0.15, dy + WH_H - 0.02, 0.0],
               "rotation": {"euler": [0.0, 0.0, 0.5]},
               "geometry": {"std": "box", "size": [0.01, 0.09, 0.18]}, "materials": ["flood_lens"], "visible_shadow": False})
    wh.append({"type": "node", "name": "flood_aim", "translation": [XG + 0.4, boat.deck_y(XG), 0.0]})
    wh.append({"type": "light", "name": "deck_flood", "shape": "spot", "translation": [x0 - 0.2, dy + WH_H - 0.05, 0.0],
               "target": "flood_aim", "energy": 220.0, "color": [1.0, 0.9, 0.75], "spot_size": 2.0, "spot_blend": 0.6,
               "radius": 0.06})
    kids += wh

    # lifebuoy on the starboard wheelhouse side (Poly Haven model, axis Z)
    kids.append({"type": "asset", "name": "lifebuoy_s", "file": f"{MOD}/lifebuoy/lifebuoy_1k.gltf",
                 "translation": [XW - 0.15, dy + 0.85, WH_W / 2 + 0.09], "scale": [0.75, 0.75, 0.75]})

    # ------------------------------------------------------------ mast, crosstree, lamp, rigging
    dym = boat.deck_y(XM)
    H = 6.0
    kids.append({"type": "mesh", "name": "mast", "translation": [XM, dym, 0],
                 "geometry": {"std": "revolve", "profile": [[0.0, 0.0], [0.095, 0.0], [0.085, 1.5], [0.06, H], [0.0, H]], "segments": 20},
                 "materials": ["mast_paint"]})
    kids.append({"type": "mesh", "name": "crosstree", "translation": [XM, dym + 4.55, 0], "rotation": {"euler": [math.pi / 2, 0, 0]},
                 "geometry": {"std": "cylinder", "radius": 0.035, "height": 1.5, "segments": 8}, "materials": ["mast_paint"]})
    kids.append({"type": "mesh", "name": "mast_lamp", "translation": [XM, dym + 5.9, 0],
                 "geometry": {"std": "sphere", "radius": 0.09, "segments": 12, "rings": 8}, "materials": ["mast_lamp"],
                 "visible_shadow": False})
    kids.append({"type": "mesh", "name": "mast_lamp_cap", "translation": [XM, dym + 6.02, 0],
                 "geometry": {"std": "cylinder", "radius": 0.08, "height": 0.04, "segments": 12}, "materials": ["frame"]})
    kids.append({"type": "light", "name": "mast_light", "shape": "point", "translation": [XM, dym + 5.9, 0],
                 "energy": 60.0, "color": [1.0, 0.82, 0.6], "radius": 0.09})
    kids.append({"type": "mesh", "name": "radar_reflector", "translation": [XM, dym + 5.2, 0], "rotation": {"euler": [0.6, 0.4, 0.2]},
                 "geometry": {"std": "box", "size": [0.22, 0.22, 0.22]}, "materials": ["capsule"]})
    top = [XM, dym + 5.6, 0.0]
    stem_top = boat.stem_line()[0]
    kids.append(wire("forestay", top, [stem_top[0] - 0.05, stem_top[1], 0.0], sag=0.03))
    for side in (1.0, -1.0):
        ct = [XM, dym + 4.55, side * 0.72]
        chain = boat.cap_line(side)[int(60 * (XM + 0.3 + boat.L / 2) / boat.L)]
        kids.append(wire(f"shroud_hi{side:+.0f}", top, ct, n=2))
        kids.append(wire(f"shroud{side:+.0f}", ct, chain, sag=0.02))
        chain2 = boat.cap_line(side)[int(60 * (XM - 0.6 + boat.L / 2) / boat.L)]
        kids.append(wire(f"shroud_lo{side:+.0f}", [XM, dym + 4.3, 0], chain2, sag=0.03))
    kids.append(wire("backstay", top, [x1 + 0.1, dy + WH_H + 0.12, 0.0], sag=0.04))
    # derrick: boom from the mast foot over the hatch, topping lift, a hook and its line
    boom0 = np.array([XM - 0.12, dym + 1.1, 0.0])
    boom1 = np.array([XM + 2.3, dym + 2.9, 0.25])
    kids.append({"type": "mesh", "name": "boom", "geometry": {"std": "sweep", "profile": circle(0.045, 10),
                 "path": [r4(boom0), r4(boom1)]}, "materials": ["green"]})
    kids.append(wire("topping_lift", [XM, dym + 4.9, 0.0], boom1, sag=0.05))
    kids.append(wire("cargo_line", boom1, boom1 + [0.05, -1.6, 0.0], radius=0.008, mat="rope", n=4))
    kids.append({"type": "mesh", "name": "hook_block", "translation": r4(boom1 + [0.05, -1.68, 0.0]),
                 "geometry": {"std": "rounded_box", "size": [0.12, 0.18, 0.07], "radius": 0.02, "segments": 2}, "materials": ["green"]})

    # ------------------------------------------------------------ winch forward of the wheelhouse
    xwn = 0.3
    dyn = boat.deck_y(xwn)
    kids.append({"type": "mesh", "name": "winch_base", "translation": [xwn, dyn + 0.14, 0],
                 "geometry": {"std": "rounded_box", "size": [0.55, 0.28, 1.0], "radius": 0.03, "segments": 2}, "materials": ["green"]})
    kids.append({"type": "mesh", "name": "winch_motor", "translation": [xwn - 0.05, dyn + 0.45, 0],
                 "geometry": {"std": "rounded_box", "size": [0.4, 0.38, 0.36], "radius": 0.05, "segments": 3}, "materials": ["green"]})
    for side in (1.0, -1.0):
        kids.append({"type": "mesh", "name": f"winch_drum{side:+.0f}", "translation": [xwn, dyn + 0.48, side * 0.42],
                     "rotation": {"euler": [math.pi / 2, 0, 0]},
                     "geometry": {"std": "cylinder", "radius": 0.15, "height": 0.36, "segments": 24}, "materials": ["wire"]})
        for f in (-1, 1):
            kids.append({"type": "mesh", "name": f"winch_flange{side:+.0f}{f:+d}", "translation": [xwn, dyn + 0.48, side * 0.42 + f * 0.19],
                         "rotation": {"euler": [math.pi / 2, 0, 0]},
                         "geometry": {"std": "cylinder", "radius": 0.24, "height": 0.025, "segments": 24}, "materials": ["green"]})

    # ------------------------------------------------------------ stern gallows (A-frame) with a block
    dyg = boat.deck_y(XG)
    for side in (1.0, -1.0):
        foot = [XG, dyg, side * 1.32]
        head = [XG - 0.15, dyg + 2.55, side * 0.85]
        kids.append({"type": "mesh", "name": f"gallows_leg{side:+.0f}", "geometry": {"std": "sweep",
                     "profile": rect(0.09, 0.09) + [rect(0.09, 0.09)[0]], "path": [r4(foot), r4(head)]}, "materials": ["green"]})
    kids.append({"type": "mesh", "name": "gallows_bar", "geometry": {"std": "sweep", "profile": rect(0.1, 0.1) + [rect(0.1, 0.1)[0]],
                 "path": [[XG - 0.15, dyg + 2.55, -0.95], [XG - 0.15, dyg + 2.55, 0.95]]}, "materials": ["green"]})
    kids.append({"type": "mesh", "name": "gallows_block", "translation": [XG - 0.2, dyg + 2.3, 0.0],
                 "geometry": {"std": "cylinder", "radius": 0.16, "height": 0.08, "segments": 20}, "rotation": {"euler": [math.pi / 2, 0, 0]},
                 "materials": ["frame"]})
    kids.append(wire("trawl_wire", [XG - 0.2, dyg + 2.15, 0.0], [xwn, dyn + 0.62, 0.42], radius=0.009, sag=0.25, n=16))

    # ------------------------------------------------------------ tyres hung over the side, buoys
    for side, tag in ((1.0, "s"), (-1.0, "p")):
        for k, x in enumerate((-2.9, -0.6, 1.7)):
            u = (x + boat.L / 2) / boat.L
            p = boat.hull_point(x, boat.sheer(u) - 0.38, side)
            nrm = np.array([0.0, 0.0, side])
            c = p + nrm * 0.095
            kids.append({"type": "asset", "name": f"tyre_{tag}{k}", "file": f"{MOD}/old_tyre/old_tyre_1k.gltf",
                         "translation": r4(c), "rotation": {"euler": [0.0, 0.0, 0.15 * (k - 1)]}, "scale": [0.85, 0.85, 0.85]})
            capp = boat.hull_point(x, boat.sheer(u) + boat.BULWARK, side) + [0, 0.02, -side * 0.03]
            kids.append(wire(f"tyre_rope_{tag}{k}", capp, c + [0, 0.24, side * 0.02], radius=0.009, mat="rope", n=3))
    for k, (x, y, z) in enumerate(((-3.6, 0.0, -0.95), (-3.25, 0.05, -0.6))):
        kids.append({"type": "mesh", "name": f"buoy{k}", "translation": [x, boat.deck_y(x) + 0.26 + y, z],
                     "geometry": {"std": "sphere", "radius": 0.24, "segments": 20, "rings": 12}, "materials": ["orange"]})

    # ------------------------------------------------------------ nets heaped on the aft deck with floats; fish boxes
    S["net_heap"](kids)
    for k, (x, z, yy, yaw) in enumerate(((-3.85, 0.85, 0.0, 0.1), (-3.85, 0.85, 0.265, 0.05), (-3.3, 1.05, 0.0, -0.2))):
        kids.append({"type": "asset", "name": f"crate{k}", "file": f"{MOD}/plastic_crate_01/plastic_crate_01_1k.gltf",
                     "translation": [x, boat.deck_y(x) + 0.03 + yy, z], "rotation": {"euler": [0, math.pi / 2 + yaw, 0]},
                     "scale": [1.3, 1.0, 1.3]})
    return kids
