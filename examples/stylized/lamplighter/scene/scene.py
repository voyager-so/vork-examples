"""Assemble Lamplighter scenes: the static set (written once to set.bin), Pip and the moth (parts.bin), and per-shot
JSON with baked animation tracks, camera, lights and fog."""
import json, math, os, sys
import numpy as np
import setpiece as SP
import robot as RB
import moth as MO
import anim as A
from mesh import Blob, merge, T, S, Rx, Ry, Rz, sphere, box
import textures as TX
LIMBS = ("shoulder", "upper", "elbow", "fore", "fpiston", "hand", "cuff", "hip", "sleeve", "piston", "foot", "sole")

CRATE1_BEFORE = (np.array([0.45, 0.0, -2.95]), 0.55)
CRATE1_AFTER = (SP.CRATE_POS + np.array([0.02, SP.CRATE, -0.01]), -0.09)
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.normpath(os.path.join(HERE, '..', 'generated'))


def surf_mat(albedo, normal, rough, tint="COLOR_0", rattr="ROUGH", ns=1.0, amix=1.0, uvs=1.0, wet=0.0, spec=1.0):
    return {"program": "surf", "inputs": {"albedo": {"image": albedo}, "normal": {"image": normal}, "rough": {"image": rough},
                                          "tint": {"attribute": tint}, "roughness": {"attribute": rattr},
                                          "normal_strength": ns, "albedo_mix": amix, "uv_scale": uvs, "wet": wet,
                                          "specular_weight": spec}}


def build_set():
    """Static set -> (geometry, materials, nodes, info). Writes generated/set.bin and textures."""
    blob = Blob("set.bin")
    geo = {}; nodes = []; info = {}
    imgs = TX.write_all(os.path.join(BUILD, 'tex'))
    mats = {
        "cobble": surf_mat("stone_a", "stone_n", "stone_r", tint="TINT", rattr="RO", ns=1.0, amix=1.0, uvs=1.0),
        "brick": surf_mat("brick_a", "brick_n", "stone_r", tint="TINT", rattr="RO", ns=1.0, amix=1.0, uvs=1.0),
        "mortar": {"inputs": {"base_color": {"image": "mortar_a"}, "geometry_normal": {"image": "mortar_n"}, "specular_roughness": 0.85}},
        "grime": {"inputs": {"base_color": [0.035, 0.032, 0.03], "specular_roughness": 0.25}},
        "plinth": surf_mat("stone_a", "stone_n", "stone_r", ns=0.8, uvs=1.5),
        "iron": {"inputs": {"base_color": {"image": "iron_a"}, "geometry_normal": {"image": "iron_n"},
                            "specular_roughness": {"image": "iron_r"}, "coat_weight": 0.3, "coat_roughness": 0.25}},
        "lampglass": {"inputs": {"transmission_weight": 1.0, "geometry_thin_walled": True, "specular_roughness": 0.08,
                                 "transmission_color": [0.92, 0.9, 0.82], "base_color": [1, 1, 1]}},
        "mantle": {"inputs": {"base_color": [0.85, 0.8, 0.7], "specular_roughness": 0.9, "emission_luminance": 0.0,
                              "emission_color": [1.0, 0.62, 0.28]}},
        "aged_brass": {"inputs": {"base_color": [0.75, 0.55, 0.28], "base_metalness": 1.0, "specular_roughness": 0.35}},
        "pipe": {"inputs": {"base_color": [0.04, 0.045, 0.045], "specular_roughness": 0.35, "coat_weight": 0.4,
                            "coat_roughness": 0.2}},
        "wood": surf_mat("wood_a", "wood_n", "wood_r", ns=1.0, amix=1.0, uvs=1.0),
        "frame": {"inputs": {"base_color": [0.12, 0.13, 0.12], "specular_roughness": 0.6}},
        "winglass": {"inputs": {"base_color": [0.01, 0.012, 0.015], "specular_roughness": 0.06, "specular_weight": 1.0}},
        "sill": {"inputs": {"base_color": [0.3, 0.29, 0.27], "specular_roughness": 0.7}},
        "room": {"inputs": {"base_color": [0.02, 0.018, 0.016], "specular_roughness": 0.9}},
        "puddle": {"inputs": {"base_color": [0.01, 0.01, 0.012], "specular_roughness": 0.02, "specular_ior": 1.33}},
        "cloth": {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": 0.8, "fuzz_weight": 0.5,
                             "geometry_thin_walled": True, "subsurface_weight": 0.3}},
        "line": {"inputs": {"base_color": [0.3, 0.28, 0.25], "specular_roughness": 0.7}},
        "darkstone": {"inputs": {"base_color": [0.05, 0.05, 0.055], "specular_roughness": 0.8}},
        "barrel": surf_mat("wood_a", "wood_n", "wood_r", ns=0.8),
        "hoop": {"inputs": {"base_color": [0.08, 0.06, 0.05], "base_metalness": 0.8, "specular_roughness": 0.55}},
        "door": surf_mat("wood_a", "wood_n", "wood_r", ns=0.6),
    }

    def mesh_node(name, m, mat, **kw):
        geo[name] = blob.mesh(name, m)
        n = {"type": "mesh", "name": name, "geometry": name, "materials": [mat]}
        n.update(kw); nodes.append(n)

    def inst_node(name, m, cols, mat):
        if not cols["T"]:
            return
        geo[name] = blob.mesh(name, m)
        attrs = {"TRANSLATION": blob.add(name + ".iT", np.array(cols["T"]), "vec3"),
                 "ROTATION": blob.add(name + ".iR", np.array(cols["R"]), "vec4"),
                 "SCALE": blob.add(name + ".iS", np.array(cols["S"]), "vec3"),
                 "TINT": blob.add(name + ".iC", np.array(cols["C"]), "vec3"),
                 "RO": blob.add(name + ".iRO", np.array(cols["RO"]), "f32")}
        nodes.append({"type": "mesh", "name": name, "geometry": name, "materials": [mat], "instances": {"attributes": attrs}})

    # ground: dark wet grime between the stones, cobbles instanced
    g = box((2 * SP.WALL_X, 0.02, SP.Z_NEAR - SP.Z_FAR)).xf(T(0, -0.0, (SP.Z_NEAR + SP.Z_FAR) / 2))
    mesh_node("grime", g, "grime")
    variants, cols, tops = SP.cobbles()
    for k, v in enumerate(variants):
        inst_node(f"cobble{k}", v, cols[k], "cobble")
    info["tops"] = tops
    info["hf"] = heightfield(variants, cols)
    for side in (-1, 1):
        bv, bc = SP.bricks(side)
        for k, v in enumerate(bv):
            inst_node(f"brick{'LR'[side > 0]}{k}", v, bc[k], "brick")
        for i, m in enumerate(SP.wall_backing(side)):
            mesh_node(f"mortar{'LR'[side > 0]}{i}", m, "mortar")
        mesh_node(f"plinth{'LR'[side > 0]}", SP.plinth(side), "plinth")
        frs, gls, sls, rms = [], [], [], []
        mesh_node(f"surround{'LR'[side > 0]}", merge([SP.surround(z0, z1, y0, y1, side) for (z0, z1, y0, y1) in SP.facade_openings(side)]), "plinth")
        for (z0, z1, y0, y1) in SP.facade_openings(side):
            if y0 <= 0.01:
                d, knob = SP.door(z0, z1, side)
                mesh_node(f"door{'LR'[side > 0]}{int(-z0 * 10)}", d, "door")
                mesh_node(f"knob{'LR'[side > 0]}{int(-z0 * 10)}", knob, "aged_brass")
                continue
            fr, gl, sl, rm = SP.window(z0, z1, y0, y1, side)
            frs.append(fr); gls.append(gl); sls.append(sl); rms.append(rm)
        mesh_node(f"wframe{'LR'[side > 0]}", merge(frs), "frame")
        mesh_node(f"wglass{'LR'[side > 0]}", merge(gls), "winglass")
        mesh_node(f"wsill{'LR'[side > 0]}", merge(sls), "sill")
        mesh_node(f"wroom{'LR'[side > 0]}", merge(rms), "room")
        mesh_node(f"roof{'LR'[side > 0]}", SP.roofline(side), "darkstone")
    L = SP.lamp()
    mesh_node("lamp_iron", L["iron"], "iron")
    # Workaround: a shadow ray cannot pass glass (vork 0.7.0 blocks direct light at transmissive surfaces), so the
    # lantern glass casts no shadow; otherwise the lamp's light could not get out and the sky would cast a solid
    # shadow of the panes. The mantle and the burner enclose the lamp's own lights: they are tagged so that
    # film.py leaves them out of those lights' shadows only, and they shadow every other light as usual.
    mesh_node("lamp_glass", L["glass"], "lampglass", visible_shadow=False)
    mesh_node("lamp_mantle", L["mantle"], "mantle", light_link_tags=["lantern_core"])
    mesh_node("lamp_brass", L["brass"], "aged_brass", light_link_tags=["lantern_core"])
    info["lamp"] = L
    pipe, brackets = SP.drainpipe()
    mesh_node("drainpipe", pipe, "pipe")
    info["brackets"] = brackets
    cm = SP.crate(np.zeros(3), 0.0, 1)
    geo["crate_a"] = blob.mesh("crate_a", cm)
    geo["crate_b"] = blob.mesh("crate_b", SP.crate(np.zeros(3), 0.0, 2))
    for i, (g_, pos, yaw) in enumerate((("crate_a", SP.CRATE_POS, 0.05), ("crate_b", CRATE1_BEFORE[0], CRATE1_BEFORE[1]),
                                        ("crate_a", np.array([1.15, 0, -5.3]), 0.3))):
        nodes.append({"type": "mesh", "name": f"crate{i}", "geometry": g_, "materials": ["wood"],
                      "translation": [float(x) for x in pos], "rotation": [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]})
    st, hp = SP.barrel(np.array([1.3, 0.0, -4.4]))
    mesh_node("barrel", st, "barrel"); mesh_node("barrel_hoops", hp, "hoop")
    for i, (cx, cz, r) in enumerate(((0.35, -1.6, 0.32), (-0.55, -4.2, 0.45), (0.6, -6.5, 0.5), (-0.2, 0.6, 0.3), (-0.45, -3.5, 0.28),
                                         (0.9, -3.9, 0.35), (-0.9, -8.5, 0.55), (0.3, -11.0, 0.6), (-1.2, -1.0, 0.25))):
        mesh_node(f"puddle{i}", SP.puddle(cx, cz, r, i), "puddle")
    ln, cl = SP.washing_line()
    mesh_node("line", ln, "line"); mesh_node("cloth", cl, "cloth")
    mesh_node("farstreet", SP.far_street(), "darkstone")
    # ---- dressing: a lived-in alley
    import dressing as DR
    imgs.update(DR.poster_images(os.path.join(BUILD, 'tex')))
    mats["vc"] = {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": {"attribute": "ROUGH"}}}
    mats["vcmetal"] = {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": {"attribute": "ROUGH"}, "base_metalness": 0.7}}
    mats["leaf"] = {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": 0.5, "subsurface_weight": 0.3,
                               "subsurface_color": [0.2, 0.4, 0.1], "geometry_thin_walled": True}}
    mats["sign"] = {"inputs": {"base_color": {"image": "sign_c"}, "specular_roughness": 0.6}}
    mats["litwin"] = {"inputs": {"base_color": [0.4, 0.3, 0.2], "emission_luminance": 1.6, "emission_color": [1.0, 0.62, 0.3],
                                 "specular_roughness": 0.9}}
    mats["farlit"] = {"inputs": {"base_color": [0.1, 0.1, 0.1], "emission_luminance": 3.0, "emission_color": [1.0, 0.75, 0.45]}}
    for nm in ("poster1", "poster2", "poster3", "poster4"):
        mats[nm] = {"inputs": {"base_color": {"image": nm + "_c"}, "geometry_opacity": {"image": nm + "_o"}, "alpha_cutoff": 0.5,
                               "specular_roughness": 0.75, "geometry_thin_walled": True}}
    mats["plastermat"] = surf_mat("stone_a", "mortar_n", "stone_r", tint="COLOR_0", rattr="ROUGH", ns=1.5, amix=0.6, uvs=1.2)
    mesh_node("plaster", DR.plaster_patches(), "plastermat")
    for i, (nm, m) in enumerate(DR.posters()):
        mesh_node(f"poster{i}", m, nm)
    mesh_node("sign", DR.sign(), "sign")
    DR.ghost_sign_image(os.path.join(BUILD, 'tex'))
    imgs["ghost_c"] = {"file": "tex/ghost_c.png"}; imgs["ghost_o"] = {"file": "tex/ghost_o.png", "color_space": "Non-Color"}
    mats["ghost"] = {"inputs": {"base_color": {"image": "ghost_c"}, "geometry_opacity": {"image": "ghost_o"}, "specular_roughness": 0.9,
                                "geometry_thin_walled": True}}
    mesh_node("ghostsign", DR.ghost_sign(), "ghost")
    mesh_node("shutters", DR.shutters(), "vc")
    mesh_node("wires", DR.wires(), "vc")
    l2, c2 = DR.laundry_line2()
    mesh_node("line2", l2, "line"); mesh_node("cloth2", c2, "cloth")
    mesh_node("bins", merge([DR.dustbin(np.array([1.38, 0.0, -2.0]), 0.0, 0), DR.dustbin(np.array([1.36, 0.0, -2.55]), 0.0, 2.1)]), "vcmetal")
    mesh_node("bicycle", DR.bicycle(np.array([-1.5, 0.0, -6.2]), math.pi / 2), "vc")
    pots, leaves = DR.flower_pots(1, -4.6, -3.6, 1.47)
    mesh_node("pots", pots, "vc"); mesh_node("leaves", leaves, "leaf")
    b1, b2 = DR.cat_bowl(np.array([1.45, 0.0, -1.62]))
    mesh_node("bowl", b1, "vc"); mesh_node("milk", b2, "vc")
    bl, ms = DR.weeds(tops)
    mesh_node("weeds", bl, "leaf"); mesh_node("moss", ms, "vc")
    mesh_node("drainpipe2", DR.drainpipe2(), "vc")
    lw = DR.lit_windows()
    mesh_node("litwindows", lw, "litwin")
    fl, fg = DR.far_street_detail()
    mesh_node("farlit", fl, "farlit"); mesh_node("farglass", fg, "winglass")
    blob.write(os.path.join(BUILD, "set.bin"))
    return geo, mats, imgs, nodes, info, blob.buffers


# ------------------------------------------------------------------ characters
ROBOT_MATS = {
    "enamel": {"inputs": {"base_color": {"image": "pip_a"}, "specular_roughness": {"image": "pip_r"},
                          "base_metalness": {"image": "pip_m"}, "coat_weight": 0.6, "coat_roughness": 0.12}},
    "enamel_hand": {"inputs": {"base_color": [0.55, 0.26, 0.05], "specular_roughness": 0.38, "coat_weight": 0.5,
                               "coat_roughness": 0.15}},
    "copper": {"inputs": {"base_color": [0.78, 0.42, 0.28], "base_metalness": 1.0, "specular_roughness": 0.32}},
    "brass": {"inputs": {"base_color": [0.8, 0.6, 0.3], "base_metalness": 1.0, "specular_roughness": 0.22}},
    "brass_dark": {"inputs": {"base_color": [0.45, 0.33, 0.18], "base_metalness": 1.0, "specular_roughness": 0.4}},
    "reflector": {"inputs": {"base_color": [0.92, 0.8, 0.6], "base_metalness": 1.0, "specular_roughness": 0.12}},
    "eyeglass": {"inputs": {"transmission_weight": 1.0, "geometry_thin_walled": True, "specular_roughness": 0.02,
                            "transmission_color": [0.98, 0.97, 0.94]}},
    "flame": {"inputs": {"base_color": [0.0, 0.0, 0.0], "emission_luminance": 3.0, "emission_color": {"attribute": "COLOR_0"},
                         "specular_weight": 0.0, "geometry_opacity": 0.85}},
    "flamecore": {"inputs": {"base_color": [1, 0.95, 0.85], "emission_luminance": 6.0, "emission_color": [1.0, 0.85, 0.6]}},
    "steel": {"inputs": {"base_color": [0.5, 0.5, 0.52], "base_metalness": 1.0, "specular_roughness": 0.3}},
    "steel_dark": {"inputs": {"base_color": [0.18, 0.18, 0.19], "base_metalness": 1.0, "specular_roughness": 0.35}},
    "chrome": {"inputs": {"base_color": [0.8, 0.8, 0.82], "base_metalness": 1.0, "specular_roughness": 0.12}},
    "lidmetal": {"inputs": {"base_color": [0.72, 0.52, 0.26], "base_metalness": 1.0, "specular_roughness": 0.28}},
    "rubber": {"inputs": {"base_color": [0.03, 0.03, 0.03], "specular_roughness": 0.7}},
    "moth_fuzz": {"inputs": {"base_color": [0.5, 0.42, 0.32], "specular_roughness": 0.8, "fuzz_weight": 1.0,
                             "fuzz_color": [0.9, 0.82, 0.68], "fuzz_roughness": 0.6}},
    "moth_wing": {"inputs": {"base_color": {"image": "moth_wing"}, "specular_roughness": 0.65, "geometry_thin_walled": True,
                             "subsurface_weight": 0.5, "subsurface_color": [0.85, 0.7, 0.5], "fuzz_weight": 0.6,
                             "fuzz_color": [0.9, 0.85, 0.75]}},
    "moth_eye": {"inputs": {"base_color": [0.02, 0.015, 0.01], "specular_roughness": 0.15}},
    "moth_ant": {"inputs": {"base_color": [0.35, 0.28, 0.2], "specular_roughness": 0.6}},
}


def build_characters():
    blob = Blob("parts.bin")
    geo = {}
    parts = RB.build_parts()
    for name, (m, mat) in parts.items():
        key = "pip_" + name.rstrip("LR") if name[-1] in "LR" and name[:-1] in LIMBS else "pip_" + name
        if key not in geo:
            geo[key] = blob.mesh(key, m)
    mp = MO.body_parts()
    geo["moth_fuzz"] = blob.mesh("moth_fuzz", mp["fuzz"])
    geo["moth_eyes"] = blob.mesh("moth_eyes", mp["eyes"])
    geo["moth_ant"] = blob.mesh("moth_ant", mp["ant"])
    geo["moth_wingL"] = blob.mesh("moth_wingL", MO.wing_mesh(1))
    geo["moth_wingR"] = blob.mesh("moth_wingR", MO.wing_mesh(-1))
    # beads of rain on Pip (body shell and glass dome), the mouse
    import rain as RN, mouse as MS
    rng = np.random.default_rng(77)
    parts["beads"] = (RN.beads_mesh(rng, "body", 90, 0.0012, 0.003), "bead")
    parts["dbeads"] = (RN.beads_mesh(rng, "eye", 16), "bead")
    geo["pip_beads"] = blob.mesh("pip_beads", parts["beads"][0])
    geo["pip_dbeads"] = blob.mesh("pip_dbeads", parts["dbeads"][0])
    for k, (m, mat) in MS.parts().items():
        geo["mouse_" + k] = blob.mesh("mouse_" + k, m)
    for k, (P, Wd, cnt, C) in MS.fur_parts(np.random.default_rng(31)).items():
        nm = "mouse_" + k
        geo[nm] = {"topology": "curves",
                   "attributes": {"POSITION": blob.add(nm + ".P", P, "vec3"), "COLOR_0": blob.add(nm + ".C", C, "vec3")},
                   "widths": blob.add(nm + ".W", Wd, "f32"), "curve_vertex_counts": blob.add(nm + ".K", cnt, "u32")}
    blob.write(os.path.join(BUILD, "parts.bin"))
    imgs = TX.write_robot(os.path.join(BUILD, 'tex'))
    return geo, parts, imgs, blob.buffers


def _extra_mats():
    import rain as RN, mouse as MS
    ROBOT_MATS.update(RN.MATS); ROBOT_MATS.update(MS.MATS)


_extra_mats()


def geom_key(name):
    base = name[:-1] if name[-1] in "LR" and name[:-1] in LIMBS else name
    return "pip_" + base


def decompose(m):
    t = m[:3, 3].copy()
    sx = np.linalg.norm(m[:3, 0]); sy = np.linalg.norm(m[:3, 1]); sz = np.linalg.norm(m[:3, 2])
    r = m[:3, :3] / np.array([sx, sy, sz])
    return t, A.quat(r), np.array([sx, sy, sz])


def track_keys(times, mats):
    """mats: list of 4x4 -> translation/rotation/scale key lists, quaternion sign-continuous."""
    T_, R_, S_ = [], [], []
    prev = None
    for t, m in zip(times, mats):
        tr, q, s = decompose(m)
        if prev is not None and np.dot(prev, q) < 0:
            q = -q
        prev = q
        T_.append([round(t, 6), [round(float(x), 6) for x in tr]])
        R_.append([round(t, 6), [round(float(x), 7) for x in q]])
        S_.append([round(t, 6), [round(float(x), 6) for x in s]])
    return T_, R_, S_


def is_static(keys, tol=1e-6):
    v = np.array([k[1] for k in keys])
    return np.ptp(v, axis=0).max() < tol


def heightfield(variants, cols, x0=-1.7, x1=1.7, z0=-5.0, z1=1.0, cell=0.004):
    """Max cobble height on a grid (splatting every transformed vertex). For the contact audit and foot placement."""
    nx = int((x1 - x0) / cell) + 1; nz = int((z1 - z0) / cell) + 1
    H = np.zeros((nz, nx), np.float32)
    for k, v in enumerate(variants):
        c = cols[k]
        if not c["T"]:
            continue
        Tt = np.array(c["T"]); Rq = np.array(c["R"]); Ss = np.array(c["S"])
        sel = (Tt[:, 2] > z0 - 0.1) & (Tt[:, 2] < z1 + 0.1)
        P = v.p.astype(np.float64)
        for t, q, sc in zip(Tt[sel], Rq[sel], Ss[sel]):
            x, y, z, w = q
            Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            W = (P * sc) @ Rm.T + t
            ix = np.clip(((W[:, 0] - x0) / cell).astype(int), 0, nx - 1)
            iz = np.clip(((W[:, 2] - z0) / cell).astype(int), 0, nz - 1)
            np.maximum.at(H, (iz, ix), W[:, 1].astype(np.float32))
    # fill holes (cells no vertex hit) with a 3x3 max then keep the larger
    Hp = np.pad(H, 1, mode="edge")
    m = np.max(np.stack([Hp[i:i + nz, j:j + nx] for i in range(3) for j in range(3)]), 0)
    H = np.where(H <= 0, m, H)
    return {"H": H, "x0": x0, "z0": z0, "cell": cell}


def ground_h(hf, x, z, r=0.0):
    """Max ground height in a disc of radius r around (x, z)."""
    c = hf["cell"]; H = hf["H"]
    ix = (x - hf["x0"]) / c; iz = (z - hf["z0"]) / c
    k = int(math.ceil(r / c))
    a0 = int(np.clip(round(iz) - k, 0, H.shape[0] - 1)); a1 = int(np.clip(round(iz) + k + 1, 1, H.shape[0]))
    b0 = int(np.clip(round(ix) - k, 0, H.shape[1] - 1)); b1 = int(np.clip(round(ix) + k + 1, 1, H.shape[1]))
    return float(H[a0:a1, b0:b1].max())
