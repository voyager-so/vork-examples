"""The "Fold" set: a sunlit oak desk against a plaster wall with an open casement window.

World: metres, Y up, desk top at y = 0, back wall's inner face at z = -0.42.

    add_set(scene, scene_dir) -> facts      appends set nodes and resources to a vork v2 scene dict
    paper_material(front=None, back=None)   material JSON for the washi program (programs/paper.slang)

The set adds no camera and no paper. Resource paths are relative to scene_dir. Buffers go to
scene_dir/set.bin; programs are expected in scene_dir/programs and textures in scene_dir/textures.

Assets (CC0, Poly Haven): ninomaru_teien_4k.hdr (Greg Zaal), oak_veneer_01 4k (Jenelle van Heerden).
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

# ------------------------------------------------------------------ fixed layout
DESK = {"x": (-0.80, 0.80), "z": (-0.418, 0.42), "top_y": 0.0, "thickness": 0.032}
FLOOR_Y = -0.74
CEIL_Y = 1.70
WALL_Z_IN, WALL_Z_OUT = -0.42, -0.58           # back wall faces
ROOM_X = (-1.5, 1.7)
ROOM_FRONT_Z = 2.8
HOLE = {"x": (-0.44, 0.44), "y": (0.012, 0.79)}  # rough opening in the wall
FRAME_W = 0.04                                   # casing width inside the hole
CLEAR = {"x": (-0.40, 0.40), "y": (0.06, 0.75)}  # clear glass/air opening inside the frame
FRAME_Z = (-0.58, -0.52)                         # casing depth
SASH = {"width": 0.40, "height": 0.69, "depth": 0.035, "stile": 0.04, "rail": 0.045, "bottom_rail": 0.06,
        "muntin": 0.014}

SUN_ELEVATION = math.radians(18.0)
SUN_AZIMUTH = math.radians(22.0)   # from straight out of the window (-Z) toward the left (-X)
SUN_IRRADIANCE = 12.0              # W/m^2 in vork's scene-linear units
SUN_COLOR = [1.0, 0.80, 0.60]
SUN_ANGLE = 0.0093                 # real solar disc
HDRI_SUN_U = 0.5985                # measured: brightest texel of ninomaru_teien_4k.hdr (u, v=0.3904 -> 19.7 deg)

PAPER_FRONT = [0.45, 0.022, 0.010]
PAPER_BACK = [0.80, 0.70, 0.54]
PAPER_GLOW = [0.85, 0.16, 0.05]


def sun_direction(elevation=SUN_ELEVATION, azimuth=SUN_AZIMUTH):
    """Unit vector from the scene toward the sun."""
    ce = math.cos(elevation)
    return [-math.sin(azimuth) * ce, math.sin(elevation), -math.cos(azimuth) * ce]


def paper_material(front=None, back=None, **inputs) -> dict:
    """Material JSON for the washi sheet. front/back are linear RGB; extra keyword inputs pass through
    (glow_color, translucency, transmission_bias, fibre_strength, fibre_size, roughness, sheen,
    sheet_size, bump_height, seed)."""
    ins = {"front_color": list(front or PAPER_FRONT), "back_color": list(back or PAPER_BACK)}
    ins.update(inputs)
    return {"program": "paper", "inputs": ins}


# ------------------------------------------------------------------ small helpers
def _q_axis(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(ang / 2)
    return [float(a[0] * s), float(a[1] * s), float(a[2] * s), float(math.cos(ang / 2))]


def _q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def _r(v, n=5):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, n) for x in v]
    return round(float(v), n)


def _box(name, lo, hi, material, **extra):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    node = {"type": "mesh", "name": name, "translation": _r((lo + hi) / 2),
            "geometry": {"std": "box", "size": _r(hi - lo)}, "materials": [material]}
    node.update(extra)
    return node


class _Bin:
    """Packs buffers into one little-endian file with offsets."""

    def __init__(self, scene, scene_dir, filename="set.bin"):
        self.scene, self.path, self.file = scene, pathlib.Path(scene_dir) / filename, filename
        self.chunks, self.size = [], 0

    def add(self, name, typ, arr):
        dt = {"f32": np.float32, "vec2": np.float32, "vec3": np.float32, "vec4": np.float32, "u32": np.uint32}[typ]
        comps = {"f32": 1, "u32": 1, "vec2": 2, "vec3": 3, "vec4": 4}[typ]
        data = np.ascontiguousarray(np.asarray(arr), dtype=dt).tobytes()
        self.scene.setdefault("buffers", {})[name] = {"type": typ, "file": self.file, "offset": self.size,
                                                       "count": len(data) // (4 * comps)}
        self.chunks.append(data)
        self.size += len(data)
        return name

    def write(self):
        self.path.write_bytes(b"".join(self.chunks))


# ------------------------------------------------------------------ pieces
def _materials(scene):
    M = scene.setdefault("materials", {})
    P = scene.setdefault("programs", {})
    I = scene.setdefault("images", {})
    P["paper"] = {"file": "programs/paper.slang"}
    P["set_sky"] = {"file": "programs/sky.slang"}
    P["set_wood"] = {"file": "programs/wood.slang"}
    P["set_plaster"] = {"file": "programs/plaster.slang"}
    P["set_dust"] = {"file": "programs/dust.slang"}
    I["set_sky"] = {"file": "textures/ninomaru_teien_4k.hdr"}
    I["set_oak_color"] = {"file": "textures/oak_veneer_01_diff_4k.jpg"}
    I["set_oak_rough"] = {"file": "textures/oak_veneer_01_rough_4k.jpg", "color_space": "Non-Color"}
    I["set_oak_normal"] = {"file": "textures/oak_veneer_01_nor_gl_4k.jpg", "color_space": "Non-Color"}

    def wood(**ins):
        base = {"color": {"image": "set_oak_color"}, "roughness": {"image": "set_oak_rough"},
                "normal": {"image": "set_oak_normal"}}
        base.update(ins)
        return {"program": "set_wood", "inputs": base}

    M["set_desk"] = wood(tint=[1.0, 0.93, 0.85], coat_weight=0.45, coat_roughness=0.22)
    M["set_sill"] = wood(tint=[0.95, 0.9, 0.82], offset=[0.37, 0.11], coat_weight=0.6, coat_roughness=0.12)
    M["set_floor"] = wood(tint=[0.55, 0.43, 0.34], tile=1.3, grain_along_z=True, offset=[0.2, 0.5],
                          coat_weight=0.35, coat_roughness=0.25)
    M["set_wall"] = {"program": "set_plaster", "inputs": {"color": [0.80, 0.75, 0.67]}}
    M["set_ceiling"] = {"program": "set_plaster", "inputs": {"color": [0.78, 0.76, 0.72], "bump_height": 0.0}}
    M["set_frame"] = {"inputs": {"base_color": [0.80, 0.79, 0.75], "specular_roughness": 0.32}}
    M["set_glass"] = {"inputs": {"transmission_weight": 1.0, "geometry_thin_walled": True,
                                 "specular_roughness": 0.0, "base_color": [1, 1, 1]}}
    M["set_stone"] = {"inputs": {"base_color": [0.50, 0.47, 0.42], "specular_roughness": 0.75}}
    M["set_legs"] = wood(tint=[0.9, 0.82, 0.72], grain_along_z=False, coat_weight=0.4)
    M["set_glaze"] = {"inputs": {"base_color": [0.50, 0.56, 0.53], "specular_roughness": 0.25,
                                 "coat_weight": 1.0, "coat_roughness": 0.04}}
    M["set_clay"] = {"inputs": {"base_color": [0.42, 0.33, 0.25], "specular_roughness": 0.85}}
    M["set_tea"] = {"inputs": {"base_color": [0.11, 0.05, 0.012], "specular_roughness": 0.02}}
    M["set_pencil_paint"] = {"inputs": {"base_color": [0.025, 0.10, 0.05], "specular_roughness": 0.28,
                                        "coat_weight": 0.6, "coat_roughness": 0.08}}
    M["set_pencil_wood"] = {"inputs": {"base_color": [0.62, 0.44, 0.28], "specular_roughness": 0.7}}
    M["set_graphite"] = {"inputs": {"base_color": [0.05, 0.05, 0.055], "base_metalness": 0.6,
                                    "specular_roughness": 0.35}}
    M["set_gold"] = {"inputs": {"base_color": [0.85, 0.66, 0.35], "base_metalness": 1.0,
                                "specular_roughness": 0.3}}


def _room(nodes):
    x0, x1 = ROOM_X
    t = 0.1
    # Back wall with the rough opening cut out of it (four boxes).
    hx0, hx1 = HOLE["x"]
    hy0, hy1 = HOLE["y"]
    zi, zo = WALL_Z_IN, WALL_Z_OUT
    nodes += [
        _box("set_wall_left", [x0, FLOOR_Y, zo], [hx0, CEIL_Y, zi], "set_wall"),
        _box("set_wall_right", [hx1, FLOOR_Y, zo], [x1, CEIL_Y, zi], "set_wall"),
        _box("set_wall_below", [hx0, FLOOR_Y, zo], [hx1, hy0, zi], "set_wall"),
        _box("set_wall_above", [hx0, hy1, zo], [hx1, CEIL_Y, zi], "set_wall"),
        _box("set_wall_side_left", [x0 - t, FLOOR_Y, zi], [x0, CEIL_Y, ROOM_FRONT_Z], "set_wall"),
        _box("set_wall_side_right", [x1, FLOOR_Y, zi], [x1 + t, CEIL_Y, ROOM_FRONT_Z], "set_wall"),
        _box("set_wall_front", [x0 - t, FLOOR_Y, ROOM_FRONT_Z], [x1 + t, CEIL_Y, ROOM_FRONT_Z + t], "set_wall"),
        _box("set_floor", [x0, FLOOR_Y - t, zi], [x1, FLOOR_Y, ROOM_FRONT_Z], "set_floor"),
        _box("set_ceiling", [x0, CEIL_Y, zi], [x1, CEIL_Y + t, ROOM_FRONT_Z], "set_ceiling"),
        # A skirting board along the back wall.
        _box("set_skirting", [x0, FLOOR_Y, zi], [x1, FLOOR_Y + 0.09, zi + 0.015], "set_frame"),
    ]


def _window(nodes, sash_left_deg, sash_right_deg):
    hx0, hx1 = HOLE["x"]
    hy0, hy1 = HOLE["y"]
    cx0, cx1 = CLEAR["x"]
    cy0, cy1 = CLEAR["y"]
    fz0, fz1 = FRAME_Z
    # Interior window board (oak) and the exterior stone sill.
    nodes.append(_box("set_window_board", [hx0 - 0.06, hy0, fz1], [hx1 + 0.06, 0.030, -0.395], "set_sill"))
    nodes.append(_box("set_outer_sill", [hx0 - 0.04, -0.03, -0.66], [hx1 + 0.04, 0.026, fz0 + 0.002], "set_stone"))
    # Casing lining the opening.
    nodes += [
        _box("set_casing_left", [hx0, 0.030, fz0], [cx0, hy1, fz1], "set_frame"),
        _box("set_casing_right", [cx1, 0.030, fz0], [hx1, hy1, fz1], "set_frame"),
        _box("set_casing_head", [cx0, cy1, fz0], [cx1, hy1, fz1], "set_frame"),
        _box("set_casing_sill", [cx0, 0.030, fz0], [cx1, cy0, fz1], "set_frame"),
    ]
    S = SASH
    w, h, d = S["width"], S["height"], S["depth"]

    def sash(name, sign, deg):
        # Local frame: hinge at the origin, sash spans x in [0, sign*w], y in [0, h], z in [-d, 0].
        kids = []
        def b(n, lo, hi, mat="set_frame", **ex):
            lo = [lo[0] * sign, lo[1], lo[2]]
            hi = [hi[0] * sign, hi[1], hi[2]]
            lo2 = np.minimum(lo, hi)
            hi2 = np.maximum(lo, hi)
            kids.append(_box(f"{name}_{n}", lo2, hi2, mat, **ex))
        st, rl, br, mu = S["stile"], S["rail"], S["bottom_rail"], S["muntin"]
        b("stile_hinge", [0, 0, -d], [st, h, 0])
        b("stile_free", [w - st, 0, -d], [w, h, 0])
        b("rail_bottom", [st, 0, -d], [w - st, br, 0])
        b("rail_top", [st, h - rl, -d], [w - st, h, 0])
        gx0, gx1, gy0, gy1 = st, w - st, br, h - rl
        mz0, mz1 = -d * 0.5 - 0.01, -d * 0.5 + 0.01
        # One horizontal glazing bar: keeps bar shadows off the desk around the origin.
        ym = gy0 + (gy1 - gy0) * 0.5
        b("muntin_h", [gx0, ym - mu / 2, mz0], [gx1, ym + mu / 2, mz1])
        # Glass: one thin-walled pane in the sash's mid plane, seen from both sides.
        gw, gh = gx1 - gx0, gy1 - gy0
        kids.append({"type": "mesh", "name": f"{name}_glass",
                     "translation": _r([sign * (gx0 + gx1) / 2, (gy0 + gy1) / 2, -d * 0.5]),
                     "rotation": _q_axis([1, 0, 0], math.pi / 2),
                     "geometry": {"std": "grid", "size": _r([gw, gh])}, "materials": ["set_glass"]})
        ang = math.radians(deg) * sign
        hinge = [cx0 if sign > 0 else cx1, cy0, fz0]
        return {"type": "node", "name": name, "translation": _r(hinge), "rotation": _r(_q_axis([0, 1, 0], ang), 6),
                "children": kids}

    nodes.append(sash("set_sash_left", +1, sash_left_deg))
    nodes.append(sash("set_sash_right", -1, sash_right_deg))
    S2 = {}
    for nm, sign, deg in (("left", 1, sash_left_deg), ("right", -1, sash_right_deg)):
        a = math.radians(deg)
        hx = cx0 if sign > 0 else cx1
        S2[nm] = {"hinge": _r([hx, cy0, fz0]), "open_deg": deg,
                  "free_edge_xz": _r([hx + sign * w * math.cos(a), fz0 - w * math.sin(a)])}
    return S2


def _desk(nodes):
    (x0, x1), (z0, z1) = DESK["x"], DESK["z"]
    th = DESK["thickness"]
    nodes.append({"type": "mesh", "name": "set_desk_top", "translation": _r([(x0 + x1) / 2, -th / 2, (z0 + z1) / 2]),
                  "geometry": {"std": "rounded_box", "size": _r([x1 - x0, th, z1 - z0]), "radius": 0.004,
                               "segments": 4},
                  "materials": ["set_desk"]})
    leg = 0.045
    for i, (lx, lz) in enumerate([(x0 + 0.05, z0 + 0.05), (x1 - 0.05, z0 + 0.05), (x0 + 0.05, z1 - 0.05),
                                  (x1 - 0.05, z1 - 0.05)]):
        nodes.append(_box(f"set_desk_leg{i}", [lx - leg / 2, FLOOR_Y, lz - leg / 2], [lx + leg / 2, -th, lz + leg / 2],
                          "set_legs"))
    nodes.append(_box("set_desk_apron_front", [x0 + 0.03, -th - 0.09, z1 - 0.07], [x1 - 0.03, -th, z1 - 0.05],
                      "set_legs"))


def _props(nodes):
    facts = {}
    # Yunomi (handle-less tea cup), back right in the sun.
    cup_at = [0.33, 0.0, -0.24]
    prof = [[0, 0.004], [0.021, 0.004], [0.022, 0.0], [0.0255, 0.0], [0.027, 0.007], [0.0325, 0.074],
            [0.0332, 0.079], [0.0322, 0.0805], [0.0308, 0.0785], [0.0302, 0.074], [0.0252, 0.013], [0.012, 0.0105],
            [0, 0.0102]]
    nodes.append({"type": "mesh", "name": "set_cup", "translation": cup_at,
                  "geometry": {"std": "revolve", "profile": prof, "segments": 64}, "materials": ["set_glaze"]})
    # Tea surface touching the cup's inner wall (no air gap).
    ty = 0.062
    r_in = 0.0252 + (0.0302 - 0.0252) * (ty - 0.013) / (0.074 - 0.013)
    nodes.append({"type": "mesh", "name": "set_tea", "translation": _r([cup_at[0], ty, cup_at[2]]),
                  "geometry": {"std": "cylinder", "radius": _r(r_in + 0.0004), "height": 0.002, "segments": 64},
                  "materials": ["set_tea"]})
    facts["cup"] = {"center": cup_at, "radius": 0.034, "height": 0.081}

    # Pencil (hexagonal, dark green), front right, lying on a flat face.
    r = 0.0036
    L = 0.155
    yaw = math.radians(-32)
    q_lay = _q_mul(_q_axis([0, 0, 1], -math.pi / 2), _q_axis([0, 1, 0], math.pi / 6))  # local +Y -> world +X
    q = _q_mul(_q_axis([0, 1, 0], yaw), q_lay)
    pencil_at = [0.25, r * math.cos(math.pi / 6), 0.17]
    kids = [
        {"type": "mesh", "name": "set_pencil_body", "translation": [0, 0, 0],
         "geometry": {"std": "cylinder", "radius": r, "height": L, "segments": 6}, "materials": ["set_pencil_paint"]},
        {"type": "mesh", "name": "set_pencil_cone", "translation": [0, L / 2 + 0.009, 0],
         "geometry": {"std": "cone", "radius": r * 0.97, "height": 0.018, "segments": 24},
         "materials": ["set_pencil_wood"]},
        {"type": "mesh", "name": "set_pencil_tip", "translation": [0, L / 2 + 0.0145, 0],
         "geometry": {"std": "cone", "radius": 0.0012, "height": 0.007, "segments": 16},
         "materials": ["set_graphite"]},
        {"type": "mesh", "name": "set_pencil_band", "translation": [0, -L / 2 + 0.004, 0],
         "geometry": {"std": "cylinder", "radius": r * 1.02, "height": 0.0015, "segments": 6},
         "materials": ["set_gold"]},
    ]
    nodes.append({"type": "node", "name": "set_pencil", "translation": _r(pencil_at), "rotation": _r(q, 6),
                  "children": kids})
    facts["pencil"] = {"center": _r(pencil_at), "length": L + 0.018}

    # A small stack of washi sheets, back left in the shade edge.
    stack_at = np.array([-0.34, 0.0, -0.20])
    cols = [([0.03, 0.06, 0.20], [0.78, 0.74, 0.66]), ([0.25, 0.40, 0.13], [0.80, 0.76, 0.66]),
            ([0.72, 0.42, 0.06], [0.82, 0.76, 0.64]), ([0.75, 0.30, 0.34], [0.82, 0.74, 0.68]),
            ([0.82, 0.75, 0.62], [0.82, 0.75, 0.62]), (PAPER_FRONT, PAPER_BACK)]
    rng = np.random.default_rng(7)
    th = 0.00045
    for k, (fc, bc) in enumerate(cols):
        yaw = math.radians(rng.uniform(-7, 7))
        off = rng.uniform(-0.004, 0.004, 2)
        mat = f"set_washi_{k}"
        nodes.append({"type": "mesh", "name": f"set_stack_{k}",
                      "translation": _r(stack_at + [off[0], th * (k + 0.5), off[1]], 6),
                      "rotation": _r(_q_axis([0, 1, 0], yaw), 6),
                      "geometry": {"std": "box", "size": [0.15, th * 0.92, 0.15]}, "materials": [mat]})
        facts.setdefault("_stack_mats", []).append((mat, fc, bc, k))
    facts["washi_stack"] = {"center": _r(stack_at), "size": [0.15, th * len(cols), 0.15]}
    return facts


def _in_beam(p, s):
    """True if the sun reaches point p through the clear opening (ignores sash bars)."""
    if p[2] <= WALL_Z_IN:
        return False
    for zplane in (WALL_Z_IN, WALL_Z_OUT):
        t = (zplane - p[2]) / s[2]
        q = p + t * s
        if not (CLEAR["x"][0] < q[0] < CLEAR["x"][1] and CLEAR["y"][0] < q[1] < CLEAR["y"][1]):
            return False
    return True


def _dust(scene, nodes, B, count, s, seed=11):
    rng = np.random.default_rng(seed)
    s = np.asarray(s)
    lo = np.array([-0.6, 0.004, -0.40])
    hi = np.array([0.75, 0.55, 0.55])
    keep_out = np.array([0.0, 0.07, 0.0])
    P = []
    n_beam = int(count * 0.85)
    tries = 0
    while len(P) < count and tries < count * 200:
        tries += 1
        p = lo + rng.random(3) * (hi - lo)
        if np.linalg.norm(p - keep_out) < 0.10:
            continue
        beam = _in_beam(p, s)
        if len(P) < n_beam and not beam:
            continue
        P.append(p)
    P = np.array(P)
    widths = np.clip(rng.lognormal(math.log(0.00032), 0.35, len(P)), 0.00015, 0.0008)
    seeds = rng.random(len(P)).astype(np.float32)
    scene.setdefault("geometry", {})["set_dust"] = {
        "topology": "points",
        "attributes": {"POSITION": B.add("set_dust_P", "vec3", P), "seed": B.add("set_dust_seed", "f32", seeds)},
        "widths": B.add("set_dust_W", "f32", widths)}
    scene.setdefault("materials", {})["set_dust"] = {"program": "set_dust", "inputs": {"seed": {"attribute": "seed"}}}
    nodes.append({"type": "mesh", "name": "set_dust", "geometry": "set_dust", "materials": ["set_dust"],
                  "visible_shadow": False})
    return {"count": int(len(P)), "region": [_r(lo), _r(hi)]}


# ------------------------------------------------------------------ public
def add_set(scene: dict, scene_dir: pathlib.Path, *, dust_count: int = 2200, sash_left_deg: float = 45.0,
            sash_right_deg: float = 105.0, sun_irradiance: float = SUN_IRRADIANCE, sky_energy: float = 1.3, sky_camera_gain: float = 1.0, fill_energy: float = 18.0) -> dict:
    """Append the set to `scene` (a vork v2 scene dict) and return facts for aiming shots."""
    scene_dir = pathlib.Path(scene_dir)
    scene.setdefault("version", 2)
    scene.setdefault("nodes", [])
    _materials(scene)
    B = _Bin(scene, scene_dir)
    s = sun_direction()

    nodes = []
    _room(nodes)
    sashes = _window(nodes, sash_left_deg, sash_right_deg)
    _desk(nodes)
    pf = _props(nodes)
    for mat, fc, bc, k in pf.pop("_stack_mats"):
        scene["materials"][mat] = paper_material(fc, bc, seed=31 + k, fibre_strength=0.8)
    dust = _dust(scene, nodes, B, dust_count, s)
    B.write()

    # Lights: the HDR sky turned so its own sun sits behind our sun light, and the sun itself.
    psi_native = 2 * math.pi * (HDRI_SUN_U - 0.5)
    psi_world = math.atan2(s[2], s[0])
    yaw = psi_native - psi_world
    scene["materials"]["set_sky"] = {"program": "set_sky", "inputs": {"sky": {"image": "set_sky"}, "yaw": _r(yaw, 6),
                                                                      "clamp_max": 8.0,
                                                                      "camera_gain": sky_camera_gain}}
    lights = [
        {"type": "light", "name": "set_sky_light", "shape": "environment", "material": "set_sky",
         "energy": sky_energy},
        {"type": "light", "name": "set_sun", "shape": "sun", "angle": SUN_ANGLE, "energy": sun_irradiance,
         "color": SUN_COLOR, "translation": _r(np.asarray(s) * 20.0), "target": [0, 0, 0]},
        # Soft cool fill: daylight from a second window behind the cameras (never in shot).
        {"type": "light", "name": "set_fill", "shape": "rectangle", "size": 1.6, "size_y": 1.0,
         "energy": fill_energy, "color": [0.78, 0.86, 1.0], "translation": [0.1, 1.0, ROOM_FRONT_Z - 0.05],
         "target": [0.0, 0.1, -0.2]},
    ]
    scene["nodes"].append({"type": "node", "name": "set", "children": nodes + lights})

    return {
        "sun_direction": _r(s, 6),                      # unit vector toward the sun
        "sun_elevation_deg": math.degrees(SUN_ELEVATION),
        "sun_azimuth_deg_left_of_minus_z": math.degrees(SUN_AZIMUTH),
        "sun_light": "set_sun", "sky_light": "set_sky_light", "fill_light": "set_fill",
        "desk": {"x": DESK["x"], "z": DESK["z"], "top_y": 0.0},
        "wall": {"inner_z": WALL_Z_IN, "outer_z": WALL_Z_OUT},
        # Clear opening a crane can fly through (inside the casing), on the wall's inner and outer planes.
        "window_opening": {"x": CLEAR["x"], "y": CLEAR["y"], "z": [WALL_Z_IN, WALL_Z_OUT],
                           "center": [0.0, round((CLEAR["y"][0] + CLEAR["y"][1]) / 2, 4), WALL_Z_OUT]},
        "window_board_top_y": 0.030,
        "sashes": sashes,
        # Flight corridor: the left sash is ajar outside (x up to its free edge); keep the crane right of it.
        "flight_corridor_x_outside": [round(max(sashes["left"]["free_edge_xz"][0], CLEAR["x"][0]) + 0.03, 3),
                                      CLEAR["x"][1] - 0.03],
        "sunlit_left_edge_x_at_z0": round(sunlit_left_edge(0.0), 4),   # desk is sunlit for x greater than this
        "props": pf,
        "dust": dust,
        "room": {"x": ROOM_X, "floor_y": FLOOR_Y, "ceiling_y": CEIL_Y, "front_z": ROOM_FRONT_Z},
        "hdri_yaw": round(yaw, 6),
    }


def sunlit_left_edge(z: float) -> float:
    """x of the left jamb's shadow edge on the desk top at depth z (desk at x greater than this is sunlit)."""
    s = sun_direction()
    # The edge comes from the casing's outer left corner (x=-0.40, z=-0.58, any y above the desk).
    return CLEAR["x"][0] + (z - WALL_Z_OUT) * (s[0] / s[2])
