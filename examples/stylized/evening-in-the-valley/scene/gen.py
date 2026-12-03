"""Build the papercut lightbox: eight sheets of cut card in a shadow box, a moving windmill, train, swallows, smoke,
clouds, a moonlit stream with a turning glint wheel and fireflies, lit from golden hour to night.

  python scene/gen.py                         the 20 s film: generated/film.json
  python scene/gen.py still --t 18.6          one moment as a still scene: generated/still.json
  python scene/gen.py bridge --t 18.2 --shot bridge     the same moment through another camera

All lighting is a function of evening time `state(ev)` (0 = golden hour, 1 = blue hour, 2 = night) and every moving
piece is a function of clip time (motion.py); a still is the film at one clip time, so they agree.

How light gets through paper cheaply: no emitter is ever enclosed by paper, and each sheet is one thin-walled
surface (no back face). Every sheet's glow comes from a light in the air gap right behind it, so the camera-facing
side is lit directly through its own sheet (thin-walled transmission); no shadow ray has to cross a second sheet.
Every other glow (windows, lamp, stream, glint, fireflies) is an emissive card, not a light, so the moving pieces add
no lights at all.
"""
import json
import math
import os
import subprocess
import sys
import argparse
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box

sys.path.insert(0, str(Path(__file__).parent))
import layers as L
import pieces as P
import motion as M

VORK = os.environ.get("VORK", "vork")
ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "generated"   # scene files sit beside geo/ and tex/, which they name relative to themselves
GEO = SCENE / "geo"
TEX = SCENE / "tex"

ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", help="scene name, written to generated/NAME.json (default: film, or still with --t)")
ap.add_argument("--shot", default="front", help="camera: front (the film's), macro, train, mill, bridge or oblique")
ap.add_argument("--t", type=float, help="build one moment, in clip seconds, as a still scene instead of the film")
ap.add_argument("--rebuild", action="store_true", help="cut and extrude the sheets and pieces again")
ap.add_argument("--set", action="append", default=[], help="override a look key: name=json")
args = ap.parse_args()


# ----------------------------------------------------------------------------------------------- geometry
def extrude(name, poly, depth):
    j = {"name": name, "outline": [list(c) for c in poly.exterior.coords[:-1]],
         "holes": [[list(c) for c in r.coords[:-1]] for r in poly.interiors], "depth": depth}
    r = subprocess.run([VORK, "std", "extrude", "-"], input=json.dumps(j), capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def write_buf(name, arr, typ):
    arr = np.ascontiguousarray(arr, dtype=np.uint32 if typ == "u32" else np.float32)
    (GEO / f"{name}.bin").write_bytes(arr.tobytes())
    n = arr.shape[0]
    return {"file": f"geo/{name}.bin", "type": typ, "count": n}


def write_mesh(name, g, seed, uv_scale=0.21):
    """Extrude a cut shape into one paper surface (front face and cut edges, no back cap) and write its buffers."""
    if isinstance(g, MultiPolygon):
        print(f"WARNING {name}: {len(g.geoms)} parts, keeping the largest", file=sys.stderr)
    g = L.clean(g)        # tiny fillets and a simplify, as for the sheets: also removes touching rings
    frag = extrude(name, g, L.THICK)
    b = frag["buffers"]
    pos = np.array(b[f"{name}_position"]["data"], np.float32)
    nrm = np.array(b[f"{name}_normal"]["data"], np.float32)
    idx = np.array(b[f"{name}_indices"]["data"], np.uint32)
    # one surface, not a slab: drop the back cap so a shadow ray through the sheet crosses one interface
    tri = idx.reshape(-1, 3)
    back = (nrm[tri][:, :, 2] < -0.99).all(1)
    idx = tri[~back].reshape(-1)
    o = np.random.default_rng(seed).uniform(0, 1, 2)
    uv = np.stack([pos[:, 0] / uv_scale + o[0], -pos[:, 1] / uv_scale + o[1]], 1).astype(np.float32)
    write_buf(f"{name}_pos", pos, "vec3")
    write_buf(f"{name}_nrm", nrm, "vec3")
    write_buf(f"{name}_uv", uv, "vec2")
    write_buf(f"{name}_idx", idx, "u32")
    print(f"{name}: {len(pos)} verts, {len(idx) // 3} tris", file=sys.stderr)
    return {"count": int(len(pos)), "icount": int(len(idx))}


def piece_shapes():
    """Every moving piece's cut shape, in its own pin frame."""
    out, extra = {}, {}
    out["sails"], _ = P.mill_sails(0.026)
    out["train"], extra["train"] = P.train()
    for i in range(3):
        out[f"cpuff{i}"], _ = P.puff(0.0085, np.random.default_rng(50 + i))
    for i in range(2):
        out[f"tpuff{i}"], _ = P.puff(0.0095, np.random.default_rng(60 + i))
    out["bird"] = P.bird_body()
    out["wing"] = P.bird_wing()
    for i, (x, y, w, h, v, dz) in enumerate(M.CLOUDS):
        out[f"cloud{i}"], _ = P.cloud(w, h, np.random.default_rng(20 + i))
    out["glintwheel"], _ = P.glint_wheel(0.054, 0.081, np.random.default_rng(90))
    from shapely.geometry import Point
    out["firefly"] = Point(0, 0).buffer(0.0013, 16)
    out["twig"], _ = P.twig()
    out["lantern"], extra["lantern"] = P.lantern()
    return out, extra


def build_geometry():
    GEO.mkdir(parents=True, exist_ok=True)
    sheets = L.build_all()
    meta = {"sheets": {}, "pieces": {}}
    for k, (g, m) in enumerate(sheets):
        meta["sheets"][k] = {**write_mesh(f"sheet{k}", g, k, 0.42 if k == 7 else 0.21), "tops": tops_for(g), **m}
    sg, sm = L.stream_sheet(np.random.default_rng(808))
    meta["stream"] = {**write_mesh("stream", L.sheet_clip(sg), 8), **sm}
    shapes, extra = piece_shapes()
    for i, (nm, g) in enumerate(shapes.items()):
        meta["pieces"][nm] = write_mesh(nm, g, 100 + i)
    meta["extra"] = extra
    (GEO / "meta.json").write_text(json.dumps(meta))
    return meta


def tops_for(g):
    """Height of the solid column from the bottom edge, every 2.5 mm across the sheet."""
    xs = np.arange(L.X0 + 0.005, L.X1 - 0.004, 0.0025)
    tops = []
    for x in xs:
        inter = g.intersection(LineString([(x, L.BOT + 0.001), (x, L.TOP)]))
        segs = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
        top = L.BOT
        for s in segs:
            if s.is_empty:
                continue
            ys = [c[1] for c in s.coords]
            if min(ys) <= L.BOT + 0.0015:
                top = max(ys)
        tops.append(top)
    return [xs.tolist(), tops]


# ----------------------------------------------------------------------------------------------- look over time
def lerp(a, b, f):
    if isinstance(a, (list, tuple)):
        return [lerp(x, y, f) for x, y in zip(a, b)]
    return a + (b - a) * f


def keyed(t, keys):
    """Piecewise smoothstep through (time, value) keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            f = f * f * (3 - 2 * f)
            return lerp(v0, v1, f)
    return keys[-1][1]


WARM = [1.0, 0.5, 0.18]
ROSE = [1.0, 0.42, 0.38]
# Night: the cream paper passes more red than green, so a pure blue light turns violet through it (and AgX pushes
# saturated blue further toward purple). A green share in the night light lands it on blue.
NIGHT = [0.03, 0.26, 1.0]
FIREFLY = [0.5, 1.0, 0.06]
MOON = [0.85, 0.92, 1.0]
LAMPLIGHT = [1.0, 0.48, 0.14]

LOOK = {"exposure": 0.2, "sky_gain": 0.5, "win_gain": 1.0, "front_gain": 0.1, "sun_gain": 1.0, "back_gain": 1.5, "moon_gain": 1.0,
        "top_gain": 0.15, "wall_gain": 0.5, "falloff": 0.55, "card0": [0.03, 0.03, 0.035], "card1": [0.18, 0.18, 0.2], "look": "punchy", "lamp_gain": 1.0,
        "sail_card": [0.5, 0.48, 0.5], "moon_x": -0.13, "chimneys": [2, 3], "night": 0.5, "night_front": 1.6, "smoke_opacity": 0.5,
        "stream_gain": 1.0, "glint_gain": 1.0, "ff_gain": 1.0, "stream_card": [0.4, 0.42, 0.45]}
for kv in args.set:
    k, v = kv.split("=", 1)
    LOOK[k] = json.loads(v)


def state(t):
    """Evening time t in [0, 2]: 0 golden hour, 1 blue hour, 2 night."""
    s = {}
    # the sky sheet: a warm horizon band under a cooler zenith
    s["sky_lo_col"] = keyed(t, [(0, WARM), (0.55, ROSE), (1.1, [0.62, 0.36, 0.8]), (2, NIGHT)])
    s["sky_lo_e"] = keyed(t, [(0, 2.4), (1.0, 1.0), (2, 0.16 * LOOK["night"])])
    s["sky_hi_col"] = keyed(t, [(0, [1.0, 0.72, 0.42]), (0.7, [0.62, 0.58, 1.0]), (1.3, [0.3, 0.4, 1.0]), (2, NIGHT)])
    s["sky_hi_e"] = keyed(t, [(0, 1.6), (1.0, 0.7), (2, 0.12 * LOOK["night"])])
    s["wall_col"] = keyed(t, [(0, [1.0, 0.85, 0.7]), (1.0, [0.55, 0.6, 1.0]), (2, [0.12, 0.36, 1.0])])
    s["wall_e"] = keyed(t, [(0, 4.0), (1.0, 2.0), (2, 2.0)])
    s["sun_y"] = keyed(t, [(0, 0.06), (0.9, 0.0), (1.2, -0.03)])
    s["sun_e"] = keyed(t, [(0, 0.45), (0.75, 0.3), (1.0, 0.04), (1.2, 0.0)])
    s["moon_y"] = keyed(t, [(0.7, -0.03), (2, 0.085)])     # rises behind the windmill's sails
    s["moon_e"] = keyed(t, [(0.6, 0.0), (0.95, 0.06), (2, 0.1)])
    # each sheet glows from a band behind it: far sheets carry the horizon colour, near ones the zenith's
    for k in range(1, 7):
        d = (k - 1) / 5.0
        s[f"back{k}_col"] = keyed(t, [(0, lerp([1.0, 0.6, 0.36], [1.0, 0.5, 0.2], d)), (1.0, lerp([0.36, 0.42, 1.0], [0.85, 0.48, 0.7], d)),
                                     (2, lerp([0.04, 0.24, 1.0], [0.1, 0.3, 1.0], d))])
        s[f"back{k}_e"] = keyed(t, [(0, 1.0), (1.0, 0.65), (2, 0.28 * (LOOK["night_front"] if k <= 2 else LOOK["night"]))])
    # windows wake one by one through blue hour
    for gi in range(8):
        on = 0.72 + gi * 0.1
        s[f"win{gi}"] = keyed(t, [(on - 0.01, 0.0), (on + 0.07, 1.0)])
    s["lamp"] = keyed(t, [(0.6, 0.0), (0.68, 1.0)])
    s["top_col"] = keyed(t, [(0, [1.0, 0.78, 0.55]), (1.0, [0.7, 0.75, 1.0]), (2, [0.4, 0.6, 1.0])])
    s["top_e"] = keyed(t, [(0, 1.0), (1.0, 0.6), (2, 0.3 * LOOK["night"])])
    s["front_e"] = keyed(t, [(0, 1.0), (2, 0.5)])
    # the stream reflects the sky: warm at golden hour, moonlit blue at night; the glint follows the moon
    s["stream_col"] = keyed(t, [(0, [1.0, 0.62, 0.35]), (0.55, [1.0, 0.5, 0.45]), (1.0, [0.5, 0.55, 1.0]), (2, [0.22, 0.5, 1.0])])
    s["stream_e"] = keyed(t, [(0, 2.4), (1.0, 1.2), (2, 0.9)])
    s["glint_e"] = keyed(t, [(0.75, 0.0), (1.2, 0.5), (2, 1.0)])
    s["ff_e"] = keyed(t, [(M.evening(15.3), 0.0), (M.evening(15.6), 1.0)])
    return s


# ----------------------------------------------------------------------------------------------- scene
args.motion = args.t is None
if args.t is None:
    args.t = 10.0
out = SCENE / f"{args.name or ('film' if args.motion else 'still')}.json"
if not (TEX / "paper_albedo.png").exists():
    subprocess.run([sys.executable, str(Path(__file__).parent / "paper_tex.py"), str(TEX)], check=True)
meta_path = GEO / "meta.json"
meta = build_geometry() if (args.rebuild or not meta_path.exists()) else json.loads(meta_path.read_text())
SH = {int(k): v for k, v in meta["sheets"].items()}
PC = meta["pieces"]
EX = meta["extra"]

buffers, geometry, materials, nodes, tracks = {}, {}, {}, [], []


def mesh_geo(name, m):
    for a, typ in (("pos", "vec3"), ("nrm", "vec3"), ("uv", "vec2")):
        buffers[f"{name}_{a}"] = {"file": f"geo/{name}_{a}.bin", "type": typ, "count": m["count"]}
    buffers[f"{name}_idx"] = {"file": f"geo/{name}_idx.bin", "type": "u32", "count": m["icount"]}
    geometry[name] = {"attributes": {"POSITION": f"{name}_pos", "NORMAL": f"{name}_nrm", "TEXCOORD_0": f"{name}_uv"}, "indices": f"{name}_idx"}


for k in range(8):
    mesh_geo(f"sheet{k}", SH[k])
for nm, m in PC.items():
    mesh_geo(nm, m)

images = {
    "paper_albedo": {"file": "tex/paper_albedo.png"},
    "paper_normal": {"file": "tex/paper_normal.png", "color_space": "Non-Color"},
    "paper_form": {"file": "tex/paper_formation.png", "color_space": "Non-Color"},
}
materials["paper"] = {"inputs": {
    "base_color": {"image": "paper_albedo"},
    "subsurface_weight": 1.0,
    "subsurface_color": {"image": "paper_albedo"},
    "subsurface_scatter_anisotropy": {"image": "paper_form"},
    "geometry_thin_walled": True,
    "specular_roughness": 0.55,
    "specular_weight": 0.35,
    "geometry_normal": {"image": "paper_normal"},
}}
materials["frame"] = {"inputs": {"base_color": [0.018, 0.016, 0.014], "specular_roughness": 0.42, "specular_weight": 0.6}}
materials["box"] = {"inputs": {"base_color": [0.025, 0.024, 0.024], "specular_roughness": 0.8}}


def card(name, tone):
    materials[name] = {"inputs": {"base_color": tone, "subsurface_weight": 1.0, "subsurface_color": tone, "subsurface_scatter_anisotropy": 0.1,
                                  "geometry_thin_walled": True, "specular_roughness": 0.6, "specular_weight": 0.3, "geometry_normal": {"image": "paper_normal"}}}


# card stock: white paper everywhere except a black card at the front, a grey card bridge, and the moving pieces'
# own stocks (black train, twig, lantern and birds; a tinted card for the sails)
card("card0", LOOK["card0"])
card("card1", LOOK["card1"])
card("sailcard", LOOK["sail_card"])
# smoke is cut from vellum: the same paper, partly see-through
materials["vellum"] = {"inputs": {**materials["paper"]["inputs"], "geometry_opacity": LOOK["smoke_opacity"]}}
SHEET_MAT = {0: "card0", 1: "card1"}
for k in range(8):
    nodes.append({"name": f"sheet{k}", "type": "mesh", "geometry": f"sheet{k}", "materials": [SHEET_MAT.get(k, "paper")],
                  "translation": [0, 0, L.Z[k]]})

# shadow box: frame lip, inner walls, back wall, backboard
W2, H2 = L.OPEN_W / 2, L.OPEN_H / 2
BX, BY, BZ0, BZ1 = 0.362, 0.222, 0.004, -0.178
FX, FY = BX + 0.012, BY + 0.012
geometry["frame"] = {"std": "extrude", "outline": [[-FX, -FY], [FX, -FY], [FX, FY], [-FX, FY]],
                     "holes": [[[-W2, -H2], [W2, -H2], [W2, H2], [-W2, H2]]], "depth": 0.02, "bevel_depth": 0.0015, "bevel_resolution": 3}
nodes.append({"name": "frame", "type": "mesh", "geometry": "frame", "materials": ["frame"], "translation": [0, 0, BZ0 + 0.01]})
geometry["lipback"] = {"std": "extrude", "outline": [[-BX - 0.01, -BY - 0.01], [BX + 0.01, -BY - 0.01], [BX + 0.01, BY + 0.01], [-BX - 0.01, BY + 0.01]],
                       "holes": [[[-W2, -H2], [W2, -H2], [W2, H2], [-W2, H2]]], "depth": 0.003}
nodes.append({"name": "lipback", "type": "mesh", "geometry": "lipback", "materials": ["box"], "translation": [0, 0, BZ0 - 0.0015]})
depth = BZ0 - BZ1
for nm, size, tr in (("wall_l", [0.006, 2 * BY, depth], [-BX - 0.003, 0, (BZ0 + BZ1) / 2]), ("wall_r", [0.006, 2 * BY, depth], [BX + 0.003, 0, (BZ0 + BZ1) / 2]),
                     ("wall_t", [2 * BX, 0.006, depth], [0, BY + 0.003, (BZ0 + BZ1) / 2]), ("wall_b", [2 * BX, 0.006, depth], [0, -BY - 0.003, (BZ0 + BZ1) / 2])):
    geometry[nm] = {"std": "box", "size": size}
    nodes.append({"name": nm, "type": "mesh", "geometry": nm, "materials": ["box"], "translation": tr})
geometry["backwall"] = {"std": "box", "size": [2 * BX, 2 * BY, 0.004]}
nodes.append({"name": "backwall", "type": "mesh", "geometry": "backwall", "materials": ["backwall"], "translation": [0, 0, BZ1 - 0.002]})
geometry["backboard"] = {"std": "box", "size": [2 * FX, 2 * FY, 0.008]}
nodes.append({"name": "backboard", "type": "mesh", "geometry": "backboard", "materials": ["frame"], "translation": [0, 0, BZ1 - 0.009]})
for nm, size, tr in (("side_l", [0.012, 2 * FY, BZ0 - BZ1 + 0.012], [-FX + 0.006, 0, (BZ0 + BZ1) / 2 - 0.004]),
                     ("side_r", [0.012, 2 * FY, BZ0 - BZ1 + 0.012], [FX - 0.006, 0, (BZ0 + BZ1) / 2 - 0.004]),
                     ("side_t", [2 * FX, 0.012, BZ0 - BZ1 + 0.012], [0, FY - 0.006, (BZ0 + BZ1) / 2 - 0.004]),
                     ("side_b", [2 * FX, 0.012, BZ0 - BZ1 + 0.012], [0, -FY + 0.006, (BZ0 + BZ1) / 2 - 0.004])):
    geometry[nm] = {"std": "box", "size": size}
    nodes.append({"name": nm, "type": "mesh", "geometry": nm, "materials": ["frame"], "translation": tr})
materials["desk"] = {"inputs": {"base_color": [0.13, 0.075, 0.04], "specular_roughness": 0.32, "specular_weight": 0.8}}
geometry["desk"] = {"std": "box", "size": [3.0, 0.04, 1.8]}
nodes.append({"name": "desk", "type": "mesh", "geometry": "desk", "materials": ["desk"], "translation": [0, -FY - 0.02, 0.5]})

T0 = args.t
S0 = state(M.evening(T0))


def light(name, shape, pos, energy, color, rot=None, **kw):
    n = {"name": name, "type": "light", "shape": shape, "translation": pos, "energy": energy, "color": color,
         "visible_camera": False, "visible_glossy": False}
    if rot is not None:
        n["rotation"] = rot
    n.update(kw)
    nodes.append(n)
    return n


def rot_x(a):
    return [math.sin(a / 2), 0, 0, math.cos(a / 2)]


animated = {}   # (path) -> (key in state, scale, fn) for the lighting tracks


def anim(path, key, scale=1.0, fn=None):
    animated[tuple(path)] = (key, scale, fn)


FWD = [0, 1, 0, 0]    # rectangle/ellipse lights emit along local -Z; this turns them to face +Z (toward the camera)

# per-sheet backlights. Sheet k glows through itself from a band a centimetre behind it, centred where the sheet
# in front of it ends, so each sheet is brightest where it rises out of the one before (mist in the valleys).
for k in range(1, 7):
    xs_, tops_front = np.array(SH[k - 1]["tops"][0]), np.array(SH[k - 1]["tops"][1])
    vis = (xs_ > -0.3) & (xs_ < 0.3)
    y = float(np.clip(np.median(tops_front[vis]), -0.17, 0.1))
    e = 0.3 * LOOK["falloff"] ** (6 - k) * LOOK["back_gain"]
    nm = f"back{k}"
    light(nm, "rectangle", [0, y, L.Z[k] - 0.011], e * S0[f"back{k}_e"], S0[f"back{k}_col"], rot=FWD, size=0.72, size_y=0.04)
    anim(["nodes", nm, "energy"], f"back{k}_e", e)
    anim(["nodes", nm, "color"], f"back{k}_col")

light("top", "rectangle", [0, 0.17, -0.006], 0.5 * S0["top_e"] * LOOK["top_gain"], S0["top_col"], rot=rot_x(math.radians(-55)), size=0.7, size_y=0.006)
anim(["nodes", "top", "energy"], "top_e", 0.5 * LOOK["top_gain"])
anim(["nodes", "top", "color"], "top_col")

ZS = L.Z[7]
light("sky_hi", "rectangle", [0, 0.11, ZS - 0.012], 2.0 * S0["sky_hi_e"] * LOOK["sky_gain"], S0["sky_hi_col"], rot=FWD, size=0.72, size_y=0.14)
light("sky_lo", "rectangle", [0, -0.005, ZS - 0.012], 2.0 * S0["sky_lo_e"] * LOOK["sky_gain"], S0["sky_lo_col"], rot=FWD, size=0.72, size_y=0.06)
for nm in ("sky_hi", "sky_lo"):
    anim(["nodes", nm, "energy"], nm + "_e", 2.0 * LOOK["sky_gain"])
    anim(["nodes", nm, "color"], nm + "_col")
materials["backwall"] = {"inputs": {"base_color": [0.0, 0.0, 0.0], "specular_weight": 0.0, "emission_color": S0["wall_col"],
                                    "emission_luminance": 1.0 * S0["wall_e"] * LOOK["wall_gain"]}}
anim(["materials", "backwall", "inputs", "emission_luminance"], "wall_e", 1.0 * LOOK["wall_gain"])
anim(["materials", "backwall", "inputs", "emission_color"], "wall_col")
light("sun", "ellipse", [0.155, S0["sun_y"], ZS - 0.004], S0["sun_e"] * LOOK["sun_gain"], [1.0, 0.6, 0.28], rot=FWD, size=0.05)
light("moon", "ellipse", [LOOK["moon_x"], S0["moon_y"], ZS - 0.003], S0["moon_e"] * LOOK["moon_gain"], MOON, rot=FWD, size=0.034)
anim(["nodes", "sun", "translation"], "sun_y", None, lambda v: [0.155, v, ZS - 0.004])
anim(["nodes", "moon", "translation"], "moon_y", None, lambda v: [LOOK["moon_x"], v, ZS - 0.003])
anim(["nodes", "sun", "energy"], "sun_e", LOOK["sun_gain"])
anim(["nodes", "moon", "energy"], "moon_e", LOOK["moon_gain"])

# window glows: warm cards behind each window group of the village sheet
groups = {}
for gi, bb in SH[3]["windows"]:
    groups.setdefault(gi, []).append(bb)
for gi, bbs in groups.items():
    mat = f"win{gi}"
    materials[mat] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": LAMPLIGHT,
                                 "emission_luminance": 6.0 * S0[f"win{gi}"] * LOOK["win_gain"]}}
    anim(["materials", mat, "inputs", "emission_luminance"], f"win{gi}", 6.0 * LOOK["win_gain"])
    for bi, (x0, y0, x1, y1) in enumerate(bbs):
        nm = f"win{gi}_{bi}"
        geometry[nm] = {"std": "box", "size": [x1 - x0 + 0.0024, y1 - y0 + 0.0024, 0.0003]}
        nodes.append({"name": nm, "type": "mesh", "geometry": nm, "materials": [mat], "translation": [(x0 + x1) / 2, (y0 + y1) / 2, L.Z[3] - 0.0009],
                      "visible_shadow": False})
# the stream: a white sheet between the bridge and the meadow, lit from behind by a glow card (no light, no
# links); its ripple slits show the card directly, and a turning wheel of moon-coloured flecks behind the slits of
# the moon path makes the glint shimmer (rackwork, as in a moving lantern slide)
ST = meta["stream"]
mesh_geo("stream", ST)
card("streamcard", LOOK["stream_card"])     # a grey card: it passes less light than white paper, so the slits shine
nodes.append({"name": "stream", "type": "mesh", "geometry": "stream", "materials": ["streamcard"], "translation": [0, 0, L.Z_STREAM]})
materials["streamglow"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": S0["stream_col"],
                                      "emission_luminance": S0["stream_e"] * LOOK["stream_gain"]}}
anim(["materials", "streamglow", "inputs", "emission_luminance"], "stream_e", LOOK["stream_gain"])
anim(["materials", "streamglow", "inputs", "emission_color"], "stream_col")
geometry["streamglow"] = {"std": "box", "size": [0.3, 0.04, 0.0003]}
nodes.append({"name": "streamglow", "type": "mesh", "geometry": "streamglow", "materials": ["streamglow"],
              "translation": [-0.01, -0.149, L.Z_STREAM - 0.0038], "visible_shadow": False})
materials["glint"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": MOON,
                                 "emission_luminance": 4.0 * S0["glint_e"] * LOOK["glint_gain"]}}
anim(["materials", "glint", "inputs", "emission_luminance"], "glint_e", 4.0 * LOOK["glint_gain"])

lx0, ly0, lx1, ly1 = SH[1]["lamp"]
materials["lamp"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": LAMPLIGHT, "emission_luminance": 10.0 * S0["lamp"] * LOOK["win_gain"]}}
anim(["materials", "lamp", "inputs", "emission_luminance"], "lamp", 10.0 * LOOK["win_gain"])
geometry["lampcard"] = {"std": "box", "size": [lx1 - lx0 + 0.003, ly1 - ly0 + 0.003, 0.0005]}
nodes.append({"name": "lampcard", "type": "mesh", "geometry": "lampcard", "materials": ["lamp"], "translation": [(lx0 + lx1) / 2, (ly0 + ly1) / 2, L.Z[1] - 0.003], "visible_shadow": False})

light("room", "rectangle", [-0.6, 0.55, 0.9], 1.0 * S0["front_e"] * LOOK["front_gain"], [0.75, 0.82, 1.0], size=0.5, size_y=0.5, target=[0, 0, -0.05])
anim(["nodes", "room", "energy"], "front_e", 1.0 * LOOK["front_gain"])


# ----------------------------------------------------------------------------------------------- moving pieces
def quat(a=0.0, turn=0.0):
    """Rotation about z by a after a turn about y by turn (xyzw)."""
    qz = np.array([0, 0, math.sin(a / 2), math.cos(a / 2)])
    qy = np.array([0, math.sin(turn / 2), 0, math.cos(turn / 2)])
    x1, y1, z1, w1 = qz
    x2, y2, z2, w2 = qy
    return [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]


posed = {}   # node name -> fn(t) -> pose


def piece(name, geo, mat, posefn, **kw):
    p = posefn(T0)
    n = {"name": name, "type": "mesh", "geometry": geo, "materials": [mat], "translation": [p[0], p[1], p[2]],
         "rotation": quat(p[3], p[4]), "scale": [p[5]] * 3}
    n.update(kw)
    nodes.append(n)
    posed[name] = posefn
    return n


meta3, meta4 = SH[3], SH[4]
hub = meta4["hub"]
piece("sails", "sails", "sailcard", lambda t: (hub[0], hub[1], L.Z[4] + 0.003, M.mill_angle(t), 0.0, 1.0))

# the train: one black card sliding in a slot behind the parapet; a warm card behind its windows moves with it
tr = piece("train", "train", "card0", M.train_pose)
materials["trainwin"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": LAMPLIGHT, "emission_luminance": 5.0 * LOOK["win_gain"]}}
tr["children"] = []
for i, (x0, y0, x1, y1) in enumerate(EX["train"]["windows"]):
    nm = f"trainwin{i}"
    geometry[nm] = {"std": "box", "size": [x1 - x0 + 0.002, y1 - y0 + 0.002, 0.0003]}
    tr["children"].append({"name": nm, "type": "mesh", "geometry": nm, "materials": ["trainwin"], "translation": [(x0 + x1) / 2, (y0 + y1) / 2, -0.0012],
                           "visible_shadow": False})
funnel = EX["train"]["funnel"]
for i in range(M.TRAIN_PUFF_SLOTS):
    piece(f"tp{i}", f"tpuff{i % 2}", "vellum", lambda t, i=i: M.train_puff_poses(t, funnel)[i])

chim = [meta3["chimneys"][i] for i in LOOK["chimneys"]]
for c in range(len(chim)):
    for i in range(M.CHIMNEY_SLOTS):
        piece(f"cp{c}_{i}", f"cpuff{(i + c) % 3}", "vellum", lambda t, c=c, i=i: M.chimney_poses(t, chim)[c][i])

for b in range(len(M.BIRDS)):
    piece(f"bird{b}", "bird", "card0", lambda t, b=b: M.bird_poses(t)[b][0])
    def wing(t, b=b, near=True):
        (x, y, z, a, turn, s), w = M.bird_poses(t)[b]
        return (x, y, z + (0.0007 if near else -0.0007), a + (w if near else 0.85 * w - 0.12), 0.0, s * (1.0 if near else 0.92))
    piece(f"wingA{b}", "wing", "card0", wing)
    piece(f"wingB{b}", "wing", "card0", lambda t, wing=wing: wing(t, near=False))

for i in range(len(M.CLOUDS)):
    piece(f"cloud{i}", f"cloud{i}", "paper", lambda t, i=i: M.cloud_poses(t)[i])

piece("glintwheel", "glintwheel", "glint", lambda t: (L.GLINT_X, L.GLINT_HUB, L.Z_STREAM - 0.0025, M.glint_angle(t), 0.0, 1.0),
      visible_shadow=False)

materials["firefly"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": FIREFLY,
                                   "emission_luminance": 16.0 * S0["ff_e"] * LOOK["ff_gain"]}}
anim(["materials", "firefly", "inputs", "emission_luminance"], "ff_e", 16.0 * LOOK["ff_gain"])
for k in range(len(M.FIREFLIES)):
    piece(f"ff{k}", "firefly", "firefly", lambda t, k=k: M.firefly_pose(t, k), visible_shadow=False)

piece("twig", "twig", "card0", M.twig_pose)
ln = piece("lantern", "lantern", "card0", M.lantern_pose)
gx0, gy0, gx1, gy1 = EX["lantern"]["glow"]
geometry["lanternglow"] = {"std": "box", "size": [gx1 - gx0, gy1 - gy0, 0.0003]}
materials["lanternglow"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0, "emission_color": LAMPLIGHT, "emission_luminance": 10.0 * S0["lamp"] * LOOK["win_gain"]}}
anim(["materials", "lanternglow", "inputs", "emission_luminance"], "lamp", 10.0 * LOOK["win_gain"])
ln["children"] = [{"name": "lanternglowcard", "type": "mesh", "geometry": "lanternglow", "materials": ["lanternglow"],
                   "translation": [(gx0 + gx1) / 2, (gy0 + gy1) / 2, -0.0009], "visible_shadow": False}]

# camera
SHOTS = {
    "front": {"pos": None, "aim": [0.0, 0.0, -0.07], "lens": 55, "fstop": 8.0, "focus": 1.013},
    "macro": {"pos": [0.13, -0.06, 0.16], "aim": [0.055, -0.012, -0.063], "lens": 45, "fstop": 5.6, "focus": None},
    "train": {"pos": [-0.02, -0.07, 0.17], "aim": [0.0, -0.095, -0.03], "lens": 40, "fstop": 5.6, "focus": None, "fp": [0.0, -0.1, -0.026]},
    "mill": {"pos": [-0.16, 0.02, 0.2], "aim": [-0.118, 0.0, -0.08], "lens": 50, "fstop": 5.6, "focus": None, "fp": [-0.118, 0.0, -0.081]},
    "bridge": {"pos": [-0.07, -0.118, 0.19], "aim": [-0.03, -0.132, -0.03], "lens": 45, "fstop": 5.6, "focus": None, "fp": [-0.03, -0.13, -0.021]},
    "oblique": {"pos": [0.21, 0.03, 0.2], "aim": [-0.06, -0.035, -0.09], "lens": 30, "fstop": 5.6, "focus": None},
}
sh = SHOTS[args.shot]
cam_pos = sh["pos"] or M.camera(T0)
focus = sh["focus"] or float(np.linalg.norm(np.array(cam_pos) - np.array(sh.get("fp", [0.07, -0.03, L.Z[3]]))))
nodes.append({"name": "aim", "type": "node", "translation": sh["aim"]})
nodes.append({"name": "cam", "type": "camera", "translation": cam_pos, "target": "aim",
              "material": {"program": "std/camera", "inputs": {"lens": sh["lens"], "use_dof": True, "aperture_fstop": sh["fstop"], "focus_distance": focus, "clip_start": 0.01, "aperture_blades": 7}}})

# ----------------------------------------------------------------------------------------------- motion
DUR = M.DUR
if args.motion:
    tracks = []
    # lighting: sampled every quarter second (it changes slowly)
    ltimes = [round(i * 0.25, 4) for i in range(int(DUR / 0.25) + 1)]
    states = [state(M.evening(t)) for t in ltimes]
    for path, (key, scale, fn) in animated.items():
        keys = []
        for t, st in zip(ltimes, states):
            v = st[key]
            v = fn(v) if fn else (v * scale if scale is not None and not isinstance(v, list) else v)
            keys.append([t, v])
        tracks.append({"path": list(path), "keys": keys})
    # pieces: one key a frame (wings beat at 2 Hz); keys only where the pose changes
    ftimes = [k / M.FPS for k in range(int(DUR * M.FPS) + 1)]
    r6 = lambda v: [round(float(x), 6) for x in v]
    for name, fn in posed.items():
        poses = [fn(t) for t in ftimes]
        for prop, get in (("translation", lambda p: r6(p[:3])), ("rotation", lambda p: r6(quat(p[3], p[4]))), ("scale", lambda p: r6([p[5]] * 3))):
            vals = [get(p) for p in poses]
            if all(v == vals[0] for v in vals):
                continue
            tracks.append({"path": ["nodes", name, prop], "keys": [[round(t, 5), v] for t, v in zip(ftimes, vals)]})
    tracks.append({"path": ["nodes", "cam", "translation"], "keys": [[round(t, 5), r6(M.camera(t))] for t in sorted(set(ftimes[::6] + [ftimes[-1]]))]})
    animation = [{"name": "evening", "tracks": tracks}]
else:
    animation = []

scene = {"version": 2, "animation": animation, "buffers": buffers, "geometry": geometry, "images": images, "materials": materials, "nodes": nodes,
         "render": {"camera": "cam", "background": [0.0, 0.0, 0.0], **({"duration": DUR, "fps": M.FPS} if args.motion else {})}}
scene["composition"] = {"space": "3d", "view": {"program": "std/agx", "inputs": {"exposure": LOOK["exposure"], "look": LOOK["look"]}}}
# an unused AOV turns adaptive sampling off on vork 0.7.0, so glow and paper grain hold still from frame to frame
scene["render"]["aovs"] = [{"name": "full", "type": "value"}]

out.write_text(json.dumps(scene, separators=(",", ":")))
print("wrote", out, file=sys.stderr)
