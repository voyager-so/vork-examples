"""The Keeper's Light: builds generated/scene.json and its buffers.

One clock drives everything (story.py holds the beats). The sea is waves.py; the boat rides it.

    python3 scene/build.py      (after python3 tools/fetch_assets.py examples/photoreal/keepers-light)
"""
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boat  # noqa: E402
import boatscene  # noqa: E402
import story  # noqa: E402
import waves  # noqa: E402

EXAMPLE = os.path.dirname(HERE)
SCENE_DIR = os.path.join(EXAMPLE, "generated")
BUF_DIR = os.path.join(SCENE_DIR, "buffers")

FPS = 24
DURATION = 16.0

# ------------------------------------------------------------------ layout (metres, Y up)
CAM = np.array([story.CAM0[0], 3.2, story.CAM0[2]])
ROCK = story.ROCK
ROCK_R = 15.0
ROCK_TOP = 7.0
TOWER_H = 24.0
LAMP = ROCK + np.array([0.0, ROCK_TOP + TOWER_H + 2.4, 0.0])
HARBOUR = story.HARBOUR

buffers = {}
images = {}
geometry = {}
class Once(dict):
    """A name table that refuses to redefine a name (two parts once shared one "glass" by accident)."""

    def __setitem__(self, k, v):
        if k in self:
            raise KeyError(f"{k!r} defined twice")
        super().__setitem__(k, v)


materials = Once()
programs = {}
nodes = []
tracks = []


def write_buf(name, arr, typ):
    os.makedirs(BUF_DIR, exist_ok=True)
    arr = np.asarray(arr)
    np.ascontiguousarray(arr, dtype="<u4" if typ == "u32" else "<f4").tofile(os.path.join(BUF_DIR, name + ".bin"))
    buffers[name] = {"type": typ, "file": f"buffers/{name}.bin"}
    return name


def r3(v):
    return [round(float(x), 5) for x in v]


def program(name):
    programs[name] = {"file": f"programs/{name}.slang"}


def track(path, keys, interp=None):
    t = {"path": path, "keys": keys}
    if interp:
        t["interpolation"] = interp
    tracks.append(t)


def times(t0=0.0, t1=DURATION, step=1 / 48):
    n = int(round((t1 - t0) / step))
    return [t0 + k * step for k in range(n + 1)]


# ------------------------------------------------------------------ noise (numpy) for meshes
def _hash3(ix, iy, iz, seed):
    h = (ix * 1597334677 ^ iy * 3812015801 ^ iz * 2654435761 ^ seed * 362437) & 0xFFFFFFFF
    h = (h ^ (h >> 15)) * 2246822519 & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 3266489917 & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def vnoise3(p, seed):
    fl = np.floor(p)
    i = fl.astype(np.int64)
    f = p - fl
    u = f * f * (3 - 2 * f)
    acc = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                acc = acc + w * _hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return acc


def fbm3(p, seed, octaves=5):
    s = 0
    a = 0.5
    for o in range(octaves):
        s = s + a * vnoise3(p, seed + 101 * o)
        p = p * 2.03 + np.array([17.1, 3.7, 9.2])
        a *= 0.5
    return s


def vertex_normals(P, I):
    tri = I.reshape(-1, 3)
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, tri[:, k], n)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N


def mesh(name, P, I, N=None, extra=None):
    if N is None:
        N = vertex_normals(P, I)
    attrs = {"POSITION": write_buf(name + "_p", P, "vec3"), "NORMAL": write_buf(name + "_n", N, "vec3")}
    for k, (arr, typ) in (extra or {}).items():
        attrs[k] = write_buf(f"{name}_{k}", arr, typ)
    geometry[name] = {"attributes": attrs, "indices": write_buf(name + "_i", I, "u32")}
    return name


# ------------------------------------------------------------------ the sea
N_ANG = 1024


def build_sea():
    """Log-polar grid centred under the camera: spacing grows with distance, so detail sits where it is seen."""
    r0, r1 = 1.0, 3200.0
    dl = 2 * math.pi / N_ANG
    n_ring = int(math.ceil(math.log(r1 / r0) / dl)) + 1
    rs = r0 * np.exp(dl * np.arange(n_ring))
    a = np.arange(N_ANG) * dl
    R, A = np.meshgrid(rs, a, indexing="ij")
    X = CAM[0] + R * np.cos(A)
    Z = CAM[2] + R * np.sin(A)
    P = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], axis=1)
    # centre fan vertex
    P = np.vstack([P, [[CAM[0], 0.0, CAM[2]]]])
    c = len(P) - 1
    idx = []
    ring = np.arange(n_ring - 1)[:, None] * N_ANG
    j = np.arange(N_ANG)[None, :]
    j1 = (j + 1) % N_ANG
    v00 = (ring + j).ravel()
    v01 = (ring + j1).ravel()
    v10 = (ring + N_ANG + j).ravel()
    v11 = (ring + N_ANG + j1).ravel()
    quads = np.stack([v00, v10, v01, v01, v10, v11], axis=1).ravel()
    fan = np.stack([np.full(N_ANG, c), j1.ravel(), j.ravel()], axis=1).ravel()
    I = np.concatenate([quads, fan]).astype(np.uint32)
    # Faces must point up: check one triangle.
    t = I[:3]
    n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
    if n[1] < 0:
        I = I.reshape(-1, 3)[:, [0, 2, 1]].ravel()
    N = np.tile([0.0, 1.0, 0.0], (len(P), 1))
    rest = P[:, [0, 2]]
    mesh("sea", P, I, N, {"rest": (rest, "vec2")})
    program("ocean")
    materials["sea"] = {"program": "ocean", "inputs": {
        "rest": {"attribute": "rest"}, "lod_scale": round(dl, 6), "centre": r3(CAM[[0, 2]]),
        "rock": r3(ROCK[[0, 2]]), "rock_radius": ROCK_R,
        "lamp": r3(LAMP), "flash_pos": r3(BOLT_BASE + [0, 220, 0]),
        "wind": [round(math.cos(waves.WIND), 5), round(math.sin(waves.WIND), 5)]}}
    nodes.append({"type": "mesh", "name": "sea", "geometry": "sea", "materials": ["sea"], "light_link_tags": ["world"]})
    print(f"sea: {len(P)} vertices, {len(I)//3} triangles")


# ------------------------------------------------------------------ the rock and the lighthouse
def build_rock():
    seg, rings = 160, 80
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    ph = np.linspace(0, math.pi, rings + 1)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(PH) * np.cos(TH), np.cos(PH), np.sin(PH) * np.sin(TH)], axis=-1).reshape(-1, 3)
    n = fbm3(d * 2.2, 3, 5)
    n2 = fbm3(d * 7.0, 9, 4)
    rad = ROCK_R * (0.78 + 0.5 * n + 0.12 * n2)
    P = d * rad[:, None]
    P[:, 1] = np.where(P[:, 1] > 0, P[:, 1] * (ROCK_TOP + 1.5) / ROCK_R, P[:, 1] * 0.6)
    # flatten a ledge for the tower and the house
    top = P[:, 1] > ROCK_TOP - 1.2
    flat = np.hypot(P[:, 0], P[:, 2]) < 8.5
    P[top & flat, 1] = ROCK_TOP + 0.25 * n2[top & flat]
    P += ROCK
    idx = []
    for i in range(seg):
        i1 = (i + 1) % seg
        for j in range(rings):
            a, b = i * (rings + 1) + j, i1 * (rings + 1) + j
            idx += [a, a + 1, b, b, a + 1, b + 1]
    I = np.array(idx, np.uint32)
    t = I[:3]
    nn = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
    mid = P[t].mean(0) - ROCK
    if np.dot(nn, mid) < 0:
        I = I.reshape(-1, 3)[:, [0, 2, 1]].ravel()
    mesh("rock", P, I)
    program("rock")
    materials["rock"] = {"program": "rock", "inputs": {}}
    nodes.append({"type": "mesh", "name": "rock", "geometry": "rock", "materials": ["rock"], "light_link_tags": ["world", "spill"]})


def build_lighthouse():
    program("tower")
    base = ROCK[1] + ROCK_TOP
    materials["tower"] = {"program": "tower", "inputs": {"bands": [base + 7.0, base + 10.0, base + 15.0, base + 18.0]}}
    materials["iron"] = {"inputs": {"base_color": [0.02, 0.022, 0.024], "specular_roughness": 0.35, "base_metalness": 0.6}}
    materials["glass"] = {"inputs": {"base_weight": 0.0, "transmission_weight": 1.0, "specular_roughness": 0.0,
                                     "geometry_thin_walled": True}}
    materials["lens"] = {"inputs": {"base_color": [0, 0, 0], "emission_luminance": 20000.0,
                                    "emission_color": [1.0, 0.86, 0.62]}}
    materials["lantern_glow"] = {"inputs": {"base_color": [0.9, 0.8, 0.6], "emission_luminance": 30.0,
                                            "emission_color": [1.0, 0.8, 0.5]}}
    H = TOWER_H
    tower = [[0.0, 0.0], [4.3, 0.0], [4.3, 0.9], [3.7, 1.0], [2.55, H - 0.3], [3.5, H - 0.25], [3.5, H + 0.15],
             [0.0, H + 0.15]]
    dome = [[0.0, H + 3.75], [2.15, H + 3.75], [2.2, H + 3.95], [1.7, H + 4.9], [0.9, H + 5.6], [0.25, H + 6.0],
            [0.0, H + 6.05]]
    L = ROCK + np.array([0, ROCK_TOP, 0])
    nodes.append({"type": "node", "name": "lighthouse", "translation": r3(L), "children": [
        {"type": "mesh", "name": "tower", "geometry": {"std": "revolve", "profile": tower, "segments": 96},
         "materials": ["tower"]},
        {"type": "mesh", "name": "lantern_floor", "translation": [0, H + 0.35, 0],
         "geometry": {"std": "cylinder", "radius": 2.0, "height": 0.4, "segments": 48}, "materials": ["iron"]},
        {"type": "mesh", "name": "lantern_glass", "translation": [0, H + 2.05, 0],
         "geometry": {"std": "cylinder", "radius": 1.95, "height": 3.3, "segments": 16}, "materials": ["glass"]},
        {"type": "mesh", "name": "dome", "geometry": {"std": "revolve", "profile": dome, "segments": 64},
         "materials": ["iron"]},
        {"type": "mesh", "name": "lens_core", "translation": [0, H + 2.4, 0],
         "geometry": {"std": "sphere", "radius": 0.32}, "materials": ["lens"], "visible_shadow": False},
        {"type": "mesh", "name": "rail", "translation": [0, H + 1.15, 0],
         "geometry": {"std": "torus", "radius": 3.4, "tube": 0.04, "segments": 96, "rings": 6}, "materials": ["iron"]},
    ]})


# ------------------------------------------------------------------ light, sky, fog
def build_world():
    program("sky")
    materials["sky"] = {"program": "sky", "inputs": {}}
    materials["fog"] = {"program": "std/height_fog", "inputs": {
        "density": 0.005, "falloff": 0.03, "base_height": 0.0, "color": [0.72, 0.86, 1.0], "anisotropy": 0.55}}
    nodes.append({"type": "light", "name": "sky", "shape": "environment", "energy": 1.0, "material": "sky",
                  "medium": "fog"})


def build_mist():
    """Spindrift mist over the water we see: a static box carrier from beyond the camera to past the boat."""
    program("mist")
    materials["mist"] = {"program": "mist", "inputs": {"wind": [round(math.cos(waves.WIND), 5), round(math.sin(waves.WIND), 5)]},
                         "extinction_majorant": 0.04}
    lo, hi = np.array([-70.0, -6.0, -150.0]), np.array([95.0, 9.0, 12.0])
    nodes.append({"type": "mesh", "name": "mist", "translation": r3((lo + hi) / 2),
                  "geometry": {"std": "box", "size": r3(hi - lo)}, "materials": ["mist"], "visible_shadow": False})


def build_beams():
    for name in ["beam_a", "beam_b"]:
        nodes.append({"type": "node", "name": name + "_aim", "translation": r3(LAMP + np.array([0, -10, -100]))})
        nodes.append({"type": "light", "name": name, "shape": "spot", "translation": r3(LAMP), "target": name + "_aim",
                      "energy": 5.0e6, "color": [1.0, 0.96, 0.9], "spot_size": 0.075, "spot_blend": 0.5, "radius": 0.25,
                      "shadowed_by": ["world"]})
    nodes.append({"type": "light", "name": "lantern", "shape": "point", "translation": r3(LAMP),
                  "energy": 400.0, "color": [1.0, 0.82, 0.6], "radius": 0.3, "shadowed_by": ["world"]})
    # Stray light from the lantern on the rock, the house and the spray below it.
    nodes.append({"type": "light", "name": "spill", "shape": "point", "translation": r3(LAMP + np.array([0, -3.0, 0])),
                  "energy": 8000.0, "color": [1.0, 0.86, 0.66], "radius": 0.5, "illuminates": ["spill"],
                  "shadowed_by": ["world"]})


def animate_beams():
    ks_a, ks_b = [], []
    for t in times():
        a = story.beam_angle(t)
        tilt = story.beam_tilt(t)
        for keys, off in ((ks_a, 0.0), (ks_b, math.pi)):
            d = np.array([math.cos(a + off) * math.cos(tilt), -math.sin(tilt), math.sin(a + off) * math.cos(tilt)])
            keys.append([round(t, 5), r3(LAMP + 100 * d)])
    track(["nodes", "beam_a_aim", "translation"], ks_a)
    track(["nodes", "beam_b_aim", "translation"], ks_b)
    # the sea needs the beam directions for the light through the crests
    track(["materials", "sea", "inputs", "beam_a"], [[t, r3((np.array(p) - LAMP) / 100.0)] for t, p in ks_a])
    track(["materials", "sea", "inputs", "beam_b"], [[t, r3((np.array(p) - LAMP) / 100.0)] for t, p in ks_b])


# ------------------------------------------------------------------ the boat
def net_heap(kids, seed=4):
    """A heap of trawl net on the aft deck: a lumpy mound wearing the net texture, floats caught in it."""
    rng = np.random.default_rng(seed)
    seg, rings = 48, 20
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    ph = np.linspace(0, math.pi / 2, rings + 1)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(PH) * np.cos(TH), np.cos(PH), np.sin(PH) * np.sin(TH)], axis=-1).reshape(-1, 3)
    lump = 0.75 + 0.5 * fbm3(d * 3.0 + 5.0, 17, 4) + 0.15 * fbm3(d * 11.0, 19, 3)
    P = d * lump[:, None] * np.array([0.75, 0.32, 0.62])
    P[:, 1] = np.maximum(P[:, 1], 0.0) - 0.01
    x = -3.35
    P += np.array([x, boat.deck_y(x) + 0.03, -0.15])
    UV = np.c_[TH.ravel() * 0.9, PH.ravel() * 1.5] * 1.6
    idx = []
    for i in range(seg):
        i1 = (i + 1) % seg
        for j in range(rings):
            a0, b0 = i * (rings + 1) + j, i1 * (rings + 1) + j
            idx += [a0, a0 + 1, b0, b0, a0 + 1, b0 + 1]
    I = np.array(idx, np.uint32)
    t = I[:3]
    if np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])[1] < 0:
        I = I.reshape(-1, 3)[:, [0, 2, 1]].ravel()
    mesh("netheap", P, I, extra={"TEXCOORD_0": (UV, "vec2")})
    kids.append({"type": "mesh", "name": "netheap", "geometry": "netheap", "materials": ["net"]})
    for k in range(9):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.2, 0.75)
        q = np.array([math.cos(a) * 0.75 * r, 0.0, math.sin(a) * 0.62 * r])
        h = 0.32 * math.sqrt(max(1 - r * r, 0.05))
        c = np.array([x, boat.deck_y(x) + 0.03 + h, -0.15]) + q
        kids.append({"type": "mesh", "name": f"netfloat{k}", "translation": r3(c),
                     "geometry": {"std": "sphere", "radius": 0.075, "segments": 14, "rings": 8}, "materials": ["orange"]})


def build_boat():
    kids = boatscene.build({"mesh": mesh, "materials": materials, "images": images, "program": program,
                            "net_heap": net_heap})
    nodes.append({"type": "node", "name": "boat", "light_link_tags": ["world"], "children": kids})


MAST_LAMP_LOCAL = np.array([boatscene.XM, boat.deck_y(boatscene.XM) + 5.9, 0.0])


def quat_rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


def animate_boat():
    ts = times()
    poses = [story.boat_pose(t) for t in ts]
    cs = [p[0] for p in poses]
    qs = [story.quat_from_matrix(p[1]) for p in poses]
    cs = story.smooth_series(ts, cs, 0.45)
    # quaternion smoothing on the 4-vector (short arcs, renormalised)
    for i in range(1, len(qs)):
        if np.dot(qs[i], qs[i - 1]) < 0:
            qs[i] = -qs[i]
    qs = [q / np.linalg.norm(q) for q in story.smooth_series(ts, qs, 0.5)]
    track(["nodes", "boat", "translation"], [[round(t, 5), r3(c + np.array([0, -0.6, 0]))] for t, c in zip(ts, cs)])
    track(["nodes", "boat", "rotation"], [[round(t, 5), [round(float(x), 6) for x in q]] for t, q in zip(ts, qs)])
    bk = []
    for t in ts:
        p = story.boat_rest(t)
        bk.append([round(t, 5), r3([p[0], p[1], story.boat_heading(t)])])
    track(["materials", "sea", "inputs", "boat"], bk)
    # masthead lamp in the world, for the light it throws through the crests around the boat
    mk = []
    for t, c, q in zip(ts, cs, qs):
        mk.append([round(t, 5), r3(c + np.array([0, -0.6, 0]) + quat_rotate(q, MAST_LAMP_LOCAL))])
    track(["materials", "sea", "inputs", "mast"], mk)


# ------------------------------------------------------------------ camera
def camera_rest(t):
    push = story.smoothstep(9.0, 16.0, t)
    return story.CAM0[[0, 2]] + push * np.array([3.3, -5.9])     # 6.8 m slow drift toward the boat


def build_camera():
    materials["cam"] = {"program": "std/camera", "inputs": {"lens": 35.0, "clip_end": 4000.0}}
    nodes.append({"type": "camera", "name": "cam", "material": "cam", "translation": r3(CAM),
                  "target": r3([-20.0, 6.0, -120.0])})


def animate_camera():
    ts = times()
    ys, xs, tg = [], [], []
    for t in ts:
        r = camera_rest(t)
        # mean of the sea over a 28 m footprint: the camera rides a larger vessel's deck, which heaves with the
        # long swell but averages out the shorter seas (keeps vertical speed near walking pace)
        ring = [(14 * math.cos(a), 14 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        hs = [waves.surface(r[0] + dx, r[1] + dz, t)[1] for dx, dz in [(0, 0)] + ring]
        ys.append(float(np.mean(hs)) + story.CAM_RIDE)
        xs.append(r)
        b = story.boat_rest(t)
        yl = math.atan2(ROCK[2] - r[1], ROCK[0] - r[0])
        yb = math.atan2(b[1] - r[1], b[0] - r[0])
        yb = yl + (yb - yl + math.pi) % (2 * math.pi) - math.pi
        w = 0.5 + 0.06 * story.smoothstep(10.0, 15.0, t)
        yaw = yl * (1 - w) + yb * w
        aim = np.array([r[0] + 100 * math.cos(yaw), ys[-1] - 100 * math.tan(math.radians(1.5)), r[1] + 100 * math.sin(yaw)])
        tg.append(aim)
    ys = [float(y[0]) for y in story.smooth_series(ts, [np.array([y]) for y in ys], 2.0)]
    tg = story.smooth_series(ts, tg, 1.0)
    track(["nodes", "cam", "translation"], [[round(t, 5), r3([x[0], y, x[1]])] for t, x, y in zip(ts, xs, ys)])
    track(["nodes", "cam", "target"], [[round(t, 5), r3(a)] for t, a in zip(ts, tg)])


# ------------------------------------------------------------------ rain, spray, lightning, harbour
def build_rain(n=70000, seed=11):
    rng = np.random.default_rng(seed)
    vel = np.array([-6.0, -9.5, -1.8])
    d = vel / np.linalg.norm(vel)
    length = np.linalg.norm(vel) * 0.5 / FPS * 1.4
    width = 0.006
    span = 40.0
    # anchors: tops of the fall span, over the region we see (camera to beyond the boat), upwind-shifted
    lo = np.array([-45.0, -6.0 + span, -85.0])
    hi = np.array([75.0, -6.0 + span, -2.0])
    A = lo + rng.random((n, 3)) * (hi - lo)
    A[:, 0] -= vel[0] / -vel[1] * span * 0.5
    # two crossed ribbons per drop, along the fall direction
    s1 = np.cross(d, [0.0, 0.0, 1.0]); s1 /= np.linalg.norm(s1)
    s2 = np.cross(d, s1); s2 /= np.linalg.norm(s2)
    corners = []
    for side in (s1, s2):
        for a, b in ((-0.5, -1), (-0.5, 1), (0.5, -1), (0.5, 1)):
            corners.append(d * length * a + side * width * 0.5 * b)
    corners = np.array(corners)                     # 8 x 3
    P = (A[:, None, :] + corners[None, :, :]).reshape(-1, 3)
    base = (np.arange(n) * 8)[:, None]
    quad = np.array([0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7])
    I = (base + quad[None, :]).ravel().astype(np.uint32)
    N = np.tile(np.r_[np.tile(np.cross(s1, d), (4, 1)), np.tile(np.cross(s2, d), (4, 1))], (n, 1))
    seed_attr = np.repeat(rng.random(n).astype(np.float32) * 1000.0, 8)
    mesh("rain", P, I, N, {"seed": (seed_attr, "f32")})
    program("rain")
    materials["rain"] = {"program": "rain", "inputs": {"seed": {"attribute": "seed"}, "velocity": r3(vel),
                                                       "span": span, "fps": FPS}}
    nodes.append({"type": "mesh", "name": "rain", "geometry": "rain", "materials": ["rain"]})


def burst_times():
    """Crests arriving on the weather side of the rock: local maxima of the sea height there."""
    wd = -np.array([math.cos(waves.WIND), math.sin(waves.WIND)])     # toward where the waves come from
    p = ROCK[[0, 2]] + wd * (ROCK_R + 1.0)
    ts = np.arange(-3.0, DURATION, 1 / 96)
    h = np.array([waves.surface(p[0], p[1], t)[1] for t in ts])
    out = []
    for i in range(1, len(ts) - 1):
        if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > 0.35 and (not out or ts[i] - out[-1][0] > 1.8):
            out.append((float(ts[i]), float(h[i])))
    return out, wd


def build_spray(per=9000, seed=5):
    rng = np.random.default_rng(seed)
    bursts, wd = burst_times()
    print("spray bursts:", [(round(t, 2), round(h, 1)) for t, h in bursts])
    P, Lch, W = [], [], []
    base_ang = math.atan2(wd[1], wd[0])
    for t0, h in bursts:
        k = per
        ang = base_ang + rng.normal(0, 0.55, k)
        r = ROCK_R * (0.85 + 0.15 * rng.random(k))
        pos = np.c_[ROCK[0] + r * np.cos(ang), rng.random(k) * 2.5 + h * 0.4, ROCK[2] + r * np.sin(ang)]
        out = np.c_[np.cos(ang), np.zeros(k), np.sin(ang)]
        strength = 0.55 + 0.45 * min(h / 1.6, 1.4)
        up = (10.0 + 18.0 * rng.random(k) ** 1.5) * strength
        v = out * (2.0 + 5.0 * rng.random(k))[:, None] + np.c_[np.zeros(k), up, np.zeros(k)]
        v += rng.normal(0, 1.2, (k, 3))
        launch = t0 - 0.15 + 0.35 * rng.random(k)
        P.append(pos)
        Lch.append(np.c_[v, launch])
        W.append(0.15 + 0.4 * rng.random(k) ** 2)
    P = np.concatenate(P)
    Lch = np.concatenate(Lch)
    W = np.concatenate(W)
    geometry["spray"] = {"topology": "points", "attributes": {"POSITION": write_buf("spray_p", P, "vec3"),
                                                               "launch": write_buf("spray_l", Lch, "vec4")},
                         "widths": write_buf("spray_w", W, "f32")}
    program("spray")
    materials["spray"] = {"program": "spray", "inputs": {"launch": {"attribute": "launch"}}}
    nodes.append({"type": "mesh", "name": "spray", "geometry": "spray", "materials": ["spray"], "light_link_tags": ["spill"]})


def build_bow_spray(per=1400, seed=21):
    """Spray thrown up when the bow buries itself in a crest: bursts where the bow sinks deepest into the sea."""
    rng = np.random.default_rng(seed)
    ts = np.arange(0.0, DURATION, 1 / 48)
    depth = []
    for t in ts:
        c, M = story.boat_pose(t)
        bow = c + M @ np.array([4.2, 0.0, 0.0]) + np.array([0, -0.6, 0])
        r = story.boat_rest(t)
        psi = story.boat_heading(t)
        b0 = r + 4.2 * np.array([math.cos(psi), -math.sin(psi)])
        sea = waves.surface(b0[0], b0[1], t)[1]
        depth.append((sea - bow[1], bow, M))
    d = np.array([x[0] for x in depth])
    bursts = []
    for i in range(1, len(ts) - 1):
        if d[i] > d[i - 1] and d[i] >= d[i + 1] and d[i] > 0.25 and (not bursts or ts[i] - bursts[-1][0] > 1.2):
            bursts.append((float(ts[i]), float(d[i]), depth[i][1], depth[i][2]))
    print("bow bursts:", [(round(t, 2), round(x, 2)) for t, x, _, _ in bursts])
    P, Lch, W = [], [], []
    for t0, dd, bow, M in bursts:
        k = per
        side = rng.choice([-1.0, 1.0], k)
        loc = np.c_[rng.uniform(-0.8, 0.3, k), rng.uniform(-0.1, 0.4, k), side * rng.uniform(0.1, 0.9, k)]
        pos = bow + (M @ loc.T).T
        vloc = np.c_[rng.uniform(0.5, 2.5, k), rng.uniform(2.5, 7.0, k) * min(dd / 0.5, 1.6), side * rng.uniform(1.5, 4.5, k)]
        v = (M @ vloc.T).T + rng.normal(0, 0.5, (k, 3))
        P.append(pos)
        Lch.append(np.c_[v, t0 - 0.05 + 0.2 * rng.random(k)])
        W.append(0.03 + 0.09 * rng.random(k) ** 2)
    if not bursts:
        return
    geometry["bowspray"] = {"topology": "points", "attributes": {
        "POSITION": write_buf("bowspray_p", np.concatenate(P), "vec3"),
        "launch": write_buf("bowspray_l", np.concatenate(Lch), "vec4")},
        "widths": write_buf("bowspray_w", np.concatenate(W), "f32")}
    materials["bowspray"] = {"program": "spray", "inputs": {"launch": {"attribute": "launch"}, "life": 1.6, "sea": -6.0}}
    nodes.append({"type": "mesh", "name": "bowspray", "geometry": "bowspray", "materials": ["bowspray"]})


def build_spindrift(n=60000, seed=31):
    rng = np.random.default_rng(seed)
    # rest points on the sea between the camera and beyond the boat, upwind so the drift carries them into view
    x = rng.uniform(-40.0, 85.0, n)
    z = rng.uniform(-110.0, -6.0, n)
    P = np.c_[x, np.zeros(n), z]
    ph = np.c_[rng.random(n), rng.uniform(1.6, 3.2, n)]
    W = 0.03 + 0.12 * rng.random(n) ** 3
    geometry["spindrift"] = {"topology": "points", "attributes": {
        "POSITION": write_buf("spindrift_p", P, "vec3"), "phase": write_buf("spindrift_ph", ph, "vec2")},
        "widths": write_buf("spindrift_w", W, "f32")}
    program("spindrift")
    materials["spindrift"] = {"program": "spindrift", "inputs": {"phase": {"attribute": "phase"}}}
    nodes.append({"type": "mesh", "name": "spindrift", "geometry": "spindrift", "materials": ["spindrift"]})


BOLT_BASE = np.array([235.0, 0.0, -540.0])


def build_lightning(seed=3):
    rng = np.random.default_rng(seed)

    def branch(a, b, depth, rough):
        pts = [a, b]
        for _ in range(depth):
            new = [pts[0]]
            for p, q in zip(pts, pts[1:]):
                m = (p + q) / 2
                L = np.linalg.norm(q - p)
                m = m + rng.normal(0, rough * L, 3) * np.array([1, 0.3, 1])
                new += [m, q]
            pts = new
        return pts

    top = BOLT_BASE + np.array([-60.0, 430.0, 40.0])
    main = branch(top, BOLT_BASE, 7, 0.16)
    strokes = [(main, 0.45)]
    for _ in range(9):
        i = rng.integers(10, len(main) - 30)
        a = main[i]
        dirn = np.array([rng.normal(0, 1), -rng.uniform(0.6, 1.4), rng.normal(0, 1)])
        b = a + dirn / np.linalg.norm(dirn) * rng.uniform(40, 130)
        strokes.append((branch(a, b, 5, 0.2), 0.22))
    Ps, Is = [], []
    off = 0
    for pts, rad in strokes:
        pts = np.array(pts)
        n = len(pts)
        T = np.gradient(pts, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        ref = np.array([1.0, 0, 0])
        sides = 5
        P = []
        for k in range(n):
            nrm = np.cross(T[k], ref); nrm /= np.linalg.norm(nrm)
            bn = np.cross(T[k], nrm)
            rr = rad * (1 - 0.6 * k / n)
            for j in range(sides):
                a = 2 * math.pi * j / sides
                P.append(pts[k] + rr * (math.cos(a) * nrm + math.sin(a) * bn))
        P = np.array(P)
        idx = []
        for k in range(n - 1):
            for j in range(sides):
                a0 = k * sides + j
                a1 = k * sides + (j + 1) % sides
                idx += [a0, a0 + sides, a1, a1, a0 + sides, a1 + sides]
        Ps.append(P)
        Is.append(np.array(idx) + off)
        off += len(P)
    mesh("bolt", np.concatenate(Ps), np.concatenate(Is).astype(np.uint32))
    materials["bolt"] = {"inputs": {"base_color": [0, 0, 0], "emission_luminance": 0.0,
                                    "emission_color": [0.8, 0.86, 1.0]}}
    nodes.append({"type": "mesh", "name": "bolt", "geometry": "bolt", "materials": ["bolt"], "visible_shadow": False})
    nodes.append({"type": "light", "name": "flash", "shape": "point", "translation": r3(BOLT_BASE + [0, 220, 0]),
                  "energy": 0.0, "color": [0.8, 0.86, 1.0], "radius": 30.0})


def animate_lightning():
    ks = sorted(set([round(t, 5) for t, _ in story.FLASH] + [round(x, 5) for x in times(story.T_FLASH - 0.2,
                                                                                        story.T_FLASH + 0.7, 1 / 96)]))
    track(["materials", "bolt", "inputs", "emission_luminance"], [[t, round(1500.0 * story.flash(t), 1)] for t in ks])
    track(["nodes", "flash", "energy"], [[t, round(7.0e6 * story.flash(t), 1)] for t in ks])
    track(["materials", "sea", "inputs", "flash_power"], [[t, round(7.0e6 * story.flash(t), 1)] for t in ks])
    track(["nodes", "bolt", "visible"], [[0.0, False], [round(story.FLASH[0][0], 5), True], [round(story.FLASH[-1][0], 5), False]],
          "STEP")
    track(["materials", "sky", "inputs", "flash"], [[t, round(0.08 * story.flash(t), 5)] for t in ks])


def build_harbour():
    materials["harbour_lamp"] = {"inputs": {"base_color": [0.5, 0.5, 0.5], "emission_luminance": 900.0,
                                            "emission_color": [1.0, 0.7, 0.38]}}
    materials["harbour_red"] = {"inputs": {"base_color": [0.5, 0.5, 0.5], "emission_luminance": 300.0,
                                           "emission_color": [1.0, 0.05, 0.03]}}
    kids = []
    for i in range(7):
        x = -36.0 * i + 12.0
        kids.append({"type": "mesh", "name": f"hlamp{i}", "translation": [x, 3.5 + 0.4 * (i % 2), 4.0 * i],
                     "geometry": {"std": "sphere", "radius": 0.45, "segments": 12, "rings": 8},
                     "materials": ["harbour_lamp"], "visible_shadow": False})
    kids.append({"type": "mesh", "name": "hred", "translation": [40.0, 6.0, 6.0],
                 "geometry": {"std": "sphere", "radius": 0.8, "segments": 12, "rings": 8}, "materials": ["harbour_red"],
                 "visible_shadow": False})
    nodes.append({"type": "node", "name": "harbour", "translation": r3(HARBOUR), "children": kids})


def build_house():
    base = ROCK + np.array([5.5, ROCK_TOP, 3.5])
    materials["house_window"] = {"inputs": {"base_color": [0.05, 0.04, 0.03], "emission_luminance": 40.0,
                                            "emission_color": [1.0, 0.7, 0.38]}}
    materials["slate"] = {"inputs": {"base_color": [0.03, 0.03, 0.035], "specular_roughness": 0.25,
                                     "coat_weight": 0.8, "coat_roughness": 0.05}}
    nodes.append({"type": "node", "name": "house", "translation": r3(base), "rotation": {"euler": [0, 0.45, 0]},
                  "light_link_tags": ["world", "spill"], "children": [
        {"type": "mesh", "name": "house_body", "translation": [0, 1.6, 0], "geometry": {"std": "box", "size": [6.0, 3.2, 4.2]},
         "materials": ["tower"]},
        {"type": "mesh", "name": "house_roof", "translation": [0, 3.2, 0], "rotation": {"euler": [0, 0, 0]},
         "geometry": {"std": "extrude", "outline": [[-3.3, 0.0], [3.3, 0.0], [0.0, 1.7]], "depth": 4.6},
         "materials": ["slate"]},
        {"type": "mesh", "name": "house_win", "translation": [1.2, 1.7, 2.11], "geometry": {"std": "box", "size": [0.9, 1.0, 0.02]},
         "materials": ["house_window"]},
    ]})


def prepare():
    """Copy the programs, profiles and fetched assets next to the scene, so generated/ renders on its own."""
    assets = os.path.join(EXAMPLE, "assets")
    if not os.path.isdir(os.path.join(assets, "textures")) or not os.path.isdir(os.path.join(assets, "models")):
        sys.exit("assets/ is missing: run python3 tools/fetch_assets.py examples/photoreal/keepers-light first")
    for sub in ("programs", "profiles", "assets"):
        dst = os.path.join(SCENE_DIR, sub)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
    shutil.copytree(os.path.join(HERE, "programs"), os.path.join(SCENE_DIR, "programs"))
    shutil.copytree(os.path.join(HERE, "profiles"), os.path.join(SCENE_DIR, "profiles"))
    for sub in ("textures", "models"):
        shutil.copytree(os.path.join(assets, sub), os.path.join(SCENE_DIR, "assets", sub))


def main():
    prepare()
    build_sea()
    build_rock()
    build_lighthouse()
    build_world()
    build_mist()
    build_beams()
    animate_beams()
    build_boat()
    animate_boat()
    build_rain()
    build_spray()
    build_bow_spray()
    build_spindrift()
    build_lightning()
    animate_lightning()
    build_harbour()
    build_house()
    build_camera()
    animate_camera()
    scene = {
        "version": 2,
        "render": {"resolution": [1920, 1080], "fps": FPS, "duration": DURATION, "camera": "cam",
                   "motion_blur": {"shutter": 0.5}},
        "composition": {"view": {"program": "std/agx", "inputs": {"exposure": 0.0}}},
        "programs": programs,
        "materials": materials,
        "geometry": geometry,
        "buffers": buffers,
        "images": images,
        "nodes": nodes,
        "animation": [{"name": "shot", "tracks": tracks}],
    }
    waves.write_table(os.path.join(SCENE_DIR, "programs", "wavetable.slang"))
    with open(os.path.join(SCENE_DIR, "scene.json"), "w") as f:
        json.dump(scene, f, indent=1)
    print("wrote scene.json:", len(nodes), "nodes")


if __name__ == "__main__":
    main()
