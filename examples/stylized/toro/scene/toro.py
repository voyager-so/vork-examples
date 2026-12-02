"""Toro, the paper-lantern spirit.

A washi body pinched at twelve bamboo ribs, lacquer caps, an off-centre handle, stick legs with bead feet, and a
real candle whose light leaves only through the paper.
- the face is ink decals 0.25 mm outside the paper (replacement shapes, like a stop-motion face kit), so the eyes
  can blink, close, squint and dart sideways; the blush and the vermilion bands stay painted on the paper;
- the legs are honest telescopes (a sleeve fixed at the hip, a rod fixed at the ankle), never scaled;
- the body frame's origin is the hip, so squash and stretch pivot there.
The body frame faces +Z, Y up, metres.
"""
import math, os
import numpy as np
from mesh import Mesh, merge, T, S, sphere, tube, revolve, grid_surface, recompute_normals, torus
from common import Kit, closed_out, face_out, save_rgb, save_gray, ss, Rx, Ry, Rz, quat, rot_from_to, spring, r6, track, light
from noise import spectral_rect, normal_from_height, enc_normal
from PIL import Image
from common import TEX

Y0 = 0.045        # bottom of the paper above the ground at rest
H = 0.15          # paper height
R = 0.066
NRIB = 12
HIP_X, HIP_Y = 0.018, Y0 + 0.004
FOOT_R = np.array([0.011, 0.0065, 0.016])          # foot ellipsoid radii
FOOT_X, FOOT_Z = 0.030, 0.011                      # rest foot centre in the body's ground frame
ANKLE = np.array([0.0, 0.0035, -0.005])            # ankle in the foot's frame
SLEEVE, ROD = 0.026, 0.034                         # telescope: sleeve fixed at the hip, rod fixed at the ankle
# shortest: the collar clears the foot and the rod's top stays inside the base cap; longest: 3 mm of rod left in the sleeve
LEG_MIN, LEG_MAX = max(SLEEVE + 0.005, ROD - 0.004), SLEEVE + ROD - 0.003
TOP = Y0 + H + 0.011 + 0.032 - HIP_Y               # top of the handle above the hip
FACE_T = 0.53                                      # eye line as a fraction of the paper height
GLOW_W = 0.8                                       # candle watts at glow 1
EYES = ("open", "wide", "half", "low", "happy", "shut", "tight")
MOUTHS = ("smile", "small", "o", "frown", "grin")


def paper_r(t):
    """Radius of the paper at height fraction t (0 bottom .. 1 top), pinched at each rib."""
    t = np.asarray(t, float)
    base = R * (1 - np.abs(2 * t - 1) ** 2.4) ** 0.42
    base = np.maximum(base, 0.034)
    pinch = 1 - 0.022 * (0.5 + 0.5 * np.cos(2 * math.pi * t * NRIB))
    return base * pinch


def paper_mesh():
    def fn(U, V):
        th = U * 2 * math.pi
        t = 0.02 + V * 0.96
        r = paper_r(t)
        return np.stack([r * np.cos(th), Y0 + t * H - HIP_Y, -r * np.sin(th)], -1)
    return face_out(grid_surface(fn, 288, 384, wrap_u=True))


def on_paper(a, b, off=0.00025):
    """Map face-plane metres (a to Toro's left, b up from the eye line) onto the paper, off metres outside it."""
    t = FACE_T + np.asarray(b, float) / (0.96 * H)   # t is the mesh V (texture v); the mesh rows span 0.02..0.98 of H
    r = paper_r(0.02 + 0.96 * t)
    th = 1.5 * math.pi + np.asarray(a, float) / r
    r = r + off
    return np.stack([r * np.cos(th), Y0 + (0.02 + 0.96 * t) * H - HIP_Y, -r * np.sin(th)], -1)


# ------------------------------------------------------------------ ink decals (built in the face plane)
def _finish(ab, idx):
    P = on_paper(ab[:, 0], ab[:, 1])
    m = recompute_normals(Mesh(P, None, np.zeros((len(P), 2)), np.asarray(idx).reshape(-1)))
    return face_out(m)


def ink_blob(cx, cy, rx, ry, hole=None, M=128, K=14):
    """An ellipse of ink, optionally with an elliptical hole (hx, hy, hrx, hry): the paper shining through."""
    hx, hy, hrx, hry = hole if hole else (cx, cy, 2e-5, 2e-5)
    phi = np.linspace(0, 2 * math.pi, M, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    # ray from the hole centre to the outer ellipse
    px, py = (hx - cx) / rx, (hy - cy) / ry; dx, dy = c / rx, s / ry
    A = dx * dx + dy * dy; B = 2 * (px * dx + py * dy); C = px * px + py * py - 1
    tout = (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)
    tin = 1 / np.sqrt((c / hrx) ** 2 + (s / hry) ** 2)
    k = np.linspace(0, 1, K + 1)[:, None]
    rad = tin[None] + (tout - tin)[None] * k
    ab = np.stack([hx + rad * c[None], hy + rad * s[None]], -1).reshape(-1, 2)
    i = np.arange((K + 1) * M).reshape(K + 1, M)
    a_, b_ = i[:-1], np.roll(i[:-1], -1, 1); c_, d_ = np.roll(i[1:], -1, 1), i[1:]
    idx = np.stack([a_, b_, c_, a_, c_, d_], -1).reshape(-1)
    return _finish(ab, idx)


def ink_stroke(pts, w, N=96, C=5, cap=10):
    """A brush stroke of half-width w along a polyline in the face plane, with round ends."""
    pts = np.asarray(pts, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    u = np.linspace(0, L[-1], N)
    P = np.stack([np.interp(u, L, pts[:, 0]), np.interp(u, L, pts[:, 1])], -1)
    tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nr = np.stack([-tg[:, 1], tg[:, 0]], -1)
    k = np.linspace(-1, 1, C)
    ab = (P[:, None] + nr[:, None] * (k[None, :, None] * w)).reshape(-1, 2)
    i = np.arange(N * C).reshape(N, C)
    a_, b_, c_, d_ = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    idx = [np.stack([a_, b_, c_, a_, c_, d_], -1).reshape(-1)]
    abs_ = [ab]; off = len(ab)
    for end, sgn in ((0, -1), (N - 1, 1)):
        ang = np.linspace(-math.pi / 2, math.pi / 2, cap + 1)
        d = (np.cos(ang)[:, None] * tg[end] * sgn + np.sin(ang)[:, None] * nr[end]) * w
        fan = np.vstack([P[end], P[end] + d])
        abs_.append(fan)
        idx.append(np.array([[off, off + 1 + j, off + 2 + j] for j in range(cap)]).reshape(-1))
        off += len(fan)
    return _finish(np.vstack(abs_), np.concatenate(idx))


EX, EY = 0.0216, 0.0          # eye centres at (+-EX, EY) in the face plane
MY = -0.0158                  # mouth line


def eye_meshes():
    out = {}
    def both(fn):
        return merge([fn(-1), fn(1)])
    out["open"] = both(lambda s: ink_blob(s * EX, EY, 0.0085, 0.0125, hole=(s * EX + 0.0023, EY + 0.0052, 0.0028, 0.0034)))
    out["wide"] = both(lambda s: ink_blob(s * EX, EY + 0.001, 0.0096, 0.0140, hole=(s * EX + 0.0026, EY + 0.0066, 0.0034, 0.0040)))
    out["half"] = both(lambda s: ink_blob(s * EX, EY - 0.0030, 0.0085, 0.0072, hole=(s * EX + 0.0023, EY - 0.0008, 0.0020, 0.0022)))
    out["low"] = both(lambda s: ink_blob(s * EX, EY - 0.0048, 0.0086, 0.0034))
    x = np.linspace(-1, 1, 41)
    arc = lambda s, up: ink_stroke(np.c_[s * EX + 0.0088 * x, EY - 0.001 + up * 0.0062 * (1 - x * x) - up * 0.002], 0.0014)
    out["happy"] = both(lambda s: arc(s, 1))            # ^ ^
    out["shut"] = both(lambda s: arc(s, -1))            # peaceful or sad lids
    out["tight"] = both(lambda s: merge([               # > <
        ink_stroke(np.array([[s * (EX + 0.0090), EY + 0.0078], [s * (EX - 0.0075), EY]]), 0.0016),
        ink_stroke(np.array([[s * (EX + 0.0090), EY - 0.0078], [s * (EX - 0.0075), EY]]), 0.0016)]))
    return out


def mouth_meshes():
    x = np.linspace(-1, 1, 41)
    out = {"smile": ink_stroke(np.c_[0.0118 * x, MY - 0.002 + 0.0046 * x * x], 0.0012),
           "small": ink_stroke(np.c_[0.0055 * x, MY + 0.0004 * np.sin(x * 3.0)], 0.0012),
           "frown": ink_stroke(np.c_[0.0085 * x, MY + 0.0015 - 0.0034 * x * x], 0.0012),
           "o": ink_blob(0.0, MY, 0.0036, 0.0044)}
    # grin: an open D of ink (flat top, round bottom)
    th = np.linspace(0, math.pi, 41)
    top = np.c_[0.0125 * x, np.full(41, MY + 0.0022)]
    g = [ink_stroke(top, 0.0011)]
    for k in np.linspace(0.12, 1.0, 9):
        g.append(ink_stroke(np.c_[0.0125 * np.cos(th) * 1.0, MY + 0.0022 - 0.0088 * k * np.sin(th)], 0.0011))
    out["grin"] = merge(g)
    return out


# ------------------------------------------------------------------ textures
def paper_texture(w=4096, h=2048):
    """Washi with long fibres and clouds, vermilion bands top and bottom, a soft blush under each eye."""
    y, x = np.mgrid[0:h, 0:w]
    u = x / w; v = y / h
    fib = spectral_rect(h, w, 1.0, 91, fmin=120, fmax=1400)
    clouds = spectral_rect(h, w, 2.4, 92, fmin=2, fmax=60)
    # long kozo fibres: a few thousand faint curved hairs
    rng = np.random.default_rng(5)
    hair = np.zeros((h, w), np.float32)
    for _ in range(2600):
        n = rng.integers(60, 260); x0, y0 = rng.uniform(0, w), rng.uniform(0, h); a = rng.uniform(0, math.pi)
        s = np.arange(n); bend = rng.normal(0, 0.004)
        xs = (x0 + np.cos(a + bend * s) * s).astype(int) % w; ys = np.clip((y0 + np.sin(a + bend * s) * s).astype(int), 0, h - 1)
        hair[ys, xs] += rng.uniform(0.3, 1.0)
    hair = np.clip(hair, 0, 1.5)
    base = np.array([0.95, 0.72, 0.42])
    paper = base * (0.93 + 0.035 * np.clip(fib, -2, 2)[..., None] + 0.045 * np.clip(clouds, -2, 2)[..., None]) * (1 - 0.10 * hair[..., None])
    circ = 2 * math.pi * R
    red = np.zeros((h, w))
    for sgn in (-1, 1):
        e = ((u - (0.75 + sgn * 0.105)) * circ / 0.012) ** 2 + ((v - 0.44) * H / 0.007) ** 2
        red = np.maximum(red, 0.45 * ss(1.0, 0.2, e))
    band = ss(0.075, 0.07, v) * ss(0.02, 0.025, v) + ss(0.925, 0.93, v) * ss(0.98, 0.975, v)
    red = np.maximum(red, band * 0.9)
    a = paper * (1 - red[..., None]) + np.array([0.75, 0.08, 0.03]) * red[..., None]
    save_rgb("washi_a.png", a)
    hgt = 0.6 * np.clip(fib, -2, 2) + 2.0 * hair
    Image.fromarray(enc_normal(normal_from_height(hgt, 0.55))).save(os.path.join(TEX, "washi_n.png"))


def wood_texture(name, seed, base, dark, n=512):
    """Fine straight grain (along v) for bamboo and beads."""
    from noise import spectral
    g = spectral(n, 1.4, seed, fmin=4, fmax=200, aniso=(1.0, 0.06))
    c = spectral(n, 2.2, seed + 1, fmin=1, fmax=12)
    t = np.clip(0.5 + 0.28 * g + 0.2 * c, 0, 1)[..., None]
    save_rgb(name + "_a.png", np.asarray(base) * (1 - t) + np.asarray(dark) * t)
    Image.fromarray(enc_normal(normal_from_height(g, 0.5))).save(os.path.join(TEX, name + "_n.png"))
    save_gray(name + "_r.png", 0.32 + 0.12 * t[..., 0])


# ------------------------------------------------------------------ the kit
def build():
    k = Kit("toro")
    paper_texture()
    k.image("washi_a", "washi_a.png", data=False); k.image("washi_n", "washi_n.png")
    k.mats["washi"] = {"inputs": {"base_color": {"image": "washi_a"}, "subsurface_color": {"image": "washi_a"},
                                  "subsurface_weight": 1.0, "geometry_thin_walled": True, "geometry_normal": {"image": "washi_n"},
                                  "subsurface_scatter_anisotropy": 0.35, "specular_roughness": 0.55, "specular_weight": 0.6}}
    k.mats["ink"] = {"inputs": {"base_color": [0.018, 0.014, 0.012], "specular_roughness": 0.5, "specular_weight": 0.5}}
    k.mats["rib"] = {"inputs": {"base_color": [0.25, 0.15, 0.06], "specular_roughness": 0.5}}
    k.mats["lacquer"] = {"inputs": {"base_color": [0.02, 0.015, 0.012], "specular_roughness": 0.18, "coat_weight": 1.0,
                                    "coat_roughness": 0.08}}
    wood_texture("bamboo", 41, (0.58, 0.42, 0.19), (0.36, 0.24, 0.09))
    wood_texture("bead", 43, (0.40, 0.26, 0.13), (0.22, 0.13, 0.06))
    for w, coat in (("bamboo", 0.4), ("bead", 0.6)):
        for s in ("_a", "_n", "_r"):
            k.image(w + s, w + s + ".png", data=(s != "_a"))
        k.mats[w] = {"inputs": {"base_color": {"image": w + "_a"}, "geometry_normal": {"image": w + "_n"},
                                "specular_roughness": {"image": w + "_r"}, "coat_weight": coat, "coat_roughness": 0.25}}
    k.mats["wax"] = {"inputs": {"base_color": [0.9, 0.85, 0.75], "subsurface_weight": 0.8, "subsurface_color": [1.0, 0.85, 0.6],
                                "subsurface_radius": 0.004, "specular_roughness": 0.4}}
    k.mats["flame"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0.0, "emission_luminance": 30.0,
                                  "emission_color": [1.0, 0.62, 0.22]}}
    body = {"type": "node", "name": "toro", "children": []}
    tag = ("char",)
    k.mesh("paper", paper_mesh(), "washi", tags=tag, parent=body)
    ribs = []
    for i in range(1, NRIB):
        t = i / NRIB
        ribs.append(torus(float(paper_r(t)) - 0.0016, 0.0009, 128, 8).xf(T(0, Y0 + t * H - HIP_Y, 0)))
    k.mesh("ribs", merge(ribs), "rib", tags=tag, parent=body)
    rb = float(paper_r(0.02)); rt = float(paper_r(0.98))
    cap_b = revolve([(0.0, -0.008), (rb + 0.004, -0.008), (rb + 0.006, -0.004), (rb + 0.006, 0.006), (rb - 0.002, 0.008), (0.0, 0.008)], 128, sub=4)
    cap_t = revolve([(0.0, -0.006), (rt - 0.002, -0.006), (rt + 0.006, -0.004), (rt + 0.006, 0.006), (rt + 0.002, 0.009), (0.0, 0.009)], 128, sub=4)
    k.mesh("caps", merge([closed_out(cap_b).xf(T(0, Y0 + 0.02 * H - 0.002 - HIP_Y, 0)),
                          closed_out(cap_t).xf(T(0, Y0 + 0.98 * H + 0.002 - HIP_Y, 0))]), "lacquer", tags=tag, parent=body)
    pts = [(0.028 * math.cos(a) - 0.002, 0.032 * math.sin(a) ** 0.9, 0.004 * math.sin(a * 2)) for a in np.linspace(0, math.pi, 64)]
    hm = tube(np.array(pts), 0.0022, 16); hm.uv = hm.uv * 30
    k.mesh("handle", hm, "bamboo", tags=tag, parent=body, translation=[0, Y0 + H + 0.011 - HIP_Y, 0])
    cy0 = Y0 + 0.02 * H + 0.006 - HIP_Y
    cand = revolve([(0, 0), (0.010, 0), (0.010, 0.030), (0.008, 0.031), (0, 0.030)], 48)
    k.mesh("candle", closed_out(cand).xf(T(0, cy0, 0)), "wax", tags=tag, parent=body)
    fy = cy0 + 0.031
    flame = revolve([(0, 0), (0.0035, 0.003), (0.0042, 0.007), (0.003, 0.012), (0.0012, 0.017), (0, 0.020)], 32, sub=4)
    k.mesh("flame", closed_out(flame), "flame", tags=tag, parent=body, visible_shadow=False, translation=[0, fy, 0])
    body["children"].append(light(name="candlelight", shape="point", radius=0.004, energy=GLOW_W, color=[1.0, 0.62, 0.28],
                                  translation=[0, fy + 0.008, 0]))
    # the face kit: eyes under one node that can turn about the body axis (a sideways glance), mouths on the body
    eyes = {"type": "node", "name": "eyes", "children": []}
    for name, m in eye_meshes().items():
        k.mesh("eyes_" + name, m, "ink", tags=tag, parent=eyes, visible=(name == "open"))
    body["children"].append(eyes)
    for name, m in mouth_meshes().items():
        k.mesh("mouth_" + name, m, "ink", tags=tag, parent=body, visible=(name == "smile"))
    k.nodes.append(body)
    # legs: sleeve from the hip (mesh runs 0..-SLEEVE along Y, with a collar), rod from the ankle (0..+ROD), bead feet
    sl = merge([tube(np.array([[0, 0.001, 0], [0, -SLEEVE * 0.5, 0], [0, -SLEEVE, 0]]), 0.0041, 16),
                torus(0.0041, 0.0011, 24, 10).xf(T(0, -SLEEVE + 0.0006, 0))])
    rod = tube(np.array([[0, 0, 0], [0, ROD * 0.5, 0], [0, ROD, 0]]), 0.0029, 16)
    foot = closed_out(sphere(1.0, 48, 24, scale=tuple(FOOT_R)))
    sl.uv = sl.uv * 30; rod.uv = rod.uv * 30
    k.geom("sleeve", sl); k.geom("rod", rod); k.geom("foot", foot)
    for side in "LR":
        k.nodes.append(k.node("slv" + side, "sleeve", "bamboo", tag))
        k.nodes.append(k.node("rod" + side, "rod", "bead", tag))
        k.nodes.append(k.node("foot" + side, "foot", "bead", tag))
    k.foot_mesh = foot
    k.flame_y = fy
    return k


# ------------------------------------------------------------------ the rig
def glow_color(g):
    """Candle colour: redder when low, a touch whiter when it flares."""
    lo, mid, hi = np.array([1.0, 0.40, 0.10]), np.array([1.0, 0.62, 0.28]), np.array(GOLD)
    if g <= 1:
        return lo + (mid - lo) * float(ss(0.1, 1.0, g))
    return mid + (hi - mid) * float(ss(1.0, 1.6, g))


GOLD = [1.0, 0.50, 0.13]     # joy is a deeper gold, not a whiter one (AgX bleaches bright warm light)


def glow_watts(g):
    """Candle watts: linear up to rest, then gently (the colour carries the joy, the flare is brief)."""
    return GLOW_W * (g if g <= 1 else 1 + 0.45 * (g - 1))


def body_R(yaw, fwd, side):
    """Body rotation: turn about Y, then bow forward (fwd > 0 tips the top toward the face) and lean sideways."""
    return Ry(yaw) @ Rx(fwd) @ Rz(side)


def bake(ts, P, flicker_seed=3):
    """Turn per-sample poses into tracks.

    ts: sample times. P: dict of arrays, one row per sample:
      org (N,3) hip position in the world; yaw, fwd, side (N) body angles; sy (N) squash (1 = rest; volume kept);
      footL, footR (N,3) foot centres; fyawL, fyawR (N) foot headings; fpitL, fpitR (N) toe-down pitch;
      glow (N) candle level (1 = normal); dart (N) eye turn about the body axis (rad, + to Toro's left);
      eyes, mouth: lists of names per sample (switched on frame boundaries by the caller's sampling);
      Rext, fRextL, fRextR: optional lists of 3x3 rotations applied on top (a raft's rock).
    Returns (tracks, derived) where derived holds the world transforms the audit needs."""
    N = len(ts); dt = float(ts[1] - ts[0]) if N > 1 else 1 / 96
    org = np.asarray(P["org"], float)
    one = np.ones(N)
    yaw = P.get("yaw", 0 * one); fwd = P.get("fwd", 0 * one); side = P.get("side", 0 * one); sy = P.get("sy", one)
    glow = P.get("glow", one); dart = P.get("dart", 0 * one)
    # secondary motion: handle and flame lag the body's acceleration (in the body's own frame)
    acc = np.gradient(np.gradient(org, dt, axis=0), dt, axis=0) if N > 4 else np.zeros((N, 3))
    ax = np.array([(Ry(yaw[i]).T @ acc[i])[0] for i in range(N)]); az = np.array([(Ry(yaw[i]).T @ acc[i])[2] for i in range(N)])
    hsx = spring(np.clip(az * 0.004, -0.6, 0.6), dt, 3.0, 0.12) if N > 4 else 0 * one     # swing fore-aft
    hsz = spring(np.clip(-ax * 0.004, -0.6, 0.6), dt, 3.0, 0.12) if N > 4 else 0 * one
    flx = spring(np.clip(az * 0.006, -0.7, 0.7), dt, 6.0, 0.2) if N > 4 else 0 * one
    flz = spring(np.clip(-ax * 0.006, -0.7, 0.7), dt, 6.0, 0.2) if N > 4 else 0 * one
    fls = spring(np.clip(-acc[:, 1] * 0.002, -0.4, 0.4), dt, 7.0, 0.2) if N > 4 else 0 * one
    rng = np.random.default_rng(flicker_seed)
    nz = np.convolve(rng.normal(0, 1, N + 40), np.ones(6) / 6, "same")[:N]
    nz2 = np.convolve(rng.normal(0, 1, N + 40), np.ones(4) / 4, "same")[:N]
    keys = {}
    def put(name, i, v):
        keys.setdefault(name, []).append([round(float(ts[i]), 6), v])
    prevq = {}
    def qc(key, m):
        q = quat(m)
        if key in prevq and np.dot(prevq[key], q) < 0:
            q = -q
        prevq[key] = q
        return [round(float(v), 7) for v in q]
    D = {"R": [], "S": [], "org": org, "foot": {"L": [], "R": []}, "leg": {"L": [], "R": []}}
    for i in range(N):
        Rm = body_R(yaw[i], fwd[i], side[i]); s = float(sy[i]); sxz = 1 / math.sqrt(s)
        if "Rext" in P:                       # the tilt of whatever Toro stands on (a rocking raft)
            Rm = P["Rext"][i] @ Rm
        Sv = np.array([sxz, s, sxz])
        D["R"].append(Rm); D["S"].append(Sv)
        put("toro.t", i, r6(org[i])); put("toro.r", i, qc("toro", Rm)); put("toro.s", i, r6(Sv))
        put("handle.r", i, qc("h", Rx(hsx[i] * 0.7) @ Rz(hsz[i] * 0.7)))
        put("flame.r", i, qc("f", Rx(flx[i] * 0.8 + 0.05 * nz[i]) @ Rz(flz[i] * 0.8 + 0.05 * nz2[i])))
        g = float(glow[i])
        fs = (1 + 0.10 * nz[i] + fls[i]) * (0.55 + 0.45 * min(g, 1.6))
        put("flame.s", i, [round(1 / math.sqrt(max(fs, 0.4)), 5), round(max(fs, 0.2), 5), round(1 / math.sqrt(max(fs, 0.4)), 5)])
        put("light.e", i, round(glow_watts(g) * (1 + 0.08 * nz[i]), 5))
        put("light.c", i, r6(glow_color(g)))
        put("flame.e", i, round(30.0 * (0.25 + 0.75 * g) * (1 + 0.12 * nz[i]), 3))
        put("eyes.r", i, qc("e", Ry(dart[i])))
        for sd, sgn in (("L", -1), ("R", 1)):
            fpos = np.asarray(P["foot" + sd][i], float)
            Rf = Ry(P["fyaw" + sd][i]) @ Rx(P["fpit" + sd][i]) if ("fpit" + sd) in P else Ry(P["fyaw" + sd][i])
            if "fRext" + sd in P:
                Rf = P["fRext" + sd][i] @ Rf
            put(f"foot{sd}.t", i, r6(fpos)); put(f"foot{sd}.r", i, qc("ft" + sd, Rf))
            hip = org[i] + Rm @ (np.array([sgn * HIP_X, 0.0, 0.0]) * Sv)
            ank = fpos + Rf @ ANKLE
            d = ank - hip; L = float(np.linalg.norm(d))
            Rl = rot_from_to([0, -1.0, 0], d)
            put(f"slv{sd}.t", i, r6(hip)); put(f"slv{sd}.r", i, qc("sl" + sd, Rl))
            put(f"rod{sd}.t", i, r6(ank)); put(f"rod{sd}.r", i, qc("rd" + sd, Rl))
            D["foot"][sd].append((fpos, Rf)); D["leg"][sd].append(L)
    paths = {"toro.t": ["nodes", "toro", "translation"], "toro.r": ["nodes", "toro", "rotation"], "toro.s": ["nodes", "toro", "scale"],
             "handle.r": ["nodes", "handle", "rotation"], "flame.r": ["nodes", "flame", "rotation"], "flame.s": ["nodes", "flame", "scale"],
             "light.e": ["nodes", "candlelight", "energy"], "light.c": ["nodes", "candlelight", "color"],
             "flame.e": ["materials", "flame", "inputs", "emission_luminance"], "eyes.r": ["nodes", "eyes", "rotation"]}
    for sd in "LR":
        for part in ("slv", "rod", "foot"):
            for kx, prop in (("t", "translation"), ("r", "rotation")):
                paths[f"{part}{sd}.{kx}"] = ["nodes", part + sd, prop]
    tracks = [track(paths[kx], v) for kx, v in keys.items()]
    # face replacement: one visibility track per shape, switching only where the name changes
    for kind, names, all_ in (("eyes", P.get("eyes"), EYES), ("mouth", P.get("mouth"), MOUTHS)):
        if names is None:
            continue
        for nm in all_:
            ks = []; prev = None
            for i in range(N):
                on = names[i] == nm
                if on != prev:
                    ks.append([round(float(ts[i]), 6), bool(on)]); prev = on
            tracks.append(track(["nodes", f"{kind}_{nm}", "visible"], ks, "STEP"))
    return tracks, D
