"""Branching trees for crittercam v2.

- tube(): a swept, tapered tube along a polyline with parallel-transport frames and bark UVs.
- make_tree(): a seeded deciduous tree (clear bole, limbs, sub-branches, twigs, sparse autumn leaf cards).
- hero tree: the trunk the squirrel climbs, with real relief displaced from the oak bark height map at ~4 mm, and a
  low limb it walks out on. HERO_R / branch_point are shared with the camera so the lens rides the real surface.
All arrays are numpy; gen.py writes them out.
"""
import math
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1] / 'generated'
BARK_TILE = 0.7   # metres of bark per texture repeat (around and along)


def _frames(P):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    a = np.array([1.0, 0, 0]) if abs(T[0, 1]) > 0.9 or abs(T[0, 0]) < 0.9 else np.array([0, 1.0, 0])
    a = np.array([0, 0, 1.0]) if abs(np.dot(T[0], a)) > 0.9 else a
    Nn = np.cross(T[0], a); Nn /= np.linalg.norm(Nn)
    Ns = [Nn]
    for i in range(1, len(P)):
        v = Ns[-1] - np.dot(Ns[-1], T[i]) * T[i]
        Ns.append(v / np.linalg.norm(v))
    Ns = np.array(Ns)
    return T, Ns, np.cross(T, Ns)


def tube(P, R, sides, v0=0.0, radial=None):
    """P (n,3) spine, R (n,) radii. radial(i, ang) -> extra radius (displacement). Returns pos, uv, tris, v_end."""
    P = np.asarray(P, float); R = np.asarray(R, float)
    T, Nn, Bn = _frames(P)
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    circ = 2 * np.pi * max(R.max(), 1e-3)
    ut = max(1, round(circ / BARK_TILE))
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    pos = []; uv = []
    for i in range(len(P)):
        rr = R[i] + (radial(i, ang) if radial is not None else 0)
        ring = P[i] + (np.cos(ang)[:, None] * Nn[i] + np.sin(ang)[:, None] * Bn[i]) * np.broadcast_to(rr, ang.shape)[:, None]
        pos.append(ring)
        uv.append(np.c_[ang / (2 * np.pi) * ut, np.full(len(ang), -(v0 + seg[i]) / BARK_TILE)])
    pos = np.concatenate(pos); uv = np.concatenate(uv)
    n = sides + 1
    i = (np.arange(sides)[None, :] + n * np.arange(len(P) - 1)[:, None]).ravel()
    tris = np.r_[np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]
    return pos, uv, tris, v0 + seg[-1]


class Builder:
    def __init__(self): self.P, self.UV, self.T, self.n = [], [], [], 0
    def add(self, p, uv, t):
        self.P.append(p); self.UV.append(uv); self.T.append(t + self.n); self.n += len(p)
    def arrays(self):
        if not self.P: return None
        return np.concatenate(self.P), np.concatenate(self.UV), np.concatenate(self.T)


def _curve(p0, d0, length, n, rng, up_bias, wander):
    pts = [np.asarray(p0, float)]; d = np.asarray(d0, float) / np.linalg.norm(d0)
    step = length / (n - 1)
    for _ in range(n - 1):
        d = d + np.array([0, up_bias, 0]) * step + rng.normal(0, wander, 3) * step
        d /= np.linalg.norm(d)
        pts.append(pts[-1] + d * step)
    return np.array(pts)


def leaf_card(rng, size, cup=0.25):
    """small 4x3 curved card, unit UV (caller remaps)."""
    a = np.linspace(-0.5, 0.5, 4); b = np.linspace(-0.5, 0.5, 3)
    A, Bq = np.meshgrid(a, b)
    Y = cup * (2 * Bq) ** 2 * 0.25 + rng.uniform(-0.1, 0.15) * (2 * A) ** 2 * 0.25
    P = np.c_[A.ravel(), Y.ravel(), Bq.ravel() * 0.6] * size
    UV = np.c_[(A.ravel() + 0.5), (Bq.ravel() + 0.5)]
    i = np.array([0, 1, 2, 4, 5, 6]); i = i[:, None]
    tris = []
    for r in range(2):
        for c in range(3):
            k = r * 4 + c
            tris += [[k, k + 4, k + 1], [k + 1, k + 4, k + 5]]
    return P, UV, np.array(tris)


def _rot_to(v):
    """rotation matrix taking +X to unit v (for leaf cards)."""
    v = v / np.linalg.norm(v)
    x = np.array([1.0, 0, 0]); ax = np.cross(x, v); s = np.linalg.norm(ax); c = np.dot(x, v)
    if s < 1e-9: return np.eye(3)
    ax /= s; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + K * s + K @ K * (1 - c)


def add_leaves(L, rng, pts, leaf_rects, n_per, size_rng):
    """L: dict set -> Builder. pts: list of (position, direction). leaf_rects: list of (set, rect)."""
    for p, d in pts:
        for _ in range(n_per):
            s_, rect = leaf_rects[rng.integers(len(leaf_rects))]
            P, UV, T = leaf_card(rng, rng.uniform(*size_rng))
            u0, v0, u1, v1 = rect[:4]
            if (u1 - u0) < (v1 - v0): UV = UV[:, ::-1]
            UV = np.c_[u0 + UV[:, 0] * (u1 - u0), v0 + UV[:, 1] * (v1 - v0)]
            dir_ = d + rng.normal(0, 0.9, 3); dir_[1] -= 0.4
            Rm = _rot_to(dir_) @ _rot_axis(dir_, rng.uniform(0, 2 * np.pi))
            off = p + rng.normal(0, 0.06, 3)
            L.setdefault(s_, Builder()).add(P @ Rm.T + off, UV, T)


def _rot_axis(ax, a):
    ax = ax / np.linalg.norm(ax); c, s = math.cos(a), math.sin(a)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + K * s + K @ K * (1 - c)


def crown(Bk, L, rng, trunk_pts, trunk_R, H, leaf_rects, y_lo=0.42, y_hi=0.9, nlimb=(6, 9), leaf_n=7, skip_az=None):
    """limbs, sub-branches, twigs and leaves off a trunk spine."""
    ys = trunk_pts[:, 1]
    nl = rng.integers(*nlimb)
    az0 = rng.uniform(0, 2 * np.pi)
    for k in range(nl):
        rel = y_lo + (y_hi - y_lo) * (k + rng.uniform(0, 0.8)) / nl
        y = ys[0] + rel * (ys[-1] - ys[0])
        i = int(np.searchsorted(ys, y)); i = min(max(i, 1), len(ys) - 2)
        base = trunk_pts[i]; rt = trunk_R[i]
        az = az0 + k * 2.39996 + rng.normal(0, 0.3)
        el = math.radians(rng.uniform(25, 50) + 25 * rel)
        d = np.array([math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el)])
        Ll = H * rng.uniform(0.22, 0.34) * (1.15 - 0.6 * rel)
        lp = _curve(base, d, Ll, 9, rng, 0.08, 0.35)
        lr = np.linspace(rt * 0.55, 0.02, len(lp))
        p, uv, t, _ = tube(lp, lr, 10); Bk.add(p, uv, t)
        nsub = rng.integers(4, 7)
        for j in range(nsub):
            f = rng.uniform(0.25, 0.9); q = int(f * (len(lp) - 1))
            pd = lp[min(q + 1, len(lp) - 1)] - lp[max(q - 1, 0)]; pd /= np.linalg.norm(pd)
            side = np.cross(pd, [0, 1, 0]); side /= np.linalg.norm(side) + 1e-9
            sd = pd + side * rng.uniform(-1, 1) + np.array([0, rng.uniform(0.0, 0.5), 0])
            sl = Ll * (1 - f) * rng.uniform(0.45, 0.8) + 0.4
            sp = _curve(lp[q], sd, sl, 6, rng, 0.05, 0.6)
            sr = np.linspace(max(lr[q] * 0.55, 0.012), 0.008, len(sp))
            p, uv, t, _ = tube(sp, sr, 6); Bk.add(p, uv, t)
            tips = []
            for m in range(rng.integers(3, 6)):
                g = rng.uniform(0.3, 1.0); qq = int(g * (len(sp) - 1))
                td = sp[min(qq + 1, len(sp) - 1)] - sp[max(qq - 1, 0)]
                td = td / np.linalg.norm(td) + rng.normal(0, 0.6, 3)
                tp = _curve(sp[qq], td, rng.uniform(0.4, 1.0), 4, rng, -0.05, 0.8)
                p, uv, t, _ = tube(tp, np.linspace(0.008, 0.003, 4), 4); Bk.add(p, uv, t)
                tips += [(tp[-1], tp[-1] - tp[0]), (tp[2], tp[-1] - tp[0])]
            add_leaves(L, rng, tips, leaf_rects, leaf_n, (0.11, 0.17))
    # leader to the top
    return Bk, L


def make_tree(seed, H, r0, leaf_rects):
    rng = np.random.default_rng(seed)
    ys = np.r_[np.linspace(-0.3, 1.0, 6), np.linspace(1.3, H, 22)]
    lean = rng.normal(0, 0.015, 2)
    P = np.c_[lean[0] * ys + 0.08 * np.sin(ys * 0.35 + seed), ys, lean[1] * ys + 0.08 * np.cos(ys * 0.3 + seed)]
    R = r0 * (1 - 0.8 * np.clip(ys / H, 0, 1) ** 1.1) * (1 + 0.35 * np.exp(-np.maximum(ys, 0) / 0.5))
    R = np.maximum(R, 0.02)
    Bk = Builder(); L = {}
    p, uv, t, _ = tube(P, R, 22, radial=lambda i, a: R[i] * (0.04 * np.sin(3 * a + seed) + (0.12 * np.maximum(0, np.sin(5 * a + seed)) * math.exp(-max(P[i, 1], 0) / 0.3))))
    Bk.add(p, uv, t)
    crown(Bk, L, rng, P, R, H, leaf_rects, y_lo=0.30, nlimb=(8, 12), leaf_n=13)
    return Bk.arrays(), {k: b.arrays() for k, b in L.items()}


# ---------------------------------------------------------------- the hero tree
HERO_C = np.array([1.55, -3.55])     # trunk centre (x, z) on the floor
HERO_R0 = 0.42
HERO_H = 24.0
HERO_DISP = 0.016                    # metres of bark relief (peak to peak about 2x this)
BRANCH_Y = 6.7
BRANCH_AZ = -math.pi / 2             # points along -Z (towards the clearing and the sun)
BRANCH_EL = math.radians(10)
BRANCH_L = 5.2


def HERO_R(y, phi=0.0):
    """smooth radius (no bark relief) of the hero trunk at height y above its base."""
    y = np.asarray(y, float)
    r = HERO_R0 * (1 - 0.55 * np.clip(y / HERO_H, 0, 1)) * (1 + 0.8 * np.exp(-np.maximum(y, 0) / 0.45))
    roots = 0.22 * np.exp(-np.maximum(y, 0) / 0.32) * np.maximum(0, np.sin(5 * np.asarray(phi) + 1.3))
    return r * (1 + 0.035 * np.sin(3 * np.asarray(phi) + 0.7) + roots)


def branch_spine():
    d = np.array([math.cos(BRANCH_AZ) * math.cos(BRANCH_EL), math.sin(BRANCH_EL), math.sin(BRANCH_AZ) * math.cos(BRANCH_EL)])
    s = np.linspace(0, BRANCH_L, 60)
    start = np.array([0.0, BRANCH_Y, 0.0]) + d * HERO_R(BRANCH_Y) * 0.2
    P = start + s[:, None] * d - np.array([0, 1, 0]) * (0.05 * (s / BRANCH_L) ** 2 * BRANCH_L)[:, None]
    R = 0.16 * (1 - 0.72 * s / BRANCH_L) * (1 + 0.5 * np.exp(-s / 0.35))
    return P, R, d


def _disp_sampler(px_per_m):
    """bark height map resampled so one texel ~ the mesh spacing (relief below that comes from the normal map)."""
    im = Image.open(HERE / 'tex/hero_disp.png').convert('L')
    n = max(16, int(BARK_TILE * px_per_m))
    a = np.asarray(im.resize((n, n), Image.BOX), np.float32) / 255.0
    a = a - a.mean()
    def f(u, v):
        x = (np.asarray(u) % 1.0) * n; y = (np.asarray(v) % 1.0) * n
        x0 = np.floor(x).astype(int) % n; y0 = np.floor(y).astype(int) % n
        fx = x - np.floor(x); fy = y - np.floor(y)
        x1 = (x0 + 1) % n; y1 = (y0 + 1) % n
        return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy
    return f


def hero_tree(leaf_rects, spacing=0.004, lite=False):
    """returns dict of meshes in tree-local coords (base at origin): 'trunk' (dense, displaced), 'upper' + 'crown'
    (coarse bark), leaves {set: arrays}."""
    rng = np.random.default_rng(77)
    if lite: spacing = 0.012
    D = _disp_sampler(1.0 / spacing)
    out = {}
    # dense trunk from below ground to 9.5 m: build the grid directly (cylindrical, vertical axis)
    circ = 2 * np.pi * HERO_R0 * 1.2
    nph = int(circ / spacing); ut = max(1, round(2 * np.pi * HERO_R0 / BARK_TILE))
    ys = np.r_[np.arange(-0.3, 9.5, spacing)]
    phi = np.linspace(0, 2 * np.pi, nph + 1)
    PH, Y = np.meshgrid(phi, ys)
    U = PH / (2 * np.pi) * ut; V = -Y / BARK_TILE
    Rr = HERO_R(Y, PH) + HERO_DISP * 2 * D(U, V)   # same (u, v) as the colour/normal maps
    P = np.stack([np.cos(PH) * Rr, Y, np.sin(PH) * Rr], -1).reshape(-1, 3)
    n = nph + 1
    i = (np.arange(nph)[None, :] + n * np.arange(len(ys) - 1)[:, None]).ravel()
    T = np.r_[np.stack([i, i + n, i + 1], 1), np.stack([i + 1, i + n, i + n + 1], 1)]
    out['trunk'] = (P, np.c_[U.ravel(), V.ravel()], T)
    # coarse upper trunk and crown
    Bk = Builder(); L = {}
    yu = np.linspace(9.4, HERO_H, 24)
    Pu = np.c_[np.zeros_like(yu), yu, np.zeros_like(yu)]
    Ru = HERO_R(yu)
    p, uv, t, _ = tube(Pu, Ru, 28, v0=9.4); Bk.add(p, uv, t)
    crown(Bk, L, rng, Pu, Ru, HERO_H, leaf_rects, y_lo=0.25, y_hi=0.92, nlimb=(9, 12), leaf_n=13)
    # the walking branch: dense displaced tube for the first 2.2 m, sub-branches and leaves further out
    BP, BR, bd = branch_spine()
    sides = int(2 * np.pi * BR.max() / (spacing * 1.5))
    k = 60   # displaced along the whole limb (a coarse outer tube left a visible collar)
    Pd = np.array([np.interp(np.linspace(0, BRANCH_L * k / 59, k * 8), np.linspace(0, BRANCH_L, 60), BP[:, c]) for c in range(3)]).T
    Rd = np.interp(np.linspace(0, BRANCH_L * k / 59, k * 8), np.linspace(0, BRANCH_L, 60), BR)
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pd, axis=0), axis=1))]
    ring_n = max(8, int(sl[-1] / (spacing * 1.5)))
    s2 = np.linspace(0, sl[-1], ring_n)
    Pd = np.array([np.interp(s2, sl, Pd[:, c]) for c in range(3)]).T; Rd = np.interp(s2, sl, Rd)
    utb = max(1, round(2 * np.pi * Rd.max() / BARK_TILE))
    def radial(ii, a):
        return HERO_DISP * 1.2 * D(a / (2 * np.pi) * utb, -s2[ii] / BARK_TILE)
    p, uv, t, _ = tube(Pd, Rd, sides, radial=radial)
    out['branch'] = (p, uv, t)
    Po = BP[20:]; Ro = BR[20:]
    for j in range(12):
        f = (j + rng.uniform(0, 1)) / 12 * 0.9 + 0.05; q = int(f * (len(Po) - 1))
        sd = bd * 0.6 + np.cross(bd, [0, 1, 0]) * (1 if j % 2 else -1) * rng.uniform(0.6, 1.3) + np.array([0, rng.uniform(0.0, 0.7), 0])
        sp = _curve(Po[q], sd, rng.uniform(1.0, 2.3) * (1.1 - 0.5 * f), 6, rng, 0.10, 0.5)
        p, uv, t, _ = tube(sp, np.linspace(Ro[q] * 0.35, 0.008, len(sp)), 6); Bk.add(p, uv, t)
        tips = []
        for m in range(rng.integers(3, 6)):
            g = rng.uniform(0.3, 1.0); qq = int(g * (len(sp) - 1))
            td = sp[min(qq + 1, len(sp) - 1)] - sp[max(qq - 1, 0)]; td = td / np.linalg.norm(td) + rng.normal(0, 0.6, 3)
            tp = _curve(sp[qq], td, rng.uniform(0.3, 0.7), 4, rng, -0.05, 0.8)
            p, uv, t, _ = tube(tp, np.linspace(0.007, 0.003, 4), 4); Bk.add(p, uv, t)
            tips += [(tp[-1], tp[-1] - tp[0]), (tp[2], tp[-1] - tp[0])]
        add_leaves(L, rng, tips, leaf_rects, 12, (0.07, 0.11))
    tips = []
    for j in range(26):
        f = rng.uniform(0.0, 1.0); q = int(f * (len(Po) - 1))
        side = np.cross(bd, [0, 1, 0]) * rng.choice([-1, 1])
        td = side * rng.uniform(0.4, 1.0) + np.array([0, rng.uniform(-0.3, 0.8), 0]) + bd * rng.uniform(0, 0.6)
        tp = _curve(Po[q] + side * Ro[q] * 0.8, td, rng.uniform(0.25, 0.6), 4, rng, 0.0, 0.8)
        p, uv, t, _ = tube(tp, np.linspace(0.008, 0.003, 4), 4); Bk.add(p, uv, t)
        tips += [(tp[-1], tp[-1] - tp[0]), (tp[1], tp[-1] - tp[0])]
    add_leaves(L, rng, tips, leaf_rects, 9, (0.07, 0.11))
    out['upper'] = Bk.arrays()
    out['leaves'] = {k_: b.arrays() for k_, b in L.items()}
    return out


def branch_frame(s):
    """point on the walking branch's axis at arc length s (approx), its radius and direction."""
    BP, BR, _ = branch_spine()
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BP, axis=0), axis=1))]
    p = np.array([np.interp(s, sl, BP[:, c]) for c in range(3)])
    r = float(np.interp(s, sl, BR))
    d = np.array([np.interp(s + 0.05, sl, BP[:, c]) for c in range(3)]) - np.array([np.interp(max(s - 0.05, 0), sl, BP[:, c]) for c in range(3)])
    return p, r, d / np.linalg.norm(d)
