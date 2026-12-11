"""Growth rules for the flora of the terminator.

Two things never change for a plant here: where the light comes from (+X, a hand's breadth
above the horizon) and where the wind comes from (-X, the night side). So nothing is radially
symmetric. Every form is a collector held broadside to the star with its back braced to the wind:

  shingle   a ground-hugging mound tiled on its sunward side with scale leaves (phyllotaxis on a dome)
  fan       pleated sails on short stalks, dished toward the star, tallest at the back
  comb      a rank of strap blades standing broadside to the light, like the teeth of a comb
  mat       leathery lobes creeping over wet ground at the waterline
  tree      a sea-fan: branching confined to the plane that faces the star (space colonisation in 2D)
  litter    what they shed: curled dead scales, snapped ribs, torn sail

Prototype frame: +X toward the star, +Y up, origin on the ground. Metres.
Vertex attribute A = (dead 0..1, thick 0..1, edge 0..1, random 0..1).
"""
import numpy as np


class Mesh:
    def __init__(self):
        self.P = []; self.N = []; self.UV = []; self.A = []; self.I = []
        self.n = 0

    def add(self, P, N, UV, A, I):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        self.P.append(P); self.N.append(np.asarray(N, dtype=np.float64).reshape(-1, 3))
        self.UV.append(np.asarray(UV, dtype=np.float64).reshape(-1, 2))
        self.A.append(np.asarray(A, dtype=np.float64).reshape(-1, 4))
        self.I.append(np.asarray(I, dtype=np.int64).reshape(-1) + self.n)
        self.n += len(P)

    def grid(self, P, UV, A):
        """A sheet from a (m, n, 3) array of points; normals from its own tangents."""
        P = np.asarray(P, dtype=np.float64)
        m, n = P.shape[:2]
        du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
        N = np.cross(du, dv)
        N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
        r = np.arange(m - 1)[:, None]; c = np.arange(n - 1)[None, :]
        a = (r * n + c).reshape(-1)
        I = np.stack([a, a + 1, a + n, a + 1, a + n + 1, a + n], -1)
        A = np.broadcast_to(np.asarray(A, dtype=np.float64), (m, n, 4))
        self.add(P, N, UV, A, I)

    def tube(self, path, radii, sides=5, A=(0, 1, 0, 0), cap=True, v0=0.0):
        """A tube along a polyline with per-point radii."""
        path = np.asarray(path, dtype=np.float64); radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), (len(path),))
        t = np.gradient(path, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
        ref = np.array([1.0, 0.0, 0.0]) if abs(t[0, 0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        frames = []
        u = np.cross(t[0], ref); u /= np.linalg.norm(u)
        for k in range(len(path)):
            u = u - t[k] * np.dot(u, t[k]); u /= max(np.linalg.norm(u), 1e-12)
            frames.append((u.copy(), np.cross(t[k], u)))
        ang = np.arange(sides + 1) * (2 * np.pi / sides)
        P = np.zeros((len(path), sides + 1, 3)); N = np.zeros_like(P)
        for k, (u, v) in enumerate(frames):
            d = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
            P[k] = path[k] + radii[k] * d; N[k] = d
        m, n = P.shape[:2]
        UV = np.stack(np.broadcast_arrays(np.linspace(0, 1, n)[None, :], v0 + np.linspace(0, 1, m)[:, None]), -1)
        r = np.arange(m - 1)[:, None]; c = np.arange(n - 1)[None, :]
        a = (r * n + c).reshape(-1)
        I = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], -1)
        self.add(P, N, UV, np.broadcast_to(np.asarray(A, dtype=np.float64), (m, n, 4)), I)
        if cap:
            c0 = len(path) - 1
            Pc = np.concatenate([path[c0:c0 + 1], P[c0, :sides]], 0)
            Ic = np.stack([np.zeros(sides, int), 1 + np.arange(sides), 1 + (np.arange(sides) + 1) % sides], -1)
            self.add(Pc, np.tile(t[c0], (sides + 1, 1)), np.zeros((sides + 1, 2)), np.broadcast_to(np.asarray(A, dtype=np.float64), (sides + 1, 4)), Ic)

    def done(self):
        return (np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.UV), np.concatenate(self.A),
                np.concatenate(self.I).astype(np.uint32))


def rot_z(P, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([P[..., 0] * c - P[..., 1] * s, P[..., 0] * s + P[..., 1] * c, P[..., 2]], -1)


def rot_y(P, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([P[..., 0] * c + P[..., 2] * s, P[..., 1], -P[..., 0] * s + P[..., 2] * c], -1)


def rot_x(P, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([P[..., 0], P[..., 1] * c - P[..., 2] * s, P[..., 1] * s + P[..., 2] * c], -1)


def frame_points(local, origin, ex, ey, ez):
    return origin + local[..., 0:1] * ex + local[..., 1:2] * ey + local[..., 2:3] * ez


# ------------------------------------------------------------------ scale leaf (used by shingle, tree, litter)
def scale_leaf(length, width, cup=0.25, curl=0.0, nu=5, nv=6, taper=0.7):
    """A spoon-shaped scale in its own frame: base at origin, long axis +Y, face +X. (nv, nu, 3) and uv."""
    v = np.linspace(0, 1, nv)[:, None]; u = np.linspace(-1, 1, nu)[None, :]
    w = width * 0.5 * np.sin(np.pi * np.clip(v, 0, 1) ** taper) ** 0.8 + 0.08 * width * (1 - v)
    z = u * w
    y = v * length
    x = -cup * width * (u ** 2) * (0.3 + v) + curl * length * v ** 2        # cupped; tip curls toward (+) or away (-)
    P = np.stack(np.broadcast_arrays(x, y, z), -1)
    UV = np.stack(np.broadcast_arrays((u + 1) / 2, v), -1)
    return P, UV


# ------------------------------------------------------------------ shingle
def shingle(rng, size=0.12, age=0.5, dead_all=False):
    """A cushion: dome elongated along the wind, tiled with scales by the golden angle."""
    M = Mesh()
    b = size / 2; a = b * rng.uniform(1.15, 1.5); h = b * rng.uniform(0.55, 0.85)
    n = int(rng.uniform(60, 110) * (0.6 + 0.8 * age))
    ga = np.pi * (3 - np.sqrt(5))
    # the body: a low dome of old husk
    th = np.linspace(0, np.pi / 2, 7)[:, None]; ph = np.linspace(0, 2 * np.pi, 17)[None, :]
    body = np.stack(np.broadcast_arrays(0.92 * a * np.sin(th) * np.cos(ph) - 0.15 * a * np.sin(th), 0.9 * h * np.cos(th), 0.92 * b * np.sin(th) * np.sin(ph)), -1)
    M.grid(body[:, ::-1], np.stack(np.broadcast_arrays(ph / (2 * np.pi), th / (np.pi / 2)), -1)[:, ::-1], (0.9, 1.0, 0.2, 0.5))
    sun = np.array([0.82, 0.57, 0.0])
    for k in range(n):
        f = (k + 0.5) / n
        polar = np.arccos(1 - f) * 1.02                       # 0 at the top to ~90 degrees at the skirt
        az = k * ga
        nrm = np.array([np.sin(polar) * np.cos(az), np.cos(polar), np.sin(polar) * np.sin(az)])
        p = np.array([a * nrm[0] - 0.15 * a * np.sin(polar), h * nrm[1], b * nrm[2]])
        sunward = nrm[0] * 0.8 + 0.35 * nrm[1]                # how well this spot sees the star
        dead = dead_all or (sunward < rng.uniform(-0.25, 0.05)) or (rng.random() < 0.06 + 0.2 * (1 - age) * f)
        if (not dead) and rng.random() < 0.03:
            continue                                          # a gap where one was shed
        L = size * rng.uniform(0.22, 0.36) * (0.7 + 0.6 * f) * (0.75 if dead else 1.0)
        W = L * rng.uniform(0.62, 0.9)
        face = sun * (0.2 if dead else 0.85) + nrm * (0.8 if dead else 0.3)
        face /= np.linalg.norm(face)
        up = np.array([-0.25, 1.0, 0.0]) + 0.5 * nrm + rng.normal(0, 0.12, 3)
        ey = up - face * np.dot(up, face); ey /= np.linalg.norm(ey)
        ez = np.cross(face, ey)
        Pl, UV = scale_leaf(L, W, cup=rng.uniform(0.15, 0.4), curl=(rng.uniform(-0.5, -0.15) if dead else rng.uniform(-0.08, 0.12)))
        Pw = frame_points(Pl, p - ey * L * 0.18, face, ey, ez)
        edge = UV[..., 1] ** 2.5
        A = np.stack([np.full(edge.shape, 1.0 if dead else 0.0) + (0 if dead else 0.25 * edge * age), np.full(edge.shape, 0.55),
                      edge, np.full(edge.shape, rng.random())], -1)
        M.grid(Pw, UV, np.clip(A, 0, 1))
    return M.done()


# ------------------------------------------------------------------ cushion
def cushion(rng, size=0.5, age=0.5):
    """A cushion plant: a tight dome of hundreds of tiny rosette scales (compare yareta).
    Old cushions die from the crown outward and on the night side, leaving a living crescent toward the star."""
    M = Mesh()
    b = size / 2; a = b * rng.uniform(1.1, 1.45); h = b * rng.uniform(0.38, 0.62)
    lump = [(rng.uniform(0, 6.28), rng.uniform(0.25, 0.75), rng.uniform(0.1, 0.25)) for _ in range(int(rng.integers(2, 6)))]
    def dome(polar, az):
        s_, c_ = np.sin(polar), np.cos(polar)
        bump = 1.0
        for (la, lp, lh) in lump:                                   # a cushion is several coalesced mounds
            d2 = (np.cos(az - la) * s_ * np.sin(lp * np.pi / 2) + c_ * np.cos(lp * np.pi / 2))
            bump = bump + lh * np.maximum(d2, 0) ** 6
        return np.stack([a * s_ * np.cos(az) * bump, h * c_ * bump, b * s_ * np.sin(az) * bump], -1)
    th = np.linspace(0, np.pi / 2, 9)[:, None]; ph = np.linspace(0, 2 * np.pi, 25)[None, :]
    body = dome(np.broadcast_to(th, (9, 25)), np.broadcast_to(ph, (9, 25))) * 0.96
    M.grid(body[:, ::-1], np.stack(np.broadcast_arrays(ph / (2 * np.pi), th / (np.pi / 2)), -1)[:, ::-1], (0.85, 1.0, 0.1, 0.5))
    n = int(rng.uniform(260, 420))
    ga = np.pi * (3 - np.sqrt(5))
    crown = rng.uniform(0.0, 0.9) * max(age - 0.35, 0) * 1.6           # polar extent of the dead crown
    cx_, cz_ = rng.normal(0, 0.25), rng.normal(0, 0.25)
    sun = np.array([0.8, 0.6, 0.0])
    for k in range(n):
        f = (k + 0.5) / n
        polar = np.arccos(1 - f) * 1.0
        az = k * ga
        p = dome(np.array(polar), np.array(az))
        nrm = np.array([np.sin(polar) * np.cos(az) / a, np.cos(polar) / h, np.sin(polar) * np.sin(az) / b]); nrm /= np.linalg.norm(nrm)
        sunward = nrm[0]
        in_crown = np.hypot(np.sin(polar) * np.cos(az) - cx_, np.sin(polar) * np.sin(az) - cz_) < crown
        dead = in_crown or (sunward < rng.uniform(-0.75, -0.25)) or rng.random() < 0.04 + 0.1 * age
        if in_crown and rng.random() < 0.35:
            continue                                                # bare husk shows through
        L = size * rng.uniform(0.055, 0.085) * (0.8 if dead else 1.0)
        face = sun * (0.15 if dead else 0.55) + nrm * (0.85 if dead else 0.6); face /= np.linalg.norm(face)
        up = nrm * 0.6 + np.array([-0.2, 0.8, 0.0]) + rng.normal(0, 0.2, 3)
        ey = up - face * np.dot(up, face); ey /= np.linalg.norm(ey)
        ez = np.cross(face, ey)
        Pl, UV = scale_leaf(L, L * rng.uniform(0.7, 1.0), cup=0.35, curl=(-0.4 if dead else 0.1), nu=3, nv=4)
        Pw = frame_points(Pl, p - ey * L * 0.3, face, ey, ez)
        edge = UV[..., 1] ** 2
        A = np.stack([np.full(edge.shape, 1.0 if dead else 0.15 * age * edge.mean()), np.full(edge.shape, 0.7), edge, np.full(edge.shape, rng.random())], -1)
        M.grid(Pw, UV, np.clip(A, 0, 1))
    return M.done()


# ------------------------------------------------------------------ fan
def fan_blade(M, rng, base, R, lean, age, dead=False, droop=0.0, yaw=0.0, half=None):
    half = half if half is not None else np.radians(rng.uniform(50, 82))
    npl = int(rng.integers(7, 15))
    nt = npl * 6 + 1; ns = 17
    th = np.linspace(-half, half, nt)[None, :]; s = np.linspace(0, 1, ns)[:, None]
    # pleats are not all the same width: warp the angle
    tn = th / half
    tn = tn + 0.5 / npl * np.sin(tn * np.pi * rng.uniform(1.5, 3.5) + rng.uniform(0, 6.28)) * (1 - tn ** 2)
    phase = npl * (tn + 1) / 2
    r0 = 0.05 * R
    lobes = 1 + 0.045 * np.cos(2 * np.pi * phase) + 0.05 * np.sin(tn * rng.uniform(4, 9) + rng.uniform(0, 6.28))
    edge = R * (1 - 0.2 * np.abs(tn) ** 2.2) * lobes
    ntear = rng.poisson(0.6 + 5.0 * age ** 2 + (5 if dead else 0))
    for _ in range(ntear):
        valley = (rng.integers(0, npl) + 0.5) / npl * 2 - 1
        depth = rng.uniform(0.08, 0.8) * (0.35 + 0.65 * age)
        edge = edge * (1 - depth * np.exp(-((tn - valley) / rng.uniform(0.012, 0.045)) ** 2))
    if dead or age > 0.75:
        side = rng.choice([-1, 1]); cut = rng.uniform(0.2, 0.75)
        edge = edge * (1 - (0.75 if dead else 0.45) * (1 / (1 + np.exp(-(side * tn - cut) * 14))))
    r = r0 + (edge - r0) * s
    rn = r / R
    ridge = np.cos(2 * np.pi * phase)                          # +1 on ridges, -1 in valleys
    pleat = 0.026 * R * (0.2 + rn) * (ridge + 0.25 * ridge ** 3) * rng.uniform(0.7, 1.2)
    dish = 0.22 * R * rn ** 2 * rng.uniform(0.6, 1.25)
    # the whole sail is a little out of true, and its rim curls
    k1, k2, p1, p2 = rng.uniform(1.5, 4), rng.uniform(2, 5), rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    warp = 0.035 * R * rn * (np.sin(tn * k1 + p1 + 2.5 * s) + 0.6 * np.sin(tn * k2 * 2 + p2 - 3 * s))
    rim = 0.05 * R * s ** 6 * (1.0 + np.sin(tn * 23 + p1)) * (2.2 if dead else 1.0)
    crumple = (0.03 if dead else 0.006) * R * rng.normal(size=(ns, nt)) * rn
    x = dish + pleat + warp - rim + crumple
    y = r * np.cos(th); z = r * np.sin(th)
    if droop > 0:
        x = x + droop * R * rn ** 2 * 0.9; y = y * (1 - 0.45 * droop * rn)
    P = np.stack(np.broadcast_arrays(x, y, z), -1)
    P = rot_x(P, rng.normal(0, 0.12))
    P = rot_z(P, -lean)
    P = rot_y(P, yaw) + np.asarray(base)
    rib = 0.5 + 0.5 * ridge
    UV = np.stack(np.broadcast_arrays(phase, s), -1)
    rnd = rng.random()
    A = np.stack(np.broadcast_arrays(np.clip((1.0 if dead else 0.0) + (0.15 + 0.55 * age) * s ** 3 * (1.0 + 0.6 * np.sin(th * 9 + rnd * 6)), 0, 1),
                                     np.clip(0.7 - 0.62 * s + 0.25 * rib ** 6, 0, 1), s ** 2.5, np.full((ns, nt), rnd)), -1)
    M.grid(P, UV, A)
    return npl


def fan(rng, height=0.35, age=0.4, dead_all=False):
    """One plant: one to five pleated sails, stadium-stepped so none shades another."""
    M = Mesh()
    k = int(np.clip(rng.poisson(1.6 + 3.2 * age), 1, 7))
    spread = height * rng.uniform(0.35, 0.6)
    for j in range(k):
        back = j / max(k - 1, 1)                               # 0 front (sunward), 1 back
        R = height * (0.42 + 0.33 * back) * rng.uniform(0.85, 1.1)
        stalk_h = height * (0.12 + 0.34 * back) * rng.uniform(0.8, 1.2)
        bx = -spread * 0.55 * back + rng.normal(0, 0.01)
        bz = rng.uniform(-1, 1) * spread * (0.3 + 0.7 * (j % 2))
        dead = dead_all or rng.random() < 0.08 + 0.25 * max(age - 0.6, 0)
        lean = np.radians(rng.uniform(4, 16) + (25 if dead else 0) * rng.random())
        yaw = rng.normal(0, 0.12)
        top = np.array([bx + np.sin(lean) * stalk_h, stalk_h * np.cos(lean), bz])
        ts = np.linspace(0, 1, 9)[:, None]
        path = np.array([bx - 0.02 * height, -0.01, bz]) * (1 - ts) + top * ts + np.array([0.03 * height, 0, 0]) * np.sin(np.pi * ts)
        sr = height * 0.03 * rng.uniform(0.8, 1.3)
        M.tube(path, sr * (0.55 + 1.1 * (1 - ts[:, 0]) ** 2.5 + 0.25 * ts[:, 0] ** 3), sides=7, A=(1.0 if dead else 0.15, 1.0, 0.0, rng.random()), cap=False)
        fan_blade(M, rng, top, R, lean, age, dead=dead, droop=(rng.uniform(0.3, 0.9) if dead else max(age - 0.7, 0) * rng.random()), yaw=yaw)
        # brace root running back into the wind
        if rng.random() < 0.7:
            br = np.array([[bx, stalk_h * 0.45, bz], [bx - 0.18 * height, stalk_h * 0.18, bz + rng.normal(0, 0.02)], [bx - 0.34 * height, -0.01, bz + rng.normal(0, 0.03)]])
            M.tube(br, [sr * 0.6, sr * 0.5, sr * 0.35], sides=4, A=(0.5, 1.0, 0.0, rng.random()), cap=False)
    # last season's blades, collapsed at the foot
    for _ in range(rng.poisson(1.0 + 2.0 * age)):
        Pl, UV = scale_leaf(height * rng.uniform(0.15, 0.3), height * rng.uniform(0.08, 0.16), cup=0.5, curl=rng.uniform(-0.6, 0.3), nu=5, nv=5)
        az = rng.uniform(0, 2 * np.pi); tilt = rng.uniform(1.1, 1.5)
        Pl = rot_y(rot_z(Pl, -tilt), az) + np.array([rng.normal(0, spread * 0.5), 0.006, rng.normal(0, spread * 0.6)])
        M.grid(Pl, UV, (1.0, 0.4, 0.5, rng.random()))
    return M.done()


# ------------------------------------------------------------------ comb
def comb(rng, height=0.18, n=22, age=0.4, dead_all=False):
    """A rank of strap blades, broad faces to the star, bowed downwind."""
    M = Mesh()
    bz = height * rng.uniform(0.35, 0.8); bx = height * rng.uniform(0.05, 0.14)
    rows = int(rng.integers(1, 4))
    for k in range(n):
        dead = dead_all or rng.random() < 0.10 + 0.35 * age ** 2
        H = height * rng.uniform(0.35, 1.0) ** 0.7 * (0.6 if dead else 1.0)
        w = height * rng.uniform(0.014, 0.034)
        row = k % rows
        ox = (row - (rows - 1) / 2) * bx * 1.6 + rng.normal(0, bx * 0.3); oz = rng.uniform(-1, 1) * bz
        H *= 1.0 - 0.25 * row / max(rows, 1)                                 # front rows stand lower
        bow = rng.uniform(0.08, 0.4) + (rng.uniform(0.4, 1.3) if dead else 0)
        splay = 0.5 * oz / bz * rng.uniform(0.1, 0.5)
        nv = 9
        v = np.linspace(0, 1, nv)[:, None]; u = np.linspace(-1, 1, 3)[None, :]
        cx = ox + H * bow * v ** 2 * 0.6
        cy = H * (v - 0.22 * bow * v ** 2)
        cz = oz + H * splay * v ** 1.5 + 0.02 * H * np.sin(v * rng.uniform(3, 8) + rng.uniform(0, 6))
        if dead and rng.random() < 0.5:
            kink = rng.uniform(0.35, 0.7)
            cy = np.where(v > kink, cy[int(kink * (nv - 1))] - (v - kink) * H * 0.5, cy)
            cx = np.where(v > kink, cx + (v - kink) * H * 0.6, cx)
        ww = w * (1 - v ** 2.6) ** 0.55 * (0.75 + 0.25 * np.sin(np.pi * v ** 0.6)) + 0.0004
        tw = rng.normal(0, 0.3) * v
        P = np.stack(np.broadcast_arrays(cx + u * ww * np.sin(tw) - 0.35 * ww * u ** 2, cy + 0 * u, cz + u * ww * np.cos(tw)), -1)
        UV = np.stack(np.broadcast_arrays((u + 1) / 2, v), -1)
        rnd = rng.random()
        A = np.stack(np.broadcast_arrays(np.clip((1.0 if dead else 0.0) + 0.5 * age * v ** 4, 0, 1), 0.85 - 0.4 * v ** 2, v ** 3, np.full((nv, 3), rnd)), -1)
        M.grid(P, UV, A)
    return M.done()


# ------------------------------------------------------------------ mat
def mat(rng, size=0.16, n=8, age=0.4):
    """Overlapping leathery lobes lying on wet ground, back edges lifted to face the star."""
    M = Mesh()
    for j in range(n):
        R = size * rng.uniform(0.18, 0.42)
        c = np.array([rng.normal(0, size * 0.3), 0.0, rng.normal(0, size * 0.33)])
        nt, ns = 21, 6
        th = np.linspace(0, 2 * np.pi, nt)[None, :]; s = np.linspace(0, 1, ns)[:, None]
        lobes = int(rng.integers(3, 7)); ph = rng.uniform(0, 6.28)
        edge = R * (1 + 0.22 * np.cos(lobes * th + ph) + 0.08 * np.cos((2 * lobes + 1) * th + 2 * ph))
        r = edge * s
        frill = 0.10 * R * s ** 3 * (np.sin(9 * th + ph) + 0.6 * np.sin(17 * th))
        lift = 0.20 * R * s ** 2 * np.maximum(-np.cos(th), 0)            # raise the night-side rim
        dead = rng.random() < 0.12 + 0.3 * age ** 2
        y = 0.004 + 0.002 * j + frill * (1.8 if dead else 1.0) + lift + 0.05 * R * (1 - s ** 2)
        P = np.stack(np.broadcast_arrays(r * np.cos(th), y, r * np.sin(th)), -1) + c
        UV = np.stack(np.broadcast_arrays(th / (2 * np.pi) * lobes, s), -1)
        rnd = rng.random()
        A = np.stack(np.broadcast_arrays(np.clip((1.0 if dead else 0.0) + 0.6 * s ** 5 * (0.5 + age), 0, 1), 0.8 - 0.3 * s, s ** 3, np.full((ns, nt), rnd)), -1)
        M.grid(P[:, ::-1], UV[:, ::-1], A[:, ::-1])
    return M.done()


# ------------------------------------------------------------------ tree
def colonise(rng, H, Wd, n_attract=7000, step=None):
    """Space colonisation in the (z, y) plane inside a fan-shaped envelope whose apex is the root.
    Returns nodes, parents."""
    from scipy.spatial import cKDTree
    step = step or H / 120.0
    lop = rng.uniform(-0.3, 0.3)                                  # no two fans are symmetric
    half = np.radians(rng.uniform(38, 58))
    k1, p1 = rng.uniform(3, 7), rng.uniform(0, 6.28)
    pts = []
    while len(pts) < n_attract:
        r = H * np.sqrt(rng.uniform(0.01, 1.0)); th = rng.uniform(-1, 1) * half * 1.15
        t = th / half
        rim = H * (1.0 - 0.13 * t ** 2 + 0.05 * np.sin(t * k1 + p1)) * (1 + lop * t * 0.3)
        notch = 1.0 - 0.5 * np.exp(-((t - lop * 2) / 0.05) ** 2) * (rng.random() < 0.0)
        if abs(t) < 1.0 - 0.25 * (1 - r / H) ** 3 and r < rim * notch and r > 0.07 * H:
            pts.append((r * np.sin(th), r * np.cos(th)))
    att = np.array(pts)
    nodes = [np.array([0.0, 0.0])]; parent = [-1]
    for k in range(max(2, int(0.06 * H / step))):
        nodes.append(nodes[-1] + np.array([rng.normal(0, 0.03) * step, step])); parent.append(len(nodes) - 2)
    di = H * 0.14; dk = step * 1.15
    alive = np.ones(len(att), bool)
    for it in range(900):
        if not alive.any():
            break
        Nd = np.array(nodes)
        A = att[alive]
        dist, near = cKDTree(Nd).query(A)
        sel = dist < di
        if not sel.any():
            break
        v = A[sel] - Nd[near[sel]]
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
        acc = np.zeros((len(Nd), 2)); cnt = np.zeros(len(Nd))
        np.add.at(acc, near[sel], v); np.add.at(cnt, near[sel], 1)
        grown = np.nonzero(cnt)[0]
        radial = Nd[grown] / np.maximum(np.linalg.norm(Nd[grown], axis=-1, keepdims=True), 1e-9)
        dvec = acc[grown] / cnt[grown][:, None] + 0.25 * radial + rng.normal(0, 0.09, (len(grown), 2))
        dvec /= np.maximum(np.linalg.norm(dvec, axis=-1, keepdims=True), 1e-9)
        new = Nd[grown] + dvec * step
        nodes.extend(list(new)); parent.extend([int(g) for g in grown])
        dmin, _ = cKDTree(new).query(att)
        alive &= dmin > dk
    return np.array(nodes), np.array(parent)


def ribbon(M, path, half_width, thickness, A, wide_axis=(0.0, 0.0, 1.0)):
    """A flattened branch: elliptical section whose broad face looks along +X."""
    path = np.asarray(path, dtype=np.float64)
    t = np.gradient(path, axis=0); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
    ex = np.array([1.0, 0.0, 0.0])
    w = np.cross(ex[None, :], t); w /= np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12)   # in-plane, across the branch
    n = np.cross(t, w)
    ang = np.arange(7) * (2 * np.pi / 6)
    hw = np.broadcast_to(np.asarray(half_width, dtype=np.float64), (len(path),))[:, None, None]
    th = np.broadcast_to(np.asarray(thickness, dtype=np.float64), (len(path),))[:, None, None]
    P = path[:, None, :] + hw * np.cos(ang)[None, :, None] * w[:, None, :] + th * np.sin(ang)[None, :, None] * n[:, None, :]
    N = (np.cos(ang)[None, :, None] * w[:, None, :] / np.maximum(hw, 1e-9) + np.sin(ang)[None, :, None] * n[:, None, :] / np.maximum(th, 1e-9))
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
    m, k = P.shape[:2]
    UV = np.stack(np.broadcast_arrays(np.linspace(0, 1, k)[None, :], np.linspace(0, len(path) * 0.5, m)[:, None]), -1)
    r = np.arange(m - 1)[:, None]; c = np.arange(k - 1)[None, :]
    a = (r * k + c).reshape(-1)
    I = np.stack([a, a + k, a + 1, a + 1, a + k, a + k + 1], -1)
    M.add(P, N, UV, np.broadcast_to(np.asarray(A, dtype=np.float64), (m, k, 4)), I)


def tree(rng, H=4.0, age=0.5, dead_all=False, leaf_density=1.0):
    """A sea-fan tree: a reticulate lattice of flattened branches in the plane that faces the star,
    bowed downwind like a filled sail. The branches themselves are the collectors."""
    M = Mesh()
    Wd = H * rng.uniform(0.40, 0.6)
    nodes, parent = colonise(rng, H, Wd, n_attract=int(5500 + 3000 * rng.random()))
    n = len(nodes)
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent[i]].append(i)
    rad = np.zeros(n)
    tip_r = H * 0.0011
    for i in range(n - 1, -1, -1):
        rad[i] = tip_r if not children[i] else (np.sum(rad[children[i]] ** 2.4)) ** (1 / 2.4)
    rad = np.minimum(rad, H * 0.03)
    bow = H * rng.uniform(0.10, 0.2)
    yy = nodes[:, 1] / H
    wander = np.zeros(n)
    for i in range(1, n):
        wander[i] = wander[parent[i]] + rng.normal(0, 0.0016) * H
    xoff = bow * yy ** 1.8 + wander
    P3 = np.stack([xoff, nodes[:, 1], nodes[:, 0]], -1)
    # dieback: whole boughs of an old fan are bare and bleached
    dead_node = np.zeros(n, bool)
    if dead_all:
        dead_node[:] = True
    else:
        for _ in range(rng.poisson(0.5 + 3.0 * age)):
            root = int(rng.integers(n // 6, n))
            stack = [root]
            while stack:
                j = stack.pop(); dead_node[j] = True; stack += children[j]
    visited = np.zeros(n, bool)
    lost = np.zeros(n, bool)                                     # beyond a snapped branch: fallen, not drawn
    starts = [0] + [j for i in range(n) for j in children[i]]
    for sidx in starts:
        if visited[sidx] and sidx != 0:
            continue
        visited[sidx] = True
        if parent[sidx] >= 0 and lost[parent[sidx]]:
            lost[sidx] = True
        c = [parent[sidx], sidx] if parent[sidx] >= 0 else [sidx]
        while children[c[-1]]:
            nxt = max(children[c[-1]], key=lambda j: rad[j])
            if visited[nxt]:
                break
            visited[nxt] = True; c.append(nxt)
            if lost[sidx]:
                lost[nxt] = True
        if lost[sidx]:
            continue
        if len(c) < 2:
            continue
        if dead_node[c[-1]] and rng.random() < 0.35 and len(c) > 3:
            keep_n = max(2, int(len(c) * rng.uniform(0.3, 0.8)))                # snapped: everything past the break is gone
            for j in c[keep_n:]:
                lost[j] = True
            c = c[:keep_n]
        r = rad[c]
        dd = float(dead_node[c[len(c) // 2]])
        # fine branches flatten into blades up to four times as wide as they are thick
        flat = 1.0 + 3.6 * np.clip(1.0 - r / (H * 0.009), 0, 1) * (0.5 if dd else 1.0)
        thick_attr = np.clip(r / (H * 0.006), 0.25, 1.0).mean()
        ribbon(M, P3[c], r * flat, r * 0.9, (0.92 if dd else 0.02 + 0.10 * age * rng.random(), thick_attr, float(r.mean() < H * 0.004), rng.random()))
    # buttress fins fore and aft
    for sgn, ln in ((1, 0.10), (-1, 0.16)):
        fh = H * 0.15; fl = H * ln
        v = np.linspace(0, 1, 7)[:, None]; u = np.linspace(0, 1, 6)[None, :]
        P = np.stack(np.broadcast_arrays(sgn * (rad[0] * 0.5 + fl * u * (1 - v) ** 1.6), fh * v * (1 - 0.15 * u) - 0.01 * H * u, 0.012 * H * (1 - u) * np.sin(3 * v) + 0 * u), -1)
        M.grid(P if sgn > 0 else P[:, ::-1], np.stack(np.broadcast_arrays(u, v), -1), (0.4, 1.0, 0.0, 0.5))
    return M.done()


# ------------------------------------------------------------------ litter
def litter(rng, kind, size=0.12):
    M = Mesh()
    if kind == 'flakes':
        for _ in range(int(rng.integers(5, 12))):
            Pl, UV = scale_leaf(size * rng.uniform(0.12, 0.3), size * rng.uniform(0.08, 0.2), cup=rng.uniform(0.3, 0.9), curl=rng.uniform(-0.9, 0.9), nu=4, nv=5)
            Pl = rot_y(rot_x(rot_z(Pl, -rng.uniform(1.2, 1.7)), rng.normal(0, 0.4)), rng.uniform(0, 6.28))
            Pl = Pl + np.array([rng.normal(0, size * 0.45), 0.004 + abs(rng.normal(0, 0.004)), rng.normal(0, size * 0.3)])
            M.grid(Pl, UV, (1.0, 0.35, 0.6, rng.random()))
    elif kind == 'sticks':
        for _ in range(int(rng.integers(2, 6))):
            L = size * rng.uniform(0.5, 2.2); az = rng.normal(0, 0.9)
            t = np.linspace(0, 1, 5)[:, None]
            p = np.array([rng.normal(0, size * 0.4), 0.004, rng.normal(0, size * 0.4)]) + t * L * np.array([np.cos(az), 0.0, np.sin(az)]) \
                + np.array([0, 1, 0]) * 0.03 * L * np.sin(np.pi * t) * rng.uniform(0, 1.5)
            M.tube(p, size * 0.018 * (1.2 - 0.6 * t[:, 0]), sides=4, A=(1.0, 1.0, 0.0, rng.random()), cap=True)
    else:                                                       # a torn piece of sail lying where the wind left it
        base = np.array([0.0, 0.0, 0.0])
        M2 = Mesh()
        fan_blade(M2, rng, base, size, 0.0, 0.95, dead=True, droop=0.2, half=np.radians(rng.uniform(25, 50)))
        P, N, UV, A, I = M2.done()
        P = rot_z(P, -np.pi / 2 + rng.normal(0, 0.12))                   # laid flat
        P[:, 1] = np.abs(P[:, 1]) * 0.6 + 0.004
        N = rot_z(N, -np.pi / 2)
        M.add(P, N, UV, A, I)
    return M.done()
