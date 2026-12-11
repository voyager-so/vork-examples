"""Mesh primitives for the flora: tubes with ribs along a bent axis, thin ribbons, a mesh
accumulator. All in numpy; a part is (positions, normals, uv, s0, s1, triangles)."""
import numpy as np

# part ids carried in _S0.z (the stalk shader switches on them)
STEM, SHEATH, BLADE, ROOT, TIP, FIBRE, CUP, SHELF, UMBRELLA = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0


class Mesh:
    def __init__(self):
        self.p, self.n, self.uv, self.s0, self.s1, self.t = [], [], [], [], [], []
        self.count = 0

    def add(self, p, n, uv, s0, s1, t):
        p = np.asarray(p, np.float32).reshape(-1, 3)
        k = len(p)
        self.p.append(p); self.n.append(np.asarray(n, np.float32).reshape(-1, 3))
        self.uv.append(np.asarray(uv, np.float32).reshape(-1, 2))
        self.s0.append(np.broadcast_to(np.asarray(s0, np.float32), (k, 4)) if np.ndim(s0) == 1 else np.asarray(s0, np.float32))
        self.s1.append(np.broadcast_to(np.asarray(s1, np.float32), (k, 4)) if np.ndim(s1) == 1 else np.asarray(s1, np.float32))
        self.t.append(np.asarray(t, np.int64).reshape(-1, 3) + self.count)
        self.count += k

    def extend(self, other, offset=(0, 0, 0)):
        if other.count == 0:
            return
        a = other.arrays()
        self.add(a["p"] + np.asarray(offset, np.float32), a["n"], a["uv"], a["s0"], a["s1"], a["t"])

    def arrays(self):
        if not self.p:
            z = np.zeros
            return {"p": z((0, 3), np.float32), "n": z((0, 3), np.float32), "uv": z((0, 2), np.float32),
                    "s0": z((0, 4), np.float32), "s1": z((0, 4), np.float32), "t": z((0, 3), np.uint32)}
        return {"p": np.concatenate(self.p), "n": np.concatenate(self.n), "uv": np.concatenate(self.uv),
                "s0": np.concatenate(self.s0), "s1": np.concatenate(self.s1),
                "t": np.concatenate(self.t).astype(np.uint32)}

    def pack(self, pack):
        a = self.arrays()
        return pack.mesh(a["p"], a["t"].reshape(-1), normal=a["n"], uv=a["uv"],
                         _S0=("vec4", a["s0"]), _S1=("vec4", a["s1"]))

    @property
    def triangles(self):
        return int(sum(len(t) for t in self.t))


def frames(points, up=(0.0, 0.0, 1.0)):
    """Rotation-minimising frames along a polyline: tangent T, normal N, binormal B."""
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    T = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    N = np.zeros_like(T); B = np.zeros_like(T)
    u = np.asarray(up, float)
    n0 = u - T[0] * np.dot(u, T[0])
    if np.linalg.norm(n0) < 1e-6:
        u = np.array([1.0, 0.0, 0.0]); n0 = u - T[0] * np.dot(u, T[0])
    N[0] = n0 / np.linalg.norm(n0)
    for i in range(1, len(p)):
        v = N[i - 1] - T[i] * np.dot(N[i - 1], T[i])
        N[i] = v / max(np.linalg.norm(v), 1e-12)
    B = np.cross(T, N)
    return T, N, B


def arc_length(points):
    p = np.asarray(points, float)
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample(points, n):
    s = arc_length(points)
    t = np.linspace(0, s[-1], n)
    p = np.asarray(points, float)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def tube(points, radius, around=16, ribs=0, rib_depth=0.0, twist=0.0, squash=1.0, squash_dir=None,
         v0=0.0, cap_start=False, cap_end=True, radial_noise=None):
    """A tube along points. radius: scalar or per point. Ribs flute the section; twist (radians
    per metre) spirals them. squash < 1 flattens the section along squash_dir (collapsed stems).
    Returns p, n, uv, tri and per-vertex (ring index, angle)."""
    pts = np.asarray(points, float)
    m = len(pts)
    r = np.broadcast_to(np.asarray(radius, float), (m,)).copy()
    T, N, B = frames(pts)
    s = arc_length(pts)
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    ang = a[None, :] + (twist * s)[:, None]
    prof = np.ones((m, around))
    if ribs:
        prof = 1.0 + rib_depth * (0.5 + 0.5 * np.cos(ribs * a[None, :])) ** 1.5 - rib_depth * 0.35
        prof = np.broadcast_to(prof, (m, around)).copy()
    if radial_noise is not None:
        prof = prof * radial_noise
    ca = np.cos(ang); sa = np.sin(ang)
    off = (ca[..., None] * N[:, None, :] + sa[..., None] * B[:, None, :]) * (r[:, None] * prof)[..., None]
    if squash != 1.0:
        sd = np.array([0.0, 1.0, 0.0]) if squash_dir is None else np.asarray(squash_dir, float)
        comp = off @ sd
        off = off - (1 - squash) * comp[..., None] * sd
    P = pts[:, None, :] + off
    # normals from the surface itself (ribs, taper and squash included)
    dU = np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)
    dV = np.gradient(P, axis=0)
    Nn = np.cross(dU, dV)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-12)
    out = np.einsum("ijk,ijk->ij", Nn, off) < 0
    Nn[out] *= -1
    # seam: duplicate the first column so u runs 0..1
    P = np.concatenate([P, P[:, :1]], 1); Nn = np.concatenate([Nn, Nn[:, :1]], 1)
    u = np.linspace(0, 1, around + 1)
    UV = np.stack([np.broadcast_to(u, (m, around + 1)), np.broadcast_to((v0 + s)[:, None], (m, around + 1))], -1)
    w = around + 1
    i = (np.arange(m - 1)[:, None] * w + np.arange(around)[None, :]).reshape(-1)
    tri = np.stack([i, i + 1, i + w, i + 1, i + w + 1, i + w], 1).reshape(-1, 3)
    p = P.reshape(-1, 3); n = Nn.reshape(-1, 3); uv = UV.reshape(-1, 2)
    ring = np.repeat(np.arange(m), w)
    if cap_end or cap_start:
        for end, flag in ((m - 1, cap_end), (0, cap_start)):
            if not flag:
                continue
            c = len(p)
            sign = 1.0 if end else -1.0
            p = np.vstack([p, pts[end][None]]); n = np.vstack([n, (T[end] * sign)[None]])
            uv = np.vstack([uv, [[0.5, v0 + s[end]]]]); ring = np.append(ring, end)
            base = end * w
            j = np.arange(around)
            cap = np.stack([np.full(around, c), base + j + (1 if end else 0), base + j + (0 if end else 1)], 1)
            tri = np.vstack([tri, cap])
    return p, n, uv, tri, ring


def ribbon(points, width, face_hint, fold=0.25, cols=3, v0=0.0, wave=None):
    """A thin blade along points. width: per-point full width. face_hint: a vector the flat
    face should look along at the start (transported along the curve). fold: how far the
    midrib sits behind the margins, as a fraction of the half width (a shallow V section).
    wave: optional per-point, per-column offsets along the face normal (ruffled margins)."""
    pts = np.asarray(points, float)
    m = len(pts)
    wdt = np.broadcast_to(np.asarray(width, float), (m,))
    T, N, B = frames(pts, up=face_hint)          # N is the face normal, B runs across the blade
    x = np.linspace(-1, 1, cols)
    P = pts[:, None, :] + B[:, None, :] * (x[None, :, None] * 0.5 * wdt[:, None, None])
    depth = (np.abs(x) - 1.0)[None, :] * fold * 0.5 * wdt[:, None]
    if wave is not None:
        depth = depth + wave
    P = P + N[:, None, :] * depth[..., None]
    dU = np.gradient(P, axis=1); dV = np.gradient(P, axis=0)
    Nn = np.cross(dU, dV)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-12)
    flip = np.einsum("ijk,ik->ij", Nn, N) < 0
    Nn[flip] *= -1
    s = arc_length(pts)
    UV = np.stack([np.broadcast_to((x + 1) * 0.5, (m, cols)), np.broadcast_to((v0 + s)[:, None], (m, cols))], -1)
    i = (np.arange(m - 1)[:, None] * cols + np.arange(cols - 1)[None, :]).reshape(-1)
    tri = np.stack([i, i + 1, i + cols, i + 1, i + cols + 1, i + cols], 1).reshape(-1, 3)
    frac = np.repeat(s / max(s[-1], 1e-9), cols)
    return P.reshape(-1, 3), Nn.reshape(-1, 3), UV.reshape(-1, 2), tri, frac


def rotate_y(p, angle):
    c, s = np.cos(angle), np.sin(angle)
    p = np.asarray(p, float)
    return np.stack([p[..., 0] * c + p[..., 2] * s, p[..., 1], -p[..., 0] * s + p[..., 2] * c], -1)


def droop_curve(start, direction, length, n, stiffness, rng, lateral=0.15, curl=0.0):
    """A hanging strap: leaves `start` along `direction`, bends under its weight toward
    straight down, with a little sideways wander. stiffness (m) sets how far it reaches
    before it hangs: low gravity and dense air leave it long and lazy."""
    d = np.asarray(direction, float); d = d / np.linalg.norm(d)
    ds = length / (n - 1)
    pts = [np.asarray(start, float)]
    down = np.array([0.0, -1.0, 0.0])
    side = np.cross(d, down); ln = np.linalg.norm(side)
    side = side / ln if ln > 1e-6 else np.array([1.0, 0, 0])
    phase = rng.uniform(0, 6.28); freq = rng.uniform(1.5, 3.5) / max(length, 0.1)
    for i in range(1, n):
        s = i * ds
        # bend toward down, faster the further out (more hanging weight beyond a stiff root)
        k = 1 - np.exp(-ds / stiffness * (0.5 + 1.5 * s / length))
        d = d + (down - d) * k
        d = d + side * lateral * np.sin(phase + s * freq * 6.28) * ds / max(length, 0.1) * 3
        if curl:
            # the last third curls back outward a little
            w = max(0.0, s / length - 0.65) / 0.35
            d = d + (np.cross(side, d)) * curl * w * ds * 4
        d = d / np.linalg.norm(d)
        pts.append(pts[-1] + d * ds)
    return np.array(pts)
