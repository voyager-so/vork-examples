"""Numpy triangle-mesh toolkit for Lamplighter: primitives, transforms, merge, and a binary buffer writer.

Every mesh has POSITION, NORMAL, TEXCOORD_0 and u32 indices; optional COLOR_0 (linear rgb) and ROUGH (f32 attribute).
"""
import math
import numpy as np


class Mesh:
    def __init__(self, p=None, n=None, uv=None, idx=None, col=None, rough=None):
        self.p = np.zeros((0, 3), np.float32) if p is None else np.asarray(p, np.float32)
        self.n = np.zeros((len(self.p), 3), np.float32) if n is None else np.asarray(n, np.float32)
        self.uv = np.zeros((len(self.p), 2), np.float32) if uv is None else np.asarray(uv, np.float32)
        self.idx = np.zeros((0,), np.uint32) if idx is None else np.asarray(idx, np.uint32).reshape(-1)
        self.col = None if col is None else np.asarray(col, np.float32)
        self.rough = None if rough is None else np.asarray(rough, np.float32)

    def copy(self):
        return Mesh(self.p.copy(), self.n.copy(), self.uv.copy(), self.idx.copy(),
                    None if self.col is None else self.col.copy(), None if self.rough is None else self.rough.copy())

    def xf(self, m):
        m = np.asarray(m, np.float64)
        p = np.c_[self.p, np.ones(len(self.p))] @ m.T
        nm = np.linalg.inv(m[:3, :3]).T
        n = self.n @ nm.T
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        out = self.copy(); out.p = p[:, :3].astype(np.float32); out.n = n.astype(np.float32)
        if np.linalg.det(m[:3, :3]) < 0:
            out.idx = out.idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy()
        return out

    def tint(self, c):
        out = self.copy(); out.col = np.tile(np.asarray(c, np.float32), (len(self.p), 1)); return out

    def setrough(self, r):
        out = self.copy(); out.rough = np.full(len(self.p), r, np.float32); return out

    def bounds(self):
        return self.p.min(0), self.p.max(0)


def merge(ms):
    ms = [m for m in ms if len(m.p)]
    if not ms:
        return Mesh()
    off = 0; idx = []
    for m in ms:
        idx.append(m.idx + off); off += len(m.p)
    col = rough = None
    if any(m.col is not None for m in ms):
        col = np.concatenate([m.col if m.col is not None else np.ones((len(m.p), 3), np.float32) for m in ms])
    if any(m.rough is not None for m in ms):
        rough = np.concatenate([m.rough if m.rough is not None else np.full(len(m.p), 0.5, np.float32) for m in ms])
    return Mesh(np.concatenate([m.p for m in ms]), np.concatenate([m.n for m in ms]),
                np.concatenate([m.uv for m in ms]), np.concatenate(idx), col, rough)


# ---------- transforms
def T(x, y=0.0, z=0.0):
    if hasattr(x, '__len__'):
        x, y, z = x
    m = np.eye(4); m[:3, 3] = (x, y, z); return m


def S(x, y=None, z=None):
    y = x if y is None else y; z = x if z is None else z
    return np.diag([x, y, z, 1.0])


def Rx(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[1, 1] = c; m[1, 2] = -s; m[2, 1] = s; m[2, 2] = c; return m


def Ry(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[0, 0] = c; m[0, 2] = s; m[2, 0] = -s; m[2, 2] = c; return m


def Rz(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[0, 0] = c; m[0, 1] = -s; m[1, 0] = s; m[1, 1] = c; return m


def chain(*ms):
    out = np.eye(4)
    for m in ms:
        out = out @ m
    return out


def recompute_normals(m):
    """Area-weighted smooth vertex normals."""
    p = m.p.astype(np.float64); f = m.idx.reshape(-1, 3)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    out = m.copy(); out.n = n.astype(np.float32); return out


# ---------- primitives
def grid_surface(fn, nu, nv, wrap_u=False, wrap_v=False, uv_scale=(1, 1), flip=False):
    """Parametric surface: fn(U, V) -> P (nv+1, nu+1, 3) arrays over u,v in [0,1]. Normals recomputed.
    Triangles face dP/dV x dP/dU; flip=True faces them dP/dU x dP/dV instead."""
    u = np.linspace(0, 1, nu + 1); v = np.linspace(0, 1, nv + 1)
    U, V = np.meshgrid(u, v)
    P = fn(U, V)
    rows, cols = nv + 1, nu + 1
    P = P.reshape(rows, cols, 3)
    uv = np.stack([U * uv_scale[0], V * uv_scale[1]], -1).reshape(-1, 2)
    idx = []
    i = np.arange(rows * cols).reshape(rows, cols)
    a = i[:-1, :-1]; b = i[:-1, 1:]; c = i[1:, 1:]; d = i[1:, :-1]
    idx = np.stack([a, c, d, a, b, c] if flip else [a, d, c, a, c, b], -1).reshape(-1)
    m = Mesh(P.reshape(-1, 3), None, uv, idx)
    m = recompute_normals(m)
    if wrap_u:  # average seam normals
        n = m.n.reshape(rows, cols, 3); s = n[:, 0] + n[:, -1]; s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-12
        n[:, 0] = s; n[:, -1] = s; m.n = n.reshape(-1, 3)
    if wrap_v:
        n = m.n.reshape(rows, cols, 3); s = n[0] + n[-1]; s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-12
        n[0] = s; n[-1] = s; m.n = n.reshape(-1, 3)
    return m


def fix_poles(m, rows, cols):
    """Give pole rows a single averaged normal (for revolve-style surfaces closing at a point)."""
    n = m.n.reshape(rows, cols, 3)
    for r in (0, rows - 1):
        p = m.p.reshape(rows, cols, 3)[r]
        if np.ptp(p, axis=0).max() < 1e-6:
            s = n[r].sum(0); s /= np.linalg.norm(s) + 1e-12; n[r] = s
    m.n = n.reshape(-1, 3)
    return m


def revolve(profile, segs=96, uv_scale=(1, 1), sub=1):
    """profile: list of (r, y) from bottom to top. Revolved around +Y. Smooth normals.
    Faces point to the right of the profile's direction: outward for a profile that runs bottom to top."""
    pr = np.asarray(profile, np.float64)
    if sub > 1:  # catmull-rom resample of profile for smoothness
        pr = catmull(pr, sub)
    nv = len(pr) - 1

    def fn(U, V):
        th = U * 2 * math.pi
        k = np.clip(np.round(V * nv).astype(int), 0, nv)
        r = pr[k, 0]; y = pr[k, 1]
        return np.stack([r * np.cos(th), y, -r * np.sin(th)], -1)
    m = grid_surface(fn, segs, nv, wrap_u=True, uv_scale=uv_scale, flip=True)
    return fix_poles(m, nv + 1, segs + 1)


def catmull(pts, sub):
    pts = np.asarray(pts, np.float64)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, sub, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1])
    return np.array(out)


def sphere(r=1.0, segs=96, rings=48, scale=(1, 1, 1)):
    def fn(U, V):
        th = U * 2 * math.pi; ph = V * math.pi
        x = np.sin(ph) * np.cos(th); y = -np.cos(ph); z = -np.sin(ph) * np.sin(th)
        return np.stack([x * r * scale[0], y * r * scale[1], z * r * scale[2]], -1)
    m = grid_surface(fn, segs, rings, wrap_u=True, flip=True)
    # analytic normals for ellipsoid
    p = m.p.astype(np.float64) / (np.array(scale) ** 2)
    m.n = (p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    return m


def superellipsoid(size, e=0.25, segs=64, rings=48):
    """Rounded box via superellipsoid; size = half extents; e small -> boxy."""
    hx, hy, hz = size

    def sgnpow(x, p):
        return np.sign(x) * np.abs(x) ** p

    def fn(U, V):
        th = U * 2 * math.pi - math.pi; ph = V * math.pi - math.pi / 2
        cph, sph = np.cos(ph), np.sin(ph); cth, sth = np.cos(th), np.sin(th)
        x = hx * sgnpow(cph, e) * sgnpow(cth, e)
        y = hy * sgnpow(sph, e)
        z = hz * sgnpow(cph, e) * sgnpow(sth, e)
        return np.stack([x, y, -z], -1)
    m = grid_surface(fn, segs, rings, wrap_u=True, flip=True)
    return fix_poles(m, rings + 1, segs + 1)


def rounded_box(size, radius, seg=4):
    """Rounded box of full size (sx,sy,sz) with corner radius; built by projecting a subdivided cube."""
    sx, sy, sz = [s / 2 for s in size]
    r = min(radius, sx, sy, sz)
    inner = np.array([sx - r, sy - r, sz - r])
    # build a cube with n divisions per face, n chosen so corners get seg steps
    n = 2 * seg + 2
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            a = np.linspace(-1, 1, n + 1)
            A, B = np.meshgrid(a, a)
            P = np.zeros(A.shape + (3,))
            o = [i for i in range(3) if i != axis]
            P[..., axis] = sign; P[..., o[0]] = A; P[..., o[1]] = B
            faces.append(P)
    ms = []
    for P in faces:
        # map cube point to rounded box: clamp to inner box then push out by radius along direction
        q = P * 1.0
        # nonlinear spacing so corner region gets the rings
        core = np.clip(q, -1, 1)
        ip = core * inner
        # direction from inner-box clamp
        d = q * (inner + r) - np.clip(q * (inner + r), -inner, inner)
        dn = np.linalg.norm(d, axis=-1, keepdims=True)
        d = np.where(dn > 1e-9, d / np.maximum(dn, 1e-9), 0)
        pos = np.clip(q * (inner + r), -inner, inner) + d * r
        rows, cols = P.shape[:2]
        i = np.arange(rows * cols).reshape(rows, cols)
        a = i[:-1, :-1]; b = i[:-1, 1:]; c = i[1:, 1:]; dd = i[1:, :-1]
        idx = np.stack([a, dd, c, a, c, b], -1).reshape(-1)
        m = Mesh(pos.reshape(-1, 3), d.reshape(-1, 3), np.zeros((rows * cols, 2)), idx)
        ms.append(m)
    out = merge(ms)
    # fix winding: ensure normals point outward relative to face normal
    f = out.idx.reshape(-1, 3); p = out.p
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    c = (p[f[:, 0]] + p[f[:, 1]] + p[f[:, 2]]) / 3
    flip = (fn * c).sum(1) < 0
    f[flip] = f[flip][:, ::-1]
    out.idx = f.reshape(-1)
    out = weld(out)
    out = recompute_normals(out)
    # box-projected uvs in metres
    an = np.abs(out.n); P = out.p
    uv = np.where(an[:, 0:1] > np.maximum(an[:, 1:2], an[:, 2:3]), P[:, [2, 1]],
                  np.where(an[:, 1:2] > an[:, 2:3], P[:, [0, 2]], P[:, [0, 1]]))
    out.uv = uv.astype(np.float32)
    return out


def weld(m, eps=1e-6):
    key = np.round(m.p / eps).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    out = Mesh(m.p[first], m.n[first], m.uv[first], inv[m.idx],
               None if m.col is None else m.col[first], None if m.rough is None else m.rough[first])
    f = out.idx.reshape(-1, 3)
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    out.idx = f[good].reshape(-1)
    return out


def tube(path, radius, segs=24, caps=True, radii=None):
    """Sweep a circle along a polyline with rotation-minimising frames. radii: per-point radius."""
    path = np.asarray(path, np.float64); npnt = len(path)
    rad = np.full(npnt, radius) if radii is None else np.asarray(radii, np.float64)
    tans = np.gradient(path, axis=0); tans /= np.linalg.norm(tans, axis=1, keepdims=True)
    up = np.array([0, 1, 0.0]) if abs(tans[0][1]) < 0.9 else np.array([1, 0, 0.0])
    nrm = np.cross(tans[0], up); nrm /= np.linalg.norm(nrm)
    frames = []
    for i in range(npnt):
        if i > 0:
            t0, t1 = tans[i - 1], tans[i]
            v = np.cross(t0, t1); s = np.linalg.norm(v); c = np.dot(t0, t1)
            if s > 1e-9:
                k = v / s; ang = math.atan2(s, c)
                nrm = nrm * math.cos(ang) + np.cross(k, nrm) * math.sin(ang) + k * np.dot(k, nrm) * (1 - math.cos(ang))
        b = np.cross(tans[i], nrm)
        frames.append((nrm.copy(), b))
    th = np.linspace(0, 2 * math.pi, segs + 1)
    P = np.zeros((npnt, segs + 1, 3)); N = np.zeros_like(P)
    for i in range(npnt):
        n_, b_ = frames[i]
        d = np.outer(np.cos(th), n_) + np.outer(np.sin(th), b_)
        N[i] = d; P[i] = path[i] + d * rad[i]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    U, V = np.meshgrid(th / (2 * math.pi) * 2 * math.pi * rad.mean(), L)
    rows, cols = npnt, segs + 1
    i = np.arange(rows * cols).reshape(rows, cols)
    a = i[:-1, :-1]; b = i[:-1, 1:]; c = i[1:, 1:]; d = i[1:, :-1]
    idx = np.stack([a, b, c, a, c, d], -1).reshape(-1)
    m = Mesh(P.reshape(-1, 3), N.reshape(-1, 3), np.stack([U, V], -1).reshape(-1, 2), idx)
    # orientation check
    f = m.idx.reshape(-1, 3); p = m.p
    fn = np.cross(p[f[0, 1]] - p[f[0, 0]], p[f[0, 2]] - p[f[0, 0]])
    if np.dot(fn, m.n[f[0, 0]]) < 0:
        m.idx = f[:, ::-1].reshape(-1).copy()
    if caps:
        ms = [m]
        for end, sgn in ((0, -1), (npnt - 1, 1)):
            c0 = path[end]; ring = P[end, :-1]
            cp = np.vstack([c0, ring]); cn = np.tile(tans[end] * sgn, (len(cp), 1))
            k = len(ring)
            fi = np.array([[0, 1 + j, 1 + (j + 1) % k] for j in range(k)])
            cm = Mesh(cp, cn, np.zeros((len(cp), 2)), fi.reshape(-1))
            fn = np.cross(cp[fi[0, 1]] - cp[0], cp[fi[0, 2]] - cp[0])
            if np.dot(fn, cn[0]) < 0:
                cm.idx = fi[:, ::-1].reshape(-1)
            ms.append(cm)
        m = merge(ms)
    return m


def torus(R, r, segs=96, rsegs=24):
    def fn(U, V):
        th = U * 2 * math.pi; ph = V * 2 * math.pi
        x = (R + r * np.cos(ph)) * np.cos(th); z = -(R + r * np.cos(ph)) * np.sin(th); y = r * np.sin(ph)
        return np.stack([x, y, z], -1)
    m = grid_surface(fn, segs, rsegs, wrap_u=True, wrap_v=True, flip=True)
    return m


def box(size, uvscale=1.0):
    sx, sy, sz = [s / 2 for s in size]
    ms = []
    for axis in range(3):
        for sign in (-1, 1):
            o = [i for i in range(3) if i != axis]
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
            P = np.zeros((4, 3)); hs = np.array([sx, sy, sz])
            P[:, axis] = sign * hs[axis]; P[:, o[0]] = c[:, 0] * hs[o[0]]; P[:, o[1]] = c[:, 1] * hs[o[1]]
            n = np.zeros((4, 3)); n[:, axis] = sign
            uv = np.c_[P[:, o[0]], P[:, o[1]]] * uvscale
            idx = np.array([0, 1, 2, 0, 2, 3])
            fn = np.cross(P[1] - P[0], P[2] - P[0])
            if np.dot(fn, n[0]) < 0:
                idx = idx[::-1]
            ms.append(Mesh(P, n, uv, idx))
    return merge(ms)


def quad(p0, p1, p2, p3, n=None, uv=None):
    P = np.array([p0, p1, p2, p3], float)
    fn = np.cross(P[1] - P[0], P[2] - P[0]); fn /= np.linalg.norm(fn)
    N = np.tile(fn if n is None else n, (4, 1))
    UV = np.zeros((4, 2)) if uv is None else np.asarray(uv)
    return Mesh(P, N, UV, [0, 1, 2, 0, 2, 3])


# ---------- writer
class Blob:
    """Accumulates typed arrays into one little-endian file; returns buffer specs for the scene JSON."""

    def __init__(self, fname):
        self.fname = fname; self.parts = []; self.off = 0; self.buffers = {}

    def add(self, name, arr, typ):
        a = np.ascontiguousarray(arr, np.uint32 if typ == 'u32' else np.float32)
        b = a.tobytes()
        self.parts.append(b)
        count = len(a) if a.ndim > 1 or typ in ('u32', 'f32') else len(a)
        self.buffers[name] = {"file": self.fname, "type": typ, "offset": self.off, "count": int(count)}
        self.off += len(b)
        pad = (-len(b)) % 16
        if pad:
            self.parts.append(b'\0' * pad); self.off += pad
        return name

    def mesh(self, name, m, extra=None):
        attrs = {"POSITION": self.add(name + ".P", m.p, "vec3"),
                 "NORMAL": self.add(name + ".N", m.n, "vec3"),
                 "TEXCOORD_0": self.add(name + ".UV", m.uv, "vec2")}
        if m.col is not None:
            attrs["COLOR_0"] = self.add(name + ".C", m.col, "vec3")
        if m.rough is not None:
            attrs["ROUGH"] = self.add(name + ".R", m.rough, "f32")
        for k, (arr, typ) in (extra or {}).items():
            attrs[k] = self.add(name + "." + k, arr, typ)
        return {"attributes": attrs, "indices": self.add(name + ".I", m.idx, "u32")}

    def write(self, path):
        with open(path, 'wb') as f:
            for b in self.parts:
                f.write(b)
