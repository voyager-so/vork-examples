"""Geometry for the music-box movement: lathe and bevelled prism builders (mm, right-handed, Y up).

Every builder returns a closed mesh (watertight per primitive) so the collision checker can voxelise it.
Mesh/merge/transforms come from mesh.py (the numpy mesh toolkit shared with the wind-up-toy example).
"""
import math
import numpy as np
import shapely
from shapely.geometry import Polygon, Point, MultiPolygon, box as sbox
from shapely import affinity
import mapbox_earcut as earcut
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, chain


def lathe(profile, segs=64, axis='x', sharp=30.0, a0=0.0, a1=2 * math.pi, tangent_dir='around'):
    """Revolve profile [(r, h), ...] (open polyline from the axis or a closed loop) about an axis.
    Profile must start and end on the axis (r=0) or be closed (first == last) for a watertight part.
    Normals are smooth along the profile except at corners sharper than `sharp` degrees.
    Local frame: revolve about +Y, then map Y to the requested axis."""
    pr = [tuple(map(float, p)) for p in profile]
    closed = np.allclose(pr[0], pr[-1])
    if closed:
        pr = pr[:-1]
    n = len(pr)
    P = np.array(pr)
    # per-edge 2D normals (outward = +r for a profile walked bottom->top along the outside)
    segs_e = [(i, (i + 1) % n) for i in range(n if closed else n - 1)]
    en = []
    for i, j in segs_e:
        d = P[j] - P[i]; L = np.hypot(*d) + 1e-12
        en.append(np.array([d[1] / L, -d[0] / L]))  # rotate (dr, dh) by -90: points outward when walking up
    en = np.array(en)
    # vertex rings: for each edge emit its two endpoints with smoothed or edge normals
    rings_p, rings_n, rings_v = [], [], []
    vlen = 0.0
    for k, (i, j) in enumerate(segs_e):
        for end, vi in ((0, i), (1, j)):
            # neighbour edge sharing this vertex
            kn = k - 1 if end == 0 else k + 1
            if not closed and (kn < 0 or kn >= len(segs_e)):
                nrm = en[k]
            else:
                kn %= len(segs_e)
                ang = math.degrees(math.acos(np.clip(np.dot(en[k], en[kn]), -1, 1)))
                nrm = en[k] if ang > sharp else (en[k] + en[kn]) / np.linalg.norm(en[k] + en[kn])
            rings_p.append(P[vi]); rings_n.append(nrm)
        rings_v.append(vlen); vlen += np.hypot(*(P[j] - P[i])); rings_v.append(vlen)
    rings_p = np.array(rings_p); rings_n = np.array(rings_n)
    full = abs(a1 - a0 - 2 * math.pi) < 1e-9
    th = np.linspace(a0, a1, segs + 1)
    ct, st = np.cos(th), np.sin(th)
    R = rings_p[:, 0][:, None]; H = rings_p[:, 1][:, None]
    # revolve around Y: x = r cos, z = -r sin
    pos = np.stack([R * ct, np.broadcast_to(H, (len(R), segs + 1)), -R * st], -1)
    nr = rings_n[:, 0][:, None]; nh = rings_n[:, 1][:, None]
    nor = np.stack([nr * ct, np.broadcast_to(nh, (len(R), segs + 1)), -nr * st], -1)
    uv = np.stack([np.broadcast_to(th[None, :] / (2 * math.pi), (len(R), segs + 1)),
                   np.broadcast_to(np.array(rings_v)[:, None], (len(R), segs + 1))], -1)
    tan = np.stack([-st, np.zeros_like(st), -ct], -1)  # d/dθ direction
    tan = np.broadcast_to(tan[None], (len(R), segs + 1, 3))
    nrows = len(R); cols = segs + 1
    idx = []
    base = np.arange(nrows * cols).reshape(nrows, cols)
    for e in range(0, nrows, 2):
        a = base[e, :-1]; b = base[e, 1:]; c = base[e + 1, 1:]; d = base[e + 1, :-1]
        idx.append(np.stack([a, b, c, a, c, d], -1).reshape(-1))
    idx = np.concatenate(idx)
    # drop triangles collapsed on the axis (two corners at r=0)
    f = idx.reshape(-1, 3); pp = pos.reshape(-1, 3)
    key = np.round(pp / 1e-6).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1)
    g = inv[f]
    keep = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])
    idx = f[keep].reshape(-1)
    m = Mesh(pos.reshape(-1, 3), nor.reshape(-1, 3), uv.reshape(-1, 2), idx)
    m.tan = tan.reshape(-1, 3).astype(np.float32)
    # orientation check: make triangle winding agree with normals
    f = m.idx.reshape(-1, 3)
    fn = np.cross(m.p[f[:, 1]] - m.p[f[:, 0]], m.p[f[:, 2]] - m.p[f[:, 0]])
    agree = (fn * m.n[f[:, 0]]).sum(1)
    if np.sum(agree < 0) > np.sum(agree > 0):
        m.idx = f[:, ::-1].reshape(-1).copy()
    if not full:
        pass
    return to_axis(m, axis)


def to_axis(m, axis):
    """Map local +Y (lathe/prism axis) to world axis."""
    if axis == 'y':
        return m
    M = {'x': Rz(-math.pi / 2), 'z': Rx(math.pi / 2)}[axis]
    out = m.xf(M)
    if hasattr(m, 'tan'):
        out.tan = (m.tan @ M[:3, :3].T).astype(np.float32)
    return out


def _ring_resample(coords, maxlen):
    c = np.asarray(coords, float)
    if np.allclose(c[0], c[-1]):
        c = c[:-1]
    keep = np.linalg.norm(c - np.roll(c, 1, 0), axis=1) > 1e-4   # drop near-duplicates
    c = c[keep]
    out = []
    area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    sg = 1.0 if area > 0 else -1.0
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        L = np.hypot(*(b - a)); k = max(1, int(math.ceil(L / maxlen)))
        nrm = np.array([b[1] - a[1], -(b[0] - a[0])]) / (L + 1e-12) * sg  # outward
        for t in range(k):
            # inserted points bow up to 4e-5 mm inside the edge (a parabola, so no three are collinear: earcut drops those)
            out.append(a + (b - a) * t / k - (nrm * (1e-5 + 1.2e-4 * t * (k - t) / k ** 2) if t else 0))
    out = np.array(out)
    # original corners get a fixed pseudo-random 4e-6 mm nudge so no three corners are exactly collinear either
    j = np.sin(np.arange(len(out)) * 12.9898) * 43758.5453
    out += np.c_[j - np.floor(j), (j * 7.31) - np.floor(j * 7.31)] * 4e-6
    return out


def _ring_normals(r, sharp):
    """Outward 2D normals per vertex for a CCW ring; returns (vertex miter dirs, edge normals, sharp flags)."""
    n = len(r)
    d = np.roll(r, -1, 0) - r
    L = np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    en = np.c_[d[:, 1], -d[:, 0]] / L  # outward for CCW
    prev = np.roll(en, 1, 0)
    s = prev + en
    s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-12
    cosang = np.clip((prev * en).sum(1), -1, 1)
    is_sharp = np.degrees(np.arccos(cosang)) > sharp
    # miter for inset: length 1/cos(half angle), capped
    half = np.clip((s * en).sum(1), 0.35, 1)
    miter = s / half[:, None]
    return miter, en, is_sharp


def _orient(ring, ccw=True):
    a = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    return ring if (a > 0) == ccw else ring[::-1]


def prism(poly, h0, h1, bevel=0.0, axis='y', maxlen=0.4, sharp=35.0, uvscale=1.0, split=False):
    """Extrude a shapely polygon (local XZ' plane = (u, v)) from height h0 to h1 along `axis`, bevelling top and
    bottom edges by `bevel`. Local frame before mapping: u -> X, v -> -Z, height -> Y (so u,v,h is right-handed).
    Returns a closed mesh. Multipolygons are handled part by part."""
    if isinstance(poly, MultiPolygon):
        return merge([prism(p, h0, h1, bevel, axis, maxlen, sharp, uvscale) for p in poly.geoms])
    poly = shapely.geometry.polygon.orient(poly, 1.0)
    rings = [_orient(_ring_resample(poly.exterior.coords, maxlen), True)]
    rings += [_orient(_ring_resample(i.coords, maxlen), False) for i in poly.interiors]
    ms = []
    b = bevel
    cap_rings_top, cap_rings_bot = [], []
    for r in rings:
        miter, en, sh = _ring_normals(r, sharp)
        inset = r - miter * b
        n = len(r)
        # wall: quads per edge with per-end normals (smooth unless sharp)
        Pw, Nw, UVw, Iw, Tw = [], [], [], [], []
        acc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(r, -1, 0) - r, axis=1))])
        prev = np.roll(en, 1, 0)
        for i in range(n):
            j = (i + 1) % n
            ni = en[i] if sh[i] else (en[i] + prev[i]) / (np.linalg.norm(en[i] + prev[i]) + 1e-12)
            nj = en[i] if sh[j] else (en[i] + en[j]) / (np.linalg.norm(en[i] + en[j]) + 1e-12)
            tdir = (r[j] - r[i]) / (np.linalg.norm(r[j] - r[i]) + 1e-12)
            for (q, nn, ins, s_) in ((r[i], ni, inset[i], acc[i]), (r[j], nj, inset[j], acc[i + 1])):
                # columns: bottom inset (bevel), bottom wall, top wall, top inset
                col = [(ins, h0, (nn * 0.7071, -0.7071)), (q, h0 + b, (nn, 0.0)), (q, h1 - b, (nn, 0.0)),
                       (ins, h1, (nn * 0.7071, 0.7071))]
                if b <= 0:
                    col = [(q, h0, (nn, 0.0)), (q, h1, (nn, 0.0))]
                for (pp, hh, (n2, ny)) in col:
                    Pw.append((pp[0], hh, -pp[1])); Nw.append((n2[0], ny, -n2[1]))
                    UVw.append((s_ * uvscale, hh * uvscale)); Tw.append((tdir[0], 0, -tdir[1]))
        k = 4 if b > 0 else 2
        Pw = np.array(Pw); base = np.arange(len(Pw)).reshape(n, 2, k)
        for i in range(n):
            for c in range(k - 1):
                a0, a1 = base[i, 0, c], base[i, 0, c + 1]
                b0, b1 = base[i, 1, c], base[i, 1, c + 1]
                Iw += [a0, b0, b1, a0, b1, a1]
        wm = Mesh(Pw, np.array(Nw), np.array(UVw), np.array(Iw))
        wm.tan = np.array(Tw, np.float32)
        ms.append(wm)
        cap_rings_top.append((r, inset if b > 0 else r))
    # caps: earcut the original (valid) rings, then move the vertices to the inset rings; a fold at a very sharp
    # corner stays sub-bevel in size and the cap still closes the wall exactly
    orig = np.concatenate([o for o, _ in cap_rings_top])
    verts = np.concatenate([i for _, i in cap_rings_top])
    ends = np.cumsum([len(o) for o, _ in cap_rings_top]).astype(np.uint32)
    tri = earcut.triangulate_float64(orig.astype(np.float64), ends).reshape(-1, 3)
    for hh, sgn in ((h1, 1), (h0, -1)):
        P = np.c_[verts[:, 0], np.full(len(verts), hh), -verts[:, 1]]
        N = np.tile([0, sgn, 0], (len(verts), 1))
        idx = tri.copy()
        fn = np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]])
        if len(fn) and np.median(fn[:, 1]) * sgn < 0:
            idx = idx[:, ::-1]
        cm = Mesh(P, N, verts * uvscale, idx.reshape(-1))
        cm.tan = np.tile([1, 0, 0], (len(verts), 1)).astype(np.float32)
        cm.is_cap = True
        ms.append(cm)
    if split:   # (walls and bevels, caps) as separate closed-together meshes
        w = [x for x in ms if not getattr(x, 'is_cap', False)]; c = [x for x in ms if getattr(x, 'is_cap', False)]
        return [to_axis(_fixwind(mergeT(g)), axis) for g in (w, c)]
    m = mergeT(ms)
    # wall winding check
    f = m.idx.reshape(-1, 3)
    fn = np.cross(m.p[f[:, 1]] - m.p[f[:, 0]], m.p[f[:, 2]] - m.p[f[:, 0]])
    bad = (fn * m.n[f[:, 0]]).sum(1) < 0
    f[bad] = f[bad][:, ::-1]
    m.idx = f.reshape(-1)
    return to_axis(m, axis)


def _fixwind(m):
    f = m.idx.reshape(-1, 3)
    fn = np.cross(m.p[f[:, 1]] - m.p[f[:, 0]], m.p[f[:, 2]] - m.p[f[:, 0]])
    bad = (fn * m.n[f[:, 0]]).sum(1) < 0
    f[bad] = f[bad][:, ::-1]
    m.idx = f.reshape(-1)
    return m


def mergeT(ms):
    ms = [m for m in ms if len(m.p)]
    out = merge(ms)
    if all(getattr(m, 'notan', False) for m in ms):
        out.notan = True
    out.tan = np.concatenate([getattr(m, 'tan', np.tile([1, 0, 0], (len(m.p), 1))).astype(np.float32) for m in ms])
    return out


def xfT(m, M):
    out = m.xf(M)
    t = getattr(m, 'tan', None)
    if t is not None:
        t2 = t @ np.asarray(M)[:3, :3].T
        t2 /= np.linalg.norm(t2, axis=1, keepdims=True) + 1e-12
        out.tan = t2.astype(np.float32)
    return out


def cyl(r, x0, x1, segs=48, bevel=0.0, axis='x'):
    """Closed cylinder along axis from x0 to x1 with optional edge chamfer."""
    b = bevel
    prof = [(0, x0), (r - b, x0), (r, x0 + b), (r, x1 - b), (r - b, x1), (0, x1)] if b > 0 else \
        [(0, x0), (r, x0), (r, x1), (0, x1)]
    return lathe(prof, segs, axis=axis)


def tube_ring(r_in, r_out, x0, x1, segs=64, bevel=0.0, axis='x'):
    b = bevel
    prof = [(r_in + b, x0), (r_out - b, x0), (r_out, x0 + b), (r_out, x1 - b), (r_out - b, x1), (r_in + b, x1),
            (r_in, x1 - b), (r_in, x0 + b), (r_in + b, x0)]
    return lathe(prof, segs, axis=axis)


def circle(r, n=64, c=(0, 0)):
    return Point(c).buffer(r, quad_segs=max(8, n // 4))


def rrect(x0, y0, x1, y1, r):
    return sbox(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=8)


_EXM = {'x': np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], float),
        'y': np.diag([1.0, 1.0, -1.0, 1.0]),
        'z': np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)}


def extrude_split(poly, a0, a1, axis, bevel=0.0, maxlen=0.4, sharp=35.0, uvscale=1.0):
    """(sides, caps) of an extrusion, for finishes applied to the flat faces only."""
    w, c = prism(poly, a0, a1, bevel, 'y', maxlen, sharp, uvscale, split=True)
    return xfT(w, _EXM[axis]), xfT(c, _EXM[axis])


def extrude(poly, a0, a1, axis, bevel=0.0, maxlen=0.4, sharp=35.0, uvscale=1.0):
    """Extrude a shapely polygon along a world axis. 2D coords are the other two axes in xyz order:
    axis x -> (y, z); axis y -> (x, z); axis z -> (x, y)."""
    m = prism(poly, a0, a1, bevel, 'y', maxlen, sharp, uvscale)
    return xfT(m, _EXM[axis])


def closed_report(m, eps=1e-5):
    """(boundary edges, nonmanifold edges, signed volume) after welding positions."""
    key = np.round(m.p / eps).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1)[m.idx.reshape(-1, 3)]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und = np.sort(e, 1)
    u, cnt = np.unique(und, axis=0, return_counts=True)
    p = m.p.astype(np.float64); F = m.idx.reshape(-1, 3)
    vol = np.einsum('ij,ij->i', p[F[:, 0]], np.cross(p[F[:, 1]], p[F[:, 2]])).sum() / 6
    return int((cnt == 1).sum()), int((cnt > 2).sum()), vol
