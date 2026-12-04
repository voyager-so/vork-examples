"""Flat-fold engine: a sheet of paper as convex facets, each with a 2D isometry into the folded plane and a layer height.

Paper space: the square sheet is the diamond with corners N(0,1) E(1,0) S(0,-1) W(-1,0). Folds act in the folded plane
(viewer looks down +z). An operation splits facets by a line and reflects a selection across a line; layer heights are
assigned by the caller. After every operation the engine checks that every shared paper edge still has one image (no
tearing), so a wrong selection fails at once instead of producing an impossible state.

The recorded states feed kinematics.py, which turns consecutive flat states into rigid 3D motion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-9


def line(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    return p, q - p


def side(pt, ln):
    p, d = ln
    return d[0] * (pt[1] - p[1]) - d[1] * (pt[0] - p[0])


def reflect_matrix(ln):
    """3x3 homogeneous 2D reflection across a line."""
    p, d = ln
    d = d / np.linalg.norm(d)
    r = np.array([[d[0] ** 2 - d[1] ** 2, 2 * d[0] * d[1]], [2 * d[0] * d[1], d[1] ** 2 - d[0] ** 2]])
    m = np.eye(3)
    m[:2, :2] = r
    m[:2, 2] = p - r @ p
    return m


def apply(m, pts):
    pts = np.asarray(pts, float)
    return pts @ m[:2, :2].T + m[:2, 2]


def poly_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip_poly(poly, ln, keep_left=True):
    """Clip a convex polygon to one side of a line (Sutherland-Hodgman)."""
    out = []
    n = len(poly)
    sgn = 1.0 if keep_left else -1.0
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        sa, sb = sgn * side(a, ln), sgn * side(b, ln)
        if sa >= -EPS:
            out.append(a)
        if (sa > EPS and sb < -EPS) or (sa < -EPS and sb > EPS):
            t = sa / (sa - sb)
            out.append(a + t * (b - a))
    if len(out) < 3:
        return None
    out = np.array(out)
    # drop duplicate consecutive points
    keep = [0]
    for i in range(1, len(out)):
        if np.linalg.norm(out[i] - out[keep[-1]]) > 1e-9:
            keep.append(i)
    out = out[keep]
    if len(out) > 2 and np.linalg.norm(out[0] - out[-1]) < 1e-9:
        out = out[:-1]
    if len(out) < 3 or abs(poly_area(out)) < 1e-10:
        return None
    return out


def convex_overlap_area(a, b):
    out = a
    n = len(b)
    ccw = poly_area(b) > 0
    for i in range(n):
        ln = line(b[i], b[(i + 1) % n])
        out = clip_poly(out, ln, keep_left=ccw)
        if out is None:
            return 0.0
    return abs(poly_area(out))


@dataclass
class Facet:
    id: int
    poly: np.ndarray  # paper coords, CCW
    m: np.ndarray  # 3x3 homogeneous isometry paper -> folded plane
    z: float
    parent: int | None = None
    children: list = field(default_factory=list)
    alive: bool = True

    @property
    def det(self):
        return 1 if np.linalg.det(self.m[:2, :2]) > 0 else -1

    def image(self):
        return apply(self.m, self.poly)

    def centroid_paper(self):
        return self.poly.mean(axis=0)

    def centroid(self):
        return self.image().mean(axis=0)


class Sheet:
    def __init__(self, initial_m=None):
        sq = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], float)  # S E N W, CCW
        m = np.eye(3) if initial_m is None else initial_m
        self.facets = {0: Facet(0, sq, m.copy(), 0.0)}
        self.next_id = 1
        self.states = []  # list of (label, {fid: (m, z)})

    # --- queries ---------------------------------------------------------------------------------
    def alive(self):
        return [f for f in self.facets.values() if f.alive]

    def select(self, pred):
        return [f.id for f in self.alive() if pred(f)]

    # --- operations ------------------------------------------------------------------------------
    def split(self, fids, ln):
        """Split the given facets by an image-space line. Returns ids of all resulting facets."""
        out = []
        for fid in fids:
            f = self.facets[fid]
            img = f.image()
            s = np.array([side(v, ln) for v in img])
            if s.max() <= 1e-7 or s.min() >= -1e-7:
                out.append(fid)
                continue
            # preimage of the line in paper space
            inv = np.linalg.inv(f.m)
            p, d = ln
            pp = apply(inv, [p, p + d])
            pln = line(pp[0], pp[1])
            # orientation flips with det: keep_left in image corresponds to keep_left*det in paper
            kids = []
            for keep_left in (True, False):
                poly = clip_poly(f.poly, pln, keep_left=keep_left)
                if poly is None:
                    continue
                if poly_area(poly) < 0:
                    poly = poly[::-1]
                c = Facet(self.next_id, poly, f.m.copy(), f.z, parent=fid)
                self.facets[c.id] = c
                self.next_id += 1
                kids.append(c.id)
            f.alive = False
            f.children = kids
            out.extend(kids)
        return out

    def reflect(self, fids, ln):
        r = reflect_matrix(ln)
        for fid in fids:
            f = self.facets[fid]
            f.m = r @ f.m

    def set_z(self, mapping):
        for fid, z in mapping.items():
            self.facets[fid].z = z

    def fold(self, ln, fids, mode, gap=1.0):
        """Split fids by ln, reflect the parts on the LEFT of ln, place them on top ('valley') or bottom ('mountain'),
        their order reversed. Returns ids that moved."""
        parts = self.split(fids, ln)
        moving = [i for i in parts if side(self.facets[i].centroid(), ln) > 0]
        if not moving:
            raise ValueError("fold moves nothing")
        zs = [self.facets[i].z for i in moving]
        allz = [f.z for f in self.alive()]
        lo, hi = min(zs), max(zs)
        self.reflect(moving, ln)
        for i in moving:
            f = self.facets[i]
            if mode == "valley":
                f.z = max(allz) + gap + (hi - f.z)
            elif mode == "mountain":
                f.z = min(allz) - gap - (f.z - lo)
            else:
                raise ValueError(mode)
        self.check()
        return moving

    # --- validation ------------------------------------------------------------------------------
    def shared_edges(self, facets=None):
        """Pairs of alive facets sharing a paper edge segment: yields (a, b, p0, p1) in paper coords."""
        fs = self.alive() if facets is None else facets
        res = []
        boxes = {f.id: (f.poly.min(0) - 1e-7, f.poly.max(0) + 1e-7) for f in fs}
        for i, a in enumerate(fs):
            for b in fs[i + 1 :]:
                (amin, amax), (bmin, bmax) = boxes[a.id], boxes[b.id]
                if (amin > bmax).any() or (bmin > amax).any():
                    continue
                seg = shared_segment(a.poly, b.poly)
                if seg is not None:
                    res.append((a.id, b.id, seg[0], seg[1]))
        return res

    def check(self):
        for a, b, p0, p1 in self.shared_edges():
            fa, fb = self.facets[a], self.facets[b]
            ia = apply(fa.m, [p0, p1])
            ib = apply(fb.m, [p0, p1])
            if np.abs(ia - ib).max() > 1e-6:
                raise RuntimeError(f"tear between facets {a} and {b} along paper {p0}-{p1}")

    def snapshot(self, label):
        self.states.append((label, {f.id: (f.m.copy(), f.z) for f in self.alive()}))

    # --- final crease pattern --------------------------------------------------------------------
    def ancestor_in(self, fid, state):
        while fid not in state:
            fid = self.facets[fid].parent
            if fid is None:
                raise KeyError
        return fid


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def shared_segment(pa, pb):
    """Overlap of collinear edges between two convex polygons (paper coords), or None."""
    best = None
    for i in range(len(pa)):
        a0, a1 = pa[i], pa[(i + 1) % len(pa)]
        da = a1 - a0
        la = np.linalg.norm(da)
        u = da / la
        for j in range(len(pb)):
            b0, b1 = pb[j], pb[(j + 1) % len(pb)]
            # collinear?
            if abs(cross2(u, b0 - a0)) > 1e-7 or abs(cross2(u, b1 - a0)) > 1e-7:
                continue
            t0, t1 = sorted([np.dot(b0 - a0, u), np.dot(b1 - a0, u)])
            lo, hi = max(0.0, t0), min(la, t1)
            if hi - lo > 1e-7:
                seg = (a0 + lo * u, a0 + hi * u)
                if best is None or hi - lo > np.linalg.norm(best[1] - best[0]):
                    best = seg
    return best


def fold_angles(sheet, state):
    """Per final crease, the flat fold angle in a recorded state: 0 flat, +pi valley, -pi mountain (seen from the
    paper's front, +z of paper space)."""
    label, st = state
    fs = sheet.alive()
    creases = sheet.shared_edges(fs)
    out = []
    for a, b, p0, p1 in creases:
        aa, bb = sheet.ancestor_in(a, st), sheet.ancestor_in(b, st)
        ma, za = st[aa]
        mb, zb = st[bb]
        da = 1 if np.linalg.det(ma[:2, :2]) > 0 else -1
        db = 1 if np.linalg.det(mb[:2, :2]) > 0 else -1
        if aa == bb or da == db:
            out.append(0.0)
        else:
            out.append(math.pi if ((zb > za) == (da > 0)) else -math.pi)
    return creases, out


def layers(sheet, state):
    """Per final facet, a layer number in the state: 1 + the highest layer of any overlapping facet below it."""
    label, st = state
    fs = sheet.alive()
    info = []
    for f in fs:
        anc = sheet.ancestor_in(f.id, st)
        m, z = st[anc]
        info.append((f.id, apply(m, f.poly), z))
    info.sort(key=lambda t: t[2])
    lay = {}
    boxes = [(img.min(0), img.max(0)) for _, img, _ in info]
    for i, (fid, img, z) in enumerate(info):
        best = 0
        for j in range(i):
            if info[j][2] >= z - 1e-9:
                continue
            (amin, amax), (bmin, bmax) = boxes[i], boxes[j]
            if (amin > bmax - 1e-6).any() or (bmin > amax - 1e-6).any():
                continue
            if convex_overlap_area(img, info[j][1]) > 1e-6:
                best = max(best, lay[info[j][0]] + 1)
        lay[fid] = best
    return lay
