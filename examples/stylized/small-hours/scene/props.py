"""Instanced props in real metres: tree species, car types, people.  Each returns (P, N, I, ranges) where ranges is a
list of (first_index, index_count) per material slot, in the order given by the builder's slot names."""
import math
import numpy as np
from mesh import Mesh, icosphere

UP = np.array([0.0, 1.0, 0.0])


class Parts:
    """Several meshes, one per material slot, concatenated into one geometry with material ranges."""

    def __init__(self, slots):
        self.slots = slots
        self.m = {s: Mesh({}) for s in slots}

    def __getitem__(self, s):
        return self.m[s]

    def build(self):
        P, N, I, ranges = [], [], [], []
        n = 0
        start = 0
        for s in self.slots:
            if self.m[s].n == 0:
                ranges.append((start, 0))
                continue
            a, idx = self.m[s].arrays()
            P.append(a["POSITION"]); N.append(a["NORMAL"]); I.append(idx + n)
            ranges.append((start, len(idx)))
            start += len(idx)
            n += len(a["POSITION"])
        return np.concatenate(P), np.concatenate(N), np.concatenate(I).astype(np.uint32), ranges


def blob(m, c, r, rng, squash=(1.0, 1.0, 1.0), level=2):
    v, f = icosphere(level)
    ph = rng.uniform(0, 6, 6)
    bump = (1 + 0.16 * np.sin(v[:, 0] * 7 + ph[0]) * np.sin(v[:, 1] * 6 + ph[1]) * np.sin(v[:, 2] * 8 + ph[2])
            + 0.08 * np.sin(v[:, 0] * 17 + ph[3]) * np.sin(v[:, 1] * 15 + ph[4]) * np.sin(v[:, 2] * 19 + ph[5]))
    p = c + v * r * bump[:, None] * np.asarray(squash)
    m.add_indexed(p, v, f)


def branch(m, a, b, r0, r1, seg=6):
    d = b - a
    L = np.linalg.norm(d)
    m.cylinder(a, d / L, r0, L, seg=seg, cap=False, r_top=r1)


def tree(species, seed):
    """A model-railway tree: a twisted trunk with branches carrying many small foam clumps in layers."""
    rng = np.random.default_rng(seed)
    T = Parts(["leaf", "bark"])
    L, B = T["leaf"], T["bark"]
    if species == "fir":
        H = 11.0
        branch(B, np.zeros(3), UP * H * 0.95, 0.25, 0.05)
        tiers = 9
        for k in range(tiers):
            y = 1.6 + (H - 1.8) * k / tiers
            R = 2.6 * (1 - k / tiers) + 0.35
            nb = max(5, int(12 * (1 - k / tiers)) + 4)
            for j in range(nb):
                a = 2 * math.pi * j / nb + rng.uniform(-0.2, 0.2) + k * 0.7
                rr = R * rng.uniform(0.55, 1.0)
                c = np.array([math.cos(a) * rr * 0.8, y - rr * 0.18, math.sin(a) * rr * 0.8])
                blob(L, c, 0.55 + 0.25 * (1 - k / tiers), rng, squash=(1.3, 0.55, 1.3))
        blob(L, UP * (H - 0.2), 0.4, rng, squash=(0.8, 1.6, 0.8))
        return T.build()
    if species == "poplar":
        H, R, crown0, n = 13.0, 1.5, 2.0, 55
    elif species == "birch":
        H, R, crown0, n = 9.0, 2.3, 3.2, 40
    elif species == "fruit":
        H, R, crown0, n = 4.6, 2.0, 1.6, 30
    elif species == "plane":
        H, R, crown0, n = 10.5, 3.9, 3.4, 75
    else:  # round / lime
        H, R, crown0, n = 8.5, 3.0, 2.6, 60
    trunk_top = UP * (crown0 + (H - crown0) * 0.35) + np.array([rng.uniform(-0.3, 0.3), 0, rng.uniform(-0.3, 0.3)])
    rt = 0.13 * R ** 0.6 if species != "poplar" else 0.22
    branch(B, np.zeros(3), trunk_top, rt, rt * 0.6)
    cy = (crown0 + H) / 2
    hy = (H - crown0) / 2
    # branches to a few clump centres
    nbr = 5 if species != "poplar" else 3
    for k in range(nbr):
        a = 2 * math.pi * k / nbr + rng.uniform(-0.4, 0.4)
        tip = np.array([math.cos(a) * R * 0.6, cy + rng.uniform(-0.2, 0.5) * hy, math.sin(a) * R * 0.6])
        branch(B, trunk_top * rng.uniform(0.75, 1.0), tip, rt * 0.45, rt * 0.15, seg=5)
    # clumps: an outer shell in layers plus a few inner ones, smaller toward the top
    for k in range(n):
        u = rng.uniform(-1, 1)
        a = rng.uniform(0, 2 * math.pi)
        s = math.sqrt(max(0.0, 1 - u * u))
        shell = rng.uniform(0.6, 1.0) if k > n * 0.2 else rng.uniform(0.1, 0.5)
        c = np.array([math.cos(a) * s * R, cy + u * hy, math.sin(a) * s * R]) * np.array([shell, 1.0, shell])
        c[1] = cy + u * hy * shell
        if species == "poplar":
            c[0] *= 0.8; c[2] *= 0.8
        size = (0.45 + 0.35 * rng.random()) * (R / 3.0) ** 0.5 * (1.0 - 0.25 * (u + 1) / 2)
        if species == "birch":
            size *= 0.8
        blob(L, c, size * 1.6, rng, squash=(1.0, 0.8, 1.0))
    return T.build()


def car(kind):
    """A small model car in real metres, nose toward +X, wheels on y=0.  Slots: paint, glass, rubber, trim, head, tail."""
    T = Parts(["paint", "glass", "rubber", "trim", "head", "tail"])
    dims = {
        #        L    W     body_top bonnet_y  ws_base_x  roof_y  roof_front roof_rear rear_x_top  wheelbase
        "hatch": (3.9, 1.74, 0.98, 0.86, 0.85, 1.48, 0.05, -1.55, -1.92, 2.45),
        "sedan": (4.6, 1.80, 0.98, 0.86, 1.10, 1.45, 0.25, -1.10, -1.75, 2.75),
        "estate": (4.6, 1.80, 1.00, 0.88, 1.05, 1.50, 0.20, -2.05, -2.25, 2.75),
        "van": (4.9, 1.95, 1.05, 1.00, 1.95, 2.25, 1.50, -2.35, -2.42, 3.0),
    }[kind]
    Ln, W, bt, bony, wsx, ry, rfx, rrx, rearx, wb = dims
    h = W / 2
    paint, glass = T["paint"], T["glass"]

    def prism(m, poly, z0, z1, ztop0=None, ztop1=None):
        """Extrude a convex side profile (x,y) between z0..z1 (optionally narrower at the top)."""
        poly = [np.array(p, float) for p in poly]
        ys = [p[1] for p in poly]
        ylo, yhi = min(ys), max(ys)
        def zat(y, side):
            if ztop0 is None:
                return z0 if side == 0 else z1
            k = (y - ylo) / max(yhi - ylo, 1e-6)
            return (z0 + (ztop0 - z0) * k) if side == 0 else (z1 + (ztop1 - z1) * k)
        P0 = [np.array([p[0], p[1], zat(p[1], 0)]) for p in poly]
        P1 = [np.array([p[0], p[1], zat(p[1], 1)]) for p in poly]
        cen = sum(P0 + P1) / (2 * len(poly))
        n = len(poly)
        for i in range(n):
            j = (i + 1) % n
            mid = (P0[i] + P0[j] + P1[i] + P1[j]) / 4
            m.quad_n(P0[i], P0[j], P1[j], P1[i], mid - cen, **{})
        c0, c1 = sum(P0) / n, sum(P1) / n
        for i in range(n):
            j = (i + 1) % n
            m.tri_n(c0, P0[i], P0[j], np.array([0, 0, -1.0]))
            m.tri_n(c1, P1[i], P1[j], np.array([0, 0, 1.0]))
        return P0, P1

    x0, x1 = -Ln / 2, Ln / 2
    body = [(x0, 0.28), (x1, 0.28), (x1 + 0.03, 0.55), (x1 - 0.08, bony - 0.06), (x1 - 0.5, bony), (wsx, bt), (rearx + 0.05, bt), (x0, bt - 0.12), (x0 - 0.02, 0.5)]
    prism(paint, body, -h, h)
    gh = [(wsx, bt), (rfx, ry), (rrx, ry), (rearx, bt)]
    zi = h - 0.17
    P0, P1 = prism(glass, gh, -h + 0.06, h - 0.06, -zi, zi)
    # roof panel in body colour just above the glass house, pillars on both sides
    paint.box((rrx - 0.02, ry - 0.01, -zi - 0.02), (rfx + 0.02, ry + 0.05, zi + 0.02))
    for side in (-1, 1):
        zz = (h - 0.06) * side
        for (xa, ya), (xb, yb) in (((wsx, bt), (rfx, ry)), ((rearx, bt), (rrx, ry))):
            a = np.array([xa, ya, zz]); b = np.array([xb, yb, zz * zi / (h - 0.06)])
            d = b - a
            paint.cylinder(a, d / np.linalg.norm(d), 0.06, np.linalg.norm(d), seg=4, cap=False)
        xm = (rfx + rrx) / 2 + (0.0 if kind != "van" else 0.6)
        paint.box((xm - 0.06, bt, zz - 0.05 * side - 0.03), (xm + 0.06, ry, zz + 0.03))
    # wheels with hubs, bumpers, lights, mirrors, plates
    for xw in (wb / 2, -wb / 2):
        for side in (-1, 1):
            c = np.array([xw, 0.31, side * (h - 0.13)])
            T["rubber"].cylinder(c - np.array([0, 0, 0.11]), np.array([0, 0, 1.0]), 0.31, 0.22, seg=12)
            T["trim"].cylinder(c + np.array([0, 0, 0.115 * side]) - np.array([0, 0, 0.01]), np.array([0, 0, side * 1.0]), 0.18, 0.012, seg=10)
    T["trim"].box((x1 - 0.05, 0.25, -h + 0.05), (x1 + 0.08, 0.45, h - 0.05))
    T["trim"].box((x0 - 0.08, 0.25, -h + 0.05), (x0 + 0.05, 0.45, h - 0.05))
    T["trim"].box((x1 + 0.08, 0.3, -0.25), (x1 + 0.1, 0.42, 0.25))
    T["trim"].box((x0 - 0.1, 0.32, -0.25), (x0 - 0.08, 0.44, 0.25))
    for side in (-1, 1):
        T["head"].box((x1 - 0.05, 0.62, side * (h - 0.4) - 0.17), (x1 + 0.05, 0.74, side * (h - 0.4) + 0.17))
        T["tail"].box((x0 - 0.05, bt - 0.28, side * (h - 0.25) - 0.15), (x0 + 0.03, bt - 0.12, side * (h - 0.25) + 0.15))
        paint.box((wsx - 0.15, bt + 0.02, side * h - 0.02), (wsx - 0.02, bt + 0.14, side * (h + 0.14)))
    if kind == "van":
        for side in (-1, 1):   # the van's load bay has no side glass: paint over the rear of the glass house
            paint.box((rrx + 0.05, bt, side * (h - 0.05) - 0.01), (rfx - 0.75, ry - 0.06, side * (h - 0.05) + 0.01))
    return T.build()


def person(pose):
    """A 1:87 figure in real metres (overscaled a little for readability).  Slots: bottom, top, skin, hair."""
    T = Parts(["bottom", "top", "skin", "hair"])
    s = 1.08
    hip, sh = 0.88 * s, 1.42 * s
    if pose == "walk":
        legs = [((0.1, 0.0, 0.25), (0.1, hip, 0.03)), ((-0.1, 0.0, -0.22), (-0.1, hip, -0.03))]
        arms = [((0.24, sh, 0.0), (0.27, 0.95 * s, -0.2)), ((-0.24, sh, 0.0), (-0.27, 0.95 * s, 0.2))]
    else:
        legs = [((0.1, 0.0, 0.0), (0.1, hip, 0.0)), ((-0.1, 0.0, 0.02), (-0.1, hip, 0.0))]
        arms = [((0.24, sh, 0.0), (0.27, 0.92 * s, 0.03)), ((-0.24, sh, 0.0), (-0.27, 0.92 * s, 0.03))]
    for a, b in legs:
        a, b = np.array(a), np.array(b)
        branch(T["bottom"], a, b, 0.085, 0.1, seg=6)
        T["bottom"].box((a[0] - 0.07, 0.0, a[2] - 0.06), (a[0] + 0.07, 0.08, a[2] + 0.16))
    T["bottom"].cylinder(np.array([0, hip - 0.12, 0]), UP, 0.19, 0.2, seg=8)
    T["top"].cylinder(np.array([0, hip, 0]), UP, 0.19, sh - hip + 0.04, seg=8, r_top=0.21)
    for a, b in arms:
        a, b = np.array(a), np.array(b)
        branch(T["top"], a, b, 0.065, 0.055, seg=5)
        blob(T["skin"], b - np.array([0, 0.05, 0]), 0.055, np.random.default_rng(1), level=1)
    T["skin"].cylinder(np.array([0, sh + 0.02, 0]), UP, 0.06, 0.1, seg=6)
    v, f = icosphere(2)
    T["skin"].add_indexed(v * 0.115 * np.array([0.95, 1.1, 1.0]) + np.array([0, sh + 0.22, 0]), v, f)
    hv = v[v[:, 1] > -0.15]
    keep = np.where(v[:, 1] > -0.15)[0]
    remap = -np.ones(len(v), int); remap[keep] = np.arange(len(keep))
    hf = [remap[t] for t in f if all(remap[t] >= 0)]
    T["hair"].add_indexed(hv * 0.125 * np.array([0.98, 1.08, 1.04]) + np.array([0, sh + 0.235, -0.01]), hv, np.array(hf))
    return T.build()
