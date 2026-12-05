"""A wooden inshore fishing boat (9 m), modelled in its own frame: bow +X, deck up +Y, starboard +Z.

The boat rides 0.6 m below the sea point it is posed on (build.py), so its waterline is at y = 0.6 here.
Hull lines are lofted from sections; every part that carries a scanned texture gets UVs in metres:
the hull skin's u runs along the hull and v down the girth from the bulwark top.
"""
import math

import numpy as np

L = 9.0           # length overall
B = 1.75          # half beam
KEEL = -0.95      # keel depth at midships
BULWARK = 0.42    # bulwark height above the deck edge
WATERLINE = 0.6


def half_breadth(u):
    if u < 0.6:
        hb = B * (0.86 + 0.14 * math.sin(math.pi * u / 1.2))
    else:
        v = (u - 0.6) / 0.4
        hb = B * math.cos(v * math.pi / 2) ** 0.8
    return max(hb, 0.03)


def sheer(u):
    """Deck edge height (the old model's sheer line)."""
    return 1.15 + 0.85 * u ** 2.2


def keel_y(u):
    k = KEEL * (1 - max(0.0, (u - 0.55) / 0.45) ** 1.6) - 0.05 * (1 - u)
    return min(k, sheer(u) - 0.2)


def deck_y(x):
    u = (x + L / 2) / L
    return sheer(u) - 0.14


def x_of(u):
    return -L / 2 + L * u


def side_point(u, s):
    """Starboard side of the skin. s in [0, 1]: 0 = bulwark top, S0 = deck edge, 1 = keel. Returns (y, z)."""
    hb = half_breadth(u)
    sh = sheer(u)
    kl = keel_y(u)
    S0 = 0.14
    if s < S0:
        t = s / S0
        y = sh + BULWARK * (1 - t)
        z = hb * (1.0 + 0.035 * (y - sh)) - 0.004 * (1 - t)
        return y, z
    t = (s - S0) / (1 - S0)
    y = sh + (kl - sh) * t
    z = hb * (1 - t ** 2.4) ** 0.55
    return y, z


def _us(n):
    # denser toward the bow, where the lines turn fastest
    a = np.linspace(0.0, 1.0, n)
    return 1 - (1 - a) ** 1.25


def skin(nu=110, ns=56):
    """Outer hull from the starboard bulwark top round the keel to the port bulwark top, with UVs."""
    us = _us(nu)
    ss = np.r_[np.linspace(0, 0.14, 7)[:-1], 0.14 + (1 - 0.14) * np.linspace(0, 1, ns) ** 1.2]
    rows, uvs = [], []
    for u in us:
        x = x_of(u)
        st = [side_point(u, s) for s in ss]
        pts = [(x, y, z) for y, z in st] + [(x, y, -z) for y, z in reversed(st[:-1])]
        pts = np.array(pts)
        girth = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[:, 1:], axis=0), axis=1))]
        half = girth[len(st) - 1]
        # v: girth from the nearer bulwark top, so both sides read the same way down
        v = np.where(np.arange(len(pts)) < len(st), girth, 2 * half - girth)
        rows.append(pts)
        uvs.append(np.c_[np.full(len(pts), x + L / 2), v])
    P = np.concatenate(rows)
    UV = np.concatenate(uvs)
    k = len(rows[0])
    idx = []
    for a in range(nu - 1):
        for j in range(k - 1):
            p0, p1 = a * k + j, a * k + j + 1
            q0, q1 = (a + 1) * k + j, (a + 1) * k + j + 1
            idx += [p0, p1, q0, p1, q1, q0]
    I = np.array(idx, np.uint32)
    return _outward(P, I, np.array([0.0, 0.3, 0.0])), P, UV


def _outward(P, I, centre):
    tri = I.reshape(-1, 3)
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    mid = P[tri].mean(1) - centre
    mid[:, 0] *= 0.15     # a long hull: judge outward mostly sideways and down
    if np.sum(np.einsum("ij,ij->i", n, mid) > 0) < len(tri) / 2:
        tri = tri[:, [0, 2, 1]]
    return tri.ravel().astype(np.uint32)


def inner(nu=80, thick=0.055):
    """Inside face of the bulwarks, from the top down to the deck, both sides, facing inboard."""
    us = _us(nu)[:-3]
    rows = []
    for u in us:
        x = x_of(u)
        hb = half_breadth(u)
        sh = sheer(u)
        dy = sh - 0.14
        ys = np.linspace(sh + BULWARK, dy - 0.02, 5)
        zs = [max(side_point(u, 0.14 * (1 - (y - sh) / BULWARK) if y >= sh else 0.14)[1] - thick, 0.02) for y in ys]
        rows.append([(x, y, z) for y, z in zip(ys, zs)])
    P, I = [], []
    for side in (1.0, -1.0):
        base = len(P)
        for r in rows:
            for x, y, z in r:
                P.append((x, y, side * z))
        k = len(rows[0])
        for a in range(len(rows) - 1):
            for j in range(k - 1):
                p0, p1 = base + a * k + j, base + a * k + j + 1
                q0, q1 = base + (a + 1) * k + j, base + (a + 1) * k + j + 1
                tri = [p0, q0, p1, p1, q0, q1] if side > 0 else [p0, p1, q0, p1, q1, q0]
                I += tri
    P = np.array(P)
    I = np.array(I, np.uint32)
    # face inboard: normal z opposite to the side
    tri = I.reshape(-1, 3)
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    bad = np.sign(n[:, 2]) == np.sign(P[tri[:, 0], 2])
    tri[bad] = tri[bad][:, [0, 2, 1]]
    return P, tri.ravel().astype(np.uint32)


def deck(nu=80, nz=10, thick=0.055):
    """Cambered deck between the bulwarks, with UVs in metres (u along, v across)."""
    us = _us(nu)[:-3]
    P, UV = [], []
    for u in us:
        x = x_of(u)
        hb = half_breadth(u)
        dy = sheer(u) - 0.14
        zmax = max(side_point(u, 0.14)[1] - thick, 0.02)
        for i in range(nz + 1):
            z = -zmax + 2 * zmax * i / nz
            camber = 0.06 * (1 - (z / max(zmax, 1e-3)) ** 2)
            P.append((x, dy + camber, z))
            UV.append((x + L / 2, z))
    P = np.array(P)
    k = nz + 1
    I = []
    for a in range(len(us) - 1):
        for j in range(nz):
            p0, p1 = a * k + j, a * k + j + 1
            q0, q1 = (a + 1) * k + j, (a + 1) * k + j + 1
            I += [p0, q0, p1, p1, q0, q1]
    I = np.array(I, np.uint32).reshape(-1, 3)
    n = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    if np.mean(n[:, 1]) < 0:
        I = I[:, [0, 2, 1]]
    return P, I.ravel().astype(np.uint32), np.array(UV)


def transom():
    """Flat stern plate closing the skin at u = 0, UV in metres (across, up)."""
    st = [side_point(0.0, s) for s in np.linspace(0, 1, 40)]
    x = x_of(0.0) - 0.005
    ring = [(x, y, z) for y, z in st] + [(x, y, -z) for y, z in reversed(st[1:-1])]
    ring = np.array(ring)
    c = ring.mean(0)
    P = np.vstack([ring, c])
    n = len(ring)
    I = []
    for j in range(n):
        I += [n, (j + 1) % n, j]
    I = np.array(I, np.uint32).reshape(-1, 3)
    nn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    if np.mean(nn[:, 0]) > 0:
        I = I[:, [0, 2, 1]]
    UV = np.c_[P[:, 2], 2.0 - P[:, 1]]
    return P, I.ravel().astype(np.uint32), UV


def rail_line(s, side, out=0.0, u0=0.0, u1=0.985, n=60):
    """A line along the hull at girth parameter s (see side_point), pushed `out` metres off the skin."""
    pts = []
    for u in np.linspace(u0, u1, n):
        y, z = side_point(u, s)
        y2, z2 = side_point(u, min(s + 0.01, 1.0))
        ny, nz = z2 - z, -(y2 - y)          # outward normal of the starboard section curve
        m = max(math.hypot(ny, nz), 1e-9)
        yy, zz = y + out * ny / m, z + out * nz / m
        pts.append([round(x_of(u), 4), round(yy, 4), round(side * zz, 4)])
    return pts


def cap_line(side, n=60):
    """Top of the bulwark (centre of the cap rail)."""
    pts = []
    for u in np.linspace(0.0, 0.985, n):
        y, z = side_point(u, 0.0)
        pts.append([round(x_of(u), 4), round(y + 0.015, 4), round(side * (z - 0.025), 4)])
    return pts


def stem_line(n=24):
    """Leading edge of the stem: from the bulwark top at the bow down to the forefoot."""
    pts = []
    for s_ in np.linspace(0.0, 1.0, n):
        y, z = side_point(0.999, s_)
        pts.append([round(x_of(1.0) + 0.02, 4), round(y, 4), 0.0])
    return pts


def hull_point(x, y_target, side):
    """Point on the skin surface at station x and height y (searching the girth)."""
    u = (x + L / 2) / L
    best = None
    for s in np.linspace(0.0, 1.0, 400):
        y, z = side_point(u, s)
        if best is None or abs(y - y_target) < abs(best[0] - y_target):
            best = (y, z)
    return np.array([x, best[0], side * best[1]])
