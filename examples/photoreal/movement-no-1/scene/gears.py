"""Gear profiles in 2D (mm). Wheels are cut by generation: the mating gear is rolled through the blank and its swept
area (plus clearance) removed, so every pair meshes without interference by construction. check_pair() measures it.

Angles: 2D (a, b) plane, CCW positive. In the scene a = y, b = z, so a 2D rotation is a rotation about +X.
A generated wheel has a tooth GAP centred at angle 0 (where the generator's tooth sat) and gaps every 2pi/Z."""
import math
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import affinity


def rot(g, ang, c=(0, 0)):
    return affinity.rotate(g, ang, origin=c, use_radians=True)


def pinion(Z, m, leaf=0.5, root=None, tip_round=True, res=24):
    """Clock pinion: Z radial leaves with semicircular (ogival) tips. Leaf 0 centred on angle 0.
    leaf = leaf thickness as a fraction of the circular pitch."""
    r = m * Z / 2
    p = math.pi * m
    w = leaf * p
    r_root = root if root is not None else r - 1.25 * m
    body = Point(0, 0).buffer(r_root, quad_segs=res * 2)
    leaves = []
    tip_c = r + 0.05 * m  # centre of the round tip
    for k in range(Z):
        L = Polygon([(r_root * 0.8, -w / 2), (tip_c, -w / 2), (tip_c, w / 2), (r_root * 0.8, w / 2)])
        L = L.union(Point(tip_c, 0).buffer(w / 2, quad_segs=res))
        leaves.append(rot(L, 2 * math.pi * k / Z))
    return unary_union([body] + leaves).simplify(1e-4)


def generated_wheel(Zw, m, gen_poly, Zg, gen_tooth_angle, addendum=0.9, clearance=0.03, steps=500, swing=1.9):
    """Wheel of Zw teeth cut by rolling gen_poly (Zg teeth, one tooth centred at gen_tooth_angle in its frame).
    Generator sits at (a, 0); a = m (Zw + Zg) / 2. Returns (polygon, generator offset angle)."""
    R = m * Zw / 2; a = m * (Zw + Zg) / 2
    off = math.pi - gen_tooth_angle  # turns the generator so that tooth points at the wheel (-a direction)
    blank = Point(0, 0).buffer(R + addendum * m, quad_segs=Zw * 6)
    g = gen_poly.buffer(clearance, quad_segs=6)
    # roll: wheel turns phi, generator turns -phi Zw/Zg; in the wheel frame the generator orbits by -phi
    lim = swing * 2 * math.pi / Zw * max(1.0, 3.0 * Zg / Zw * 0 + 1.0)
    # sweep until the generator has turned far enough to bring its teeth in and out of the blank
    lim = max(lim, (math.pi / 2) * Zg / Zw)
    cuts = []
    for phi in np.linspace(-lim, lim, steps):
        pg = rot(g, off - phi * Zw / Zg - phi)  # generator orientation in wheel frame
        c = (a * math.cos(-phi), a * math.sin(-phi))
        cuts.append(affinity.translate(pg, *c))
    cut = unary_union(cuts)
    # keep the part of the cut near gap 0 and replicate it round the wheel
    wedge = Polygon([(0, 0)] + [((R + 3 * m) * 2 * math.cos(t), (R + 3 * m) * 2 * math.sin(t))
                                for t in np.linspace(-math.pi / Zw * 1.02, math.pi / Zw * 1.02, 16)])
    cut0 = cut.intersection(wedge)
    allcut = unary_union([rot(cut0, 2 * math.pi * k / Zw) for k in range(Zw)])
    wheel = blank.difference(allcut)
    return wheel.simplify(2e-4), off


def crossings(profile, rim_in, hub_r, n, spoke_w, bore=None, curve=0.0, fillet=0.25):
    """Wheel with n spokes (crossings) cut out between hub_r and rim_in."""
    hole = Point(0, 0).buffer(rim_in, quad_segs=64).difference(Point(0, 0).buffer(hub_r, quad_segs=32))
    spokes = []
    for k in range(n):
        t = 2 * math.pi * k / n
        if curve:
            pts = []
            for s in np.linspace(0, 1, 12):
                rr = hub_r * 0.8 + (rim_in * 1.05 - hub_r * 0.8) * s
                tt = t + curve * math.sin(math.pi * s * 0.5) * s
                pts.append((rr * math.cos(tt), rr * math.sin(tt)))
            from shapely.geometry import LineString
            spokes.append(LineString(pts).buffer(spoke_w / 2, quad_segs=6))
        else:
            spokes.append(rot(Polygon([(hub_r * 0.5, -spoke_w / 2), (rim_in * 1.1, -spoke_w / 2),
                                       (rim_in * 1.1, spoke_w / 2), (hub_r * 0.5, spoke_w / 2)]), t))
    window = hole.difference(unary_union(spokes))
    # round the window corners
    window = window.buffer(-fillet, quad_segs=6).buffer(fillet, quad_segs=6)
    out = profile.difference(window)
    if bore:
        out = out.difference(Point(0, 0).buffer(bore, quad_segs=24))
    return out


def ratchet(Z, r_out, depth, bore_sq=None):
    """Sawtooth ratchet wheel (teeth lean CCW: the click stops CW back-running)."""
    pts = []
    for k in range(Z):
        t0 = 2 * math.pi * k / Z; t1 = 2 * math.pi * (k + 1) / Z
        pts.append(((r_out - depth) * math.cos(t0), (r_out - depth) * math.sin(t0)))
        for s in np.linspace(0, 1, 6)[1:]:
            t = t0 + (t1 - t0) * s * 0.92
            rr = r_out - depth + depth * s ** 1.4
            pts.append((rr * math.cos(t), rr * math.sin(t)))
    poly = Polygon(pts).buffer(0)
    if bore_sq:
        h = bore_sq / 2
        poly = poly.difference(Polygon([(-h, -h), (h, -h), (h, h), (-h, h)]))
    return poly


def place_angles(pair_alpha, off, phi, Zw, Zg):
    """World angles (wheel, generator) for a generated pair whose line of centres (wheel -> generator) is at
    pair_alpha, rolled by phi."""
    return pair_alpha + phi, pair_alpha + off - phi * Zw / Zg


def check_pair(wheel, gen_poly, Zw, Zg, a, off, n=240):
    """Max overlap area (mm^2) between the two profiles over a full generator-tooth cycle of rolling."""
    worst = 0.0
    for phi in np.linspace(0, 2 * math.pi / Zw * 2, n):
        w = rot(wheel, phi)
        g = affinity.translate(rot(gen_poly, off - phi * Zw / Zg), a, 0)
        worst = max(worst, w.intersection(g).area)
    return worst
