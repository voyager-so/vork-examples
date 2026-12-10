"""Reusable part builders: wheels, pinions, arbors, jewels, chatons, screws, pins."""
import numpy as np
import manifold3d as m3
import shapely
from shapely.geometry import Polygon, LineString, Point
from shapely import affinity
from shapely.ops import unary_union

from . import gears
from .mesh import (Mesh, prism, revolve, arc_profile, disc, fillet, from_manifold, translation,
                   rotation_z, rotation_x, rotation_y, TAU)

DEG = np.pi / 180


def spoked_blank(outer_r, hub_r, rim_w, spokes, spoke_w, hole_r, fillet_r=0.12, taper=0.0, phase=0.0):
    """Windows to subtract from a wheel blank: annulus between hub and rim minus spokes."""
    annulus = disc(0, 0, outer_r - rim_w, 160).difference(disc(0, 0, hub_r, 64))
    bars = []
    for i in range(spokes):
        a = phase + i * TAU / spokes
        w0, w1 = spoke_w * (1 + taper), spoke_w * (1 - taper)
        bar = Polygon([(0, -w0 / 2), (outer_r, -w1 / 2), (outer_r, w1 / 2), (0, w0 / 2)])
        bars.append(affinity.rotate(bar, a, origin=(0, 0), use_radians=True))
    windows = annulus.difference(unary_union(bars))
    return fillet(windows, convex=fillet_r, concave=0.0)


def wheel(mesh, outline, z0, z1, windows=None, hole_r=0.0, finishes=None, bevel=0.03):
    shape = Polygon(outline)
    if windows is not None:
        shape = shape.difference(windows)
    if hole_r > 0:
        shape = shape.difference(disc(0, 0, hole_r, 32))
    prism(mesh, shape, z0, z1, finishes, chamfer_top=0.0, chamfer_bottom=0.0,
          hole_chamfer_top=bevel, hole_chamfer_bottom=bevel * 0.6,
          hole_finishes=dict(wall=finishes.get('window', finishes['wall']), chamfer=finishes['chamfer']))
    return shape


def pinion_leaves(mesh, leaves, module, z0, z1, phase=0.0, finish='steel_pinion', end_finish='steel_polish'):
    outline = gears._rot(gears.pinion(leaves, module), phase)
    prism(mesh, Polygon(outline), z0, z1, dict(top=end_finish, bottom=end_finish, wall=finish))


def arbor(mesh, stations, finish='steel_polish', segments=40, pivot_finish='steel_pivot'):
    """Turned arbor from (z, radius) stations, bottom to top, with conical pivot shoulders.

    stations: list of (z0, z1, r). Consecutive stations are joined by a flat shoulder.
    """
    profile = [(0.0, stations[0][0])]
    for i, (z0, z1, r) in enumerate(stations):
        fin = pivot_finish if r < 0.09 else finish
        profile.append((r, z0, fin))
        profile.append((r, z1, fin))
    profile.append((0.0, stations[-1][1]))
    # round the two pivot ends slightly
    revolve(mesh, profile, finish, segments=segments)


def hole_jewel(mesh, r, h, hole_r, z_top, sink_r=None, finish='ruby', dome=0.0, segments=48, flip=False):
    """Pressed hole jewel: flat functional face, oil sink on the visible side.

    Built with its sink facing +z, top face at z_top; flip=True mirrors it to face -z.
    """
    sink_r = sink_r or r * 0.62
    sink_depth = min(h * 0.45, sink_r * 0.45)
    zb = z_top - h
    bevel = min(0.04, r * 0.12)
    profile = [(hole_r, zb), (r - bevel, zb), (r, zb + bevel), (r, z_top - bevel), (r - bevel, z_top)]
    # concave oil sink from the rim in toward the hole
    n = 9
    for k in range(n + 1):
        u = k / n
        rr = sink_r + (hole_r * 1.25 - sink_r) * u
        zz = z_top - sink_depth * np.sin(u * np.pi / 2) ** 1.3
        profile.append((rr, zz))
    profile += [(hole_r, z_top - sink_depth - 0.02), (hole_r, zb)]
    tmp = Mesh()
    revolve(tmp, profile, finish, segments=segments)
    if flip:
        m = np.eye(4)
        m[2, 2] = -1
        m[2, 3] = 2 * z_top - h
        flipped = Mesh()
        for f, (p, nrm, t) in tmp.arrays().items():
            p2 = p.copy(); p2[:, 2] = (z_top - h) + (z_top - p[:, 2])
            n2 = nrm.copy(); n2[:, 2] *= -1
            flipped.add(f, p2, n2, t[:, ::-1])
        tmp = flipped
    mesh.merge(tmp)


def cap_jewel(mesh, r, h, z_bottom, finish='ruby', segments=48):
    """End stone: flat working face down, slightly domed top."""
    bevel = 0.03
    zt = z_bottom + h
    profile = [(0, z_bottom), (r - bevel, z_bottom), (r, z_bottom + bevel), (r, zt - bevel)]
    for k in range(8):
        u = (k + 1) / 8
        profile.append((r * (1 - u) * 0.96, zt - bevel + bevel * 1.5 * np.sin(u * np.pi / 2)))
    revolve(mesh, profile, finish, segments=segments)


def chaton(mesh, r_in, r_out, z_bottom, z_top, finish='gold_polish', top_finish='gold_grain', segments=64):
    """Gold setting ring around a jewel with a polished bevel inside and out."""
    b = min(0.06, (r_out - r_in) * 0.3)
    profile = [(r_in, z_bottom), (r_out, z_bottom), (r_out, z_top - b, finish), (r_out - b, z_top, top_finish),
               (r_in + b, z_top, finish), (r_in, z_top - b, finish), (r_in, z_bottom)]
    revolve(mesh, profile, finish, segments=segments)


def screw(head_r, head_h, slot_w=None, slot_d=None, shank_r=None, shank_l=0.4, bevel=None,
          top='blued_polish', side='blued_polish', slot='blued_slot', segments=48, dome=0.0):
    """Slotted screw, head top at z = 0, slot along x. Returns a Mesh."""
    slot_w = slot_w or head_r * 0.24
    slot_d = slot_d or head_h * 0.55
    bevel = bevel if bevel is not None else head_r * 0.10
    shank_r = shank_r or head_r * 0.5
    prof = [(0, -head_h - shank_l), (shank_r, -head_h - shank_l), (shank_r, -head_h), (head_r, -head_h),
            (head_r, -bevel), (head_r - bevel, 0.0), (0, 0.0)]
    cs = m3.CrossSection([[(max(r, 0.0), z) for r, z in prof]])
    body = m3.Manifold.revolve(cs, segments)
    cutter = m3.Manifold.cube([head_r * 2.4, slot_w, slot_d + 0.1], True).translate([0, 0, -slot_d / 2 + 0.05])
    solid = body - cutter

    def classify(c, n):
        if n[2] > 0.9 and c[2] > -1e-4:
            return top
        if c[2] > -slot_d - 1e-3 and abs(c[1]) < slot_w / 2 + 1e-4 and (abs(n[1]) > 0.5 or n[2] > 0.5) and c[2] < -1e-5:
            return slot
        return side

    out = Mesh()
    from_manifold(out, solid, classify, sharp_deg=35)
    return out


def pin(mesh, x, y, r, z0, z1, finish='steel_polish', segments=24, round_top=True):
    b = r * 0.35 if round_top else 0.0
    profile = [(0, z0), (r, z0), (r, z1 - b), (r - b, z1), (0, z1)]
    revolve(mesh, profile, finish, segments=segments, centre=(x, y))


def capsule(p0, p1, r0, r1=None, n=24):
    """2D tapered capsule between two points (convex hull of two discs)."""
    r1 = r0 if r1 is None else r1
    return unary_union([Point(p0).buffer(r0, n), Point(p1).buffer(r1, n)]).convex_hull
