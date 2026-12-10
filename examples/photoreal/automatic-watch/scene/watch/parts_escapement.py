"""Escape wheel, pallet fork and balance assembly, built on escapement.design()."""
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely import affinity
from shapely.ops import unary_union

from . import design as D
from .mesh import Mesh, prism, revolve, disc, fillet, translation, rotation_z, rotation_y, TAU
from .builders import spoked_blank, pinion_leaves, arbor, screw, capsule, pin, DEG
from .parts_train import mesh_phase
from .scenegen import Part

STEEL = dict(top='steel_black', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel')


def close_corners(shape, r):
    return shape.buffer(r, 6).buffer(-r, 6)


def escape_wheel_shape(g):
    pitch = g['pitch']
    teeth = []
    for k in range(g['teeth']):
        for poly in (g['tooth_head'], g['tooth_arm']):
            teeth.append(affinity.rotate(Polygon(poly), k * pitch, origin=(0, 0), use_radians=True))
    rim_outer = g['rim_outer']
    rim = disc(0, 0, rim_outer, 200).difference(disc(0, 0, rim_outer - 0.24, 160))
    shape = unary_union(teeth + [rim])
    shape = close_corners(shape, 0.035)
    windows = spoked_blank(rim_outer, 0.40, 0.24, 4, 0.20, 0.1, fillet_r=0.09, taper=0.2, phase=0.3)
    inner = disc(0, 0, rim_outer - 0.12, 160).difference(windows)
    return unary_union([shape, inner]).difference(disc(0, 0, 0.13, 24))


def escape_parts(g):
    Z, t = D.Z, D.TRAIN
    m = Mesh()
    shape = escape_wheel_shape(g)
    prism(m, shape, *Z['escape_wheel'], STEEL, hole_chamfer_top=0.02, hole_chamfer_bottom=0.012)
    phase = mesh_phase(D.FOURTH, t['fourth']['teeth'], 0.0, D.ESCAPE, t['escape']['pinion'],
                       D.SENSE['escape']) - D.ESCAPE_REF
    pinion_leaves(m, t['escape']['pinion'], t['fourth']['module'], *Z['escape_pinion'], phase=phase)
    arbor(m, [(-0.36, -0.04, 0.06), (-0.04, 0.24, 0.13), (0.24, 0.30, 0.26), (0.30, 0.46, 0.14),
              (0.46, 0.88, 0.12), (0.88, 1.25, 0.15), (1.25, 1.40, 0.115), (1.40, 1.72, 0.06)])
    return [Part('escape_wheel', m, (*D.ESCAPE, 0), drive=('escape', 1.0, 0.0))]


def fork_shape(g):
    n = g['notch']
    hw, y0, y1 = n['half_width'], n['bottom'], n['top']
    horn = n['horn']
    right = np.concatenate([[[hw, y1]], horn])
    wall = 0.075
    pieces = []
    for sign in (1, -1):
        line = LineString(right * [sign, 1]).parallel_offset(wall, 'right' if sign > 0 else 'left')
        pieces.append(line.buffer(wall, 8))
    head = unary_union(pieces + [box(-hw - 2 * wall, y0 - 0.17, hw + 2 * wall, y1 + 0.01)])
    tip = right[-1]
    opening = Polygon([(-hw, y0), (hw, y0), *right, (tip[0], tip[1] + 2), (-tip[0], tip[1] + 2),
                       *(right[::-1] * [-1, 1])])
    shaft = capsule((0, 0), (0, y0 - 0.1), 0.19, 0.125)
    boss = Point(0, 0).buffer(0.30, 24)
    arms, slots = [], []
    for s in (g['entry'], g['exit']):
        poly = Polygon(s['polygon'])
        c = np.asarray(poly.centroid.coords[0])
        f = s['f_fork']
        outer = np.asarray(s['c_fork']) + f * 0.8          # far end of the stone on the locking side
        # holder around the outer 62 % of the stone
        cut = affinity.translate(poly, *(f * 0.30))
        holder = poly.intersection(cut).buffer(0.085, 8)
        arms.append(unary_union([capsule((0, 0), tuple(c + f * 0.2), 0.20, 0.17), holder]))
        slots.append(poly.buffer(0.004))
    body = unary_union([head, shaft, boss] + arms)
    body = close_corners(body, 0.10)
    body = body.difference(opening).difference(unary_union(slots)).difference(Point(0, 0).buffer(0.11, 16))
    return body


def fork_parts(g):
    Z = D.Z
    m = Mesh()
    prism(m, fork_shape(g), *Z['fork'], STEEL, chamfer_top=0.022, chamfer_bottom=0.012)
    for s in (g['entry'], g['exit']):
        prism(m, Polygon(s['polygon']), *Z['stones'], dict(top='ruby', bottom='ruby', wall='ruby'))
    # guard pin (dart) under the notch, reaching toward the safety roller
    n = g['notch']
    tip_y = g['fork_length'] - 0.36 - 0.035
    dart = Polygon([(-0.05, n['bottom'] - 0.3), (0.05, n['bottom'] - 0.3), (0.045, tip_y - 0.07), (0.0, tip_y), (-0.045, tip_y - 0.07)])
    prism(m, dart, *Z['guard_pin'], dict(top='brass', wall='brass'))
    pin(m, 0.0, n['bottom'] - 0.22, 0.05, Z['guard_pin'][1], Z['fork'][0] + 0.01, 'brass', round_top=False)
    arbor(m, [(-0.36, -0.04, 0.055), (-0.04, 0.30, 0.12), (0.30, 0.46, 0.105), (0.46, 0.62, 0.15),
              (0.62, 0.92, 0.10), (0.92, 1.22, 0.055)])
    rot = D.ESCAPEMENT_ROT
    return [Part('pallet_fork', m, (*D.PALLET, 0), drive=('fork', 1.0, rot))]


def balance_parts(g):
    Z = D.Z
    m = Mesh()
    R = D.BALANCE_R
    rim_in = R - D.BALANCE_RIM_W
    BAL = dict(top='balance_top', bottom='balance_top', wall='balance_wall', chamfer='balance_bevel')
    # rim
    rim = disc(0, 0, R, 240).difference(disc(0, 0, rim_in, 220))
    prism(m, rim, *Z['balance_rim'], BAL, chamfer_top=0.045, chamfer_bottom=0.045)
    # arms and hub
    arms = [Point(0, 0).buffer(0.66, 40)]
    for a in D.BALANCE_ARM_ANGLES_DEG:
        d = np.array([np.cos(a * DEG), np.sin(a * DEG)])
        arms.append(capsule((0, 0), tuple(d * (rim_in + 0.1)), 0.30, 0.22))
    spider = unary_union(arms)
    spider = spider.buffer(0.35, 8).buffer(-0.35, 8).difference(disc(0, 0, rim_in + 0.05, 200).symmetric_difference(disc(0, 0, rim_in + 0.05, 200)))
    spider = spider.intersection(disc(0, 0, rim_in + 0.06, 220)).difference(disc(0, 0, 0.21, 24))
    prism(m, spider, *Z['balance_arm'], BAL, chamfer_top=0.04, chamfer_bottom=0.02)
    # timing screws around the rim
    zc = sum(Z['balance_rim']) / 2
    proto = screw(0.19, 0.22, slot_w=0.06, slot_d=0.10, shank_r=0.09, shank_l=0.2,
                  top='gold_polish', side='gold_polish', slot='gold_slot', segments=28)
    for i in range(D.BALANCE_SCREWS):
        a = (i + 0.5) * TAU / D.BALANCE_SCREWS
        mat = rotation_z(a) @ translation(R + 0.22, 0, zc) @ rotation_y(np.pi / 2)
        m.merge(proto, mat)
    # staff
    arbor(m, [(-0.56, -0.26, 0.045), (-0.26, 0.12, 0.10), (0.12, 0.50, 0.17), (0.50, 1.50, 0.21),
              (1.50, 1.56, 0.34), (1.56, 1.80, 0.21), (1.80, 2.30, 0.19), (2.30, 2.42, 0.11), (2.42, 2.76, 0.045)],
          segments=40)
    # safety roller with its crescent, facing the fork at theta = 0 (local -y)
    safety = disc(0, 0, 0.36, 64).difference(Point(0, -0.41).buffer(0.17, 24)).difference(disc(0, 0, 0.16, 24))
    prism(m, safety, *Z['safety_roller'], dict(top='steel_polish', wall='steel_polish'))
    # impulse roller (table) carrying the D-shaped ruby pin
    table = disc(0, 0, 0.78, 96).difference(disc(0, 0, 0.20, 24))
    prism(m, table, *Z['impulse_roller'], dict(top='steel_polish', bottom='steel_flat', wall='steel_polish'),
          chamfer_top=0.03, chamfer_bottom=0.02)
    pr, rr = g['pin_r'], g['pin_radius']
    jewel = Point(0, -pr).buffer(rr, 32).intersection(box(-1, -pr - 0.05, 1, -pr + 1))
    prism(m, jewel, Z['impulse_jewel'][0], Z['impulse_jewel'][1] - 0.02, dict(top='ruby', wall='ruby'))
    # collet for the hairspring
    collet = disc(0, 0, 0.60, 64).difference(disc(0, 0, 0.19, 24)).difference(box(0.3, -0.03, 0.7, 0.03))
    prism(m, collet, *Z['collet'], dict(top='brass', wall='brass', chamfer='brass'), chamfer_top=0.03)
    rot = D.ESCAPEMENT_ROT
    return [Part('balance', m, (*D.BALANCE, 0), drive=('balance', 1.0, rot))]


def _polar_moment(shape):
    """Integral of r^2 dA over a shapely shape (mm^4), by triangulation."""
    import mapbox_earcut as earcut
    from .mesh import polygons_of, ring_points
    total = 0.0
    for poly in polygons_of(shape):
        rings = [ring_points(poly.exterior)] + [ring_points(r) for r in poly.interiors]
        verts = np.concatenate(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        tris = earcut.triangulate_float64(verts, ends).reshape(-1, 3)
        a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        dots = (a * a).sum(1) + (b * b).sum(1) + (c * c).sum(1) + (a * b).sum(1) + (b * c).sum(1) + (c * a).sum(1)
        total += float((area / 6.0 * dots).sum())
    return total


def balance_inertia():
    """Moment of inertia of the balance about its staff, from the modelled geometry (kg m^2)."""
    Z = D.Z
    R = D.BALANCE_R
    rim_in = R - D.BALANCE_RIM_W
    rho_glucydur, rho_gold, rho_steel = 8.26e-6, 15.0e-6, 7.8e-6          # kg / mm^3
    rim = disc(0, 0, R, 400).difference(disc(0, 0, rim_in, 400))
    h_rim = Z['balance_rim'][1] - Z['balance_rim'][0]
    arms = [Point(0, 0).buffer(0.66, 40)]
    for a in D.BALANCE_ARM_ANGLES_DEG:
        d = np.array([np.cos(a * DEG), np.sin(a * DEG)])
        arms.append(capsule((0, 0), tuple(d * rim_in), 0.30, 0.22))
    spider = unary_union(arms).intersection(disc(0, 0, rim_in, 400))
    h_arm = Z['balance_arm'][1] - Z['balance_arm'][0]
    parts = {
        'rim': rho_glucydur * h_rim * _polar_moment(rim),
        'arms_and_hub': rho_glucydur * h_arm * _polar_moment(spider),
        'timing_screws': D.BALANCE_SCREWS * rho_gold * (np.pi * 0.19 ** 2 * 0.22 + np.pi * 0.09 ** 2 * 0.2) * (R + 0.08) ** 2,
        'staff_rollers_collet': rho_steel * (0.12 * _polar_moment(disc(0, 0, 0.78, 64)) + 0.28 * _polar_moment(disc(0, 0, 0.6, 64))
                                             + 2.5 * _polar_moment(disc(0, 0, 0.2, 32))),
    }
    total = sum(parts.values()) * 1e-6        # kg mm^2 -> kg m^2
    return total, {k: v * 1e-6 for k, v in parts.items()}
