"""Mainplate, bridges and cocks, with their jewels, chatons and screws."""
import numpy as np
from shapely.geometry import Polygon, Point, box, LineString
from shapely import affinity
from shapely.ops import unary_union

from . import design as D
from .mesh import Mesh, prism, revolve, disc, fillet, translation, rotation_z, engrave, TAU
from . import text as T
from .builders import screw, hole_jewel, cap_jewel, chaton, capsule, pin, DEG
from .scenegen import Part

BRIDGE = dict(top='bridge_top', bottom='bridge_under', wall='bridge_wall', chamfer='bridge_bevel')
SINK = dict(wall='bridge_sink', chamfer='bridge_sink')
EDGE_R = D.PLATE_R - 0.45            # bridges stop short of the plate edge
ANGLAGE = 0.11


def polar(deg, r):
    return np.array([np.cos(deg * DEG), np.sin(deg * DEG)]) * r


def slab(mesh, shape, z0, z1, finishes=BRIDGE, chamfer=ANGLAGE, counterbores=(), holes=(),
         chamfer_bottom=0.03, hole_chamfer=0.07, engraving=None):
    """A bridge slab with through holes and counterbored screw holes.

    counterbores: (x, y, r_through, r_bore, depth); holes: (x, y, r).
    The slab is split at the counterbore floor so the floor is a real face.
    """
    through = [disc(x, y, r, 40) for x, y, r in holes] + [disc(x, y, rt, 32) for x, y, rt, rb, d in counterbores]
    base = shape.difference(unary_union(through)) if through else shape
    if counterbores:
        depth = max(c[4] for c in counterbores)
        bores = unary_union([disc(x, y, rb, 56) for x, y, rt, rb, d in counterbores])
        zc = z1 - depth
        prism(mesh, base, z0, zc, dict(top='bridge_sink', bottom=finishes['bottom'], wall=finishes['wall'],
                                       chamfer=finishes['chamfer']),
              chamfer_bottom=chamfer_bottom, hole_chamfer_bottom=0.0, hole_finishes=SINK)
        prism(mesh, base.difference(bores), zc, z1, finishes, chamfer_top=chamfer, hole_chamfer_top=hole_chamfer,
              hole_finishes=SINK, cap_bottom=False, top_cut=engraving)
    else:
        prism(mesh, base, z0, z1, finishes, chamfer_top=chamfer, chamfer_bottom=chamfer_bottom,
              hole_chamfer_top=hole_chamfer, hole_chamfer_bottom=0.0, hole_finishes=SINK, top_cut=engraving)
    if engraving is not None:
        engrave(mesh, engraving, z1, 0.045)


class Fasteners:
    """Collects screws, jewels and chatons as their own static parts."""

    def __init__(self):
        self.screws = Mesh()
        self.jewels = Mesh()
        self.chatons = Mesh()
        self._proto = {}

    def screw(self, x, y, z_top, head_r=0.92, head_h=0.45, angle=0.0, kind='blued'):
        key = (head_r, head_h, kind)
        if key not in self._proto:
            fin = dict(blued=('blued_polish', 'blued_polish', 'blued_slot'),
                       steel=('steel_black', 'steel_polish', 'steel_slot'))[kind]
            self._proto[key] = screw(head_r, head_h, top=fin[0], side=fin[1], slot=fin[2],
                                     segments=40 if head_r > 0.5 else 24)
        self.screws.merge(self._proto[key], translation(x, y, z_top) @ rotation_z(angle))

    def jewel_in_chaton(self, x, y, z_top, jewel_r, hole_r, chaton_r, jewel_h=0.40, screws=3, rng=None, phase=0.0):
        m = Mesh()
        hole_jewel(m, jewel_r, jewel_h, hole_r, z_top - 0.07)
        self.jewels.merge(m, translation(x, y, 0))
        c = Mesh()
        chaton(c, jewel_r, chaton_r, z_top - 0.55, z_top + 0.03)
        self.chatons.merge(c, translation(x, y, 0))
        for k in range(screws):
            a = phase + k * TAU / screws
            sx, sy = x + (chaton_r + 0.13) * np.cos(a), y + (chaton_r + 0.13) * np.sin(a)
            self.screw(sx, sy, z_top + 0.05, head_r=0.23, head_h=0.16, angle=a * 2.3 + k)

    def plain_jewel(self, x, y, z_top, r, hole_r, h=0.30, flip=False):
        m = Mesh()
        hole_jewel(m, r, h, hole_r, z_top, flip=flip)
        self.jewels.merge(m, translation(x, y, 0))


def bridge_screw_angle(i):
    return (i * 2.399963 + 0.7) % np.pi       # slots at assorted angles, as in a real movement


def barrel_bridge_shape():
    region = Polygon([(-17, -4.6), (-1.2, -1.75), (1.7, -1.3), (15.0, 9.4), (17, 17), (-17, 17)])
    shape = region.intersection(disc(0, 0, EDGE_R, 400))
    return fillet(shape, convex=0.7, concave=1.2)


def winding_recess():
    crown_tip = D.CROWN_WHEEL_R + 0.2
    click = click_geometry()
    # the recess takes the ratchet and crown wheels and leaves a ledge round the barrel window
    parts = [disc(*D.BARREL, D.BARREL_WINDOW_R + 0.38, 200), disc(*D.CROWN_WHEEL, crown_tip + 0.28, 120),
             click['recess']]
    return fillet(unary_union(parts), convex=0.0, concave=0.5)


def click_geometry():
    """Click (pawl) beside the ratchet wheel, on the side away from the crown wheel."""
    b = D.BARREL
    ang = D.CLICK_PIVOT_DEG * DEG          # direction from the barrel centre to the click pivot
    pivot = b + D.CLICK_PIVOT_R * np.array([np.cos(ang), np.sin(ang)])
    # the pawl points from the pivot to the tooth space it sits in; the spring lies beside it
    contact = b + (D.RATCHET_R + 0.35) * np.array([np.cos(D.CLICK_CONTACT_DEG * DEG), np.sin(D.CLICK_CONTACT_DEG * DEG)])
    turn = np.arctan2(*(contact - pivot)[::-1]) + 67.9 * DEG
    rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    recess = unary_union([Point(*pivot).buffer(1.25, 32),
                          capsule(tuple(pivot), tuple(pivot + rot @ np.array([2.45, -1.9])), 0.75, 0.6)])
    return dict(pivot=pivot, recess=recess, rot=rot)


def barrel_window():
    """Opening over the barrel: the mainspring shows through, a bar carries the arbor bearing."""
    b = D.BARREL
    window = disc(*b, D.BARREL_WINDOW_R, 240)
    bar_dir = D.BAR_DEG * DEG
    d = np.array([np.cos(bar_dir), np.sin(bar_dir)])
    # the bar carries the arbor's upper bearing and the post of the reduction wheel
    # (one-sided, so that the far side of the barrel is open to the wall)
    bar = unary_union([capsule(tuple(b), tuple(b + 6.5 * d), 0.70), Point(*b).buffer(1.20, 48),
                       Point(*D.REDUCTION).buffer(0.78, 40), Point(*D.CROWN_WHEEL).buffer(1.18, 40)])      # and a land for the crown wheel's core
    return fillet(window.difference(bar), convex=0.32)


BRIDGE_SCREWS = [polar(a, 14.3) for a in (47.0, 99.0, 151.0, 196.5)]


def barrel_bridge(fast):
    Z = D.Z
    m = Mesh()
    shape = barrel_bridge_shape()
    recess = winding_recess().intersection(shape)
    window = barrel_window()
    top, under, deck = Z['bridge_top'], Z['bridge_under'], Z['deck']
    cb = [(x, y, 0.5, 1.06, 0.38) for x, y in BRIDGE_SCREWS]
    centre_hole = (0.0, 0.0, 1.0)
    # winding pinion opening through the deck under the crown wheel's edge
    slot = box(D.WINDING_PINION_X - 0.85, -0.95, D.WINDING_PINION_X + 0.75, 0.95)
    # upper slab (around the recess), with screw counterbores and the centre chaton hole
    lettering = unary_union([
        T.on_arc('CALIBRE NF-17A', 0.95, 13.9, 72.0 * DEG, 'Aileron-Bold.otf', tracking=0.14),
        T.on_arc('28800 A/H', 0.80, 13.95, 173.5 * DEG, 'Aileron-Bold.otf', tracking=0.14),
    ])
    slab(m, shape.difference(recess).difference(window), deck, top, counterbores=cb, holes=[centre_hole],
         engraving=lettering)
    # deck: floor of the recess and everything under the upper slab
    deck_shape = shape.difference(window).difference(slot)
    cw = D.CROWN_WHEEL
    click = click_geometry()
    deck_holes = [(*D.BARREL, 0.47), centre_hole, (cw[0], cw[1], 0.55), (*click['pivot'], 0.3), (*D.REDUCTION, 0.21)] + \
                 [(x, y, 0.5) for x, y in BRIDGE_SCREWS]
    prism(m, deck_shape.difference(unary_union([disc(x, y, r, 32) for x, y, r in deck_holes])), under, deck,
          dict(top='bridge_deck', bottom='bridge_under', wall='bridge_wall', chamfer='bridge_bevel'),
          chamfer_top=0.0, chamfer_bottom=0.03, hole_chamfer_top=0.05, hole_finishes=SINK)
    # feet: the rim of the bridge stands on the plate, clear of the barrel and the stem channel
    feet = shape.difference(disc(0, 0, 13.15, 240))
    stem_channel = box(-17, -0.8, -9.0, 0.8)
    prism(m, feet.difference(stem_channel), 0.0, under, dict(top='bridge_under', bottom='bridge_under', wall='bridge_wall'),
          cap_top=False)
    prism(m, feet.intersection(stem_channel), 1.62, under, dict(top='bridge_under', bottom='bridge_under', wall='bridge_wall'),
          cap_top=False)
    for i, (x, y) in enumerate(BRIDGE_SCREWS):
        fast.screw(x, y, top + 0.07, angle=bridge_screw_angle(i))
    # the centre jewel sits under the rotor post, so its chaton has no screws
    fast.jewel_in_chaton(0.0, 0.0, top, jewel_r=0.62, hole_r=0.17, chaton_r=0.98, phase=0.5, screws=0)
    return Part('barrel_bridge', m)


def finger_cock(fast, name, boss_xy, foot_xy, foot_len=3.0, jewel_r=0.5, hole_r=0.09, chaton_r=0.78,
                boss_r=1.12, width=(1.05, 0.80), screw_index=0, under=None, top=None, foot_inner_r=11.5):
    """A cock: foot screwed to the plate near the edge, finger reaching to the pivot."""
    Z = D.Z
    under = Z['finger_under'] if under is None else under
    top = Z['bridge_top'] if top is None else top
    boss = np.asarray(boss_xy, float)
    foot = np.asarray(foot_xy, float)
    tangent = np.array([-foot[1], foot[0]]) / np.linalg.norm(foot)
    foot_blob = capsule(tuple(foot - tangent * foot_len / 2), tuple(foot + tangent * foot_len / 2), 1.30)
    finger = capsule(tuple(foot), tuple(boss), width[0], width[1])
    shape = unary_union([foot_blob, finger, Point(*boss).buffer(boss_r, 48)]).intersection(disc(0, 0, EDGE_R, 400))
    shape = fillet(shape, convex=0.0, concave=0.9)
    m = Mesh()
    slab(m, shape, under, top, counterbores=[(foot[0], foot[1], 0.5, 1.06, 0.38)],
         holes=[(boss[0], boss[1], chaton_r + 0.02)])
    foot_shape = shape.difference(disc(0, 0, foot_inner_r, 240))
    prism(m, foot_shape, 0.0, under, dict(top='bridge_under', bottom='bridge_under', wall='bridge_wall'), cap_top=False)
    fast.screw(foot[0], foot[1], top + 0.07, angle=bridge_screw_angle(5 + screw_index))
    fast.jewel_in_chaton(boss[0], boss[1], top, jewel_r=jewel_r, hole_r=hole_r, chaton_r=chaton_r,
                         phase=0.3 + screw_index)
    return Part(name, m)


def balance_cock(fast):
    Z = D.Z
    under, top = Z['cock']
    b = D.BALANCE
    foot = polar(9.0, 13.6)
    tangent = np.array([-foot[1], foot[0]]) / np.linalg.norm(foot)
    foot_blob = capsule(tuple(foot - tangent * 1.9), tuple(foot + tangent * 1.9), 1.55)
    arm = capsule(tuple(foot), tuple(b), 1.5, 1.05)
    # stud arm: a lug on the side of the cock that holds the hairspring stud
    h = D.HAIRSPRING
    stud_r = h['inner_radius'] + h['pitch'] * (D.HAIRSPRING_TURNS - D.HAIRSPRING_ARC / TAU) + D.HAIRSPRING_OUTER_OFFSET
    stud = b + stud_r * np.array([np.cos(D.STUD_ANGLE), np.sin(D.STUD_ANGLE)])
    lug = capsule(tuple(b), tuple(stud), 0.9, 0.52)
    shape = unary_union([foot_blob, arm, lug, Point(*b).buffer(1.62, 64)]).intersection(disc(0, 0, EDGE_R, 400))
    shape = fillet(shape, convex=0.0, concave=0.8)
    m = Mesh()
    slab(m, shape, under, top, counterbores=[(foot[0], foot[1], 0.5, 1.06, 0.38)],
         holes=[(b[0], b[1], 0.56), (stud[0], stud[1], 0.16)])
    clear = disc(*b, D.BALANCE_R + 0.75, 240)
    prism(m, shape.difference(clear), 0.0, under, dict(top='bridge_under', bottom='bridge_under', wall='bridge_wall'),
          cap_top=False)
    fast.screw(foot[0], foot[1], top + 0.07, angle=bridge_screw_angle(11))
    # balance jewel in the cock and the cap jewel in its end piece above
    fast.plain_jewel(b[0], b[1], top - 0.12, 0.55, 0.05, h=0.34)
    return Part('balance_cock', m), dict(foot=foot, shape=shape)


def pallet_bridge(fast):
    """Pallet cock: one foot, set back toward the balance so both pallet stones stay in view."""
    Z = D.Z
    under, top = Z['pallet_bridge']
    u = np.array([np.cos(D.ESCAPEMENT_AXIS_DEG * DEG), np.sin(D.ESCAPEMENT_AXIS_DEG * DEG)])
    v = np.array([-u[1], u[0]])
    p = D.PALLET
    foot = p + 1.45 * u + 2.35 * v
    shape = unary_union([capsule(tuple(foot), tuple(p), 0.62, 0.46), Point(*foot).buffer(0.86, 40), Point(*p).buffer(0.60, 32)])
    shape = fillet(shape, concave=0.4)
    m = Mesh()
    slab(m, shape, under, top, chamfer=0.07, counterbores=[(foot[0], foot[1], 0.3, 0.58, 0.24)],
         holes=[(p[0], p[1], 0.36)], hole_chamfer=0.05)
    prism(m, Point(*foot).buffer(0.86, 40), 0.0, under, dict(top='bridge_under', bottom='bridge_under', wall='bridge_wall'), cap_top=False)
    fast.screw(foot[0], foot[1], top + 0.02, head_r=0.50, head_h=0.26, angle=bridge_screw_angle(20))
    fast.plain_jewel(p[0], p[1], top - 0.02, 0.35, 0.06, h=0.30)
    return Part('pallet_bridge', m), [foot]


def mainplate(fast, g):
    Z = D.Z
    m = Mesh()
    PL = dict(top='plate_top', bottom='plate_bottom', wall='plate_wall', chamfer='plate_bevel')
    plate = disc(0, 0, D.PLATE_R, 480)
    pocket = unary_union([disc(*D.BARREL, 6.3, 240), disc(0, 0, 1.35, 64)])
    pocket = fillet(pocket, concave=0.5)
    lower_jewels = [(*D.THIRD, 0.42, 0.09), (*D.FOURTH, 0.42, 0.08), (*D.ESCAPE, 0.36, 0.065),
                    (*D.PALLET, 0.33, 0.06), (*D.BALANCE, 0.50, 0.05)]
    jewel_holes = unary_union([disc(x, y, r, 40) for x, y, r, h in lower_jewels])
    through = unary_union([disc(0, 0, 0.5, 32), disc(*D.BARREL, 0.45, 32)])
    # upper layer, with the barrel pocket cut out
    upper = plate.difference(pocket).difference(jewel_holes)
    prism(m, upper, Z['barrel_pocket'], 0.0, PL, chamfer_top=0.05, hole_chamfer_top=0.06,
          hole_finishes=dict(wall='plate_wall', chamfer='bridge_sink'), cap_bottom=False)
    lower = plate.difference(through).difference(jewel_holes)
    prism(m, lower, Z['plate_bottom'], Z['barrel_pocket'],
          dict(top='plate_pocket', bottom='plate_bottom', wall='plate_wall', chamfer='plate_bevel'),
          chamfer_bottom=0.05)
    for x, y, r, h in lower_jewels:
        fast.plain_jewel(x, y, -0.02, r, h, h=0.30, flip=True)
    # banking pins either side of the fork
    u = np.array([np.cos(D.ESCAPEMENT_AXIS_DEG * DEG), np.sin(D.ESCAPEMENT_AXIS_DEG * DEG)])
    v = np.array([-u[1], u[0]])
    reach, pin_r, shaft_half = 1.95, 0.11, 0.155
    off = reach * np.tan(g['bank']) + (shaft_half + pin_r) / np.cos(g['bank'])
    for s in (1, -1):
        c = D.PALLET + reach * u + s * off * v
        pin(m, c[0], c[1], pin_r, 0.0, 0.58, 'brass')
    return Part('mainplate', m)


def plate_parts(g):
    fast = Fasteners()
    parts = [mainplate(fast, g), barrel_bridge(fast)]
    parts.append(finger_cock(fast, 'third_cock', D.THIRD, polar(217.0, 13.75), screw_index=0))
    parts.append(finger_cock(fast, 'fourth_cock', D.FOURTH, polar(257.0, 13.75), screw_index=1, jewel_r=0.46, chaton_r=0.74))
    # the escape cock is kept low and small: the pallets work right beside it
    parts.append(finger_cock(fast, 'escape_cock', D.ESCAPE, polar(293.0, 13.75), screw_index=2, jewel_r=0.34,
                             hole_r=0.065, chaton_r=0.56, boss_r=0.80, width=(0.95, 0.62), under=1.40, top=2.00))
    cock, cock_info = balance_cock(fast)
    parts.append(cock)
    pb, feet = pallet_bridge(fast)
    parts.append(pb)
    parts += [Part('screws', fast.screws), Part('jewels', fast.jewels), Part('chatons', fast.chatons)]
    parts.append(dust_part(cock_info['shape']))
    return parts, dict(cock=cock_info, fast=fast)


def dust_part(cock_shape, seed=5, specks=150, fibres=7):
    """Bench dust: what a macro lens finds on a movement that has been worn and opened once.

    Specks of 5-45 micrometres, more of them small than large and more of them along the foot of
    a wall or in a corner than out on the open face; a few flat flakes; lint fibres of 7-14
    micrometres, some short and curled and two long ones that lie over a step and lift off the
    metal. Every real macro photograph of a movement has some; a perfectly clean one reads as a
    drawing. Nothing sits on a moving part.
    """
    from shapely.geometry import Point as P_
    rng = np.random.default_rng(seed)
    Z = D.Z
    bridge = barrel_bridge_shape().difference(winding_recess()).difference(barrel_window())
    plate_open = disc(0, 0, D.PLATE_R - 0.3, 200).difference(barrel_bridge_shape().buffer(0.2))
    for c, r in ((D.CENTRE, 4.5), (D.THIRD, 3.6), (D.FOURTH, 3.2), (D.ESCAPE, 2.7), (D.BALANCE, D.BALANCE_R + 0.4), (D.PALLET, 2.2)):
        plate_open = plate_open.difference(disc(c[0], c[1], r, 64))
    plate_open = plate_open.difference(cock_shape.buffer(0.2))
    # strips along the foot of walls, where dust ends up
    bridge_edge = bridge.difference(bridge.buffer(-0.35))
    plate_foot = plate_open.intersection(barrel_bridge_shape().buffer(0.6).union(cock_shape.buffer(0.6)))
    screw_heads = unary_union([disc(x, y, 0.8, 24) for x, y in BRIDGE_SCREWS])
    # tops of the finger cocks (same outlines as finger_cock, drawn in a little from the edge)
    fingers = []
    for boss, foot_deg, top in ((D.THIRD, 217.0, Z['bridge_top']), (D.FOURTH, 257.0, Z['bridge_top']), (D.ESCAPE, 293.0, 2.00)):
        foot = polar(foot_deg, 13.75)
        fingers.append((capsule(tuple(foot), tuple(boss), 0.85, 0.55).difference(Point(*boss).buffer(0.95, 24))
                        .difference(Point(*foot).buffer(1.15, 24)), top))
    surfaces = [(bridge, Z['bridge_top'], 0.28), (bridge_edge, Z['bridge_top'], 0.14), (cock_shape, Z['cock'][1], 0.10),
                (plate_open, 0.0, 0.18), (plate_foot, 0.0, 0.14), (screw_heads, Z['bridge_top'] + 0.07, 0.05)]
    surfaces += [(sh, top, 0.04) for sh, top in fingers]
    surfaces = [(sh, z, w) for sh, z, w in surfaces if not sh.is_empty]
    m = Mesh()
    # unit icosahedron
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v[0])
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
                  [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])

    def sample(shape):
        x0, y0, x1, y1 = shape.bounds
        while True:
            p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
            if shape.contains(P_(*p)):
                return p

    def speck(x, y, z, size, flat):
        scale = np.array([size * rng.uniform(0.6, 1.6), size * rng.uniform(0.6, 1.6), size * rng.uniform(0.35, 0.9) * flat])
        pts = v * (1 + rng.normal(0, 0.18, (12, 1))) * scale
        a = rng.uniform(0, TAU)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        pts = pts @ rot.T + [x, y, z + scale[2] * 0.7]
        tri = pts[f]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        m.add('dust' if rng.random() < 0.8 else 'dust_dark', tri.reshape(-1, 3), np.repeat(nrm, 3, axis=0),
              np.arange(len(f) * 3).reshape(-1, 3))

    weights = np.array([w for _, _, w in surfaces])
    weights = weights / weights.sum()
    for _ in range(specks):
        shape, z, _w = surfaces[rng.choice(len(surfaces), p=weights)]
        x, y = sample(shape)
        size = float(np.clip(rng.lognormal(np.log(0.0055), 0.55), 0.0025, 0.024))
        flat = 0.25 if rng.random() < 0.15 else 1.0
        speck(x, y, z, size * (1.6 if flat < 1 else 1.0), flat)
        if rng.random() < 0.18:                     # dust clumps: a couple of smaller grains beside it
            for _k in range(rng.integers(1, 4)):
                dx, dy = rng.normal(0, size * 3.5, 2)
                if shape.contains(P_(x + dx, y + dy)):
                    speck(x + dx, y + dy, z, size * rng.uniform(0.3, 0.6), 1.0)

    # a few things big enough to see without a loupe: flakes of 40-90 micrometres
    for _ in range(max(3, specks // 14)):
        shape, z, _w = surfaces[rng.choice(len(surfaces), p=weights)]
        x, y = sample(shape)
        speck(x, y, z, rng.uniform(0.020, 0.042), 0.18)

    def fibre(line, z_line, radius, finish):
        """A five-sided tube along a 3D polyline."""
        c = np.column_stack([line, z_line])
        dvec = np.gradient(c, axis=0)
        dvec /= np.linalg.norm(dvec, axis=1)[:, None]
        side = np.cross(dvec, [0, 0, 1.0])
        side /= np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]
        upv = np.cross(side, dvec)
        k = 5
        ang = np.arange(k) * TAU / k
        ring = c[:, None, :] + radius * (np.cos(ang)[None, :, None] * side[:, None, :] + np.sin(ang)[None, :, None] * upv[:, None, :])
        nrm = np.cos(ang)[None, :, None] * side[:, None, :] + np.sin(ang)[None, :, None] * upv[:, None, :]
        n = len(c)
        idx = np.arange(n * k).reshape(n, k)
        tris = []
        for j in range(k):
            j1 = (j + 1) % k
            a_, b_, c_, d_ = idx[:-1, j], idx[:-1, j1], idx[1:, j1], idx[1:, j]
            tris.append(np.stack([a_, b_, c_], -1))
            tris.append(np.stack([a_, c_, d_], -1))
        m.add(finish, ring.reshape(-1, 3), nrm.reshape(-1, 3), np.concatenate(tris))

    fibre_surfaces = [(bridge, Z['bridge_top']), (plate_open, 0.0), (cock_shape, Z['cock'][1])]
    for i in range(fibres):
        long = i < 2
        shape, z = fibre_surfaces[i % len(fibre_surfaces)] if not long else fibre_surfaces[0]
        x, y = sample(shape.buffer(-0.5) if not shape.buffer(-0.5).is_empty else shape)
        length = rng.uniform(1.8, 3.4) if long else rng.uniform(0.25, 0.8)
        n = 90 if long else 28
        u = np.linspace(0, 1, n)
        a0, bend = rng.uniform(0, TAU), rng.normal(0, 1.4 if long else 2.5)
        ang = a0 + bend * u + (0.5 if long else 0.6) * np.sin(u * rng.uniform(4, 9) + rng.uniform(0, 6))
        step = length / (n - 1)
        line = np.cumsum(np.stack([np.cos(ang), np.sin(ang)], -1) * step, axis=0) + [x, y]
        radius = rng.uniform(0.0035, 0.007)
        # lint rests on a few points and arches between them
        lift = np.abs(np.sin(u * np.pi * rng.integers(1, 4))) * rng.uniform(0.01, 0.05 if long else 0.02)
        fibre(line, z + radius + lift, radius, 'lint' if i % 3 else 'lint_blue')
    return Part('dust', m)
