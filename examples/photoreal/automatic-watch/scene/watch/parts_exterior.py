"""Dial, hands, case, crystal, crown and caseback: the watch around the movement.

The dial faces -z. Shapes that must read correctly from the dial side are mirrored in x.
"""
import numpy as np
import manifold3d as m3
from shapely.geometry import Polygon, Point, box
from shapely import affinity
from shapely.ops import unary_union

from . import design as D, gears, text as T
from .mesh import (Mesh, prism, revolve, disc, fillet, from_manifold, translation, rotation_z, rotation_x,
                   rotation_y, arc_profile, TAU)
from .builders import screw, capsule, pin, arbor, DEG
from .scenegen import Part

DIAL_R = 16.9
DIAL_FACE = -1.75                # z of the visible dial surface
SUBDIAL_R = 4.6
CASE_R = 19.7
CRYSTAL_R = 17.25


def flip(mesh):
    """Mirror a mesh built facing +z so it faces the dial side (-z); x is mirrored too."""
    out = Mesh()
    for fin, (p, n, t) in mesh.arrays().items():
        out.add(fin, p * [-1, 1, -1], n * [-1, 1, -1], t)
    return out


def clock(angle_deg, r):
    """Point at a clock angle (degrees clockwise from 12) in the dial-up frame (+z up, x right)."""
    a = angle_deg * DEG
    return np.array([np.sin(a), np.cos(a)]) * r


def dial_part():
    """Built dial-up (face at z = 0, +z toward the crystal), then flipped into place."""
    m = Mesh()
    sub_c = (0.0, -np.linalg.norm(D.FOURTH))          # small seconds at 6 o'clock
    face = disc(0, 0, DIAL_R, 360)
    sub = disc(*sub_c, SUBDIAL_R, 200)
    holes = unary_union([disc(0, 0, 1.05, 48), disc(*sub_c, 0.42, 32)])
    DIAL = dict(top='dial_face', bottom='dial_back', wall='dial_edge', chamfer='dial_step')
    # body below the subdial floor, face around the subdial
    prism(m, face.difference(holes), -0.40, -0.12, dict(top='dial_sub', bottom='dial_back', wall='dial_edge'))
    prism(m, face.difference(sub).difference(holes), -0.12, 0.0, DIAL, hole_chamfer_top=0.05,
          hole_finishes=dict(wall='dial_step', chamfer='dial_step'), cap_bottom=False)

    # printing: minute track, seconds track, lettering (ink stands a few microns proud)
    ink = []
    for i in range(60):
        long = i % 5 == 0
        r0, r1, w = (15.25, 16.05, 0.10) if not long else (15.25, 16.05, 0.16)
        a = i * 6.0
        tick = Polygon([clock(a, r0) + clock(a + 90, w / 2), clock(a, r1) + clock(a + 90, w / 2),
                        clock(a, r1) - clock(a + 90, w / 2), clock(a, r0) - clock(a + 90, w / 2)])
        ink.append(tick)
    ink.append(disc(0, 0, 16.10, 360).difference(disc(0, 0, 16.03, 360)))
    ink.append(disc(0, 0, 15.27, 360).difference(disc(0, 0, 15.20, 360)))
    ink.append(affinity.translate(T.layout('VORK', 1.55, 'Aileron-Bold.otf', tracking=0.32)[0], 0, 6.3))
    ink.append(affinity.translate(T.layout('AUTOMATIK', 0.62, 'Aileron-Regular.otf', tracking=0.30)[0], 0, 4.9))
    main_ink = unary_union(ink).difference(sub.buffer(0.3))
    prism(m, main_ink, 0.0, 0.012, dict(top='dial_ink', wall='dial_ink'), cap_bottom=False)
    sub_ink = []
    for i in range(60):
        long = i % 5 == 0
        r0, r1, w = (3.55, 4.05, 0.07) if not long else (3.35, 4.05, 0.11)
        a = i * 6.0
        sub_ink.append(Polygon([clock(a, r0) + clock(a + 90, w / 2), clock(a, r1) + clock(a + 90, w / 2),
                                clock(a, r1) - clock(a + 90, w / 2), clock(a, r0) - clock(a + 90, w / 2)]))
    sub_ink.append(disc(0, 0, 4.10, 200).difference(disc(0, 0, 4.045, 200)))
    for label, a in (('60', 0), ('15', 90), ('30', 180), ('45', 270)):
        pos = clock(a, 2.72)
        sub_ink.append(affinity.translate(T.layout(label, 0.78, 'Aileron-Regular.otf', tracking=0.05)[0], pos[0], pos[1] - 0.28))
    sub_shape = affinity.translate(unary_union(sub_ink), *sub_c)
    prism(m, sub_shape, -0.12, -0.108, dict(top='dial_ink', wall='dial_ink'), cap_bottom=False)

    # applied hour markers: polished batons with a bevelled crown, double at 12, none at 6
    IDX = dict(top='index_top', bottom='index_top', wall='index_side', chamfer='index_bevel')
    for h in range(12):
        if h == 6:
            continue
        a = h * 30.0
        offsets = (-0.42, 0.42) if h == 0 else (0.0,)
        for off in offsets:
            c0, c1 = clock(a, 12.3) + clock(a + 90, off), clock(a, 14.7) + clock(a + 90, off)
            baton = capsule(tuple(c0), tuple(c1), 0.001).buffer(0.30, cap_style=3, join_style=2)
            prism(m, baton, 0.0, 0.42, IDX, chamfer_top=0.14)
    return Part('dial', flip(m), (0, 0, DIAL_FACE), group='dial'), sub_c


def hand_shape(length, width, tail, boss_r, style='leaf'):
    """Outline of a hand pointing +y with its pivot at the origin."""
    if style == 'leaf':
        n = 40
        t = np.linspace(0, 1, n)
        half = width / 2 * np.sin(np.pi * t ** 0.85) ** 0.9 * (1 - 0.25 * t) + 0.035
        y = boss_r * 0.6 + (length - boss_r * 0.6) * t
        pts = np.concatenate([np.stack([half, y], -1), np.stack([-half[::-1], y[::-1]], -1)])
        blade = Polygon(pts)
    else:
        blade = Polygon([(-width / 2, 0), (width / 2, 0), (width * 0.12, length), (-width * 0.12, length)])
    parts = [blade, Point(0, 0).buffer(boss_r, 40)]
    if tail > 0:
        parts.append(capsule((0, 0), (0, -tail), width * 0.32, width * 0.55 if style != 'leaf' else width * 0.30))
    return fillet(unary_union(parts), concave=0.06)


def hands_parts(sub_c, time=(10, 8, 37.0)):
    """Hour, minute and small seconds hands; each turns with its arbor.

    Hands are built dial-up; the returned offsets are the angles at the reference pose.
    """
    HAND = dict(top='blued_polish', bottom='blued_polish', wall='blued_polish', chamfer='blued_polish')
    h, mnt, sec = time
    r = D.train_ratios()
    ratio = {k: D.SENSE[k] / D.SENSE['escape'] * r[k] / r['escape'] for k in ('centre', 'fourth')}
    rates = {'train_hour': ratio['centre'] / 12.0, 'train_minute': ratio['centre'], 'train_seconds': ratio['fourth']}
    parts = []
    specs = [
        ('hour_hand', hand_shape(8.6, 1.55, 0.0, 0.95), 0.50, 0.66, (h % 12 + mnt / 60) * 30.0, 'train_hour', (0, 0), 0.50),
        ('minute_hand', hand_shape(13.2, 1.25, 0.0, 0.80), 0.90, 1.06, (mnt + sec / 60) * 6.0, 'train_minute', (0, 0), 0.33),
        ('seconds_hand', hand_shape(3.75, 0.20, 1.25, 0.34, 'needle'), 0.30, 0.40, sec * 6.0, 'train_seconds', sub_c, 0.11),
    ]
    for name, shape, z0, z1, clock_deg, channel, centre, hole in specs:
        m = Mesh()
        prism(m, shape.difference(Point(0, 0).buffer(hole, 32)), z0, z1, HAND, chamfer_top=0.045, hole_chamfer_top=0.02)
        # pipe/collet under the hand and a polished cap
        tube_r = hole + 0.14
        revolve(m, [(hole, -0.3), (tube_r, -0.3), (tube_r, z1 + 0.05, 'steel_polish'), (hole, z1 + 0.05)], 'steel_polish', segments=40)
        if name == 'minute_hand':
            revolve(m, [(0, z1), (0.28, z1), (0.28, z1 + 0.16), (0.2, z1 + 0.24), (0, z1 + 0.26)], 'steel_polish', segments=32)
        if name == 'seconds_hand':
            revolve(m, [(0, z1), (0.1, z1), (0.1, z1 + 0.1), (0, z1 + 0.12)], 'steel_polish', segments=24)
        cx, cy = centre
        # dial-up frame -> movement frame: x mirrored, z flipped; clockwise on the dial is
        # counter-clockwise (positive) seen from the bridge side
        part = Part(name, flip(m), (-cx, cy, DIAL_FACE), drive=('train', rates[channel], clock_deg * DEG), group='dial')
        parts.append(part)
    return parts


def case_parts():
    """Round steel case built dial-up (crystal on +z), then flipped."""
    parts = []
    top = 3.75          # bezel top above the dial face (dial-up coordinates, dial face at 0)
    m = Mesh()
    mid_lo, mid_hi = -6.20, 1.9          # the back stands 1.05 mm deeper than the hand-wound case: room for the rotor
    # middle and bezel as one turned profile; inside faces included where the eye can reach
    prof = [
        (17.6, mid_lo, 'case_brushed_flat'), (CASE_R - 0.5, mid_lo, 'case_polish'), (CASE_R, mid_lo + 0.5, 'case_flank'),
        (CASE_R, mid_hi - 0.35, 'case_polish'), (CASE_R - 0.35, mid_hi, 'case_polish'),
        (CASE_R - 0.75, mid_hi + 0.25, 'case_polish'),
    ]
    prof += [(r, z, 'case_polish') for r, z in arc_profile(CASE_R - 2.45, mid_hi + 0.25, 1.7, 0.0, np.pi / 2, 12)]
    prof += [(CRYSTAL_R + 0.02, top, 'case_polish'), (CRYSTAL_R + 0.02, 1.75, 'rehaut'), (DIAL_R - 0.25, 1.55, 'rehaut'),
             (DIAL_R - 0.45, 0.02, 'case_inner'), (17.6, 0.02, 'case_inner'), (17.6, mid_lo)]
    revolve(m, prof, 'case_polish', segments=256)
    # lugs: plan outline cut by a curved side profile
    lug_plan = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            lug_plan.append([(sx * 10.1, sy * 13.0), (sx * 13.4, sy * 13.0), (sx * 13.1, sy * 24.2), (sx * 10.4, sy * 24.2)])
    lugs = None
    for pts in lug_plan:
        cs = m3.CrossSection([pts if Polygon(pts).exterior.is_ccw else pts[::-1]])
        solid = m3.Manifold.extrude(cs.offset(0.0), 9.0).translate([0, 0, -6.0])
        lugs = solid if lugs is None else lugs + solid
    # side profile in (y, z): the lug sweeps down from the case flank to its tip
    ys = np.linspace(11.0, 25.0, 40)
    z_top = 1.55 - 5.6 * np.clip((ys - 14.5) / 10.0, 0, 1) ** 1.7
    z_bot = np.full_like(ys, -5.2) + 0.6 * np.clip((ys - 18.0) / 7.0, 0, 1) ** 2
    side = np.concatenate([np.stack([ys, z_top], -1), np.stack([ys[::-1], z_bot[::-1]], -1)])
    side_cs = m3.CrossSection([side.tolist() if Polygon(side).exterior.is_ccw else side[::-1].tolist()])
    # extrude along x: build in (y, z) plane then rotate so that extrusion axis becomes x
    cutter = m3.Manifold.extrude(side_cs, 40.0).translate([0, 0, -20.0])
    # extruded solid has profile in XY and length along Z: map (X,Y,Z) -> (z_ext, y, z): rotate
    cutter = cutter.rotate([90, 0, 0]).rotate([0, 0, 90])        # now profile (y,z), length along x
    mirror = cutter.mirror([0, 1, 0])
    shaped = (lugs ^ (cutter + mirror))
    bars = None
    for sy in (-1, 1):
        hole = m3.Manifold.cylinder(30.0, 0.5, 0.5, 24, True).rotate([0, 90, 0]).translate([0, sy * 22.3, -3.1])
        bars = hole if bars is None else bars + hole
    shaped = shaped - bars

    def classify(c, n):
        if n[2] > 0.55:
            return 'case_brushed_top'
        if abs(n[0]) > 0.8:
            return 'case_polish'
        if n[2] < -0.55:
            return 'case_brushed_flat'
        return 'case_flank'

    from_manifold(m, shaped, classify, sharp_deg=28)
    # spring bars
    for sy in (-1, 1):
        bar = Mesh()
        arbor(bar, [(-10.2, -9.6, 0.42), (-9.6, 9.6, 0.75), (9.6, 10.2, 0.42)], finish='steel_grainless', segments=32)
        m.merge(bar, translation(0, sy * 22.3, -3.1) @ rotation_y(np.pi / 2))
    parts.append(Part('case', flip(m), (0, 0, DIAL_FACE), group='case'))
    m = Mesh()
    # caseback ring with the sapphire window seat, fixed by screws
    back = [(15.2, mid_lo - 0.02, 'case_inner'), (15.2, mid_lo - 1.35, 'case_polish'), (15.55, mid_lo - 1.7, 'case_back'),
            (18.6, mid_lo - 1.7, 'case_polish'), (CASE_R - 0.55, mid_lo - 1.2, 'case_polish'), (CASE_R - 0.5, mid_lo - 0.02, 'case_inner'),
            (15.2, mid_lo - 0.02)]
    revolve(m, back, 'case_back', segments=256)
    lettering = unary_union([
        T.on_arc('NULLFRAME  ·  CALIBRE NF-17A  ·  AUTOMATIK', 0.95, 17.05, np.pi / 2, 'Aileron-Bold.otf', tracking=0.16),
        T.on_arc('EDELSTAHL  ·  SAPHIRGLAS  ·  5 BAR', 0.95, 17.05, -np.pi / 2, 'Aileron-Bold.otf', tracking=0.16, inward=True),
    ])
    # engraved lettering on the caseback (the back faces -z in dial-up coordinates)
    eng = Mesh()
    prism(eng, lettering, 0.0, 0.004, dict(top='case_engrave', wall='case_engrave'), cap_bottom=False)
    for fin, (p, n, t) in eng.arrays().items():
        # read from the back: mirror in x as well as z
        m.add(fin, p * [-1, 1, -1] + [0, 0, mid_lo - 1.7], n * [-1, 1, -1], t)
    proto = screw(0.55, 0.3, top='steel_black', side='steel_polish', slot='steel_slot', segments=24)
    for k in range(6):
        a = (k + 0.5) * TAU / 6
        mat = translation(18.25 * np.cos(a), 18.25 * np.sin(a), mid_lo - 1.72) @ rotation_x(np.pi) @ rotation_z(k * 1.1)
        m.merge(proto, mat)
    parts.append(Part('caseback', flip(m), (0, 0, DIAL_FACE), group='caseback'))

    # movement ring between movement and case
    ring = Mesh()
    revolve(ring, [(D.PLATE_R + 0.03, 0.45), (17.58, 0.45), (17.58, 3.0, 'case_ring'), (D.PLATE_R + 0.03, 3.0, 'case_ring'),
                   (D.PLATE_R + 0.03, 0.45)], 'case_ring', segments=200)
    parts.append(Part('movement_ring', ring, (0, 0, -1.7), group='case'))

    # crystals: domed sapphire over the dial, flat sapphire in the back
    front = Mesh()
    dome_r = 60.0
    edge_z = top - 0.05
    centre_z = edge_z + (dome_r - np.sqrt(dome_r ** 2 - CRYSTAL_R ** 2))
    prof = [(0, 1.85), (CRYSTAL_R - 0.03, 1.85), (CRYSTAL_R - 0.03, edge_z - 0.15), (CRYSTAL_R - 0.18, edge_z)]
    for rr in np.linspace(CRYSTAL_R - 0.18, 0, 40)[1:]:
        prof.append((rr, edge_z + (np.sqrt(dome_r ** 2 - rr ** 2) - np.sqrt(dome_r ** 2 - (CRYSTAL_R - 0.18) ** 2))))
    revolve(front, prof, 'sapphire', segments=256, smooth_deg=40)
    parts.append(Part('crystal', flip(front), (0, 0, DIAL_FACE), group='crystal'))
    backglass = Mesh()
    revolve(backglass, [(0, mid_lo - 1.25), (15.18, mid_lo - 1.25), (15.18, mid_lo - 0.25), (0, mid_lo - 0.25)], 'sapphire', segments=200)
    parts.append(Part('back_crystal', flip(backglass), (0, 0, DIAL_FACE), group='back_crystal'))
    return parts


def crown_part():
    """Fluted crown on the stem, turning with it."""
    m = Mesh()
    flutes = 36
    r = 3.25
    pts = []
    for i in range(flutes):
        a0 = i * TAU / flutes
        for f, rr in ((0.0, r), (0.34, r), (0.50, r - 0.26), (0.84, r - 0.26)):
            a = a0 + f * TAU / flutes
            pts.append((rr * np.cos(a), rr * np.sin(a)))
    prism(m, Polygon(pts), 0.5, 3.3, dict(top='case_polish', bottom='case_polish', wall='case_polish', chamfer='case_polish'),
          chamfer_top=0.28, chamfer_bottom=0.2)
    revolve(m, [(0, 3.3), (2.55, 3.3), (2.4, 3.7), (0, 3.86)], 'case_polish', segments=96)
    revolve(m, [(0, -0.6), (1.55, -0.6), (1.55, 0.5), (0, 0.5)], 'case_polish', segments=64)
    out = m.transformed(rotation_y(-np.pi / 2))
    return Part('crown', out, (-(CASE_R + 0.35), 0.0, D.STEM_Z), drive=('stem', 1.0, 0.0), axis='x', group='case')


def holder_part():
    """Bench movement holder: a turned brass ring with a seat for the mainplate."""
    m = Mesh()
    zb = D.Z['plate_bottom']
    prof = [(14.6, -9.0, 'holder_flat'), (21.0, -9.0, 'holder_bevel'), (21.5, -8.5, 'holder_wall'), (21.5, -1.3, 'holder_bevel'),
            (21.1, -0.9, 'holder_top'), (16.12, -0.9, 'holder_wall'), (16.12, zb, 'holder_top'), (15.2, zb, 'holder_wall'),
            (15.2, -4.0, 'holder_flat'), (14.6, -4.0, 'holder_wall'), (14.6, -9.0)]
    revolve(m, prof, 'holder_wall', segments=256)
    # stem slot through the wall
    return Part('holder', m, (0, 0, 0), group='holder')


def strap_part():
    """Two pieces of a black rubber strap, open, curving away toward the wrist side.

    Built dial-up like the case. Each piece is a rounded section swept from the spring bar
    along an arc; it tapers in thickness and a little in width.
    """
    m = Mesh()
    ring_n = 40

    def section(half_w, half_t):
        r = min(half_t * 0.92, 0.9)
        pts, nrm = [], []
        corners = [(half_w - r, half_t - r, 0.0), (-(half_w - r), half_t - r, np.pi / 2),
                   (-(half_w - r), -(half_t - r), np.pi), (half_w - r, -(half_t - r), 1.5 * np.pi)]
        for cx, cy, a0 in corners:
            for a in np.linspace(a0, a0 + np.pi / 2, ring_n // 4):
                pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
                nrm.append((np.cos(a), np.sin(a)))
        return np.array(pts), np.array(nrm)

    for sy, length in ((1, 78.0), (-1, 118.0)):
        s = np.concatenate([np.linspace(0, 1.7, 9)[:-1], np.linspace(1.7, length, int(length / 1.2))])
        theta = np.radians(-18.0) - s / 46.0
        y = 20.75 + np.concatenate([[0], np.cumsum((np.cos(theta[1:]) + np.cos(theta[:-1])) / 2 * np.diff(s))])
        z = -3.1 + np.concatenate([[0], np.cumsum((np.sin(theta[1:]) + np.sin(theta[:-1])) / 2 * np.diff(s))])
        half_t = np.interp(s, [0, 6, 30, length], [1.75, 1.75, 1.25, 1.15])
        half_t = np.where(s < 1.7, 1.75 * np.sqrt(np.clip(1 - ((1.7 - s) / 1.7) ** 2, 0.004, 1)), half_t)   # rounded end at the case
        half_w = np.interp(s, [0, 8, 40, length], [9.85, 9.85, 9.2, 8.9])
        rings_p, rings_n = [], []
        for i in range(len(s)):
            sec, sn = section(half_w[i], half_t[i])
            t_y, t_z = np.cos(theta[i]), np.sin(theta[i])
            n_y, n_z = -t_z, t_y                               # thickness direction
            rings_p.append(np.column_stack([sec[:, 0], sy * (y[i] + sec[:, 1] * n_y), z[i] + sec[:, 1] * n_z]))
            rings_n.append(np.column_stack([sn[:, 0], sy * sn[:, 1] * n_y, sn[:, 1] * n_z]))
        P, N = np.concatenate(rings_p), np.concatenate(rings_n)
        k = len(rings_p[0])
        T = []
        for i in range(len(s) - 1):
            for j in range(k):
                a, b = i * k + j, i * k + (j + 1) % k
                c, d = a + k, b + k
                T += [(a, b, d), (a, d, c)] if sy > 0 else [(a, d, b), (a, c, d)]
        m.add('rubber', P, N, T)
        # far end
        end = rings_p[-1]
        centre = end.mean(0)
        tn = np.array([0.0, sy * np.cos(theta[-1]), np.sin(theta[-1])])
        fan = [(0, j + 1, (j + 1) % k + 1) for j in range(k)]
        m.add('rubber', np.concatenate([[centre], end]), np.tile(tn, (k + 1, 1)), fan if sy > 0 else [(a, c, b) for a, b, c in fan])
    return Part('strap', flip(m), (0, 0, DIAL_FACE), group='strap')


def exterior_parts():
    dial, sub_c = dial_part()
    return [dial] + hands_parts(sub_c) + case_parts() + [crown_part(), holder_part(), strap_part()]
