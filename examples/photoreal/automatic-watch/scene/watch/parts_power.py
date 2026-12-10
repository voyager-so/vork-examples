"""Barrel and mainspring, winding wheels and click, stem; hairspring, regulator and stud."""
import numpy as np
from shapely.geometry import Polygon, Point, box, LineString
from shapely import affinity
from shapely.ops import unary_union

from . import design as D, gears, springs
from .mesh import Mesh, prism, revolve, ribbon, disc, fillet, translation, rotation_z, rotation_x, rotation_y, TAU
from .builders import spoked_blank, screw, capsule, pin, arbor, hole_jewel, cap_jewel, DEG
from .parts_train import GOLD, mesh_phase
from .parts_plate import click_geometry, polar
from .scenegen import Part

STEEL = dict(top='steel_snail', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel')
THETA_MAX = np.radians(312.0)


def barrel_parts():
    Z, t = D.Z, D.TRAIN['barrel']
    ms = D.MAINSPRING
    m = Mesh()
    z0, z1 = Z['barrel']
    R_in = ms['barrel_inner_radius']
    R_out = R_in + 0.28
    BAR = dict(top='gold_grain', bottom='gold_grain', wall='barrel_wall', chamfer='gold_bevel')
    # floor
    prism(m, disc(0, 0, R_out, 240).difference(disc(0, 0, 0.47, 32)), z0, Z['barrel_floor'], BAR)
    # wall
    # shallow notches in the wall: the bridle's end holds in one until the spring is full
    n_notch = ms['notches']
    na = [ms['notch_phase_deg'] * DEG + k * TAU / n_notch for k in range(n_notch)]
    notches = unary_union([disc((R_in + 0.07) * np.cos(t), (R_in + 0.07) * np.sin(t), 0.18, 24) for t in na])
    prism(m, disc(0, 0, R_out, 240).difference(disc(0, 0, R_in, 240)).difference(notches), Z['barrel_floor'], z1,
          dict(top='gold_grain', bottom='gold_grain', wall='barrel_wall', chamfer='gold_bevel'), chamfer_top=0.03)
    # toothed band
    outline = gears.cycloidal_wheel(t['teeth'], t['module'], D.TRAIN['centre']['pinion'])
    prism(m, Polygon(outline).difference(disc(0, 0, R_out - 0.02, 240)), *Z['barrel_teeth'],
          dict(top='gold_grain', bottom='gold_grain', wall='gold_wall'))
    # open-worked lid: ring, three arms, hub with the upper bearing
    # lid: a hub and three arms that snap into the wall, so the whole spring can be seen
    lid = unary_union([disc(0, 0, 1.05, 64)] +
                      [capsule((0, 0), tuple(polar(60 + 120 * k, R_in + 0.1)), 0.42, 0.30) for k in range(3)])       # between notches
    lid = fillet(lid, concave=0.35).intersection(disc(0, 0, R_in + 0.08, 240)).difference(disc(0, 0, 0.47, 32))
    prism(m, lid, *Z['barrel_lid'], dict(top='barrel_lid', bottom='gold_grain', wall='gold_wall', chamfer='gold_bevel'),
          chamfer_top=0.035, hole_chamfer_top=0.035)
    r = D.train_ratios()
    ratio = D.SENSE['barrel'] / D.SENSE['escape'] * r['barrel'] / r['escape']
    barrel = Part('barrel', m, (*D.BARREL, 0), drive=('barrel', 1.0, 0.0))

    # arbor: core the spring winds on, pivots, square for the ratchet
    a = Mesh()
    arbor(a, [(-1.22, -0.80, 0.44), (-0.80, -0.56, 0.60), (-0.56, 0.98, ms['arbor_radius'] - 0.03), (0.98, 1.04, 0.62),
              (1.04, 2.12, 0.44)], segments=64)
    half = 0.36
    prism(a, box(-half, -half, half, half), 2.12, Z['winding_wheels'][1] + 0.02, dict(top='steel_polish', wall='steel_polish'))
    # hook that catches the inner coil
    hook = Polygon([(ms['arbor_radius'] - 0.05, -0.02), (ms['arbor_radius'] + 0.09, 0.0), (ms['arbor_radius'] - 0.05, 0.42)])
    prism(a, hook, -0.2, 0.6, dict(top='steel_polish', wall='steel_polish'))
    barrel_arbor = Part('barrel_arbor', a, (*D.BARREL, 0), drive=('wind', 1.0, 0.0))
    return [barrel, barrel_arbor]


def mainspring_part():
    """Mainspring as a strip whose vertices carry (arc length, lateral offset)."""
    Z = D.Z
    ms = D.MAINSPRING
    L = D.mainspring_design()['length_mm']
    a_ref = 0.5 * (L - springs.MAINSPRING_BRIDGE)
    pts, s, total = springs.mainspring_shape(a_ref, 3400)
    m = Mesh()
    stations = ribbon(m, pts, ms['thickness'] - 0.013, *Z['mainspring'], 'mainspring', edge_finish='mainspring_edge', bevel=0.022)
    attrs = {}
    arrays = m.arrays()
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    left = np.stack([-d[:, 1], d[:, 0]], -1)
    for fin, st in stations.items():
        p = arrays[fin][0]
        lateral = np.einsum('ij,ij->i', p[:, :2] - pts[st], left[st])
        attrs[fin] = {'_MS': np.stack([s[st], lateral], -1)}
    r = D.train_ratios()
    ratio = D.SENSE['barrel'] / D.SENSE['escape'] * r['barrel'] / r['escape']
    return Part('mainspring', m, (*D.BARREL, 0), drive=('spring_outer', 1.0, 0.0), attributes=attrs), a_ref


def winding_parts():
    Z, w = D.Z, D.WINDING
    z0, z1 = Z['winding_wheels']
    parts = []
    # ratchet wheel: skeletonised so the mainspring shows through
    m = Mesh()
    outline = gears.spur_wheel(w['ratchet'], w['module'])
    R = D.RATCHET_R
    windows = spoked_blank(R - 1.1 * w['module'], 1.15, 0.62, 5, 0.62, 0.3, fillet_r=0.22, taper=0.3)
    half = 0.36
    shape = Polygon(outline).difference(windows).difference(box(-half, -half, half, half))
    prism(m, shape, z0, z1, STEEL, hole_chamfer_top=0.06, hole_chamfer_bottom=0.02,
          hole_finishes=dict(wall='steel_wall', chamfer='steel_bevel'))
    m.merge(screw(0.82, 0.30, top='steel_black', side='steel_polish', slot='steel_slot'), translation(0, 0, z1 + 0.30))
    parts.append(Part('ratchet_wheel', m, (*D.BARREL, 0), drive=('wind', 1.0, 0.0)))

    # crown wheel with its core
    m = Mesh()
    outline = gears.spur_wheel(w['crown_wheel'], w['module'])
    phase = mesh_phase(D.BARREL, w['ratchet'], 0.0, D.CROWN_WHEEL, w['crown_wheel'], +1, backlash_fraction=0.0)
    shape = affinity.rotate(Polygon(outline), phase, origin=(0, 0), use_radians=True).difference(disc(0, 0, 0.98, 64))
    prism(m, shape, z0, z1, STEEL, hole_chamfer_top=0.05, hole_finishes=dict(wall='steel_wall', chamfer='steel_bevel'))
    parts.append(Part('crown_wheel', m, (*D.CROWN_WHEEL, 0), drive=('wind', -w['ratchet'] / w['crown_wheel'], 0.0)))
    core = Mesh()
    revolve(core, [(0.0, D.Z['deck']), (0.94, D.Z['deck']), (0.94, z1 + 0.04, 'steel_polish'), (1.22, z1 + 0.04, 'steel_polish'),
                   (1.22, z1 + 0.16, 'steel_bevel'), (1.14, z1 + 0.24, 'steel_circ'), (0.0, z1 + 0.24)], 'steel_polish', segments=64)
    core.merge(screw(0.62, 0.26, top='steel_black', side='steel_polish', slot='steel_slot'), translation(0, 0, z1 + 0.42))
    parts.append(Part('crown_core', core, (*D.CROWN_WHEEL, 0)))
    return parts


def click_parts():
    """Click pawl on its screw; returns the part, the click spring and data for the kinematics."""
    Z = D.Z
    z0, z1 = Z['winding_wheels']
    b = D.BARREL
    c = click_geometry()
    pivot = c['pivot']
    w = D.WINDING
    pitch = TAU / w['ratchet']
    ca = (round(D.CLICK_CONTACT_DEG * DEG / pitch - 0.5) + 0.5) * pitch      # centre of a tooth space
    radial = np.array([np.cos(ca), np.sin(ca)])
    tang = np.array([-radial[1], radial[0]])
    root = D.RATCHET_R - 1.1 * w['module']
    tip_r = D.RATCHET_R + 0.9 * w['module']
    T = b + (root + 0.06) * radial
    B = b + (tip_r + 0.17) * radial
    wedge_world = np.array([T - 0.055 * tang, T + 0.055 * tang, B + 0.19 * tang, B - 0.19 * tang])
    ang = np.arctan2(*(B - pivot)[::-1])
    back = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    to_pawl = lambda q: (np.asarray(q) - pivot) @ back.T
    wedge = Polygon(to_pawl(wedge_world))
    reach = np.linalg.norm(B - pivot)
    body = capsule((0, 0), (reach, 0), 0.50, 0.21)
    tail = capsule((0, 0), (-1.25, 0.55), 0.52, 0.30)
    pawl = unary_union([Point(0, 0).buffer(0.56, 40), body, tail])
    pawl = fillet(pawl, concave=0.25)
    pawl = unary_union([pawl, wedge]).difference(Point(0, 0).buffer(0.22, 24))
    m = Mesh()
    prism(m, pawl, z0, z1 - 0.03, dict(top='steel_grain', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel'),
          chamfer_top=0.05, hole_chamfer_top=0.03)
    click = Part('click', m, (*pivot, 0), drive=('click', 1.0, ang))
    s = Mesh()
    s.merge(screw(0.50, 0.24, top='steel_black', side='steel_polish', slot='steel_slot'), translation(0, 0, z1 + 0.20))
    revolve(s, [(0, D.Z['deck']), (0.21, D.Z['deck']), (0.21, z1), (0, z1)], 'steel_polish', segments=24)
    click_screw = Part('click_screw', s, (*pivot, 0))
    # click spring: a wire from an anchor post round to the pawl's tail
    tail_tip = pivot + (np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.array([-1.25, 0.86]))
    anchor = pivot + c['rot'] @ np.array([2.40, -1.75])
    mid = (anchor + tail_tip) / 2 + c['rot'] @ np.array([0.55, 0.45])
    tt = np.linspace(0, 1, 60)[:, None]
    curve = (1 - tt) ** 2 * anchor + 2 * (1 - tt) * tt * mid + tt ** 2 * tail_tip
    sp_mesh = Mesh()
    stations = ribbon(sp_mesh, curve, 0.09, z0 + 0.04, z0 + 0.26, 'steel_grain', edge_finish='steel_polish')
    u = np.linspace(0, 1, len(curve))
    attrs = {fin: {'_BEND': u[st]} for fin, st in stations.items()}
    end_dir = tail_tip - curve[-2]
    normal = np.array([-end_dir[1], end_dir[0]]) / np.linalg.norm(end_dir)
    spring = Part('click_spring', sp_mesh, (0, 0, 0), attributes=attrs)
    post = Mesh()
    pin(post, anchor[0], anchor[1], 0.16, D.Z['deck'], z0 + 0.34, 'steel_polish')
    return [click, click_screw, spring, Part('click_post', post)], dict(
        pivot=pivot, rest_angle=ang, pawl=pawl, spring_normal=normal, tail_radius=float(np.hypot(1.25, 0.86)))


def click_kinematics(info, samples=240):
    """Pawl angle against ratchet phase: the beak rides up each tooth and drops behind it.

    Returns phases (fraction of a tooth pitch the ratchet has turned in the winding
    direction) and the pawl rotation from rest for each.
    """
    w = D.WINDING
    outline = Polygon(gears.spur_wheel(w['ratchet'], w['module']))
    pitch = TAU / w['ratchet']
    pawl, pivot, rest = info['pawl'], info['pivot'], info['rest_angle']
    rel = pivot - D.BARREL

    def gap(wheel_angle, lift):
        wheel = affinity.rotate(outline, wheel_angle, origin=(0, 0), use_radians=True)
        p = affinity.translate(affinity.rotate(pawl, rest + lift, origin=(0, 0), use_radians=True), *rel)
        return wheel.intersection(p).area

    # ratchet turns clockwise when winding; lifting the beak away from the wheel is a positive
    # or negative pawl rotation depending on the side: find the sign that clears the teeth
    sign = 1.0 if gap(0.0, 0.12) < gap(0.0, -0.12) else -1.0
    phases = np.linspace(0, 1, samples, endpoint=False)
    lifts = []
    for ph in phases:
        lo, hi = 0.0, 0.30
        if gap(-ph * pitch, 0.0) <= 1e-9:
            lifts.append(0.0)
            continue
        for _ in range(26):
            mid = (lo + hi) / 2
            if gap(-ph * pitch, sign * mid) > 1e-9:
                lo = mid
            else:
                hi = mid
        lifts.append(sign * hi)
    return phases, np.array(lifts)


def stem_parts():
    """Winding stem and pinion (axis along -x), turning about the stem axis."""
    w = D.WINDING
    m = Mesh()
    x0 = D.WINDING_PINION_X
    # built along +z then laid down along x: local z -> movement -x
    arbor(m, [(-0.9, 0.0, 0.42), (0.0, 0.2, 0.30), (0.2, 1.1, 0.55), (1.1, 1.3, 0.42), (1.3, 3.9, 0.52), (3.9, 12.6, 0.46)],
          segments=40)
    # the winding pinion runs free on the stem: the crown wheel turns it when the rotor winds,
    # and its ratchet teeth slip over the sliding pinion, so the stem and crown stay still
    pm = Mesh()
    outline = gears.spur_wheel(w['winding_pinion'], w['module'], addendum=0.85)
    prism(pm, Polygon(outline).difference(disc(0, 0, 0.5, 24)), 0.45, 1.75,
          dict(top='steel_flat', bottom='steel_flat', wall='steel_pinion'))
    lay = rotation_y(-np.pi / 2)
    # after the rotation local z maps to -x: shift so the pinion is centred on WINDING_PINION_X
    shift = x0 + 1.10
    return [Part('stem', m.transformed(lay), (shift, 0.0, D.STEM_Z), drive=('stem', 1.0, 0.0), axis='x'),
            Part('winding_pinion', pm.transformed(lay), (shift, 0.0, D.STEM_Z), drive=('winding_pinion', 1.0, 0.0), axis='x')]


def hairspring_part():
    """Hairspring ribbon with per-vertex polar polynomials of the solved elastica shapes."""
    Z, h = D.Z, D.HAIRSPRING
    rest, length = springs.hairspring_rest(ds=0.05)
    thetas = np.radians(np.arange(-312.0, 312.1, 4.0))
    shapes, energy = springs.solve_hairspring(rest, thetas)
    m = Mesh()
    stations = ribbon(m, rest, h['thickness'], *Z['hairspring'], 'blued_spring', edge_finish='blued_spring_edge')
    # lateral offset tracks: normal of the deformed centreline at each theta
    d = np.gradient(shapes, axis=1)
    d /= np.linalg.norm(d, axis=2)[..., None]
    left = np.stack([-d[..., 1], d[..., 0]], -1)
    d0 = np.gradient(rest, axis=0)
    d0 /= np.linalg.norm(d0, axis=1)[:, None]
    left0 = np.stack([-d0[:, 1], d0[:, 0]], -1)
    arrays = m.arrays()
    attrs, worst = {}, 0.0
    for fin, st in stations.items():
        p = arrays[fin][0]
        lateral = np.einsum('ij,ij->i', p[:, :2] - rest[st], left0[st])
        tracks = shapes[:, st, :] + lateral[None, :, None] * left[:, st, :]
        rc, pc, err = springs.fit_polar(tracks, thetas, THETA_MAX, degree=7)
        worst = max(worst, err)
        attrs[fin] = {'_HR0': rc[:, :4], '_HR1': rc[:, 4:], '_HP0': pc[:, :4], '_HP1': pc[:, 4:]}
    torque = np.gradient(energy, thetas)
    info = dict(length_mm=float(length), fit_error_mm=float(worst), thetas=thetas, energy=energy, torque_over_EI=torque,
                rest=rest)
    return Part('hairspring', m, (*D.BALANCE, 0), attributes=attrs), info


def regulator_parts(hs_info):
    """Stud, regulator with its curb pins, and the end piece with the cap jewel."""
    Z = D.Z
    top = Z['cock'][1]
    b = D.BALANCE
    rest = hs_info['rest']
    stud_xy = rest[-1]
    parts = []
    # stud: pinned to the outer end of the spring, held in a lug of the cock
    m = Mesh()
    pin(m, stud_xy[0], stud_xy[1], 0.15, Z['hairspring'][0] - 0.05, top + 0.05, 'steel_polish', segments=32)
    parts.append(Part('stud', m, (*b, 0)))
    # regulator: ring under the end piece, pointer along the cock, short arm carrying two pins
    r_out = np.hypot(*rest[-1])
    pa = D.REGULATOR_PIN_ANGLE
    foot_dir = np.arctan2(*(polar(9.0, 13.6) - b)[::-1])
    pin_pos = r_out * np.array([np.cos(pa), np.sin(pa)])
    ring = disc(0, 0, 1.00, 96).difference(disc(0, 0, 0.56, 64))
    pointer = capsule((0, 0), tuple(4.3 * np.array([np.cos(foot_dir), np.sin(foot_dir)])), 0.36, 0.09)
    armp = capsule((0, 0), tuple(pin_pos), 0.34, 0.24)
    shape = unary_union([ring, pointer.difference(disc(0, 0, 0.56, 64)), armp.difference(disc(0, 0, 0.56, 64))])
    shape = fillet(shape, concave=0.25).difference(disc(0, 0, 0.56, 64))
    m = Mesh()
    prism(m, shape, top + 0.01, top + 0.17, dict(top='steel_grain', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel'),
          chamfer_top=0.035)
    radial = pin_pos / np.linalg.norm(pin_pos)
    for sgn in (-1, 1):
        c = pin_pos + sgn * 0.075 * radial
        pin(m, c[0], c[1], 0.04, Z['hairspring'][0] - 0.06, top + 0.02, 'brass', segments=16)
    parts.append(Part('regulator', m, (*b, 0)))
    # end piece (coqueret) with the cap jewel, two blued screws along the cock
    m = Mesh()
    axis = np.array([np.cos(foot_dir), np.sin(foot_dir)])
    ears = [axis * 1.30, -axis * 1.30]
    plate = unary_union([disc(0, 0, 0.86, 64)] + [capsule((0, 0), tuple(e), 0.5, 0.42) for e in ears])
    plate = fillet(plate, concave=0.2)
    holes = unary_union([disc(0, 0, 0.44, 48)] + [disc(e[0], e[1], 0.15, 24) for e in ears])
    prism(m, plate.difference(holes), top + 0.18, top + 0.36,
          dict(top='steel_black', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel'),
          chamfer_top=0.045, hole_chamfer_top=0.03)
    for i, e in enumerate(ears):
        m.merge(screw(0.27, 0.16, top='blued_polish', side='blued_polish', slot='blued_slot', segments=24),
                translation(e[0], e[1], top + 0.36 + 0.13) @ rotation_z(0.9 + 1.7 * i))
    cap_jewel(m, 0.43, 0.20, top + 0.17)
    parts.append(Part('endpiece', m, (*b, 0)))
    return parts, dict(stud=stud_xy, pin=pin_pos)
