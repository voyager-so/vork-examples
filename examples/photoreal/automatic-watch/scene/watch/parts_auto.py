"""The automatic module: rotor and ball bearing, eccentric wheel, pawl lever, pawl wheel,
reduction wheel, and the slipping bridle in the barrel."""
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box
from shapely import affinity
from shapely.ops import unary_union

from . import design as D, gears, auto, text as T
from .mesh import Mesh, prism, revolve, ribbon, disc, fillet, translation, rotation_z, engrave, TAU
from .builders import spoked_blank, screw, capsule, pin, DEG
from .parts_train import mesh_phase
from .scenegen import Part

STEEL = dict(top='steel_circ', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel')
GILT = dict(top='gold_grain', bottom='gold_grain', wall='gold_wall', chamfer='gold_bevel', window='gold_window')


def sphere(mesh, centre, radius, finish, rings=12, segments=20):
    lat = np.linspace(-np.pi / 2, np.pi / 2, rings + 1)
    lon = np.arange(segments + 1) * TAU / segments
    n = np.stack([np.outer(np.cos(lat), np.cos(lon)), np.outer(np.cos(lat), np.sin(lon)),
                  np.outer(np.sin(lat), np.ones_like(lon))], -1).reshape(-1, 3)
    m = segments + 1
    tris = []
    for i in range(rings):
        for j in range(segments):
            a, b = i * m + j, i * m + j + 1
            c, d = a + m, b + m
            if i > 0:
                tris.append((a, b, d))
            if i < rings - 1:
                tris.append((a, d, c))
    mesh.add(finish, np.asarray(centre, float) + radius * n, n, tris)


def dust_on(mesh, shape, z, count, rng, fibres=0):
    """A little dust on a flat face: specks of 5-40 micrometres and the odd lint fibre."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v[0])
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
                  [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    x0, y0, x1, y1 = shape.bounds

    def sample():
        while True:
            q = (rng.uniform(x0, x1), rng.uniform(y0, y1))
            if shape.contains(Point(*q)):
                return q
    for _ in range(count):
        x, y = sample()
        size = float(np.clip(rng.lognormal(np.log(0.0055), 0.55), 0.0025, 0.022))
        flat = 0.25 if rng.random() < 0.15 else 1.0
        scale = np.array([size * rng.uniform(0.6, 1.6), size * rng.uniform(0.6, 1.6), size * rng.uniform(0.35, 0.9) * flat])
        pts = v * (1 + rng.normal(0, 0.18, (12, 1))) * scale + [x, y, z + scale[2] * 0.7]
        tri = pts[f]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        mesh.add('dust' if rng.random() < 0.8 else 'dust_dark', tri.reshape(-1, 3), np.repeat(nrm, 3, axis=0), np.arange(len(f) * 3).reshape(-1, 3))
    for i in range(fibres):
        x, y = sample()
        n = 40
        u = np.linspace(0, 1, n)
        ang = rng.uniform(0, TAU) + rng.normal(0, 2.0) * u + 0.6 * np.sin(u * rng.uniform(4, 9))
        line = np.cumsum(np.stack([np.cos(ang), np.sin(ang)], -1) * rng.uniform(0.4, 1.1) / (n - 1), axis=0) + [x, y]
        radius = rng.uniform(0.0035, 0.006)
        ribbon(mesh, line, radius * 2, z + 0.001, z + radius * 2, 'lint' if i % 2 else 'lint_blue')


def annular_sector(r0, r1, half_angle, n=200):
    t = np.linspace(-half_angle, half_angle, n)
    outer = np.stack([r1 * np.cos(t), r1 * np.sin(t)], -1)
    inner = np.stack([r0 * np.cos(t[::-1]), r0 * np.sin(t[::-1])], -1)
    return Polygon(np.concatenate([outer, inner]))


# ---------------------------------------------------------------------------- rotor
def rotor_parts():
    Z, r, a = D.Z, D.ROTOR, D.AUTO
    half = r['half_angle_deg'] * DEG
    zp0, zp1 = Z['rotor_plate']
    zr0, zr1 = Z['rotor_rim']
    zb0, zb1 = Z['bearing']
    m = Mesh()
    # heavy rim: a ledge under the plate, then the full section outside it
    RIM = dict(top='rotor_rim_top', bottom='rotor_rim_under', wall='rotor_rim_wall', chamfer='rotor_rim_bevel')
    step = r['plate_outer'] + 0.05
    full = fillet(annular_sector(step, r['rim_outer'], half), convex=0.35)
    ledge = annular_sector(r['rim_inner'], step + 0.02, half - 0.004)
    prism(m, ledge, zr0, zp0, RIM, chamfer_bottom=0.06, cap_top=True)
    prism(m, full, zr0, zr1, RIM, chamfer_top=0.22, chamfer_bottom=0.10)
    # plate: hub disc and a sector, pressed on the bearing's outer ring
    rim_shape, plate = auto.rotor_shapes()
    lettering = unary_union([
        # read with the weight hanging down: letter tops toward the bearing
        T.on_arc('NULLFRAME   AUTOMATIC', 0.92, 10.1, 0.0, 'Aileron-Bold.otf', tracking=0.20, inward=True),
        T.on_arc('SEVENTEEN JEWELS  ·  CALIBRE NF-17A', 0.62, 8.6, 0.0, 'Aileron-Bold.otf', tracking=0.18, inward=True),
    ])
    hole = disc(0, 0, 1.585, 96)
    PLATE = dict(top='rotor_plate_top', bottom='rotor_plate_under', wall='rotor_plate_wall', chamfer='rotor_plate_bevel')
    prism(m, plate.difference(hole), zp0, zp1, PLATE, chamfer_top=0.07, chamfer_bottom=0.02, hole_chamfer_top=0.05,
          top_cut=lettering)
    engrave(m, lettering, zp1, 0.04)
    # three rivets hold the rim to the plate
    for ang in (-56.0, 0.0, 56.0):
        c = (r['rim_inner'] + 0.28) * np.array([np.cos(ang * DEG), np.sin(ang * DEG)])
        revolve(m, [(0, zp1), (0.19, zp1), (0.19, zp1 + 0.03), (0.12, zp1 + 0.075), (0, zp1 + 0.085)], 'steel_polish',
                segments=24, centre=tuple(c))
    # bearing outer ring with its raceway, and the gear that drives the eccentric wheel
    g0, g1 = Z['auto_gear']
    ring = [(1.585, zb0, 'steel_polish'), (1.95, zb0, 'steel_polish'), (1.95, zp0, 'steel_circ'), (1.62, zp0, 'steel_polish'),
            (1.585, zp0 - 0.035, 'steel_polish'), (1.585, 3.47, 'steel_polish'), (1.62, 3.30, 'steel_polish'),
            (1.585, 3.13, 'steel_polish'), (1.585, zb0)]
    revolve(m, ring, 'steel_polish', segments=96)
    neck = [(1.05, g1), (1.80, g1, 'steel_polish'), (1.80, zb0, 'steel_polish'), (1.585, zb0, 'steel_polish'), (1.05, zb0, 'steel_polish'), (1.05, g1)]
    revolve(m, neck, 'steel_polish', segments=96)
    outline = gears.involute_wheel(a['rotor_gear'], a['module_a'])
    prism(m, Polygon(outline).difference(disc(0, 0, 1.05, 64)), g0, g1,
          dict(top='steel_circ', bottom='steel_flat', wall='steel_pinion', chamfer='steel_bevel'))
    # the rotor carries its own dust round with it
    rng = np.random.default_rng(11)
    dust_on(m, plate.difference(disc(0, 0, 2.4, 48)).buffer(-0.15), zp1, 26, rng, fibres=1)
    dust_on(m, full.buffer(-0.3), zr1, 14, rng, fibres=1)
    rotor = Part('rotor', m, (0, 0, 0), drive=('rotor', 1.0, 0.0), group='rotor')

    # fixed side: post pressed into the bridge over the centre jewel, inner ring, retaining screw
    f = Mesh()
    top = D.Z['bridge_top']
    post = [(1.36, top), (1.62, top, 'steel_circ'), (1.62, top + 0.06, 'steel_circ'), (0.74, top + 0.06, 'steel_polish'),
            (0.62, top + 0.14, 'steel_polish'), (0.62, zb1, 'steel_polish'), (0.0, zb1)]
    revolve(f, post, 'steel_polish', segments=64)
    inner = [(0.62, zb0, 'steel_polish'), (1.015, zb0, 'steel_polish'), (1.015, 3.13, 'steel_polish'), (0.98, 3.30, 'steel_polish'),
             (1.015, 3.47, 'steel_polish'), (1.015, zb1 - 0.03, 'steel_polish'), (0.985, zb1, 'steel_circ'), (0.62, zb1)]
    revolve(f, inner, 'steel_polish', segments=96)
    f.merge(screw(0.90, 0.22, top='steel_black', side='steel_polish', slot='steel_slot', segments=48),
            translation(0, 0, zb1 + 0.22) @ rotation_z(0.6))
    fixed = Part('rotor_post', f, (0, 0, 0), group='rotor')

    # balls and cage turn at the cage speed
    b = Mesh()
    n, rb, rp = a['bearing_balls'], a['ball_diameter'] / 2, a['ball_pitch_radius']
    zc = 3.30
    pockets = []
    for k in range(n):
        ang = k * TAU / n
        c = (rp * np.cos(ang), rp * np.sin(ang))
        sphere(b, (*c, zc), rb, 'bearing_ball')
        pockets.append(disc(*c, rb + 0.025, 32))
    cage = disc(0, 0, rp + 0.17, 96).difference(disc(0, 0, rp - 0.17, 96)).difference(unary_union(pockets))
    prism(b, cage, zc - 0.07, zc + 0.07, dict(top='steel_flat', bottom='steel_flat', wall='steel_flat'))
    r_in, r_out = rp - rb, rp + rb
    cage_ratio = r_out / (r_in + r_out)            # inner ring fixed, outer ring turning with the rotor
    balls = Part('bearing_balls', b, (0, 0, 0), drive=('rotor', cage_ratio, 0.0), group='rotor')
    return [rotor, fixed, balls]


# ---------------------------------------------------------------------------- lever train
def eccentric_parts():
    Z, a = D.Z, D.AUTO
    g0, g1 = Z['auto_gear']
    l0, l1 = Z['auto_lever']
    e, rc = a['eccentricity'], a['cam_radius']
    m = Mesh()
    # rotor gear at angle 0 has tooth 0 on +x; the wheel turns opposite, one for one
    phase = mesh_phase(D.CENTRE, a['rotor_gear'], 0.0, D.ECCENTRIC, a['eccentric_wheel'], -1, backlash_fraction=0.0)
    outline = gears._rot(gears.involute_wheel(a['eccentric_wheel'], a['module_a']), phase)
    holes = unary_union([disc(0, 0, 0.225, 32), disc(-1.42, 0, 0.13, 24)] +
                        [disc(1.28 * np.cos(t), 1.28 * np.sin(t), 0.30, 32) for t in (2.2, -2.2)])
    prism(m, Polygon(outline).difference(holes), g0, g1, GILT, hole_chamfer_top=0.03,
          hole_finishes=dict(wall='gold_wall', chamfer='gold_bevel'))
    cam = disc(e, 0, rc, 96).difference(disc(0, 0, 0.225, 32))
    prism(m, cam, g1, l1 + 0.02, dict(top='steel_circ', bottom='steel_flat', wall='steel_polish', chamfer='steel_bevel'),
          chamfer_top=0.02, hole_chamfer_top=0.0)
    wheel = Part('eccentric_wheel', m, (*D.ECCENTRIC, 0), drive=('ecc', 1.0, 0.0), group='auto')
    return [wheel], phase


def lever_shape():
    """Pawl lever in its own frame: pin centre at the origin, +x toward the pawl wheel.

    Returns the outline, the claw corners (push, pull) and the attribute function that
    tells the bending program how far along which arm a vertex lies.
    """
    a = D.AUTO
    g = auto.lever_geometry()
    L, h, dist, r0 = g['length'], g['half_angle'], g['distance'], g['r0']
    W = np.array([dist, 0.0])
    rc = a['cam_radius']
    strap = disc(0, 0, rc + 0.36, 96)
    pieces = [strap]
    corners = {}
    for c, sign in ((0, +1), (1, -1)):
        u = np.array([np.cos(sign * h), np.sin(sign * h)])            # pin -> corner
        K = L * u
        n = (K - W) / np.linalg.norm(K - W)                           # outward from the wheel
        role = 'push' if g['roles']['push'] == c else 'pull'
        corners[role] = K
        lift = a['pawl_tooth_depth'] + 0.08                           # arm's inner edge above the root circle
        width = 0.26
        # arm: a slightly bowed strip from the strap to the claw
        end = K + n * (lift + width / 2) + (u * 0.40 if role == 'pull' else -u * 0.04)
        start = (rc + 0.20) * np.array([np.cos(sign * (h + 0.30)), np.sin(sign * (h + 0.30))])
        mid = (start + end) / 2 + n * 0.16
        tt = np.linspace(0, 1, 24)[:, None]
        curve = (1 - tt) ** 2 * start + 2 * (1 - tt) * tt * mid + tt ** 2 * end
        widths = np.linspace(0.20, width / 2, len(curve))
        arm = unary_union([LineString([curve[i], curve[i + 1]]).buffer((widths[i] + widths[i + 1]) / 2, 8)
                           for i in range(len(curve) - 1)])
        # The claw meets the wheel at one corner. Its working face leans back from the tooth's
        # radial face and its other flank is relieved more steeply than the back of a tooth,
        # so that nothing but the corner touches as the lever rocks.
        lean, relief = np.tan(20 * DEG), np.tan(55 * DEG)
        if role == 'push':
            # the end of the arm is the working face
            top = lift + width
            nose = Polygon([K, K + n * top - u * (top * lean), K + n * top - u * 0.55, K + n * lift - u * 0.55,
                            K + n * lift - u * (lift / relief)])
        else:
            # hook: the arm passes over the crests and a tooth hangs down behind the face
            top = lift + 0.04
            nose = Polygon([K, K + n * top + u * (top * lean), K + n * top + u * (top / relief)])
        pieces += [arm, nose]
    shape = unary_union(pieces)
    # blend the arms into the strap
    body = strap.buffer(0.55, 24)
    blend = fillet(shape.intersection(body), concave=0.22)
    shape = unary_union([shape.difference(body), blend]).buffer(0.002).buffer(-0.002)
    shape = shape.difference(disc(0, 0, rc + 0.012, 96))
    return shape, corners, g


def lever_parts():
    Z, a = D.Z, D.AUTO
    l0, l1 = Z['auto_lever']
    shape, corners, g = lever_shape()
    m = Mesh()
    prism(m, shape, l0, l1, dict(top='lever_top', bottom='steel_flat', wall='steel_wall', chamfer='steel_bevel'),
          chamfer_top=0.03, chamfer_bottom=0.01)
    L, h = g['length'], g['half_angle']
    root = a['cam_radius'] + 0.36
    attrs = {}
    for fin, (p, nrm, tri) in m.arrays().items():
        data = np.zeros((len(p), 3))
        for c, sign in ((0, +1.0), (1, -1.0)):
            u = np.array([np.cos(sign * h), np.sin(sign * h)])
            perp = np.array([-u[1], u[0]])
            along = p[:, :2] @ u
            side = p[:, :2] @ perp
            sel = (np.sign(p[:, 1]) == sign) & (along > root)
            frac = np.clip((along - root) / (L - root), 0, 1.15)
            # arm 0 bends by +bend, arm 1 by -bend (the arms open and close together)
            data[sel, 0] = perp[0] * L * sign
            data[sel, 1] = perp[1] * L * sign
            data[sel, 2] = frac[sel]
        attrs[fin] = {'_BEND': data}
    # child of the eccentric wheel: the pin is at (e, 0) in the wheel's frame
    lever = Part('pawl_lever', m, (a['eccentricity'], 0.0, 0.0), drive=('lever_rel', 1.0, 0.0), group='auto',
                 attributes=attrs, parent='eccentric_wheel')
    return [lever], dict(corners=corners, base=g['base'])


def pawl_wheel_parts():
    Z, a = D.Z, D.AUTO
    g0, g1 = Z['auto_gear']
    l0, l1 = Z['auto_lever']
    s = D.SENSE_AUTO['pawl']
    r1, depth = a['pawl_tip_radius'], a['pawl_tooth_depth']
    m = Mesh()
    outline = gears.saw_wheel(a['pawl_teeth'], r1, depth, sense=s)
    windows = spoked_blank(r1 - depth, 0.52, 0.30, 5, 0.22, 0.2, fillet_r=0.10, taper=0.15, phase=0.4)
    shape = Polygon(outline).difference(windows).difference(disc(0, 0, 0.20, 32))
    # gilt like the other wheels of the winding train, so the steel claws read against it
    prism(m, shape, l0, l1, dict(top='gold_grain', bottom='gold_grain', wall='gold_wall', chamfer='gold_bevel'),
          hole_chamfer_top=0.03, hole_chamfer_bottom=0.01,
          hole_finishes=dict(wall='gold_window', chamfer='gold_bevel'))
    # pinion under the wheel, meshing the reduction wheel (tooth 0 of that wheel at angle 0)
    phase = mesh_phase(D.REDUCTION, a['reduction_wheel'], 0.0, D.PAWL, a['pawl_pinion'], s, backlash_fraction=0.0)
    pin_outline = gears._rot(gears.involute_wheel(a['pawl_pinion'], a['module_b']), phase)
    prism(m, Polygon(pin_outline).difference(disc(0, 0, 0.20, 32)), g0 - 0.06, l0,
          dict(top='steel_polish', bottom='steel_polish', wall='steel_pinion'))
    wheel = Part('pawl_wheel', m, (*D.PAWL, 0), drive=('pawl', 1.0, 0.0), group='auto')
    return [wheel]


def reduction_parts():
    Z, a, w = D.Z, D.AUTO, D.WINDING
    g0, g1 = Z['auto_gear']
    p0, p1 = Z['reduction_pinion']
    m = Mesh()
    outline = gears.involute_wheel(a['reduction_wheel'], a['module_b'])
    rp = a['reduction_wheel'] * a['module_b'] / 2
    windows = spoked_blank(rp - 1.35 * a['module_b'], 0.62, 0.36, 5, 0.34, 0.2, fillet_r=0.16, taper=0.25, phase=0.2)
    shape = Polygon(outline).difference(windows).difference(disc(0, 0, 0.22, 32))
    prism(m, shape, g0, g1, GILT, hole_chamfer_top=0.035, hole_chamfer_bottom=0.02,
          hole_finishes=dict(wall='gold_window', chamfer='gold_bevel'))
    # pinion meshing the ratchet wheel (ratchet tooth 0 at angle 0), then a plain hub up to the wheel
    phase = mesh_phase(D.BARREL, w['ratchet'], 0.0, D.REDUCTION, a['reduction_pinion'], D.SENSE_AUTO['reduction'], backlash_fraction=0.0)
    pin_outline = gears._rot(gears.spur_wheel(a['reduction_pinion'], w['module'], thickness=0.38), phase)
    prism(m, Polygon(pin_outline).difference(disc(0, 0, 0.22, 32)), p0, p1,
          dict(top='steel_polish', bottom='steel_polish', wall='steel_pinion'))
    revolve(m, [(0.22, p1), (0.52, p1, 'steel_polish'), (0.52, g0, 'steel_polish'), (0.22, g0)], 'steel_polish', segments=40)
    chain = auto.winding_chain()
    wheel = Part('reduction_wheel', m, (*D.REDUCTION, 0), drive=('pawl', chain['reduction'], 0.0), group='auto')
    return [wheel]


def post_parts():
    """Shouldered screws that the three wheels turn on."""
    Z = D.Z
    g0, g1 = Z['auto_gear']
    l0, l1 = Z['auto_lever']
    top = Z['bridge_top']
    m = Mesh()
    specs = [
        (D.ECCENTRIC, top, l1 + 0.02, 0.215, 0.42, 0.14, 0.4),        # head sits on the cam and keeps the lever down
        (D.PAWL, top, l1, 0.19, 0.40, 0.14, 1.9),
        (D.REDUCTION, Z['deck'], g1, 0.21, 0.46, 0.14, 2.7),
    ]
    for pos, z_base, z_seat, shank_r, head_r, head_h, ang in specs:
        revolve(m, [(0, z_base), (shank_r, z_base), (shank_r, z_seat, 'steel_polish'), (0, z_seat)], 'steel_polish', segments=24,
                centre=tuple(pos))
        m.merge(screw(head_r, head_h, top='steel_black', side='steel_polish', slot='steel_slot', segments=32),
                translation(pos[0], pos[1], z_seat + head_h) @ rotation_z(ang))
    return [Part('auto_posts', m, (0, 0, 0), group='auto')]


# ---------------------------------------------------------------------------- bridle
def bridle_part():
    """Slipping bridle: a stiffer strip welded to the spring's outer end, lying on the barrel wall."""
    Z, ms = D.Z, D.MAINSPRING
    R, t = ms['barrel_inner_radius'], ms['bridle_thickness']
    turn = ms['bridle_turn']
    # the spring's outer end is at angle 0 and arrives from negative angles; the bridle lies
    # outside the last coil, from its free end at -turn round to a short tail past the weld
    ang = np.linspace(-turn * TAU, 0.10, 400)
    line = np.stack([(R - t / 2) * np.cos(ang), (R - t / 2) * np.sin(ang)], -1)
    m = Mesh()
    ribbon(m, line, t - 0.012, *Z['mainspring'], 'bridle', edge_finish='bridle_edge', bevel=0.02)
    bridle = Part('bridle', m, (*D.BARREL, 0), drive=('spring_outer', 1.0, 0.0))
    # the free end is turned out a little: this is what sits in a notch of the wall. While the
    # bridle slides the end is sprung in flat against the strip (channel 'nub' = 1).
    a0 = ang[0]
    radial = np.array([np.cos(a0), np.sin(a0)])
    c = (R - 0.010) * radial
    nm = Mesh()
    prism(nm, Point(*c).buffer(0.10, 16).intersection(disc(0, 0, R + 0.085, 240)), Z['mainspring'][0] + 0.05, Z['mainspring'][1] - 0.05,
          dict(top='bridle_edge', bottom='bridle_edge', wall='bridle'))
    nub = Part('bridle_nub', nm, (0.0, 0.0, 0.0), parent='bridle', slide=('nub', (-0.092 * radial[0], -0.092 * radial[1], 0.0)))
    return [bridle, nub]


def auto_parts():
    parts = rotor_parts()
    ecc, _ = eccentric_parts()
    lever, info = lever_parts()
    parts += ecc + lever + pawl_wheel_parts() + reduction_parts() + post_parts()
    return parts, info
