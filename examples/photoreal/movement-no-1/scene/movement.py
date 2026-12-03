"""The cylinder music-box movement, part by part, in its assembled pose (mm; X along the cylinder, Y up, Z to the comb).

Each Part keeps its meshes in part-local coordinates around `pivot` (its rotation axis for turning parts) and the
primitive list (closed meshes) the collision checker voxelises."""
import math
import numpy as np
from shapely.geometry import Polygon, Point, box as sbox, MultiPoint
from shapely.ops import unary_union
from shapely import affinity
from geo import extrude, extrude_split, lathe, cyl, tube_ring, circle, rrect, mergeT, xfT, closed_report
from mesh import Mesh, T, Rx, Ry, Rz, chain
import gears
from gears import pinion, generated_wheel, crossings, ratchet, rot
import score

M = 0.3                      # module of every gear (mm)
YC = 9.0                     # cylinder axis height above the bedplate
CYL_R = 7.0
PIN_R = 0.18                 # pin radius
PIN_TIP = 7.9                # pin tip radius
PIN_ROOT = 6.75
TOOTH_H = 1.2                # tooth underside above the cylinder axis
TOOTH_T = 1.0                # tooth thickness
TIP_Z = 7.75                 # tooth tip edge (radial overlap with pin tips 0.15)
PITCH = 1.95
TOOTH_W = 1.55
X0 = -19.0                   # centre of tooth 0
COMB_X1 = 15.1               # right edge of the comb
N_TEETH = 18
COMB_BACK = 31.0
BASE_BOT = YC + TOOTH_H + TOOTH_T - 3.5
CYL_X = (-20.6, 15.8)
W1_X = (18.0, 19.2)
Z_W1, Z_B, Z_P2, Z_W2, Z_P3 = 72, 80, 8, 48, 8
R_W1, R_B, R_W2 = M * Z_W1 / 2, M * Z_B / 2, M * Z_W2 / 2
A_W1B = M * (Z_W1 + Z_B) / 2         # 22.8
A_W1P2 = M * (Z_W1 + Z_P2) / 2       # 12.0
A_W2P3 = M * (Z_W2 + Z_P3) / 2       # 8.4
BARREL_C = (13.6, -math.sqrt(A_W1B ** 2 - (13.6 - YC) ** 2))      # (y, z)
INT_C = (8.4, math.sqrt(A_W1P2 ** 2 - (YC - 8.4) ** 2))
_b = math.radians(-6)
FLY_C = (INT_C[0] + A_W2P3 * math.sin(_b), INT_C[1] + A_W2P3 * math.cos(_b))
CYL_C = (YC, 0.0)
LCHEEK_X = (-25.0, -21.5)
RCHEEK_X = (24.0, 27.5)
GLASS_Y = (27.2, 29.6)
PLATE = (-31.0, 34.0, -37.0, 33.0)    # x0 x1 z0 z1
COMB_SCREWS = [(-15.0, 28.0), (-2.5, 28.0), (10.0, 28.0)]


def tooth_x(i):
    return X0 + PITCH * i


def tooth_len(i):
    f = score.freq(score.COMB[i]); ftop = score.freq(score.COMB[-1])
    L = 7.0 * math.sqrt(ftop / f)
    return L * (0.82 if i < 4 else 1.0)


class Part:
    def __init__(self, name, pivot=(0, 0, 0), axis=None, label=None):
        self.name = name; self.pivot = np.array(pivot, float); self.axis = axis
        self.meshes = {}; self.prims = []; self.children = []; self.label = label

    def add(self, mat, m, world=True, collide=True, notan=False, tangent=None):
        """Add a mesh given in world (assembled) coordinates unless world=False.
        notan: let vork derive tangents from UVs (normal-mapped finishes); tangent: fixed brushing direction."""
        if world:
            m = xfT(m, T(*(-self.pivot)))
        if notan:
            m.notan = True
        if tangent is not None:
            m.tan = np.tile(np.asarray(tangent, np.float32), (len(m.p), 1))
        self.meshes.setdefault(mat, []).append(m)
        if collide:
            self.prims.append(m)
        return m

    def merged(self):
        return {k: mergeT(v) for k, v in self.meshes.items()}


def ring2d(c, r):
    return Point(c[0], c[1]).buffer(r, quad_segs=24)


def gear_profiles():
    p2 = pinion(Z_P2, M, leaf=0.4)
    W1, off12 = generated_wheel(Z_W1, M, p2, Z_P2, 0.0, addendum=1.15)
    B, offB = generated_wheel(Z_B, M, W1, Z_W1, math.pi / Z_W1, steps=200)
    p3 = pinion(Z_P3, M, leaf=0.4)
    W2, off23 = generated_wheel(Z_W2, M, p3, Z_P3, 0.0, addendum=1.15)
    return dict(p2=p2, W1=W1, B=B, p3=p3, W2=W2, off12=off12, offB=offB, off23=off23)


def screw(name, tip, direction, length, head_r=1.25, shank_r=0.55, mat='blued', label=None):
    """A slotted screw with a domed head; `tip` is the head's bearing face centre, the shank runs along -direction."""
    d = np.array(direction, float); d /= np.linalg.norm(d)
    p = Part(name, tip, None, label)
    # build along +Y then rotate Y -> d
    hh = head_r * 0.75
    prof = [(0, -length), (shank_r - 0.08, -length), (shank_r, -length + 0.08), (shank_r, 0)] + \
           [(head_r * math.cos(a), hh * 0.25 + hh * 0.75 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 10)]
    prof = [(head_r, 0)] + [(r, h) for r, h in prof[4:]]
    full = [(0, -length), (shank_r - 0.08, -length), (shank_r, -length + 0.08), (shank_r, 0)] + prof
    m = lathe(full, 40, axis='y')
    # slot: dark recess suggested by a thin steel bar of the same material, lowered into the dome (render detail)
    slot = extrude(sbox(-head_r * 1.02, -0.17, head_r * 1.02, 0.17), hh * 0.55, hh + 0.02, 'y', 0.0)
    q = _rot_y_to(d)
    p.add(mat, xfT(m, q), world=False)
    p.add('slotdark', xfT(slot, q), world=False, collide=False)
    p.dir = d; p.length = length
    return p


def _rot_y_to(d):
    y = np.array([0, 1.0, 0]); d = np.asarray(d, float)
    v = np.cross(y, d); c = float(np.dot(y, d))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(4) if c > 0 else Rx(math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
    out = np.eye(4); out[:3, :3] = R; return out


def build():
    G = gear_profiles()
    parts = {}

    # ---------------- cheeks
    def cheek(name, xr, centres, holes, foot_x, label, screw_z=None):
        p = Part(name, ((xr[0] + xr[1]) / 2, 0, 0), label=label)
        shape = MultiPoint([(c[0], c[1]) for c in centres]).buffer(3.6, quad_segs=16).convex_hull
        zs = [c[1] for c in centres]
        base = sbox(0.0, min(zs) - 4.0, 6.0, max(zs) + 4.0)
        shape = unary_union([shape, base]).convex_hull
        shape = shape.buffer(-0.8, quad_segs=8).buffer(0.8, quad_segs=8)
        shape = shape.intersection(sbox(0.0, -100, 100, 100))
        for (c, r) in holes:
            shape = shape.difference(ring2d(c, r))
        # lighten: an arched window between the pivots
        sides, caps = extrude_split(shape, xr[0], xr[1], 'x', 0.35, uvscale=1 / 18.0)
        p.add('plate_plain', sides, collide=False); p.add('plate_cotes', caps, notan=True, collide=False)
        p.prims.append(xfT(extrude(shape, xr[0], xr[1], 'x', 0.35), T(*(-p.pivot))))
        foot = rrect(foot_x[0], min(zs) - 4.0, foot_x[1], max(zs) + 4.0, 0.8)
        fz = (min(zs) - 4.0, max(zs) + 4.0)
        foot_h = sbox(foot_x[0], fz[0], foot_x[1], fz[1])
        ft = rrect(foot_x[0], fz[0], foot_x[1], fz[1], 0.8)
        sx_ = sum(foot_x) / 2 + (0.25 if foot_x[0] > 0 else -0.2)
        screws_at = [(sx_, z) for z in (screw_z or (fz[0] + 3.0, fz[1] - 3.0))]
        for sx, sz in screws_at:
            ft = ft.difference(Point(sx, sz).buffer(0.62, quad_segs=12))
        p.add('plate_plain', extrude(ft, 0.0, 2.0, 'y', 0.25))
        p.screws = screws_at
        return p

    pivots = [(CYL_C, 1.06), (BARREL_C, 1.06)]
    lc = cheek('cheek_left', LCHEEK_X, [CYL_C, BARREL_C], [(CYL_C, 1.06), (BARREL_C, 1.82)], (-27.9, -25.0), 'cheek',
               screw_z=(-13.0, 1.5))
    rc = cheek('cheek_right', RCHEEK_X, [CYL_C, BARREL_C, INT_C, FLY_C],
               pivots + [(INT_C, 0.55), (FLY_C, 0.5)], (27.5, 30.4), 'cheek')
    # ruby jewels in gold settings on the outer face of the right cheek (intermediate and fly pivots)
    for (cy_, cz_) in (INT_C, FLY_C):
        x = RCHEEK_X[1]
        rc.add('brass', xfT(tube_ring(0.95, 1.5, x - 0.2, x + 0.22, 40, 0.08), T(0, cy_, cz_)))
        rc.add('ruby', xfT(lathe([(0.3, x - 0.4), (0.95, x - 0.4), (0.95, x + 0.12), (0.7, x + 0.34), (0.3, x + 0.3),
                                   (0.3, x - 0.4)], 40, axis='x'), T(0, cy_, cz_)))
    parts['cheek_left'] = lc; parts['cheek_right'] = rc
    k = 0
    for ch in (lc, rc):
        for sx, sz in ch.screws:
            s = screw('screw_cheek%d' % k, (sx, 2.0, sz), (0, 1, 0), 5.0)
            parts[s.name] = s; k += 1

    # ---------------- bedplate (with comb pad, train posts and glass pillars)
    bp = Part('bedplate', (0, 0, 0), label='bedplate')
    x0, x1, z0, z1 = PLATE
    plate = rrect(x0, z0, x1, z1, 4.0)
    # a slot for the great wheel, which dips below the plate's top
    plate = plate.difference(rrect(W1_X[0] - 0.7, -7.6, W1_X[1] + 0.7, 7.6, 1.0))
    for (sx, sz) in lc.screws + rc.screws:
        plate = plate.difference(Point(sx, sz).buffer(0.62, quad_segs=12))
    sides, caps = extrude_split(plate, -4.0, 0.0, 'y', 0.45, uvscale=1 / 11.0)
    bp.add('plate_plain', sides, collide=False); bp.add('plate', caps, notan=True, collide=False)
    bp.prims.append(extrude(plate, -4.0, 0.0, 'y', 0.45))
    # the comb sits on three posts, one under each comb screw (tapped: the checker sees them with their holes)
    post = lathe([(0.62, -0.5), (2.5, -0.5), (2.5, 0.3), (1.9, 1.1), (1.9, BASE_BOT - 0.9), (2.3, BASE_BOT - 0.5),
                  (2.3, BASE_BOT), (0.62, BASE_BOT), (0.62, -0.5)], 48, axis='y')
    for sx, sz in COMB_SCREWS:
        bp.add('plate_plain', xfT(post, T(sx, 0, sz)))      # turned pillars, tapped for the comb screws
    # train posts: left pivots of the intermediate and fly arbors
    for (cy, cz), xr in ((INT_C, (15.3, 16.6)), (FLY_C, (15.3, 16.5))):
        prof = unary_union([ring2d((cy, cz), 1.45), sbox(-0.5, cz - 1.45, cy, cz + 1.45)])
        bp.add('plate_plain', extrude(prof.difference(ring2d((cy, cz), 0.5)), xr[0], xr[1], 'x', 0.15))
    parts['bedplate'] = bp

    # ---------------- cylinder with pins and great wheel W1
    cy = Part('cylinder', (0, YC, 0), 'x', 'cylinder')
    c0, c1 = CYL_X
    prof = [(0, c0), (5.2, c0), (5.6, c0 + 0.15), (CYL_R - 0.25, c0 + 0.15), (CYL_R, c0 + 0.45),
            (CYL_R, c1 - 0.45), (CYL_R - 0.25, c1 - 0.15), (5.6, c1 - 0.15), (5.2, c1), (0, c1)]
    barrel = lathe(prof, 160, axis='x')
    barrel.uv[:, 1] /= 6.0                       # one turned-finish tile per 6 mm along the axis
    cy.add('brass_turned', barrel, world=False)
    cy.add('steel', cyl(1.0, -24.3, 27.3, 32, 0.12), world=False)           # arbor
    cy.add('steel', cyl(2.0, c0 - 0.8, c0 + 0.1, 40, 0.2), world=False)      # left collar
    cy.add('brass', cyl(2.3, c1 - 0.1, W1_X[0] + 0.01, 40, 0.2), world=False)  # W1 hub
    w1 = crossings(G['W1'], R_W1 - 1.6, 2.3, 5, 1.0, bore=1.0, curve=0.0)
    cy.add('brass', extrude(w1, W1_X[0], W1_X[1], 'x', 0.08, maxlen=0.12), world=False)
    # pins: one per note at the angle where it releases its tooth at the note's time (set by animate.pin_angles)
    cy.pins = []
    parts['cylinder'] = cy

    # ---------------- comb (base) and its teeth (child parts)
    cb = Part('comb', (0, 0, 0), label='comb')
    ty0 = YC + TOOTH_H; ty1 = ty0 + TOOTH_T
    roots = [TIP_Z + tooth_len(i) for i in range(N_TEETH)]
    pts = [(CYL_X[0], COMB_BACK)]
    for i in range(N_TEETH):
        xl = tooth_x(i) - PITCH / 2; xr_ = tooth_x(i) + PITCH / 2
        if i == 0:
            xl = CYL_X[0]
        if i == N_TEETH - 1:
            xr_ = COMB_X1
        pts += [(xl, roots[i]), (xr_, roots[i])]
    pts += [(COMB_X1, COMB_BACK)]
    base = Polygon(pts).buffer(0)
    base = base.buffer(-0.3, join_style=2).buffer(0.3, join_style=2)
    cb.screws = COMB_SCREWS
    for sx, sz in cb.screws:
        base = base.difference(Point(sx, sz).buffer(0.62, quad_segs=12))
    cb.add('comb', extrude(base, BASE_BOT, ty1, 'y', 0.2, maxlen=0.6), tangent=(0, 0, 1))
    parts['comb'] = cb
    for i in range(N_TEETH):
        x = tooth_x(i)
        t = Part('tooth%02d' % i, (x, ty0, roots[i]), 'x')
        poly = sbox(x - TOOTH_W / 2, TIP_Z, x + TOOTH_W / 2, roots[i] + 0.002)
        t.add('comb', extrude(poly, ty0, ty1, 'y', 0.06, maxlen=0.8), tangent=(0, 0, 1))
        if i < 4:   # lead tuning weight under the bass teeth
            t.add('lead', extrude(rrect(x - 0.62, TIP_Z + 1.2, x + 0.62, TIP_Z + 5.0, 0.3), ty0 - 1.6, ty0, 'y', 0.12))
        t.length = roots[i] - TIP_Z
        cb.children.append(t)
    for j, (sx, sz) in enumerate(cb.screws):
        s = screw('screw_comb%d' % j, (sx, ty1, sz), (0, 1, 0), 5.0)
        parts[s.name] = s

    # ---------------- barrel: drum (toothed), cap, mainspring, arbor; ratchet and click
    by, bz = BARREL_C
    dr = Part('barrel', (0, by, bz), 'x', 'barrel')
    dr.add('brass', tube_ring(10.2, 11.0, 4.5, 17.6, 128, 0.15), world=False)
    dr.add('brass', extrude(ring2d((0, 0), 11.0).difference(ring2d((0, 0), 1.6)), 17.5, W1_X[0] + 0.01, 'x', 0.12), world=False)
    bring = G['B'].difference(ring2d((0, 0), 9.2))
    dr.add('brass', extrude(bring, W1_X[0], W1_X[1], 'x', 0.08, maxlen=0.12), world=False)
    parts['barrel'] = dr
    cap = Part('barrel_cap', (0, by, bz), 'x', 'barrel cover')
    cap.add('brass', extrude(ring2d((0, 0), 10.18).difference(ring2d((0, 0), 1.6)), 3.9, 4.5, 'x', 0.1), world=False)
    cap.add('brass', extrude(ring2d((0, 0), 11.0).difference(ring2d((0, 0), 1.6)), 3.5, 3.9, 'x', 0.1), world=False)
    parts['barrel_cap'] = cap
    sp = Part('mainspring', (0, by, bz), 'x', 'mainspring')
    sp.add('blued', spiral_spring(2.1, 9.9, 9.25, 0.24, 5.2, 16.8), world=False)
    parts['mainspring'] = sp
    ab = Part('barrel_arbor', (0, by, bz), 'x', 'barrel arbor')
    ab.add('steel', cyl(1.0, -24.9, 27.3, 32, 0.12), world=False)
    ab.add('steel', cyl(1.5, 4.6, 17.4, 40, 0.15), world=False)                 # core the spring hooks on
    ab.add('steel', cyl(1.76, -25.1, -21.4, 40, 0.1), world=False)             # bearing collar in the left cheek
    sq = sbox(-1.0, -1.0, 1.0, 1.0).buffer(0.12, join_style=1)
    ab.add('steel', extrude(sq, -29.6, -25.2, 'x', 0.12), world=False)          # winding square
    parts['barrel_arbor'] = ab
    rt = Part('ratchet', (0, by, bz), 'x', 'ratchet')
    rpoly = ratchet(24, 5.2, 0.9, bore_sq=2.32)
    rt.add('steel', extrude(rpoly, -26.6, -25.25, 'x', 0.1, maxlen=0.15), world=False)
    parts['ratchet'] = rt
    # click: pawl pivoting on a screw at (y, z), its nose in a ratchet tooth
    cpiv = (by + 7.4, bz + 4.0)
    nose_ang = math.atan2(cpiv[0] - by, cpiv[1] - bz)
    click = Part('click', (-25.9, cpiv[0], cpiv[1]), None, 'click')
    dv = np.array([cpiv[0] - by, cpiv[1] - bz]); dv /= np.linalg.norm(dv)
    a = math.radians(-28)
    nd = np.array([dv[0] * math.cos(a) - dv[1] * math.sin(a), dv[0] * math.sin(a) + dv[1] * math.cos(a)])
    nose = (by + 4.55 * nd[0], bz + 4.55 * nd[1])
    cl = MultiPoint([cpiv, nose]).buffer(1.0, quad_segs=12).convex_hull
    cl = unary_union([cl, ring2d(cpiv, 1.5)])
    cl = cl.difference(affinity.translate(rpoly, by, bz).buffer(0.06)).difference(ring2d(cpiv, 0.55))
    if cl.geom_type == 'MultiPolygon':
        cl = max(cl.geoms, key=lambda g: g.area)
    click.add('steel', extrude(cl.buffer(-0.15).buffer(0.15), -26.6, -25.25, 'x', 0.1, maxlen=0.2))
    parts['click'] = click
    s = screw('screw_click', (-26.6, cpiv[0], cpiv[1]), (-1, 0, 0), 3.0, head_r=1.05, shank_r=0.5)
    parts[s.name] = s

    # ---------------- intermediate (pinion p2 + wheel W2) and fly (pinion p3 + air brake vanes)
    it = Part('intermediate', (0, INT_C[0], INT_C[1]), 'x', 'intermediate wheel')
    it.add('steel', cyl(0.5, 15.4, 27.0, 24, 0.08), world=False)
    it.add('steel', cyl(0.25, 26.9, 27.7, 16, 0.05), world=False)
    it.add('steel', extrude(G['p2'], 17.6, 19.6, 'x', 0.06, maxlen=0.08), world=False)
    w2 = crossings(G['W2'], R_W2 - 1.4, 1.5, 4, 0.8, bore=0.5)
    it.add('brass', extrude(w2, 21.0, 22.0, 'x', 0.07, maxlen=0.12), world=False)
    it.add('brass', cyl(1.5, 20.2, 21.01, 32, 0.12), world=False)
    parts['intermediate'] = it
    fl = Part('fly', (0, FLY_C[0], FLY_C[1]), 'x', 'governor fly')
    fl.add('steel', cyl(0.45, 15.4, 27.0, 24, 0.08), world=False)
    fl.add('steel', cyl(0.25, 26.9, 27.7, 16, 0.05), world=False)
    fl.add('steel', extrude(G['p3'], 20.7, 22.3, 'x', 0.06, maxlen=0.08), world=False)
    fl.add('brass', cyl(1.0, 16.6, 20.45, 32, 0.1), world=False)
    # two pierced air-brake blades (outline in x, y; 0.26 mm thick), inside the swept envelope of the earlier flat vane
    blade = unary_union([sbox(17.7, 0.9, 19.45, 2.6),
                         Polygon([(17.7, 2.5), (19.45, 2.5), (20.4, 3.4), (20.4, 5.9), (16.75, 5.9), (16.75, 3.4)])])
    blade = blade.buffer(-0.45, quad_segs=8).buffer(0.45, quad_segs=8)
    blade = blade.difference(rrect(17.45, 3.25, 19.7, 5.15, 0.55))
    vane = unary_union([blade, affinity.scale(blade, 1.0, -1.0, origin=(0, 0))])
    fl.add('vane', extrude(vane, -0.13, 0.13, 'z', 0.04, maxlen=0.15), world=False)
    parts['fly'] = fl

    return parts, G


def spiral_spring(r0, r1, turns, t, x0, x1, seg_per_turn=96):
    """Flat spiral ribbon (Archimedean), closed thin box swept along the spiral, axis X, local (y,z)."""
    n = int(turns * seg_per_turn)
    th = np.linspace(0, turns * 2 * math.pi, n + 1)
    r = r0 + (r1 - r0) * th / th[-1]
    c = np.stack([r * np.cos(th), r * np.sin(th)], -1)
    d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.stack([d[:, 1], -d[:, 0]], -1)
    # outward normal (pointing away from the centre)
    sgn = np.sign((nrm * c).sum(1, keepdims=True)); nrm *= sgn
    inner = c - nrm * t / 2; outer = c + nrm * t / 2
    from shapely.geometry import Polygon as P
    poly = P(np.vstack([outer, inner[::-1]])).buffer(0)
    return extrude(poly, x0, x1, 'x', 0.0, maxlen=0.5)


if __name__ == '__main__':
    import time
    t0 = time.time()
    parts, G = build()
    print('built in %.1fs' % (time.time() - t0))
    for n, p in parts.items():
        tri = sum(len(m.idx) // 3 for ms in p.meshes.values() for m in ms)
        bad = [closed_report(m)[:2] for m in p.prims]
        print('%-16s tris %7d prims %2d open %s' % (n, tri, len(p.prims), [b for b in bad if b != (0, 0)]))
    print(BARREL_C, INT_C, FLY_C)


def add_pins(parts, pins):
    """Steel pins on the cylinder: pins = [(tooth, tau, psi)], psi in the cylinder frame."""
    cy = parts['cylinder']
    tmpl = lathe([(0, PIN_ROOT - 0.4), (PIN_R, PIN_ROOT - 0.4), (PIN_R, PIN_TIP - PIN_R)] +
                 [(PIN_R * math.cos(a), PIN_TIP - PIN_R + PIN_R * math.sin(a)) for a in np.linspace(0, math.pi / 2, 6)[1:]],
                 10, axis='y')
    ms = [xfT(tmpl, chain(T(tooth_x(k), 0, 0), Rx(psi))) for k, tau, psi in pins]
    cy.add('steel', mergeT(ms), world=False, collide=False)
    cy.pins = pins
