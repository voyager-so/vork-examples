"""Author the ruined abbey as individual rigid stones and build the vork rigid solver.

Axes: x along the nave (tower at +x, ruined west gable at -x), y up, z across (camera side +z = south).
Every stone is a body. Mortar is a force: gravity is cancelled per stone until its release time
(release buffer), charges are per-stone velocity kicks (kick buffer). See hold.slang.
"""
import argparse, json, math, random, subprocess, time, hashlib
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--part', default='all', help='all | tower | bay (two bays + vault) for pilots')
ap.add_argument('--duration', type=float, default=11.0)
ap.add_argument('--dt', default='1/240')
ap.add_argument('--out', default='.')
ap.add_argument('--no-sim', action='store_true')
args = ap.parse_args()
rnd = random.Random(1187)
OUT = Path(args.out); OUT.mkdir(exist_ok=True)

H = 0.30          # course height
L = 0.60          # block length
T = 0.60          # wall thickness
G = 0.002         # horizontal joint (collision gap)
GV = 0.0006       # bed joint gap
RHO = 2250.0
FRICTION = 0.78
NB, B = 5, 5.4
SUN_ENERGY = 2.5
X0 = -NB * B      # nave runs X0..0
ZW = 4.2          # wall centreline |z|
WALL_H = 9.6
TOW = 9.0         # tower plan
TOWER_COURSES = 84
VR0, VR1, VZC = 5.2, 5.6, 1.3     # vault radii and arc-centre offset
RIB_R0 = 4.9
NV = 20           # voussoirs per side

geometry = {}
bodies = []       # solver rows
meta = []         # dict(pos, tag, half)
materials = {}


def mat_for(geo, half, moss):
    name = f"st_{geo}{'_m' if moss else ''}"
    if name not in materials:
        materials[name] = dict(program='stone', inputs=dict(
            albedo=dict(image='stone_a'), albedo2=dict(image='stone_b'), rough=dict(image='stone_r'),
            normal=dict(image='stone_n'),
            half=[round(h, 4) for h in half], moss=1.0 if moss else 0.0,
            seed=float(int(hashlib.md5(name.encode()).hexdigest()[:4], 16) % 977)))
    return name


def quat_from_matrix(m):
    m = np.asarray(m, float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, .25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, .25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, .25 * s, (m[1, 0] - m[0, 1]) / s]
    n = math.sqrt(sum(c * c for c in q))
    return [c / n for c in q]


def add_box(size, pos, tag, yaw=0.0, moss=False):
    """size is world [x,y,z] before yaw."""
    sz = [round(v, 4) for v in size]
    key = 'b_' + '_'.join(str(round(v * 1000)) for v in sz)
    if key not in geometry:
        geometry[key] = dict(std='rounded_box', size=sz, radius=min(0.014, min(sz) * .2), segments=2)
    b = dict(geometry=key, materials=[mat_for(key, [v / 2 for v in sz], moss)], shape=dict(type='box', size=sz),
             translation=[round(v, 5) for v in pos], mass=round(RHO * sz[0] * sz[1] * sz[2], 2), friction=FRICTION)
    if yaw:
        b['rotation'] = [0, round(math.sin(yaw / 2), 6), 0, round(math.cos(yaw / 2), 6)]
    bodies.append(b); meta.append(dict(pos=list(pos), tag=tag))


def poly_area_centroid(p):
    a = cx = cy = 0
    for i in range(len(p)):
        x0, y0 = p[i]; x1, y1 = p[(i + 1) % len(p)]
        c = x0 * y1 - x1 * y0; a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
    a /= 2
    return a, cx / (6 * a), cy / (6 * a)


def canon(loc):
    """Rotate a centred CCW outline so its longest edge runs along +u; returns (outline, angle)."""
    n = len(loc); best = None
    for i in range(n):
        e = (loc[(i + 1) % n][0] - loc[i][0], loc[(i + 1) % n][1] - loc[i][1])
        ln = math.hypot(*e)
        if best is None or ln > best[0] + 1e-7: best = (ln, i, math.atan2(e[1], e[0]))
    _, i0, th = best
    c, s_ = math.cos(-th), math.sin(-th)
    rot = [(u * c - v * s_, u * s_ + v * c) for u, v in loc]
    rot = rot[i0:] + rot[:i0]
    return [(round(u, 4) + 0.0, round(v, 4) + 0.0) for u, v in rot], th


def add_prism(outline, depth, origin, ex, ey, ez, tag, moss=False):
    """Convex outline (plane coords) extruded +-depth/2 along ez. origin is the plane origin in world;
    ex, ey, ez are world unit vectors of the plane axes and extrusion axis (right-handed).
    Congruent and mirrored stones share one geometry: the outline is put in a canonical frame and the
    difference goes into the body rotation (fewer pieces nodes, smaller take footer)."""
    a, cx, cy = poly_area_centroid(outline)
    if a < 0:
        outline = outline[::-1]; a = -a
    loc = [(u - cx, v - cy) for u, v in outline]
    ex, ey, ez = np.array(ex, float), np.array(ey, float), np.array(ez, float)
    pos = [origin[i] + cx * ex[i] + cy * ey[i] for i in range(3)]
    c1, th1 = canon(loc)
    mir = [(u, -v) for u, v in loc][::-1]
    c2, th2 = canon(mir)
    if c2 < c1:
        loc, th = c2, th2; ey, ez = -ey, -ez
    else:
        loc, th = c1, th1
    ex2 = math.cos(th) * ex + math.sin(th) * ey
    ey2 = -math.sin(th) * ex + math.cos(th) * ey
    key = 'p_' + hashlib.md5(json.dumps([loc, round(depth, 4)]).encode()).hexdigest()[:10]
    if key not in geometry:
        geometry[key] = dict(std='extrude', outline=[list(p) for p in loc], depth=round(depth, 4),
                             bevel_depth=0.012, bevel_resolution=2)
    verts = [[u, v, s * depth / 2] for u, v in loc for s in (-1, 1)]
    m = np.array([ex2, ey2, ez], float).T
    us = [u for u, _ in loc]; vs = [v for _, v in loc]
    half = [max(abs(u) for u in us), max(abs(v) for v in vs), depth / 2]
    b = dict(geometry=key, materials=[mat_for(key, half, moss)], shape=dict(type='convex_hull', vertices=verts),
             translation=[round(v, 5) for v in pos], mass=round(RHO * a * depth, 2), friction=FRICTION)
    q = quat_from_matrix(m)
    if abs(q[3]) < 0.999999:
        b['rotation'] = [round(c, 7) for c in q]
    bodies.append(b); meta.append(dict(pos=pos, tag=tag))


# ---------------------------------------------------------------- walls
def arch_w(a, sill, spring):
    """Half-opening of a pointed (equilateral) window at height y, or None outside it."""
    apex = spring + a * math.sqrt(3)
    def w(y):
        if y < sill - 1e-6 or y > apex + H: return None
        if y <= spring: return a
        h = y - spring
        return max(0.004, math.sqrt(max(0, 4 * a * a - h * h)) - a)
    return w, apex


def lay_course(u0, u1, k, phase, holes, emit, minlen=0.2, edges=None):
    """One course of a wall in plane coords (u along wall, y up). holes: list of (centre, w(y)).
    edges: optional (lo(y), hi(y)) clipping functions (gables, broken tops). emit(lb, lt, rb, rt, y0, y1)."""
    y0, y1 = k * H, (k + 1) * H
    joints = [u0]
    n = math.ceil((u0 - phase) / L - 1e-9)
    u = phase + n * L
    while u < u1 - 1e-9:
        if u > u0 + 1e-9: joints.append(u)
        u += L
    joints.append(u1)
    pieces = [[joints[i], joints[i], joints[i + 1], joints[i + 1]] for i in range(len(joints) - 1)]  # lb, lt, rb, rt
    cuts = []
    for c, w in holes:
        wb, wt = w(y0 + 1e-4), w(y1 - 1e-4)
        if wb is None and wt is None: continue
        if wb is None: wb = wt
        if wt is None: wt = 0.004
        cuts.append((c - wb, c - wt, c + wb, c + wt))
    if edges:
        lo, hi = edges
        cuts.append((-1e9, -1e9, lo(y0), lo(y1)))
        cuts.append((hi(y0), hi(y1), 1e9, 1e9))
    for hab, hat, hbb, hbt in cuts:
        nxt = []
        for lb, lt, rb, rt in pieces:
            if max(rb, rt) <= min(hab, hat) + 1e-9 or min(lb, lt) >= max(hbb, hbt) - 1e-9:
                nxt.append([lb, lt, rb, rt]); continue
            left = [lb, lt, min(rb, hab), min(rt, hat)]
            right = [max(lb, hbb), max(lt, hbt), rb, rt]
            for p in (left, right):
                if p[2] - p[0] > 0.02 and p[3] - p[1] > 0.02: nxt.append(p)
        pieces = nxt
    pieces.sort()
    # merge slivers into a neighbour sharing a vertical joint
    merged = []
    for p in pieces:
        mean = (p[2] - p[0] + p[3] - p[1]) / 2
        if merged and abs(merged[-1][2] - p[0]) < 1e-6 and abs(merged[-1][3] - p[1]) < 1e-6:
            q = merged[-1]; qmean = (q[2] - q[0] + q[3] - q[1]) / 2
            if mean < minlen or qmean < minlen:
                q[2], q[3] = p[2], p[3]; continue
        merged.append(p)
    for lb, lt, rb, rt in merged:
        if (rb - lb + rt - lt) / 2 < 0.09: continue
        emit(lb + G / 2, lt + G / 2, rb - G / 2, rt - G / 2, y0 + GV / 2, y1 - GV / 2)


def wall(axis, fixed, u0, u1, k0, k1, holes, tag, phase_fn=None, range_fn=None, edges=None, thick=T, moss_below=7):
    """axis 'x': u = world x, wall at z = fixed. axis 'z': u = world z, wall at x = fixed."""
    for k in range(k0, k1):
        a, b = range_fn(k) if range_fn else (u0, u1)
        phase = phase_fn(k) if phase_fn else (0.0 if k % 2 == 0 else L / 2)
        moss = k < moss_below and rnd.random() < (0.75 - 0.09 * k)

        def emit(lb, lt, rb, rt, y0, y1):
            if abs(lb - lt) < 1e-6 and abs(rb - rt) < 1e-6:
                ln, c = rb - lb, (lb + rb) / 2
                if axis == 'x': add_box([ln, y1 - y0, thick], [c, (y0 + y1) / 2, fixed], tag, moss=moss)
                else: add_box([thick, y1 - y0, ln], [fixed, (y0 + y1) / 2, c], tag, moss=moss)
            else:
                out = [(lb, y0), (rb, y0), (rt, y1), (lt, y1)]
                if axis == 'x': add_prism(out, thick, [0, 0, fixed], [1, 0, 0], [0, 1, 0], [0, 0, 1], tag, moss)
                else: add_prism(out, thick, [fixed, 0, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0], tag, moss)
        lay_course(a, b, k, phase, holes, emit, edges=edges(k) if edges else None)


def mullion(axis, fixed, c, sill, top, tag):
    k = round(sill / H)
    y = sill
    while y < top - 0.05:
        h = min(0.6, top - y)
        sz = [0.2, h - GV, 0.26] if axis == 'x' else [0.26, h - GV, 0.2]
        pos = [c, y + h / 2, fixed] if axis == 'x' else [fixed, y + h / 2, c]
        add_box(sz, pos, tag); y += h


# ---------------------------------------------------------------- nave
def nave(bays):
    xa, xb = X0 + bays[0] * B, X0 + (bays[-1] + 1) * B
    w_win, win_apex = arch_w(0.9, 2.4, 7.5)
    for side in (1, -1):
        holes = [(X0 + (i + .5) * B, w_win) for i in bays]
        # ruined west bay: the wall top is broken down toward the gable
        def edges(k, side=side):
            if 0 not in bays: return None
            top_missing = (k * H - 6.3) * (1.5 if side > 0 else 1.05) + 0.6 * math.sin(k * 1.7 + side)
            lo = X0 + max(0.0, top_missing) if k * H > 6.0 else -1e9
            return (lambda y: lo, lambda y: 1e9)
        wall('x', side * ZW, xa, xb, 0, round(WALL_H / H), holes, f'wall', edges=edges)
        for i in bays:
            mullion('x', side * ZW, X0 + (i + .5) * B, 2.4, 7.5 + 1.38, 'mullion')
        # interior pilasters carrying the ribs, exterior buttresses
        for i in range(bays[0], bays[-1] + 2):
            xbn = X0 + i * B
            if 1 <= i <= NB - 1:
                for k in range(round(WALL_H / H)):
                    add_box([L - G, H - GV, 0.3 - G], [xbn, (k + .5) * H, side * (ZW - T / 2 - 0.15)], 'pilaster', moss=k < 3)
            for k in range(30):
                y = (k + .5) * H
                depth = 1.5 if k < 14 else (1.05 if k < 24 else 0.6)
                zc = side * (ZW + T / 2 + depth / 2 + G)
                if k % 2 == 0:
                    for s in (-1, 1):
                        add_box([0.9 - G, H - GV, depth / 2 - G], [xbn, y, zc + s * depth / 4], 'buttress', moss=k < 5)
                else:
                    for s in (-1, 1):
                        add_box([0.45 - G, H - GV, depth - G], [xbn + s * 0.225, y, zc], 'buttress', moss=k < 5)
    # pointed barrel vault with thicker rib rings at the bay lines
    yc = WALL_H + 0.0012
    phi_max = math.acos(VZC / VR0)
    dphi = phi_max / NV
    eps = 0.00022
    ribs = [X0 + i * B for i in range(1, NB) if bays[0] <= i <= bays[-1] + 1 and xa < X0 + i * B < xb + 1e-6]
    segs = []   # (x0, x1, is_rib)
    cur = xa
    for xr in ribs:
        if xr - .3 > cur: segs.append((cur, xr - .3, False))
        if xr + .3 <= xb + 1e-9: segs.append((xr - .3, xr + .3, True))
        cur = xr + .3
    if cur < xb: segs.append((cur, xb, False))
    for side in (1, -1):
        for j in range(NV):
            p0, p1 = j * dphi + eps, (j + 1) * dphi - eps
            for (s0, s1, is_rib) in segs:
                r0 = RIB_R0 if is_rib else VR0
                # cross-section in (zz, y) with zz = side*z measured from the arc centre at zz=-VZC
                pts = [(-VZC + r * math.cos(p), r * math.sin(p)) for r, p in ((r0, p0), (VR1, p0), (VR1, p1), (r0, p1))]
                pts = clip_min_u(pts, 0.0015)
                if len(pts) < 3 or abs(poly_area_centroid(pts)[0]) < 0.01: continue
                # stones along x
                if is_rib:
                    xs = [(s0, s1)]
                else:
                    ph = s0 if j % 2 == 0 else s0 - L / 2
                    cutsx = [s0]; u = ph + L
                    while u < s1 - 1e-9:
                        if u > s0 + 1e-9: cutsx.append(u)
                        u += L
                    cutsx.append(s1)
                    xs = [(cutsx[i], cutsx[i + 1]) for i in range(len(cutsx) - 1)]
                for (a, b) in xs:
                    xm = (a + b) / 2
                    # ruined west bay: vault already fallen, ragged edge
                    if xm < X0 + 4.6 + 1.3 * math.sin(j * 0.9 + side) + (0.5 if j > 14 else 0): continue
                    ex = [0, 0, float(side)]; ey = [0, 1, 0]
                    ez = [-1.0 * side, 0, 0] if side > 0 else [1.0, 0, 0]
                    ez = list(np.cross(ex, ey))
                    add_prism(pts, (b - a) - G, [xm, yc, 0], ex, ey, ez, 'rib' if is_rib else 'vault')


def clip_min_u(pts, umin):
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        ina, inb = a[0] >= umin, b[0] >= umin
        if ina: out.append(a)
        if ina != inb:
            t = (umin - a[0]) / (b[0] - a[0]); out.append((umin, a[1] + t * (b[1] - a[1])))
    return out


def gable():
    w_big, apex = arch_w(1.5, 3.0, 7.8)
    w_door, _ = arch_w(0.75, 0.0, 1.5)
    top = 15.4
    def edges(k):
        def hw(y): return 4.5 if y <= WALL_H else max(0.0, 4.5 * (1 - (y - WALL_H) / (top - WALL_H)))
        # broken gable top, stepped down on one shoulder
        def lo(y): return -hw(y) if y < 11.2 else max(-hw(y), -0.6 + (y - 11.2) * 1.1)
        def hi(y): return hw(y) if y < 12.9 else min(hw(y), -0.2)
        return (lo, hi)
    wall('z', X0 - T / 2 - G, -4.5, 4.5, 0, round(13.8 / H), [(0.0, w_big)], 'gable', edges=edges)
    for c in (-0.5, 0.5):
        mullion('z', X0 - T / 2 - G, c, 3.0, 7.8 + 1.5, 'mullion_g')


def tower():
    n0 = len(bodies)
    tower_core()
    for b_, m_ in zip(bodies[n0:], meta[n0:]):
        b_['translation'][0] = round(b_['translation'][0] + 0.004, 5); m_['pos'][0] += 0.004


def tower_core():
    w_arch, _ = arch_w(2.4, 0.0, 6.0)
    w_low, _ = arch_w(0.45, 3.0, 6.0)
    w_bel, _ = arch_w(0.6, 18.0, 21.3)
    w_mid, _ = arch_w(0.3, 11.4, 13.8)
    zc = TOW / 2 - T / 2
    def rx(k): return (0.0, TOW) if k % 2 == 0 else (T, TOW - T)
    def rz(k): return (-(TOW / 2 - T), TOW / 2 - T) if k % 2 == 0 else (-TOW / 2, TOW / 2)
    def px(k): return 0.0 if k % 2 == 0 else L / 2
    def pz(k): return (-(TOW / 2 - T)) if k % 2 == 0 else (-TOW / 2 + L / 2)
    K = TOWER_COURSES
    def battlement(k):
        if k < K - 2: return None
        return 'merlon'
    for side in (1, -1):
        holes = [(TOW / 2, w_low), (TOW / 2 - 1.5, w_bel), (TOW / 2 + 1.5, w_bel), (TOW / 2, w_mid)]
        wall('x', side * zc, 0, TOW, 0, K - 2, holes, 'tower', phase_fn=px, range_fn=rx, moss_below=5)
    wall('z', T / 2, 0, 0, 0, K - 2, [(0.0, w_arch), (-1.5, w_bel), (1.5, w_bel)], 'tower', phase_fn=pz, range_fn=rz, moss_below=5)
    wall('z', TOW - T / 2, 0, 0, 0, K - 2, [(0.0, w_low), (-1.5, w_bel), (1.5, w_bel), (0.0, w_mid)], 'tower', phase_fn=pz, range_fn=rz, moss_below=5)
    # crenellated parapet: two more courses with gaps
    for k in (K - 2, K - 1):
        y = (k + .5) * H
        for n in range(15):
            if n % 2 == 1: continue
            u = n * L + L / 2
            for side in (1, -1):
                add_box([L - G, H - GV, T], [u, y, side * zc], 'tower')
        for n in range(1, 14):
            if n % 2 == 1: continue
            u = -TOW / 2 + n * L + L / 2
            add_box([T, H - GV, L - G], [T / 2, y, u], 'tower')
            add_box([T, H - GV, L - G], [TOW - T / 2, y, u], 'tower')
    for c in (-1.5, 1.5):
        for side in (1, -1):
            mullion('x', side * zc, TOW / 2 + c, 18.0, 21.3 + 0.9, 'tower')


def rubble():
    placed = []
    tries = 0
    while len(placed) < 170 and tries < 400000:
        tries += 1
        if rnd.random() < 0.6:
            x, z = rnd.uniform(X0 + 0.6, X0 + 5.6), rnd.uniform(-2.9, 2.9)
        else:
            x, z = rnd.uniform(X0 - 10, X0 + 8), rnd.choice([-1, 1]) * rnd.uniform(6.6, 13.5)
        if any((x - a) ** 2 + (z - b) ** 2 < 1.02 ** 2 for a, b in placed): continue
        placed.append((x, z))
        sz = rnd.choice([[L - G, H - GV, T], [L - G, H - GV, T], [0.3 - G, H - GV, T], [0.45 - G, H - GV, 0.75 - G]])
        add_box(sz, [x, sz[1] / 2 + 0.0008, z], 'rubble', yaw=rnd.uniform(0, math.pi), moss=True)


part = args.part
if part == 'all':
    nave(list(range(NB))); gable(); tower(); rubble()
elif part == 'tower':
    tower()
elif part == 'bay':
    nave([2, 3])
N = len(bodies)
P = np.array([m['pos'] for m in meta]); tags = np.array([m['tag'] for m in meta])

# ---------------------------------------------------------------- demolition schedule
NEVER = 1e6
release = np.full(N, NEVER)
kick = np.zeros((N, 4)); kick[:, 3] = NEVER
T_TOWER = 1.5
CUT_X = 6.3
NAVE_T = {4: 2.1, 3: 2.7, 2: 3.3, 1: 3.9}       # rib line i (x = X0 + i*B) -> charge time, east to west
WAVE = 110.0
events = []       # for sound and dust: (time, [x,y,z], strength)
jit = np.array([[rnd.uniform(-1, 1) for _ in range(3)] for _ in range(N)])

is_tower = tags == 'tower'
if is_tower.any():
    # felling cut: a wedge through the west 60% of the base, so the centre of mass overhangs the hinge
    cut = is_tower & (P[:, 0] < CUT_X) & (P[:, 1] < 3.9 - 3.0 * P[:, 0] / CUT_X)
    out = np.zeros((N, 3))
    out[:, 2] = np.sign(P[:, 2]) * np.where(np.abs(P[:, 2]) > 3.6, 1.0, 0.25)
    out[:, 0] = np.where(P[:, 0] < 0.7, -0.9, -0.15)
    v = out * 7.5 + jit * 1.6; v[:, 1] = np.abs(jit[:, 1]) * 1.5 + 0.6
    kick[cut, :3] = v[cut]; kick[cut, 3] = T_TOWER + 0.004 * rnd.random()
    release[cut] = T_TOWER
    for z in (-4.2, 4.2): events.append((T_TOWER, [1.5, 1.2, z], 1.0))
    events.append((T_TOWER, [0.0, 1.2, 0.0], 0.8))

nave_tags = np.isin(tags, ['wall', 'vault', 'rib', 'pilaster', 'buttress', 'mullion'])
for i, tc in NAVE_T.items():
    xb = X0 + i * B
    # each charge frees the bay to its east and (for the last) the ruined west bays
    lo, hi = (xb - 0.31, xb + B - 0.31)
    if i == 1: lo = X0 - 1
    if i == 4: hi = 0.5
    sel = nave_tags & (P[:, 0] >= lo) & (P[:, 0] < hi) & (release > 1e5)
    for side in (1, -1):
        c0 = np.array([xb, 0.6, side * ZW])
        d = np.linalg.norm(P - c0, axis=1)
        s2 = sel & (P[:, 2] * side >= 0)
        release[s2] = np.minimum(release[s2], tc + 0.22 + d[s2] / WAVE)
        # shot holes in the pier: wall and pilaster go inward, buttress foot goes outward
        near = (np.abs(P[:, 0] - xb) < 1.75) & (P[:, 1] < 2.1) & (P[:, 2] * side > 0)
        w = nave_tags & near & np.isin(tags, ['wall', 'pilaster'])
        v = np.zeros((N, 3)); v[:, 2] = -side * 6.5; v += jit * 1.5; v[:, 1] = np.abs(jit[:, 1]) * 1.2 + 0.4
        kick[w, :3] = v[w]; kick[w, 3] = tc
        release[w] = np.minimum(release[w], tc)
        bt = nave_tags & near & (tags == 'buttress') & (P[:, 1] < 1.5)
        v = np.zeros((N, 3)); v[:, 2] = side * 5.5; v += jit * 1.3; v[:, 1] = np.abs(jit[:, 1]) * 1.0 + 0.3
        kick[bt, :3] = v[bt]; kick[bt, 3] = tc
        release[bt] = np.minimum(release[bt], tc)
        events.append((tc, [xb, 1.0, side * ZW], 0.7))
# the loose rubble on the ground is never held
release[tags == 'rubble'] = 0.0

# ---------------------------------------------------------------- the tower's fall
# vork has no joints or cohesion, and a dry-stacked hollow tower unzips instead of toppling (pilot 1), while
# stiff pairwise bond springs made it stand and buzz (pilot 2). So the mortared tower is modelled the way an
# engineer would: until the mortar fails it is one rigid mass rotating about the hinge left by the felling cut.
# theta(t) is integrated here from the real mass distribution; in hold.slang each stone is tied to its place in
# that rotating frame by a capped spring, and the tie fades out as the lean passes 28-48 degrees. From there on
# it is 4,000 loose stones with the velocity of a falling tower.
HINGE = np.array([CUT_X, 0.45])
home = np.zeros((N, 4))
home[:, :3] = P
guided = is_tower & (kick[:, 3] > 1e5)
home[guided, 3] = 1.0
dt_s = eval(args.dt)
nt = int(round(args.duration / dt_s)) + 2
theta_tab = np.zeros((nt, 4))
T_LEAN = T_TOWER + 0.30
if guided.any():
    mass_all = np.array([b['mass'] for b in bodies])
    mg = mass_all[guided]; rg = P[guided][:, :2] - HINGE
    I_h = float((mg * (rg ** 2).sum(1)).sum()); M_t = float(mg.sum()); rc = (mg[:, None] * rg).sum(0) / M_t
    def alpha(th):
        # torque of gravity about the hinge for a lean th toward -x
        xh = rc[0] * math.cos(th) - rc[1] * math.sin(th)
        return -9.81 * M_t * xh / I_h
    th = om = 0.0
    k0 = int(round(T_LEAN / dt_s))
    for k in range(k0, nt):
        w_ = 1.0 - min(1.0, max(0.0, (th - math.radians(32)) / math.radians(20))); w_ = w_ * w_ * (3 - 2 * w_)
        theta_tab[k] = [th, om, alpha(th), w_]
        # semi-implicit Euler at the solver step, like the solver itself
        om += alpha(th) * dt_s; th += om * dt_s
        th = min(th, math.radians(80))
    release[guided] = T_LEAN
    t28 = next((k * dt_s for k in range(nt) if theta_tab[k, 0] > math.radians(28)), None)
    t48 = next((k * dt_s for k in range(nt) if theta_tab[k, 0] > math.radians(48)), None)
    print('tower: guided stones', int(guided.sum()), 'mass t', round(M_t / 1000), 'com from hinge', np.round(rc, 2),
          'lean 28 deg at', t28, '48 deg at', t48, flush=True)

# ---------------------------------------------------------------- scene
scene = dict(version=2, nodes=[], geometry=geometry, materials=materials, images={}, buffers={}, programs={},
             render=dict(resolution=[1920, 1080], fps=24, duration=args.duration, camera='wide',
                         motion_blur=dict(shutter=0.5)))
scene['images'] = {
    'stone_a': dict(file='tex/rough_concrete_diff_2k.jpg'),
    'stone_b': dict(file='tex/sandstone_cracks_diff_2k.jpg'),
    'stone_r': dict(file='tex/rough_concrete_rough_2k.jpg', color_space='Non-Color'),
    'stone_n': dict(file='tex/rough_concrete_nor_gl_2k.jpg', color_space='Non-Color'),
    'grass': dict(file='tex/sparse_grass_diff_2k.jpg'),
    'sky': dict(file='tex/lilienstein_4k.hdr'),
}
scene['programs']['stone'] = dict(source=Path('stone_stub.slang').read_text())
scene['programs']['field'] = dict(source=Path('field.slang').read_text())
scene['programs']['hold'] = dict(source=Path('hold.slang').read_text())
scene['materials']['field'] = dict(program='field', inputs=dict(albedo=dict(image='grass')))
scene['buffers']['release'] = dict(type='f32', data=[round(float(v), 4) for v in release])
scene['buffers']['kick'] = dict(type='vec4', data=[[round(float(c), 3) for c in row] for row in kick])
scene['buffers']['home'] = dict(type='vec4', data=np.round(home, 4).tolist())
scene['buffers']['lean'] = dict(type='vec4', data=np.round(theta_tab, 6).tolist())
nodes = scene['nodes']
nodes.append(dict(type='mesh', name='ground', geometry=dict(std='box', size=[900, 1.0, 900]), translation=[0, -0.5, 0],
                  materials=['field']))
SUN_AZ, SUN_EL = math.radians(145), math.radians(21)   # world azimuth atan2(z,x) of the sun
SUN_YAW = math.radians(36) - SUN_AZ
nodes.append(dict(type='light', name='sky', shape='environment', energy=1.0, rotation=dict(euler=[0, SUN_YAW, 0]),
                  material=dict(program='std/environment_image', inputs=dict(image=dict(image='sky')))))


sd = [math.cos(SUN_EL) * math.cos(SUN_AZ), math.sin(SUN_EL), math.cos(SUN_EL) * math.sin(SUN_AZ)]
nodes.append(dict(type='light', name='sun', shape='sun', translation=[200 * c for c in sd], target=[0, 0, 0],
                  energy=SUN_ENERGY, color=[1.0, 0.86, 0.68], angle=0.0093))


def camera(n, p, t, lens, stop):
    nodes.append(dict(type='camera', name=n, translation=p, target=t, material=dict(program='std/camera', inputs=dict(
        lens=lens, use_dof=True, aperture_fstop=stop, focus_distance=round(math.dist(p, t), 3)))))


camera('wide', [-10.0, 1.7, 150.0], [-10.0, 12.5, 0.0], 75, 8)
camera('low', [X0 + 1.5, 0.55, 1.1], [-8.0, 7.2, -0.2], 24, 5.6)
camera('up', [-13.5 + 0.9, 0.5, 0.6], [-13.5 + 2.3, 14.0, 0.0], 18, 5.6)
camera('three', [-52.0, 6.0, 44.0], [-6.0, 8.0, 0.0], 40, 8)

opts = dict(name='abbey', body=bodies, dt=args.dt,
            collider=[dict(node='ground', shape=dict(type='box', size=[900, 1.0, 900]), friction=0.9)],
            force=dict(program='hold', inputs={'release': {'buffer': 'release'}, 'kick': {'buffer': 'kick'},
                                            'home': {'buffer': 'home'}, 'lean': {'buffer': 'lean'},
                                            'hinge_x': float(HINGE[0]), 'hinge_y': float(HINGE[1]), 'inv_dt': 1.0 / dt_s}))
counts = {t: int((tags == t).sum()) for t in sorted(set(tags))}
print('bodies', N, counts, 'geometries', len(geometry), 'materials', len(materials), flush=True)
(OUT / 'events.json').write_text(json.dumps(dict(events=events, tower_t=T_TOWER, nave_t=NAVE_T)))
np.save(OUT / 'body_pos0.npy', P.astype(np.float32))
(OUT / 'body_tags.json').write_text(json.dumps(list(map(str, tags))))
req = OUT / 'request.json'
req.write_text(json.dumps(dict(scene=scene, options=opts), separators=(',', ':')))
if args.no_sim:
    raise SystemExit
t0 = time.monotonic()
subprocess.run(['vork', 'sim', 'rigid', str(req), '--output', str(OUT / 'reply.json')], check=True)
d = json.loads((OUT / 'reply.json').read_text())
(OUT / 'live.json').write_text(json.dumps(d['scene'], separators=(',', ':')))
(OUT / 'pieces.json').write_text(json.dumps([p['node'] for p in d['result']['added']['pieces']]))
for old in OUT.glob('reply.json.buffers.*.bin'):
    if old.name not in json.dumps(d['scene'].get('buffers', {})): old.unlink()
(OUT / 'reply.json').unlink()
chk = subprocess.run(['vork', 'check', str(OUT / 'live.json'), '--profile', 'std/path'], capture_output=True, text=True)
print('vork check:', (chk.stdout + chk.stderr).strip().splitlines()[-1][:300], flush=True)
print('built in', round(time.monotonic() - t0, 2), 's; pieces nodes', len(d['result']['added']['pieces']), flush=True)
