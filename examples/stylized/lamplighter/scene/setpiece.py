"""The alley set: cobbles, brick walls, the street lamp, the drainpipe, crates, puddles, washing line, far street.

Coordinates: metres, Y up. The alley runs along -Z; walls at x = +-WALL_X. Everything here is static.
Exports build(blob, tex) -> (geometry, materials, images, nodes, info) dict pieces for the scene.
"""
import math
import numpy as np
from mesh import (Mesh, merge, T, S, Rx, Ry, Rz, chain, revolve, tube, box, rounded_box, sphere, superellipsoid,
                  torus, quad, recompute_normals, weld, grid_surface)
from noise import Noise3

WALL_X = 1.7
Z_NEAR, Z_FAR = 6.0, -26.0
LAMP = np.array([-1.0, 0.0, -3.0])        # lamp post foot
LAMP_H = 3.62                              # bottom of the lantern
PIPE = np.array([-WALL_X + 0.075, 0.0, -3.35])  # drainpipe axis (x, z)
PIPE_R = 0.045
CRATE = 0.46                               # crate edge
CRATE_POS = np.array([-0.18, 0.0, -2.45])  # stack position (bottom crate centre on ground)
COBBLE_TOP = 0.026                         # mean top height of cobbles
BAR_Y, BAR_HALF, BAR_R = 3.3, 0.42, 0.016   # the lamp's ladder bar: height, half length along x, radius
ARM_R = 0.007                              # the four arms from the capital up to the lantern's corners
LANTERN_HB, LANTERN_HT, LANTERN_H = 0.12, 0.18, 0.5   # lantern half width at the bottom and top, height
LANTERN_FRAME_R = 0.012                    # radius of the lantern's frame bars (the corner posts are 0.011)

rng = np.random.default_rng(7)
N3 = Noise3(3)


def quat_from_mat(m):
    m = np.asarray(m)[:3, :3]
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s; y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def yaw_quat(a):
    return np.array([0, math.sin(a / 2), 0, math.cos(a / 2)])


def srgb(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------ cobbles
def cobble_variant(seed, hx=0.058, hz=0.047, h=0.034):
    m = superellipsoid((hx, h, hz), e=0.42, segs=40, rings=24)
    p = m.p.astype(np.float64)
    nz = Noise3(100 + seed)
    d = nz.fbm(p * 18.0, octaves=4) * 0.006 + nz.fbm(p * 60.0, octaves=3) * 0.0012
    # flatten the bottom so stones sit; dome top
    top = p[:, 1] > 0
    p[top, 1] *= 0.75
    nrm = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-9)
    p += nrm * d[:, None]
    m.p = p.astype(np.float32)
    m = recompute_normals(m)
    m.uv = (p[:, [0, 2]] * 4.0 + seed * 0.37).astype(np.float32)
    return m


def cobbles():
    """Rows across the alley, running bond, jittered. Returns variant meshes and instance columns per variant."""
    nvar = 6
    variants = [cobble_variant(s) for s in range(nvar)]
    cols = {k: {"T": [], "R": [], "S": [], "C": [], "RO": []} for k in range(nvar)}
    z = Z_NEAR
    row = 0
    tops = []
    while z > Z_FAR:
        dz = 0.098 + rng.uniform(-0.006, 0.006)
        x = -WALL_X + 0.03 + (0.06 if row % 2 else 0.0)
        while x < WALL_X - 0.03:
            dx = 0.12 + rng.uniform(-0.012, 0.012)
            cx = x + dx / 2 + rng.uniform(-0.004, 0.004); cz = z - dz / 2 + rng.uniform(-0.004, 0.004)
            sx = dx / 0.124 * rng.uniform(0.93, 1.0); sz = dz / 0.102 * rng.uniform(0.92, 1.0)
            sy = rng.uniform(0.85, 1.12)
            k = int(rng.integers(nvar))
            # gentle crown of the alley: centre higher, gutters lower; worn stones near the middle
            crown = 0.012 * (1 - (cx / WALL_X) ** 2)
            ty = -0.006 + crown + rng.uniform(-0.003, 0.003)
            yaw = rng.uniform(-0.12, 0.12)
            tilt = Rx(rng.uniform(-0.05, 0.05)) @ Rz(rng.uniform(-0.05, 0.05)) @ Ry(yaw)
            q = quat_from_mat(tilt)
            # colour: grey granite with warm/cool variation, a few dark and a few pale
            base = np.array([0.105, 0.1, 0.095]) * rng.uniform(0.7, 1.35)
            hue = rng.normal(0, 1)
            base = base * (1 + 0.08 * hue * np.array([1, 0.2, -0.8]))
            if rng.random() < 0.06:
                base *= 0.6
            if rng.random() < 0.05:
                base *= 1.5
            # moss creeping out from the walls, damp darker gutters
            mw = float(np.clip((abs(cx) - 1.25) / 0.4, 0, 1)) * (0.5 + 0.5 * N3.fbm(np.array([[cx * 3, 0, cz * 3]]), 3)[0])
            base = base * (1 - 0.6 * mw) + np.array([0.035, 0.05, 0.018]) * 0.6 * mw
            cols[k]["T"].append([cx, ty, cz]); cols[k]["R"].append(q); cols[k]["S"].append([sx, sy, sz])
            cols[k]["C"].append(base); cols[k]["RO"].append(rng.uniform(0.32, 0.6))
            tops.append((cx, cz, ty + 0.034 * 0.75 * sy, dx / 2, dz / 2))
            x += dx
        z -= dz
        row += 1
    return variants, cols, np.array(tops)


def ground_height_fn(tops):
    """Analytic-ish ground height under a point: max dome height of the stones near (x, z)."""
    xs = tops[:, 0]; zs = tops[:, 1]

    def h(x, z):
        sel = (np.abs(xs - x) < 0.09) & (np.abs(zs - z) < 0.08)
        best = 0.0
        for cx, cz, ty, hx, hz in tops[sel]:
            u = (x - cx) / hx; v = (z - cz) / hz
            r2 = u * u + v * v
            if r2 < 1:
                best = max(best, ty - 0.012 * r2)
        return best
    return h


# ------------------------------------------------------------------ bricks
def brick_variant(seed):
    m = rounded_box((0.215, 0.065, 0.1), 0.004, seg=1)
    p = m.p.astype(np.float64)
    nz = Noise3(200 + seed)
    d = nz.fbm(p * 30, octaves=3) * 0.0015
    p += m.n * d[:, None]
    m.p = p.astype(np.float32); m = recompute_normals(m)
    m.uv = (m.uv * 3.0 + seed * 0.21).astype(np.float32)
    return m


def facade_openings(side):
    """Rectangles (z0, z1, y0, y1) cut out of each wall for windows and doors."""
    if side < 0:  # left wall (drainpipe, lamp side)
        return [(-6.6, -5.6, 1.4, 2.9), (-6.6, -5.6, 4.4, 5.9), (0.6, 1.5, 1.5, 2.9), (0.6, 1.5, 4.4, 5.8),
                (-10.9, -9.9, 1.5, 3.0), (-10.9, -9.9, 4.4, 5.9), (-15.5, -14.6, 0.0, 2.3), (-19.5, -18.5, 1.5, 3.0)]
    return [(-1.4, -0.4, 0.0, 2.25), (-4.6, -3.6, 1.5, 3.0), (-4.6, -3.6, 4.4, 5.9), (2.0, 3.0, 1.5, 3.0),
            (-8.6, -7.6, 1.5, 3.0), (-8.6, -7.6, 4.4, 5.9), (-13.0, -12.0, 1.5, 3.0), (-17.2, -16.2, 0.0, 2.3)]


def bricks(side, height=7.4):
    nvar = 4
    variants = [brick_variant(s + (0 if side < 0 else 10)) for s in range(nvar)]
    cols = {k: {"T": [], "R": [], "S": [], "C": [], "RO": []} for k in range(nvar)}
    ops = facade_openings(side)
    x0 = side * WALL_X
    course = 0.075
    plinth = 0.42
    y = plinth
    row = 0
    # building segments with different brick tones
    segs = [(Z_NEAR, -2.0, srgb([120, 58, 42])), (-2.0, -12.0, srgb([104, 62, 50])), (-12.0, Z_FAR, srgb([96, 66, 58]))]
    if side > 0:
        segs = [(Z_NEAR, -6.2, srgb([92, 60, 52])), (-6.2, -14.0, srgb([116, 64, 44])), (-14.0, Z_FAR, srgb([100, 70, 60]))]
    while y < height:
        z = Z_NEAR - (0.11 if row % 2 else 0.0)
        while z > Z_FAR:
            L = 0.225
            if row % 6 == 0 and (-12.0 < z < -2.0 if side < 0 else -14.0 < z < -6.2):
                L = 0.1125                          # header course (Flemish-ish) on one building per side
            za, zb = z - L + 0.005, z - 0.005      # brick span (mortar gaps 5 mm each side)
            cy = y + course / 2
            spans = [(za, zb)]
            for (b0, a0, c0, d0) in ops:           # (z0, z1, y0, y1)
                if c0 - 0.06 < cy < d0 + 0.16:
                    lo, hi = b0 - 0.11 - 0.005, a0 + 0.11 + 0.005
                    nxt = []
                    for (s0, s1) in spans:
                        if s1 <= lo or s0 >= hi:
                            nxt.append((s0, s1))
                        else:
                            if s0 < lo:
                                nxt.append((s0, lo))
                            if s1 > hi:
                                nxt.append((hi, s1))
                    spans = nxt
            for (s0, s1) in spans:
                ln = s1 - s0
                if ln < 0.045:
                    continue
                if rng.random() < 0.012 and cy > 0.6:
                    continue                        # a missing brick
                if rng.random() < 0.03:
                    ln *= rng.uniform(0.6, 0.9)     # a broken brick
                cz = (s0 + s1) / 2
                tone = segs[0][2]
                for za_, zb_, tc in segs:
                    if za_ >= cz > zb_:
                        tone = tc
                k = int(rng.integers(nvar))
                c = tone * rng.uniform(0.72, 1.22) * (1 + 0.1 * rng.normal(0, 1) * np.array([1, 0.4, -0.3]))
                if rng.random() < 0.07:
                    c = c * 0.55  # burnt headers
                damp = math.exp(-(cy - plinth) / 0.9) * 0.35
                stain = 0.5 + 0.5 * N3.fbm(np.array([[cz * 0.35, cy * 0.35, side * 3.0]]), 4)[0]
                streak = 0.5 + 0.5 * N3.fbm(np.array([[cz * 2.2, cy * 0.08, side * 7.0 + 1.0]]), 3)[0]
                # rain runs: dark vertical streaks hanging from sills, the gutter line and the pipes
                run = 0.0
                for (b0, a0, c0, d0) in ops:
                    if b0 - 0.1 < cz < a0 + 0.1 and cy < c0:
                        run = max(run, math.exp(-(c0 - cy) / 1.4) * (0.5 + 0.5 * math.sin(cz * 37.0) ** 2))
                if side < 0 and abs(cz - PIPE[2]) < 0.35:
                    run = max(run, 0.6 * math.exp(-abs(cz - PIPE[2]) / 0.15))
                top = math.exp(-(7.4 - cy) / 1.1) * (0.4 + 0.6 * streak)
                salt = math.exp(-(cy - plinth) / 0.35) * max(stain - 0.5, 0) * 1.4
                c = c * (1 - 0.65 * damp) * (0.62 + 0.6 * stain) * (1 - 0.55 * max(streak - 0.5, 0) * 2.0)
                c = c * (1 - 0.45 * run) * (1 - 0.4 * top)
                c = c * (1 - salt) + np.array([0.42, 0.41, 0.38]) * salt
                yaw = rng.uniform(-0.006, 0.006)
                inset = rng.uniform(-0.0015, 0.003)
                q = quat_from_mat(Ry(math.pi / 2 + yaw) @ Rx(rng.uniform(-0.008, 0.008)))
                cols[k]["T"].append([x0 + side * (0.05 + inset), cy, cz]); cols[k]["R"].append(q)
                cols[k]["S"].append([ln / 0.215, rng.uniform(0.92, 1.0), 1.0])
                cols[k]["C"].append(c); cols[k]["RO"].append(rng.uniform(0.62, 0.9))
            z -= L
        y += course
        row += 1
    return variants, cols


def wall_backing(side, height=9.5):
    """Mortar plane just behind the brick faces, plus the stone plinth and openings' reveals."""
    x = side * (WALL_X - 0.004 * 0) - side * 0.0
    xm = side * WALL_X
    ms = []
    # mortar: a plane at the wall line, set 9 mm behind the brick faces
    xp = xm - side * 0.0  # brick faces at xm - side*0.0 ... bricks are centred 5 cm into the wall; their faces at xm
    mort = quad([xm + side * 0.006, 0.4, Z_NEAR], [xm + side * 0.006, 0.4, Z_FAR], [xm + side * 0.006, height, Z_FAR],
                [xm + side * 0.006, height, Z_NEAR])
    if np.dot(mort.n[0], [-side, 0, 0]) < 0:
        mort.idx = mort.idx.reshape(-1, 3)[:, ::-1].reshape(-1); mort.n = -mort.n
    mort.uv = np.c_[mort.p[:, 2], mort.p[:, 1]].astype(np.float32)
    ms.append(mort)
    return ms


def plinth(side):
    """Stone plinth blocks along the base of each wall."""
    ms = []
    z = Z_NEAR
    xm = side * WALL_X
    while z > Z_FAR:
        L = rng.uniform(0.5, 0.9)
        b = rounded_box((0.16, 0.4, L - 0.012), 0.012, seg=2)
        b = b.xf(T(xm - side * 0.04, 0.2, z - L / 2))
        c = srgb([88, 86, 82]) * rng.uniform(0.6, 1.0)
        ms.append(b.tint(c).setrough(rng.uniform(0.4, 0.75)))
        z -= L
    return merge(ms)


def surround(z0, z1, y0, y1, side):
    """Dressed stone jambs and lintel around an opening (covers the clipped brick ends)."""
    xm = side * WALL_X
    ms = []
    for (a, b) in ((z0 - 0.11, z0), (z1, z1 + 0.11)):
        yy = max(y0 - 0.06, 0.0)
        h = y1 - yy
        nseg = max(int(round(h / 0.3)), 1)
        for i in range(nseg):
            hy = h / nseg
            st = rounded_box((0.11, hy - 0.006, b - a - 0.004), 0.006, seg=2).xf(T(xm - side * 0.045, yy + hy * (i + 0.5), (a + b) / 2))
            c = srgb([132, 126, 116]) * rng.uniform(0.75, 1.0)
            ms.append(st.tint(c).setrough(rng.uniform(0.55, 0.8)))
    lin = rounded_box((0.12, 0.16, z1 - z0 + 0.22), 0.008, seg=2).xf(T(xm - side * 0.05, y1 + 0.08, (z0 + z1) / 2))
    ms.append(lin.tint(srgb([128, 122, 112]) * rng.uniform(0.8, 1.0)).setrough(0.7))
    return merge(ms)


def window(z0, z1, y0, y1, side, lit=False):
    """Recessed window: reveal, sill, frame and mullions, a dark pane. Returns (frame mesh, glass mesh, sill mesh)."""
    xm = side * WALL_X
    d = 0.16  # reveal depth
    zc = (z0 + z1) / 2; w = z1 - z0; h = y1 - y0
    frame = []
    # reveals (inner walls of the opening)
    for (a, b) in ((z0, z0), (z1, z1)):
        q = quad([xm, y0, a], [xm + side * d, y0, a], [xm + side * d, y1, a], [xm, y1, a])
        frame.append(q)
    frame.append(quad([xm, y1, z0], [xm + side * d, y1, z0], [xm + side * d, y1, z1], [xm, y1, z1]))
    # wooden frame and sashes
    fw = 0.05
    xs = xm + side * (d - 0.03)
    for zz in (z0 + fw / 2, z1 - fw / 2, zc):
        frame.append(box((0.06, h, fw if zz != zc else 0.035)).xf(T(xs, (y0 + y1) / 2, zz)))
    for yy in (y0 + fw / 2, y1 - fw / 2, y0 + h * 0.5, y0 + h * 0.25, y0 + h * 0.75):
        frame.append(box((0.06, fw if yy in (y0 + fw / 2, y1 - fw / 2) else 0.03, w)).xf(T(xs, yy, zc)))
    fr = merge(frame)
    glass = quad([xm + side * (d - 0.02), y0, z0], [xm + side * (d - 0.02), y0, z1],
                 [xm + side * (d - 0.02), y1, z1], [xm + side * (d - 0.02), y1, z0])
    if np.dot(glass.n[0], [-side, 0, 0]) < 0:
        glass.idx = glass.idx.reshape(-1, 3)[:, ::-1].reshape(-1); glass.n = -glass.n
    sill = rounded_box((0.22, 0.06, w + 0.12), 0.01, seg=2).xf(T(xm - side * 0.02, y0 - 0.03, zc))
    # dark room behind the glass (closed box) so the window has depth
    room = box((1.2, h + 0.4, w + 0.4)).xf(T(xm + side * (d + 0.6), (y0 + y1) / 2, zc))
    room.idx = room.idx.reshape(-1, 3)[:, ::-1].reshape(-1); room.n = -room.n
    return fr, glass, sill, room


def door(z0, z1, side, h=2.25):
    xm = side * WALL_X
    zc = (z0 + z1) / 2; w = z1 - z0
    d = 0.2
    parts = []
    # planks
    n = 5
    for i in range(n):
        pz = z0 + (i + 0.5) * w / n
        b = rounded_box((0.045, h - 0.02, w / n - 0.006), 0.006, seg=1).xf(T(xm + side * d, h / 2, pz))
        parts.append(b.tint(srgb([46, 62, 58]) * rng.uniform(0.85, 1.1)).setrough(0.55))
    for yy in (0.35, h - 0.35):
        parts.append(rounded_box((0.03, 0.12, w - 0.08), 0.008, seg=1).xf(T(xm + side * (d - 0.035), yy, zc))
                     .tint(srgb([40, 55, 52])).setrough(0.5))
    for (a, b) in ((z0, z0), (z1, z1)):
        q = quad([xm, 0, a], [xm + side * d, 0, a], [xm + side * d, h, a], [xm, h, a]); parts.append(q.tint(srgb([90, 80, 72])).setrough(0.8))
    parts.append(quad([xm, h, z0], [xm + side * d, h, z0], [xm + side * d, h, z1], [xm, h, z1]).tint(srgb([90, 80, 72])).setrough(0.8))
    # stone step
    step = rounded_box((0.34, 0.14, w + 0.3), 0.02, seg=2).xf(T(xm - side * 0.12, 0.07, zc))
    parts.append(step.tint(srgb([84, 82, 78])).setrough(0.55))
    knob = sphere(0.025, 24, 12).xf(T(xm + side * (d - 0.04), 1.0, z0 + w * 0.82))
    brass = knob
    return merge(parts), brass


# ------------------------------------------------------------------ lamp
def lamp():
    """Victorian cast-iron gas lamp. Returns dict of meshes: iron, glass, mantle, brass, plus key points."""
    x, _, z = LAMP
    iron = []
    # base: stepped plinth, fluted bell
    prof = [(0.0, 0.0), (0.19, 0.0), (0.19, 0.05), (0.165, 0.07), (0.165, 0.11), (0.14, 0.14), (0.12, 0.22),
            (0.105, 0.32), (0.098, 0.42), (0.11, 0.46), (0.11, 0.5), (0.085, 0.54), (0.07, 0.6)]
    base = revolve(prof, segs=96)
    p = base.p.astype(np.float64)
    th = np.arctan2(-p[:, 2], p[:, 0])
    flute = (p[:, 1] > 0.14) & (p[:, 1] < 0.42)
    r = np.hypot(p[:, 0], p[:, 2])
    r2 = r - flute * 0.006 * (0.5 + 0.5 * np.cos(th * 16))
    p[:, 0] *= r2 / np.maximum(r, 1e-9); p[:, 2] *= r2 / np.maximum(r, 1e-9)
    base.p = p.astype(np.float32); base = recompute_normals(base)
    iron.append(base)
    # column with slight taper and rings
    col = revolve([(0.07, 0.6), (0.062, 1.2), (0.055, 2.2), (0.05, 3.0), (0.048, 3.25)], segs=64, sub=4)
    iron.append(col)
    for yy, rr in ((0.62, 0.078), (1.6, 0.066), (3.18, 0.06)):
        iron.append(torus(rr, 0.012, 64, 16).xf(T(0, yy, 0)))
    post = list(iron)      # the round post from the ground to the capital, for the geometry audit
    # ladder bar (cross arm) toward the wall (-x) and the street (+x)
    arm_y = BAR_Y
    iron.append(tube([[-BAR_HALF, arm_y, 0], [BAR_HALF, arm_y, 0]], BAR_R, segs=20))
    for sx in (-1, 1):
        iron.append(sphere(0.026, 24, 12).xf(T(sx * BAR_HALF, arm_y, 0)))
        # scroll brace under the arm
        pts = [[sx * (0.05 + 0.3 * t), arm_y - 0.22 * (1 - t) ** 1.6 - 0.02, 0] for t in np.linspace(0, 1, 24)]
        iron.append(tube(pts, 0.009, segs=12))
    # capital: a fluted cup that narrows to a neck carrying the gas pipe, and four arms up to the lantern's
    # corners. The lantern has a glass floor, so the light falls straight down.
    iron.append(revolve([(0.0, 3.25), (0.06, 3.25), (0.088, 3.33), (0.082, 3.39), (0.05, 3.44), (0.03, 3.48),
                         (0.022, 3.52), (0.0, 3.52)], segs=64, sub=2))
    iron.append(torus(0.024, 0.006, 32, 10).xf(T(0, 3.505, 0)))
    post += iron[-2:]
    arms = []
    for (bx, bz) in ((0.12, 0.12), (-0.12, 0.12), (-0.12, -0.12), (0.12, -0.12)):
        pts = [[bx * (0.25 + 0.75 * t), 3.47 + (LAMP_H - 3.47) * t ** 0.7, bz * (0.25 + 0.75 * t)] for t in np.linspace(0, 1, 14)]
        iron.append(tube(pts, ARM_R, segs=10))
        arms.append(np.asarray(pts) + LAMP)
    # lantern: four-sided, flaring outward towards the top
    hb, ht, H = LANTERN_HB, LANTERN_HT, LANTERN_H
    y0 = LAMP_H; y1 = LAMP_H + H
    corners_b = [(hb, hb), (-hb, hb), (-hb, -hb), (hb, -hb)]
    corners_t = [(ht, ht), (-ht, ht), (-ht, -ht), (ht, -ht)]
    for (bx, bz), (tx, tz) in zip(corners_b, corners_t):
        iron.append(tube([[bx, y0, bz], [tx, y1, tz]], 0.011, segs=12))
    for k in range(4):
        a = corners_b[k]; b = corners_b[(k + 1) % 4]
        iron.append(tube([[a[0], y0, a[1]], [b[0], y0, b[1]]], LANTERN_FRAME_R, segs=12))
        a = corners_t[k]; b = corners_t[(k + 1) % 4]
        iron.append(tube([[a[0], y1, a[1]], [b[0], y1, b[1]]], LANTERN_FRAME_R, segs=12))
    # glass panes (thin-walled), inset slightly
    glass = []
    for k in range(4):
        a, b = corners_b[k], corners_b[(k + 1) % 4]; c, d = corners_t[(k + 1) % 4], corners_t[k]
        sh = 0.97
        q = quad([a[0] * sh, y0 + 0.01, a[1] * sh], [b[0] * sh, y0 + 0.01, b[1] * sh], [c[0] * sh, y1 - 0.01, c[1] * sh], [d[0] * sh, y1 - 0.01, d[1] * sh])
        cen = np.array([0, (y0 + y1) / 2, 0])
        if np.dot(q.n[0], q.p[0] - cen) < 0:
            q.idx = q.idx.reshape(-1, 3)[:, ::-1].reshape(-1); q.n = -q.n
        glass.append(q)
    # glass floor (thin-walled, like the panes)
    fl = quad([-hb * 0.97, y0 + 0.004, -hb * 0.97], [hb * 0.97, y0 + 0.004, -hb * 0.97], [hb * 0.97, y0 + 0.004, hb * 0.97], [-hb * 0.97, y0 + 0.004, hb * 0.97])
    if fl.n[0][1] > 0:
        fl.idx = fl.idx.reshape(-1, 3)[:, ::-1].reshape(-1); fl.n = -fl.n
    glass.append(fl)
    # roof: pyramid with a crown and finial
    roof = revolve([(0.0, y1 + 0.0), (ht * 1.55, y1), (ht * 1.5, y1 + 0.02), (0.06, y1 + 0.17), (0.035, y1 + 0.19),
                    (0.045, y1 + 0.21), (0.0, y1 + 0.215)], segs=4)
    roof = roof.xf(Ry(math.pi / 4))
    roof = weld(roof); roof = recompute_normals(roof)
    iron.append(roof)
    iron.append(revolve([(0.0, y1 + 0.2), (0.025, y1 + 0.21), (0.03, y1 + 0.25), (0.012, y1 + 0.3), (0.02, y1 + 0.33),
                         (0.0, y1 + 0.36)], segs=32, sub=3))
    # gas burner inside: small pipe and a mantle (sock)
    brass = [revolve([(0.0, 3.52), (0.008, 3.52), (0.008, y0 + 0.13), (0.016, y0 + 0.15), (0.0, y0 + 0.15)], segs=32),
             torus(0.011, 0.004, 24, 8).xf(T(0, y0 + 0.06, 0))]
    mantle = revolve([(0.0, y0 + 0.15), (0.017, y0 + 0.152), (0.021, y0 + 0.18), (0.02, y0 + 0.215), (0.012, y0 + 0.235), (0.0, y0 + 0.24)], segs=48, sub=3)
    # access door hinge flap on the lantern bottom (where the robot touches the flame in)
    out = {"iron": merge(iron).xf(T(x, 0, z)), "glass": merge(glass).xf(T(x, 0, z)),
           "mantle": mantle.xf(T(x, 0, z)), "brass": merge(brass).xf(T(x, 0, z)),
           "mantle_pos": np.array([x, y0 + 0.195, z]), "arm_y": arm_y, "lantern_y": (y0, y1),
           "post": [m.xf(T(x, 0, z)) for m in post], "arms": arms}
    return out


# ------------------------------------------------------------------ drainpipe
def drainpipe(top=7.6):
    x, _, z = PIPE
    parts = []
    parts.append(tube([[x, 0.12, z], [x, top, z]], PIPE_R, segs=32, caps=False))
    # shoe at the bottom
    pts = [[x, 0.22, z], [x, 0.12, z], [x + 0.03, 0.07, z], [x + 0.12, 0.05, z]]
    parts.append(tube(pts, PIPE_R, segs=32))
    # joint collars every 1.8 m and brackets every 0.9 m (the robot's rungs)
    brackets = []
    for y in np.arange(0.9, top, 0.9):
        parts.append(torus(PIPE_R + 0.004, 0.007, 48, 12).xf(T(x, y, z)))
        # bracket: band around the pipe and two ears pinned to the wall
        parts.append(rounded_box((0.07, 0.03, 0.17), 0.006, seg=1).xf(T(-WALL_X + 0.035, y, z)))
        brackets.append(y)
    for y in np.arange(1.8, top, 1.8):
        parts.append(revolve([(PIPE_R, y - 0.05), (PIPE_R + 0.008, y - 0.04), (PIPE_R + 0.008, y + 0.04), (PIPE_R, y + 0.05)], segs=32).xf(T(x, 0, z)))
    # gutter at the top running along the wall, and hopper head
    parts.append(revolve([(PIPE_R, top), (0.09, top + 0.18), (0.09, top + 0.25), (0.0, top + 0.25)], segs=4).xf(T(x, 0, z)))
    gut = tube([[-WALL_X + 0.1, top + 0.3, Z_NEAR], [-WALL_X + 0.1, top + 0.3, Z_FAR]], 0.06, segs=24)
    parts.append(gut)
    m = merge(parts)
    return m, brackets


# ------------------------------------------------------------------ crates
def plank_set(size, nplanks, axis_u, axis_v, normal_axis, sign, center, gap=0.006, thick=0.018):
    """Planks covering one face of a crate."""
    ms = []
    su = size[axis_u]; sv = size[axis_v]
    w = (sv - gap * (nplanks - 1)) / nplanks
    for i in range(nplanks):
        dims = [0, 0, 0]
        dims[axis_u] = su - 0.004; dims[axis_v] = w; dims[normal_axis] = thick
        b = rounded_box(dims, 0.003, seg=1)
        off = [0, 0, 0]
        off[axis_v] = -sv / 2 + w / 2 + i * (w + gap); off[normal_axis] = sign * (size[normal_axis] / 2 - thick / 2)
        # per-plank uv: u along the board, v across it, each board cut from a different part of the tree
        along = b.p[:, axis_u]; across = b.p[:, axis_v] + b.p[:, normal_axis] * 0.5
        b.uv = np.c_[along * 1.1 + rng.uniform(0, 1), across * 1.1 + rng.uniform(0, 1)].astype(np.float32)
        b = b.xf(T(*(np.array(off) + center)))
        b = b.setrough(rng.uniform(0.6, 0.85))
        b.col = np.tile(np.array([rng.uniform(0.82, 1.12)] * 3, np.float32), (len(b.p), 1))
        ms.append(b)
    return ms


def crate(c, yaw=0.0, seed=0):
    s = CRATE
    size = [s, s, s]
    ms = []
    zero = np.zeros(3)
    for ax, (u, v) in ((0, (1, 2)), (2, (1, 0))):
        for sg in (-1, 1):
            ms += plank_set(size, 4, u, v, ax, sg, zero)
    ms += plank_set(size, 4, 2, 0, 1, 1, zero)
    ms += plank_set(size, 4, 2, 0, 1, -1, zero)
    # corner posts and edge battens
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms.append(stick((0.04, s, 0.04), 1, T(sx * (s / 2 - 0.02 + 0.008), 0, sz * (s / 2 - 0.02 + 0.008))))
    for sy in (-1, 1):
        for sx in (-1, 1):
            ms.append(stick((0.035, 0.04, s), 2, T(sx * (s / 2 + 0.006), sy * (s / 2 - 0.02), 0)))
        for sz in (-1, 1):
            ms.append(stick((s, 0.04, 0.035), 0, T(0, sy * (s / 2 - 0.02), sz * (s / 2 + 0.006))))
    m = merge(ms)
    # wood colour: a per-board tone (set in plank_set) times the crate's base, damp and dark toward the bottom
    lr = np.random.default_rng(seed)
    tone = srgb([128, 96, 64]) * lr.uniform(0.8, 1.0)
    nz = N3.fbm(m.p * np.array([2.0, 2.0, 2.0]) + seed * 5, octaves=2)
    damp = np.clip(1 - (m.p[:, 1] + s / 2) / 0.12, 0, 1)
    m.col = (tone[None, :] * m.col * (0.92 + 0.12 * nz[:, None]) * (1 - 0.35 * damp[:, None])).astype(np.float32)
    return m.xf(T(c[0], c[1] + s / 2, c[2]) @ Ry(yaw))


def stick(dims, axis, M):
    """A corner post or batten with its grain along its long axis."""
    b = rounded_box(dims, 0.005, seg=1)
    other = [i for i in range(3) if i != axis]
    b.uv = np.c_[b.p[:, axis] * 1.1 + rng.uniform(0, 1), (b.p[:, other[0]] + b.p[:, other[1]]) * 1.1 + rng.uniform(0, 1)].astype(np.float32)
    b = b.xf(M).setrough(0.75)
    b.col = np.tile(np.array([rng.uniform(0.7, 0.9)] * 3, np.float32), (len(b.p), 1))
    return b


def barrel(c):
    prof = [(0.0, 0.0), (0.2, 0.0), (0.215, 0.05), (0.235, 0.3), (0.215, 0.55), (0.2, 0.6), (0.0, 0.6)]
    m = revolve(prof, segs=64, sub=6)
    staves = m.copy()
    th = np.arctan2(-m.p[:, 2], m.p[:, 0])
    staves.col = (srgb([110, 78, 50])[None, :] * (0.8 + 0.25 * np.cos(th * 9 + 1.3)[:, None] ** 8 * 0 + 0.2 * np.sin(th * 18)[:, None] ** 2)).astype(np.float32)
    staves.uv = np.c_[th * 0.22, m.p[:, 1]].astype(np.float32)
    staves.rough = np.full(len(m.p), 0.7, np.float32)
    hoops = [torus(0.228, 0.006, 64, 8).xf(S(1, 1.2, 1) @ T(0, y, 0)) for y in ()]
    hoops = []
    for y, r in ((0.08, 0.222), (0.18, 0.232), (0.42, 0.232), (0.52, 0.222)):
        hoops.append(revolve([(r - 0.001, y - 0.02), (r + 0.004, y - 0.018), (r + 0.004, y + 0.018), (r - 0.001, y + 0.02)], segs=64))
    return staves.xf(T(*c)), merge(hoops).xf(T(*c))


# ------------------------------------------------------------------ puddles
def puddle(cx, cz, r, seed, y=0.0215):
    nz = np.random.default_rng(seed)
    n = 96
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = np.arange(1, 6)
    amp = nz.normal(0, 1, 5) / k ** 1.4 * 0.22; ph = nz.uniform(0, 6.28, 5)
    rr = r * (1 + (amp[None, :] * np.cos(k[None, :] * th[:, None] + ph[None, :])).sum(1)) * np.array([1.0])
    ring = np.c_[cx + rr * np.cos(th), np.full(n, y), cz + rr * np.sin(th) * 0.7]
    P = np.vstack([[cx, y, cz], ring])
    idx = np.array([[0, 1 + (j + 1) % n, 1 + j] for j in range(n)]).reshape(-1)
    m = Mesh(P, np.tile([0, 1, 0], (len(P), 1)), P[:, [0, 2]], idx)
    return m


# ------------------------------------------------------------------ washing line and far street
def washing_line():
    ms = []; cloth = []
    a = np.array([-WALL_X, 4.9, -7.5]); b = np.array([WALL_X, 4.75, -8.3])
    pts = [a + (b - a) * t + np.array([0, -0.32 * 4 * t * (1 - t), 0]) for t in np.linspace(0, 1, 40)]
    ms.append(tube(pts, 0.004, segs=8, caps=False))
    for t, w, h, col in ((0.2, 0.42, 0.55, [150, 140, 120]), (0.42, 0.3, 0.4, [120, 60, 50]), (0.62, 0.55, 0.7, [180, 175, 160]), (0.83, 0.3, 0.45, [70, 90, 120])):
        p = a + (b - a) * t + np.array([0, -0.32 * 4 * t * (1 - t), 0])
        d = (b - a) / np.linalg.norm(b - a)

        def fn(U, V, p=p, w=w, h=h, d=d):
            x = (U - 0.5) * w; y = -V * h
            sway = 0.03 * np.sin(U * 9 + V * 4) * V
            return p[None, None, :] + x[..., None] * d[None, None, :] + y[..., None] * np.array([0, 1, 0]) + (sway[..., None] * np.array([0.3, 0, 1]))
        c = grid_surface(lambda U, V: fn(U, V), 12, 12)
        cloth.append(c.tint(srgb(col)))
    return merge(ms), merge(cloth)


def far_street():
    """Beyond the alley's far end: a cross street, the opposite facade, a distant cool lamp glow."""
    ms = []
    zf = Z_FAR - 4.0
    ms.append(box((14, 10, 0.4)).xf(T(0, 5, zf - 0.2)))
    for x in (-5.0, 5.0):
        ms.append(box((7, 10, 4.0)).xf(T(x, 5, Z_FAR - 2.0)))
    return merge(ms)


def roofline(side):
    """Eaves and chimneys above each wall, silhouettes against the sky."""
    ms = []
    xm = side * WALL_X
    z = Z_NEAR
    while z > Z_FAR:
        L = rng.uniform(4.5, 7.5)
        h = rng.uniform(7.6, 9.4)
        ms.append(box((0.5, 0.18, L)).xf(T(xm - side * 0.1, h, z - L / 2)))
        ms.append(box((0.3, h - 7.4, L)).xf(T(xm + side * 0.15, 7.4 + (h - 7.4) / 2, z - L / 2)))
        if rng.random() < 0.6:
            cz = z - rng.uniform(0.8, L - 0.8)
            ms.append(box((0.6, 1.2, 0.5)).xf(T(xm + side * 0.6, h + 0.6, cz)))
            for k in range(2):
                ms.append(revolve([(0.0, 0), (0.08, 0), (0.08, 0.35), (0.06, 0.4), (0.0, 0.4)], segs=16).xf(T(xm + side * 0.6, h + 1.2, cz - 0.12 + k * 0.24)))
        z -= L
    return merge(ms)
