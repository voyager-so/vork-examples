#!/usr/bin/env python3
"""The hero car: an original early-1980s-style convertible (no real model, brand or badge), seen from behind and to
its right. Built as a handful of flat 3D faces, projected with the road camera (world.py) and filled without
antialiasing at 1x, back to front, then given hand-placed pixel details (rim light, chrome, tail lights).
Writes pix/car0..2.png (wheel frames) and pix/car.json (grid position at t=0)."""
import json, math
import numpy as np
import world as W
from pixlib import Canvas, OUT

T0 = 0.0
UC = W.cam_u(T0)
HW = 0.88                 # half width
LEN = 4.4
YAW = W.CAR_YAW


def P(x, y, z):
    """Car-local point (x right, y up, z forward from the rear bumper) -> grid (x, y) at t=0."""
    zc = z - LEN / 2
    xr = x * math.cos(YAW) - zc * math.sin(YAW)
    zr = x * math.sin(YAW) + zc * math.cos(YAW) + LEN / 2
    zz = W.CAR_AHEAD + zr
    return W.project(W.CAR_U + xr, zz, y, T0)


PAD = 4
corners = [P(x, y, z) for x in (-HW - 0.15, HW + 0.15) for y in (0, 1.5) for z in (-0.1, LEN)]
X0 = int(math.floor(min(p[0] for p in corners))) - PAD
Y0 = int(math.floor(min(p[1] for p in corners))) - PAD
X1 = int(math.ceil(max(p[0] for p in corners))) + PAD
Y1 = int(math.ceil(max(p[1] for p in corners))) + PAD


def Q(x, y, z):
    px, py = P(x, y, z)
    return px - X0, py - Y0


def side_pts(zy, x):
    return [Q(x, y, z) for (z, y) in zy]


def circle_side(x, zc, yc, r, n=20):
    return [Q(x, yc + r * math.sin(a), zc + r * math.cos(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def draw(frame):
    c = Canvas(X1 - X0, Y1 - Y0)
    L = lambda a, b, col: c.line(*a, *b, col)
    # ---- rear tyres (their back faces show under the bumper)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * 0.62, sx * 0.86))
        c.poly([Q(x0, 0.0, 0.66), Q(x1, 0.0, 0.66), Q(x1, 0.5, 0.66), Q(x0, 0.5, 0.66)], 'ty1')
        for k in range(3):                               # tread blocks crawl with the wheel frame
            yy = 0.05 + ((k * 0.13 + frame * 0.043) % 0.39)
            L(Q(x0 + 0.02, yy, 0.66), Q(x1 - 0.02, yy, 0.66), 'ty2')
    # ---- right side body
    sidez = [(0.0, 0.27), (0.0, 0.9), (1.2, 0.93), (3.0, 0.91), (4.3, 0.85), (4.4, 0.55), (4.35, 0.28)]
    c.poly(side_pts(sidez, HW), 'c3')
    c.poly(side_pts([(0.0, 0.62), (0.0, 0.88), (1.2, 0.91), (3.0, 0.89), (4.3, 0.83), (4.38, 0.62)], HW), 'c4')
    c.poly(side_pts([(0.0, 0.27), (0.0, 0.36), (4.35, 0.36), (4.35, 0.28)], HW), 'c1')          # rocker in shade
    L(Q(HW, 0.66, 0.05), Q(HW, 0.64, 4.35), 'c6')                                               # warm crease
    L(Q(HW, 0.92, 0.05), Q(HW, 0.91, 3.0), 'c7')                                                # sunlit beltline
    # wheel arches and the two right wheels
    for zc in (0.95, 3.55):
        c.poly(circle_side(HW + 0.001, zc, 0.31, 0.37), 'ty0')
        c.poly(circle_side(HW + 0.03, zc, 0.30, 0.30), 'ty1')
        c.poly(circle_side(HW + 0.035, zc, 0.30, 0.18), 'ch1')
        c.poly(circle_side(HW + 0.04, zc, 0.30, 0.07), 'ch0')
        for k in range(5):                                # spokes, rotated per frame
            a = 2 * math.pi * (k / 5 + frame / 15)
            L(Q(HW + 0.04, 0.30 + 0.07 * math.sin(a), zc + 0.07 * math.cos(a)),
              Q(HW + 0.04, 0.30 + 0.17 * math.sin(a), zc + 0.17 * math.cos(a)), 'ch0')
    # side mirror stalk sits on the door top
    # ---- hood (seen past the open cabin)
    c.poly([Q(-HW + 0.02, 0.91, 3.0), Q(HW, 0.91, 3.0), Q(HW, 0.85, 4.3), Q(-HW + 0.04, 0.85, 4.3)], 'c5')
    L(Q(HW, 0.91, 3.0), Q(HW, 0.85, 4.3), 'c7')
    # ---- cabin tub
    c.poly([Q(-HW + 0.07, 0.93, 1.15), Q(HW - 0.07, 0.93, 1.15), Q(HW - 0.07, 0.92, 3.0), Q(-HW + 0.07, 0.92, 3.0)], 'in0')
    # folded top under its boot, behind the seats
    c.poly([Q(-HW + 0.06, 0.93, 1.1), Q(HW - 0.06, 0.93, 1.1), Q(HW - 0.08, 1.0, 1.3), Q(-HW + 0.08, 1.0, 1.3)], 'c1')
    c.poly([Q(-HW + 0.08, 1.0, 1.3), Q(HW - 0.08, 1.0, 1.3), Q(HW - 0.08, 0.95, 1.5), Q(-HW + 0.08, 0.95, 1.5)], 'c2')
    # seats: passenger (right) then driver; backs face us
    for x0, x1 in ((0.14, 0.70), (-0.70, -0.14)):
        c.poly([Q(x0, 0.92, 1.72), Q(x1, 0.92, 1.72), Q(x1, 1.16, 1.80), Q(x0, 1.16, 1.80)], 'in1')
        c.poly([Q(x0 + 0.12, 1.16, 1.80), Q(x1 - 0.12, 1.16, 1.80), Q(x1 - 0.14, 1.30, 1.84), Q(x0 + 0.14, 1.30, 1.84)], 'in1')
        L(Q(x0 + 0.13, 1.30, 1.84), Q(x1 - 0.14, 1.30, 1.84), 'in2')
        L(Q(x0, 1.16, 1.80), Q(x1, 1.16, 1.80), 'in2')
    # driver: shoulders and head above the seat back, seen from behind
    c.poly([Q(-0.66, 1.10, 1.95), Q(-0.18, 1.10, 1.95), Q(-0.24, 1.24, 1.95), Q(-0.60, 1.24, 1.95)], 'shirt')
    hx, hy, hz = -0.42, 1.38, 1.98
    c.poly([Q(hx + 0.10 * math.cos(a), hy + 0.12 * math.sin(a), hz) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)], 'hair')
    c.poly([Q(hx - 0.03, 1.25, hz), Q(hx + 0.04, 1.25, hz), Q(hx + 0.04, 1.29, hz), Q(hx - 0.03, 1.29, hz)], 'skin')
    c.put(*Q(hx + 0.08, hy + 0.06, hz), 'pr1')                                           # sunset catching the hair
    # ---- rear face, bumper, lights
    c.poly([Q(-HW, 0.27, 0.0), Q(HW, 0.27, 0.0), Q(HW, 0.90, 0.04), Q(-HW, 0.90, 0.04)], 'c2')
    c.poly([Q(-HW, 0.60, 0.02), Q(HW, 0.60, 0.02), Q(HW, 0.90, 0.04), Q(-HW, 0.90, 0.04)], 'c3')
    for sx in (-1, 1):                                  # wraparound tail-light bars
        xa, xb = sorted((sx * 0.22, sx * 0.86))
        c.poly([Q(xa, 0.63, 0.02), Q(xb, 0.63, 0.02), Q(xb, 0.77, 0.03), Q(xa, 0.77, 0.03)], 'cr2')
        L(Q(xa + 0.02, 0.73, 0.03), Q(xb - 0.02, 0.73, 0.03), 'cr3')
        L(Q(xa + 0.02, 0.64, 0.02), Q(xb - 0.02, 0.64, 0.02), 'cr1')
        L(Q(xa + 0.04, 0.75, 0.03), Q(xa + 0.20, 0.75, 0.03), 'cr4')
    c.poly([Q(-0.21, 0.63, 0.02), Q(0.21, 0.63, 0.02), Q(0.21, 0.77, 0.03), Q(-0.21, 0.77, 0.03)], 'cr0')    # dark centre panel
    c.poly([Q(-0.19, 0.41, 0.0), Q(0.19, 0.41, 0.0), Q(0.19, 0.56, 0.01), Q(-0.19, 0.56, 0.01)], 'ch0')       # blank plate recess
    c.poly([Q(-0.17, 0.43, 0.0), Q(0.17, 0.43, 0.0), Q(0.17, 0.54, 0.01), Q(-0.17, 0.54, 0.01)], 'pl')
    c.poly([Q(-HW - 0.02, 0.25, -0.06), Q(HW + 0.02, 0.25, -0.06), Q(HW + 0.02, 0.37, -0.05), Q(-HW - 0.02, 0.37, -0.05)], 'ch1')
    L(Q(-HW, 0.37, -0.05), Q(HW + 0.02, 0.37, -0.05), 'ch2')
    L(Q(-HW, 0.25, -0.06), Q(HW + 0.02, 0.25, -0.06), 'ch0')
    c.poly(side_pts([(-0.06, 0.25), (-0.06, 0.37), (0.3, 0.37), (0.3, 0.25)], HW + 0.02), 'ch1')        # bumper wrap
    for ex in (-0.58, -0.46):                           # twin exhaust tips
        c.put(*Q(ex, 0.21, -0.03), 'ch1')
    # ---- trunk lid (top surfaces mirror the pink sky)
    c.poly([Q(-HW, 0.90, 0.04), Q(HW, 0.90, 0.04), Q(HW, 0.93, 1.12), Q(-HW, 0.93, 1.12)], 'c5')
    L(Q(-HW + 0.02, 0.90, 0.04), Q(HW, 0.90, 0.04), 'c6')
    L(Q(-HW + 0.3, 0.92, 0.6), Q(HW - 0.1, 0.92, 0.6), 'c6')                            # sky highlight
    L(Q(HW, 0.90, 0.04), Q(HW, 0.93, 1.12), 'c7')
    # ---- windshield: frame only, glass left clear with two reflection streaks
    for sx in (-1, 1):
        L(Q(sx * 0.80, 0.92, 3.0), Q(sx * 0.76, 1.30, 2.66), 'ch0')
    L(Q(-0.76, 1.30, 2.66), Q(0.76, 1.30, 2.66), 'ch1')
    L(Q(-0.76, 1.31, 2.66), Q(0.76, 1.31, 2.66), 'c0')
    L(Q(0.30, 1.27, 2.68), Q(0.48, 0.97, 2.96), 'gl2')
    L(Q(0.40, 1.27, 2.68), Q(0.56, 1.00, 2.94), 'gl1')
    c.poly([Q(-0.07, 1.22, 2.7), Q(0.07, 1.22, 2.7), Q(0.07, 1.28, 2.68), Q(-0.07, 1.28, 2.68)], 'c0')     # mirror
    # right door mirror
    c.poly([Q(HW + 0.04, 0.95, 2.92), Q(HW + 0.16, 0.95, 2.92), Q(HW + 0.16, 1.05, 2.92), Q(HW + 0.04, 1.05, 2.92)], 'c2')
    c.put(*Q(HW + 0.15, 1.04, 2.92), 'c6')
    # ---- 1-px dark outline where the car meets the road (keeps the silhouette crisp against the asphalt)
    a = c.a
    op = a[..., 3] > 0
    edge = np.zeros_like(op)
    edge[1:] |= op[:-1] & ~op[1:]                 # below
    edge[:, 1:] |= op[:, :-1] & ~op[:, 1:]
    edge[:, :-1] |= op[:, 1:] & ~op[:, :-1]
    ys, xs = np.nonzero(edge)
    for y, x in zip(ys, xs):
        if y > (Y1 - Y0) * 0.55: c.put(x, y, 'ty0')
    return c


frames = [draw(f).save(f'car{f}.png') for f in range(3)]


(OUT / 'car.json').write_text(json.dumps({'frames': frames, 'x': X0, 'y': Y0, 'wheel_fps': 12}))
print('car box', X0, Y0, X1 - X0, Y1 - Y0)
