"""Where the paper is in the room (global placement G) and where the camera looks, on the shot clock in choreo.py.

World: metres, Y up, desk top at y = 0, window wall behind at negative z, camera on the +z side.
"""

from __future__ import annotations

import math

import numpy as np

from choreo import (
    DURATION, FLAP_DESK, FLIGHT_FLAP, LAYER, STEPS, TAKEOFF, UNIT, WINGS, Choreo, qmul, quat_axis, quat_from_matrix,
    quat_to_matrix, slerp, smooth, smoother,
)

HOVER = np.array([0.0, 0.085, 0.03])  # centre of the folding model in the air
TILT = math.radians(64)  # folding plane tilted up towards the camera
DESK_AT = np.array([0.02, 0.0, 0.03])  # where the crane lands (body bottom on the desk)
WINDOW = np.array([0.0, 0.36, -0.42])  # centre of the open window
OUTSIDE = np.array([0.12, 0.62, -1.45])
FLIGHT_END = 20.4  # the crane reaches OUTSIDE just after the last frame

Q_FLAT = quat_from_matrix(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float))  # columns: Xf->X, Yf->-Z, Zf->Y
Q_SIDE = np.array([0.0, 0.0, 0.0, 1.0])  # crane profile to camera, neck towards +X
Q_WINDOW = quat_axis([0, 1, 0], math.pi / 2)  # neck towards -Z (the window)

LIFT = (2.45, 3.4)  # paper rises off the desk
STAND = (13.5, 14.9)  # plane tilts to vertical while the wings come down
LAND = (14.85, 15.45)
TURN = (16.0, 16.55)  # hop-turn towards the window during the desk flap
FLIP_TIMES = [(6.0, 6.75), (7.55, 8.2), (9.05, 9.7), (10.55, 11.0)]  # half turns about the model's vertical


def interp_keys(keys, t, ease=smooth):
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t < t1:
            u = ease((t - t0) / (t1 - t0))
            return v0 + (v1 - v0) * u
    return keys[-1][1]


def flip_angle(t):
    a = 0.0
    for t0, t1 in FLIP_TIMES:
        a += math.pi * smoother((t - t0) / (t1 - t0))
    return a


class Shot:
    def __init__(self):
        self.c = Choreo()
        self.anchor = {}
        # per state, the centre of the flat image (folded-plane units): the model turns about this point
        for k, name in enumerate(self.c.names):
            pts = []
            for i, f in enumerate(self.c.m.facets):
                T = self.c.flat[k][i]
                P = np.c_[f.poly, np.zeros(len(f.poly)), np.ones(len(f.poly))] @ T.T
                pts.append(P[:, :2])
            pts = np.vstack(pts)
            self.anchor[name] = 0.5 * (pts.min(0) + pts.max(0))
        # crane body bottom (folded-plane y) with wings spread
        T, lay = self.c.local_pose(WINGS[1] + 0.01)
        ys = []
        for i, f in enumerate(self.c.m.facets):
            P = np.c_[f.poly, np.zeros(len(f.poly)), np.ones(len(f.poly))] @ T[i].T
            ys.append(P[:, 1].min())
        self.crane_bottom = min(ys)

    def anchor_at(self, t):
        keys = [(0.0, self.anchor["flat"])]
        prev = "flat"
        for name, t0, t1 in STEPS:
            keys.append((t0, self.anchor[prev]))
            keys.append((t1, self.anchor[name]))
            prev = name
        a = interp_keys(keys, t)
        # the crane turns about its body: blend to x=anchor, y=body bottom while standing up
        crane = np.array([self.anchor["head"][0], self.crane_bottom])
        u = smooth((t - STAND[0]) / (STAND[1] - STAND[0]))
        return a * (1 - u) + crane * u

    def orientation(self, t):
        tilt = TILT * smooth((t - LIFT[0]) / (LIFT[1] - LIFT[0]))
        q_fold = qmul(quat_axis([1, 0, 0], tilt), qmul(Q_FLAT, quat_axis([0, 1, 0], flip_angle(t))))
        # flip_angle ends at 4*pi so q_fold equals the unflipped pose again
        u = smooth((t - STAND[0]) / (STAND[1] - STAND[0]))
        q = slerp(q_fold, Q_SIDE, u) if u > 0 else q_fold
        if t > TURN[0]:
            q = slerp(Q_SIDE, Q_WINDOW, smooth((t - TURN[0]) / (TURN[1] - TURN[0])))
        if t > TAKEOFF:
            # climb attitude: nose up, a little bank, gentle bob with the wingbeat
            ft = t - TAKEOFF
            pitch = math.radians(14) * smooth(ft / 0.6) - math.radians(4) * smooth((ft - 1.6) / 1.0)
            ph = 2 * math.pi * ft / FLIGHT_FLAP
            pitch += math.radians(3) * math.sin(ph)
            bank = math.radians(8) * math.sin(0.9 * ft) * smooth(ft / 0.8)
            # body axes after Q_WINDOW: forward (neck) = -Z world; pitch about world X, bank about forward
            q = qmul(quat_axis([0, 0, -1], bank), qmul(quat_axis([1, 0, 0], pitch), Q_WINDOW))
        return q

    def position(self, t):
        # the model's anchor point in world space
        base = np.array([0.0, 0.0012, 0.0])
        lift = smooth((t - LIFT[0]) / (LIFT[1] - LIFT[0]))
        bob = 0.004 * math.sin(2 * math.pi * (t - LIFT[0]) / 3.1) * lift
        p = base * (1 - lift) + HOVER * lift + np.array([0.0, bob, 0.0])
        # flat paper lies centred on the origin: before lifting the anchor is the flat sheet's centre already
        land = smooth((t - LAND[0]) / (LAND[1] - LAND[0]))
        desk = DESK_AT + np.array([0.0, 0.0006, 0.0])
        p = p * (1 - land) + desk * land
        if FLAP_DESK[0] <= t < TAKEOFF:  # the big flap lifts it a hair
            u = (t - FLAP_DESK[0]) / (TAKEOFF - FLAP_DESK[0])
            p = p + np.array([0.0, 0.004 * math.sin(math.pi * u) ** 2, 0.0])
        if t >= TAKEOFF:
            p = self.flight(t)
        return p

    def flight(self, t):
        """Crane anchor along the flight: up off the desk, a climbing arc to the window, out over the garden."""
        desk = DESK_AT + np.array([0.0, 0.0006, 0.0])
        ft = t - TAKEOFF
        dur = FLIGHT_END - TAKEOFF
        u = min(1.0, max(0.0, ft / dur))
        p0 = desk
        p1 = desk + np.array([0.0, 0.17, -0.02])
        p2 = WINDOW + np.array([0.04, 0.0, 0.22])
        p3 = OUTSIDE
        s = u ** 1.25
        p = ((1 - s) ** 3) * p0 + 3 * ((1 - s) ** 2) * s * p1 + 3 * (1 - s) * s * s * p2 + (s ** 3) * p3
        ph = 2 * math.pi * ft / FLIGHT_FLAP
        return p + np.array([0.0, 0.006 * math.sin(ph + 1.2), 0.0]) * smooth(ft / 0.4)

    def panels(self, t):
        """Per facet: world rotation (3x3) and translation (metres) mapping facet paper coords * UNIT to world."""
        T, lay = self.c.local_pose(t)
        q = self.orientation(t)
        R = quat_to_matrix(q)
        a = self.anchor_at(t)
        p = self.position(t)
        out = []
        for i, Tf in enumerate(T):
            r = R @ Tf[:3, :3]
            n = r @ np.array([0.0, 0.0, 1.0])
            tr = R @ (UNIT * (Tf[:3, 3] - np.array([a[0], a[1], 0.0]))) + p + n * lay[i] * LAYER
            out.append((r, tr))
        return out

    def world_polys(self, t):
        res = []
        for (r, tr), f in zip(self.panels(t), self.c.m.facets):
            P = np.c_[f.poly * UNIT, np.zeros(len(f.poly))] @ r.T + tr
            res.append(P)
        return res

    def crane_center(self, t):
        P = np.vstack(self.world_polys(t))
        return 0.5 * (P.min(0) + P.max(0))


def camera(shot, t):
    """Camera position and look-at target."""
    c = HOVER.copy()
    if t < LIFT[0]:
        target = np.array([0.0, 0.0, 0.0])
    else:
        target = shot.crane_center(t)
    # orbit: azimuth (from +z towards +x), radius, height above the target
    az = interp_keys([(0.0, math.radians(28)), (3.0, math.radians(26)), (13.5, math.radians(-50)),
                      (15.3, math.radians(-28)), (16.5, math.radians(-8))], t)
    rad = interp_keys([(0.0, 0.34), (3.0, 0.36), (13.5, 0.33), (15.3, 0.23), (16.5, 0.24)], t)
    hgt = interp_keys([(0.0, 0.17), (3.0, 0.07), (13.5, 0.06), (15.3, 0.10), (16.5, 0.09)], t)
    pivot = interp_keys([(0.0, np.zeros(3)), (3.0, HOVER), (14.9, HOVER), (15.4, DESK_AT + [0, 0.04, 0])], t)
    eye = pivot + np.array([rad * math.sin(az), hgt, rad * math.cos(az)])
    if t > TAKEOFF:
        # follow the crane out: trail behind and above it, stop at the window sill
        ft = t - TAKEOFF
        u = smooth(ft / 2.2)
        c = shot.flight(t)
        chase = c + np.array([0.03, 0.07, 0.30])
        chase[2] = max(chase[2], -0.12)
        chase[1] = min(chase[1], 0.42)
        eye = eye * (1 - u) + chase * u
    return eye, target
