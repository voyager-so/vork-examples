"""One clock for the whole shot: which fold happens when, where the paper is, and every panel's pose per frame.

Single-axis folds (valley folds, narrowing, the reverse folds of neck, tail and head, the wings) are exact rigid
rotations of the moving panels about their crease line. Multi-crease moves (the two squash folds and the two petal
folds) come from the loop-closure solver in kinematics.py. The global placement G carries the model: lying on the
desk, rising into the sunbeam, turning while it folds, standing up as a crane, landing, and flying out of the window.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np

import crane
from kinematics import Model, StepSolver, embed2d, rot_axis, state_layers

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "generated" / "cache"  # solved squash and petal folds

FPS = 24
DURATION = 20.0
PAPER = 0.15  # sheet side in metres
UNIT = PAPER / math.sqrt(2.0)  # paper-space diagonal is 2
LAYER = 0.00022  # metres between stacked layers

SOLVED = ("squash1", "squash2", "petal1", "petal2")

# (state reached, start, end) in seconds; progress eased in-out inside each window
STEPS = [
    ("valley1", 2.9, 4.0),
    ("valley2", 4.15, 5.0),
    ("squash1", 5.15, 6.35),
    ("squash2", 6.5, 7.7),
    ("petal1", 7.85, 9.2),
    ("petal2", 9.35, 10.7),
    ("narrow", 10.85, 11.7),
    ("tail", 11.85, 12.55),
    ("neck", 12.65, 13.35),
    ("head", 13.45, 13.9),
]
WINGS = (14.0, 14.9)  # wings come down from straight up to spread (pi/2)
BREATHS = [(0.7, 1.5, 0.16), (1.6, 2.6, 0.30)]  # (start, end, peak angle) of the first fold's hesitations
# wing angle from vertical-up: spread = pi/2; one big flap on the desk, then flight flaps
FLAP_DESK = (16.0, 16.7)
TAKEOFF = 16.55
FLIGHT_FLAP = 0.42  # seconds per wingbeat in flight
REST_WING = 0.45 * math.pi  # resting wings: raised ~9 deg above horizontal


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def smoother(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def reflection_line(m2a, m2b):
    """The line of the 2D reflection taking isometry a to b (b = R a)."""
    r = m2b @ np.linalg.inv(m2a)
    A, b = r[:2, :2], r[:2, 2]
    w, v = np.linalg.eig(A)
    d = np.real(v[:, np.argmin(np.abs(w - 1))])
    return b / 2.0, d / np.linalg.norm(d)


def rot_about_line(p, d, ang):
    """4x4 rotation about the folded-plane line (p, d) (z=0) by ang."""
    r = rot_axis(np.array([d[0], d[1], 0.0]), ang)
    q = np.array([p[0], p[1], 0.0])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = q - r @ q
    return m


class Choreo:
    def __init__(self):
        self.sheet = crane.build()
        self.m = Model(self.sheet)
        self.names = self.m.state_names
        self.flat = [[self.m.flat_transform(k, i) for i in range(len(self.m.facets))] for k in range(len(self.names))]
        self.layers = state_layers(self.m)
        self.rigid = {}
        self.solved = {}
        CACHE.mkdir(parents=True, exist_ok=True)
        for name, _, _ in STEPS:
            k1 = self.names.index(name)
            if name in SOLVED:
                self.solved[name] = self._solve(k1 - 1)
            else:
                self.rigid[name] = self._rigid(k1 - 1)
        self.wing = self._rigid(self.names.index("wings") - 1)
        self.breath = self._rigid(0)

    # --- steps ---------------------------------------------------------------------------------------
    def _rigid(self, k):
        """Moving panels of a single-axis step: per facet (line point, line dir, rotation sign)."""
        mv = {}
        lab0, st0 = self.sheet.states[k]
        lab1, st1 = self.sheet.states[k + 1]
        for i, f in enumerate(self.m.facets):
            a0 = self.sheet.ancestor_in(f.id, st0)
            a1 = self.sheet.ancestor_in(f.id, st1)
            m0, z0 = st0[a0]
            m1, z1 = st1[a1]
            if np.allclose(m0, m1):
                continue
            p, d = reflection_line(m0, m1)
            # positive rotation about (d) lifts the left side of d towards +z; choose the sign that moves the facet
            # towards the side it ends on: up if its height rose
            c = (m0[:2, :2] @ f.poly.mean(0)) + m0[:2, 2]
            left = d[0] * (c[1] - p[1]) - d[1] * (c[0] - p[0]) > 0
            up = z1 > z0
            sgn = 1.0 if (left == up) else -1.0
            mv[i] = (p, d, sgn)
        # reverse folds: the whole tip swings one way (towards the viewer) so its layers stay together
        if lab1 in ("tail", "neck", "head"):
            ref = next(iter(mv.values()))
            p0, d0, _ = ref
            for i, (p, d, s) in mv.items():
                c = self.flat[k][i][:2, 3]
                cc = self.m.facets[i].poly.mean(0)
                cimg = (self.flat[k][i][:2, :2] @ cc) + c
                left = d[0] * (cimg[1] - p[1]) - d[1] * (cimg[0] - p[0]) > 0
                mv[i] = (p, d, 1.0 if left else -1.0)
        return k, mv

    def _solve(self, k):
        path = CACHE / f"solve_{self.names[k + 1]}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        root = max(
            (i for i in range(len(self.m.facets)) if np.allclose(self.flat[k][i], self.flat[k + 1][i])),
            key=lambda i: self.m.areas[i],
        )
        S = StepSolver(self.m, root)
        ss = np.linspace(0.0, 1.0, 33)
        xs = S.solve(self.m.state_angles[k], self.m.state_angles[k + 1], ss)
        res = dict(k=k, root=root, s=ss, x=np.array(xs))
        path.write_bytes(pickle.dumps(res))
        return res

    def rigid_pose(self, step, s, scale=1.0):
        k, mv = step
        T = []
        for i in range(len(self.m.facets)):
            if i in mv:
                p, d, sgn = mv[i]
                T.append(rot_about_line(p, d, sgn * math.pi * s * scale) @ self.flat[k][i])
            else:
                T.append(self.flat[k][i])
        return T

    def solved_pose(self, res, s):
        ss, xs = res["s"], res["x"]
        j = min(len(ss) - 2, int(s * (len(ss) - 1)))
        f = s * (len(ss) - 1) - j
        x = xs[j] * (1 - f) + xs[j + 1] * f
        S = getattr(self, "_solvers", {}).get(res["root"])
        if S is None:
            self._solvers = getattr(self, "_solvers", {})
            S = self._solvers[res["root"]] = StepSolver(self.m, res["root"])
        return self.m.fk(x, res["root"], self.flat[res["k"]][res["root"]], S.tree)

    # --- the clock -----------------------------------------------------------------------------------
    def wing_angle(self, t):
        """0 = wings straight up (flat crane folded up), pi/2 = spread level, larger = below level."""
        if t < WINGS[0]:
            return 0.0
        if t < FLAP_DESK[0]:
            return REST_WING * smooth((t - WINGS[0]) / (WINGS[1] - WINGS[0]))
        amp = 0.85
        bottom = 0.5 * math.pi + amp
        if t < TAKEOFF:
            # one big flap on the desk: wings rise high, then a strong downstroke that lifts it off
            mid = FLAP_DESK[0] + 0.55 * (TAKEOFF - FLAP_DESK[0])
            if t < mid:
                u = smooth((t - FLAP_DESK[0]) / (mid - FLAP_DESK[0]))
                return REST_WING + (0.42 - REST_WING) * u
            u = (t - mid) / (TAKEOFF - mid)
            return 0.42 + (bottom - 0.42) * (1 - math.cos(math.pi * u)) / 2
        ft = t - TAKEOFF
        a0 = 0.5 * math.pi + amp * math.cos(2 * math.pi * ft / FLIGHT_FLAP)
        return min(a0, math.pi * 0.86)

    def local_pose(self, t):
        """Panel transforms in folded-plane units, and signed layer heights."""
        nst = len(self.names)
        # breathing: the first fold lifts a little and settles back
        for b0, b1, peak in BREATHS:
            if b0 <= t < b1:
                u = (t - b0) / (b1 - b0)
                ang = peak * math.sin(math.pi * u) ** 2
                return self.rigid_pose(self.breath, ang / math.pi), self.layers[0]
        prev = 0
        for name, t0, t1 in STEPS:
            k1 = self.names.index(name)
            if t < t0:
                return self.flat[prev], self.layers[prev]
            if t < t1:
                s = smoother((t - t0) / (t1 - t0))
                lay = self.layers[k1 - 1] * (1 - s) + self.layers[k1] * s
                if name in SOLVED:
                    return self.solved_pose(self.solved[name], s), lay
                return self.rigid_pose(self.rigid[name], s), lay
            prev = k1
        # after the head: wings
        k = self.names.index("head")
        a = self.wing_angle(t)
        T = self.rigid_pose(self.wing, a / math.pi)
        s = min(1.0, a / math.pi)
        lay = self.layers[k] * (1 - s) + self.layers[k + 1] * s
        return T, lay


def quat_from_matrix(r):
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp(a, b, u):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + u * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)


def quat_axis(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.r_[axis * math.sin(ang / 2), math.cos(ang / 2)]


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )
