"""Lamplighter shot by shot: Pip's acting, the moth's flight, cameras, crate placement, lamp state.

Each shot is a dict: dur, pose (callable t->pose dict), moth (callable t->moth state or None), cam (pos, tgt, lens,
fstop), crates (placements, may be animated), lamp (t->ignition 0..1), eye (t->eye light watts).
Shot-local time t runs from 0 to dur.
"""
import math
import numpy as np
import anim as A
import robot as RB
import setpiece as SP
import scene as SC
from anim import C, Curve, const, Spring, arc, EASE
from mesh import T, S, Rx, Ry, Rz

HF = None
LAMPI = None


def gh(x, z, r=0.05):
    return SC.ground_h(HF, x, z, r)


def foot_ground(x, z, yaw):
    """Highest cobble under the sole footprint of a foot at (x, z) facing yaw."""
    best = -1.0
    c, sn = math.cos(yaw), math.sin(yaw)
    for u in np.linspace(-RB.FOOT[0], RB.FOOT[0], 9):
        for v in np.linspace(-RB.FOOT[2], RB.FOOT[2], 11):
            if (u / RB.FOOT[0]) ** 2 + (v / RB.FOOT[2]) ** 2 > 1.0:
                continue
            v = v + 0.012
            px = x + c * u + sn * v; pz = z - sn * u + c * v
            best = max(best, SC.ground_h(HF, px, pz, 0.0))
    return best


def ease(e, x):
    return EASE[e](float(np.clip(x, 0, 1)))


def lerp(a, b, x):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * x


def win(t, a, b):
    return float(np.clip((t - a) / (b - a), 0, 1))


def bump(t, a, b):
    """0 -> 1 -> 0 smooth over [a, b]."""
    x = win(t, a, b)
    return math.sin(math.pi * x) ** 2


def wobble(t, t0, amp, freq, decay):
    if t < t0:
        return 0.0
    u = t - t0
    return amp * math.exp(-decay * u) * math.sin(2 * math.pi * freq * u)


def standing(p, x, z, yaw, gy=None):
    """Set feet planted on the ground below (x, z) for a standing pose facing yaw; body above."""
    if gy is None:
        gy = gh(x, z)
    p['pos'] = np.array([x, gy + RB.STAND_H, z])
    p['yaw'] = yaw
    for s, sg in (("L", 1), ("R", -1)):
        off = Ry(yaw)[:3, :3] @ np.array([sg * RB.HIP[0], 0, 0])
        fx, fz = x + off[0], z + off[2]
        p['f' + s + 'W'] = np.array([fx, foot_ground(fx, fz, yaw), fz]); p['f' + s + 'w'] = 1.0
    return p


def turn_toward(a, b):
    """Heading b expressed as the nearest equivalent to heading a, so a blend from a turns the short way."""
    return a + (b - a + math.pi) % (2 * math.pi) - math.pi


def breathe(p, t, amp=0.006, rate=0.45):
    p['pos'] = p['pos'] + np.array([0, amp * math.sin(2 * math.pi * rate * t), 0])
    p['sq'] = p['sq'] * (1 + 0.012 * math.sin(2 * math.pi * rate * t))


# ------------------------------------------------------------------ hop locomotion
class Hops:
    """Two-footed hops between ground points. events: list of (t_takeoff, (x, z), yaw) landing targets.
    Before the first takeoff Pip stands at start. Each hop: crouch (0.09 s), air (air s), land squash (0.14 s)."""

    def __init__(self, start, start_yaw, hops, air=0.2, apex=0.07, crouch=0.09):
        self.start = np.asarray(start, float); self.start_yaw = start_yaw
        self.hops = hops; self.air = air; self.apex = apex; self.crouch = crouch

    def pose(self, p, t):
        x, z = self.start; yaw = self.start_yaw
        prev = (x, z, yaw)
        phase = ('stand', 0.0)
        for (tk, (hx, hz), hyaw) in self.hops:
            if t < tk - self.crouch:
                break
            if t < tk:
                phase = ('crouch', (t - (tk - self.crouch)) / self.crouch, prev, (hx, hz, hyaw), tk)
                break
            if t < tk + self.air:
                phase = ('air', (t - tk) / self.air, prev, (hx, hz, hyaw), tk)
                break
            phase = ('land', t - tk - self.air, prev, (hx, hz, hyaw), tk)
            prev = (hx, hz, hyaw)
        if phase[0] == 'stand':
            standing(p, prev[0], prev[1], prev[2])
            return p
        kind = phase[0]
        (x0, z0, y0w), (x1, z1, y1w) = phase[2], phase[3]
        if kind == 'crouch':
            u = phase[1]
            standing(p, x0, z0, y0w)
            d = ease('smooth', u)
            p['pos'] = p['pos'] + np.array([0, -0.02 * d, 0])
            p['sq'] = 1 - 0.1 * d
            p['pitch'] = p['pitch'] + 0.12 * d
            p['lid'] = p.get('lid', 0.1)
            return p
        if kind == 'air':
            u = phase[1]
            g0 = gh(x0, z0); g1 = gh(x1, z1)
            a = np.array([x0, g0 + RB.STAND_H - 0.02, z0]); b = np.array([x1, g1 + RB.STAND_H, z1])
            uu = u
            p['pos'] = arc(a, b, self.apex, uu)
            p['yaw'] = y0w + (turn_toward(y0w, y1w) - y0w) * ease('smooth', u)
            # stretch on takeoff, round in the middle, slight stretch before landing
            p['sq'] = 1 + 0.12 * (1 - ease('out', min(u * 2.2, 1))) + 0.04 * ease('in', max(0, u - 0.7) / 0.3)
            p['pitch'] = 0.12 * (1 - u) - 0.06 * math.sin(math.pi * u)
            # feet: tuck in the air (local), blend from/to planted at the ends
            for s, sg in (("L", 1), ("R", -1)):
                p['f' + s] = np.array([sg * RB.HIP[0], -RB.STAND_H + 0.02 * math.sin(math.pi * u), 0.01 * math.sin(math.pi * u)])
                w0 = 1 - ease('smooth', u / 0.18)
                w1 = ease('smooth', (u - 0.86) / 0.14)
                if w0 > 0:
                    off = Ry(y0w)[:3, :3] @ np.array([sg * RB.HIP[0], 0, 0])
                    p['f' + s + 'W'] = np.array([x0 + off[0], foot_ground(x0 + off[0], z0 + off[2], y0w), z0 + off[2]]); p['f' + s + 'w'] = w0
                elif w1 > 0:
                    off = Ry(y1w)[:3, :3] @ np.array([sg * RB.HIP[0], 0, 0])
                    p['f' + s + 'W'] = np.array([x1 + off[0], foot_ground(x1 + off[0], z1 + off[2], y1w), z1 + off[2]]); p['f' + s + 'w'] = w1
                else:
                    p['f' + s + 'w'] = 0.0
            # arms swing back on takeoff, forward on landing
            sw = math.sin(math.pi * u)
            p['hL'] = np.array([0.19, -0.1 + 0.05 * sw, -0.04 + 0.06 * u]); p['hR'] = np.array([-0.19, -0.1 + 0.05 * sw, -0.04 + 0.06 * u])
            return p
        # land
        dt = phase[1]
        standing(p, x1, z1, y1w)
        sq = 1 - 0.13 * math.exp(-dt * 16) * math.cos(dt * 30)
        p['sq'] = sq
        p['pos'] = p['pos'] + np.array([0, -0.016 * math.exp(-dt * 14) * max(math.cos(dt * 26), -0.3), 0])
        p['pitch'] = p['pitch'] - 0.05 * math.exp(-dt * 10) * math.sin(dt * 20)
        return p


# ------------------------------------------------------------------ moth flight
class MothPath:
    """Catmull-Rom through (t, pos) waypoints; heading from velocity; flap while flying, fold while perched."""

    def __init__(self, way, perch=None, flap=15.0):
        self.way = [(float(t), np.asarray(p, float)) for t, p in way]
        self.perch = perch     # list of (t0, t1, pos, heading_yaw, surface_normal)
        self.flap = flap

    def pos(self, t):
        w = self.way
        if t <= w[0][0]:
            return w[0][1]
        if t >= w[-1][0]:
            return w[-1][1]
        for i in range(len(w) - 1):
            if w[i][0] <= t <= w[i + 1][0]:
                p0 = w[max(i - 1, 0)][1]; p1 = w[i][1]; p2 = w[i + 1][1]; p3 = w[min(i + 2, len(w) - 1)][1]
                u = (t - w[i][0]) / (w[i + 1][0] - w[i][0])
                u2, u3 = u * u, u * u * u
                return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)

    def state(self, t):
        """-> (body matrix, wing angle, perched)"""
        if self.perch:
            for (t0, t1, pp, yaw, nrm) in self.perch:
                if t0 <= t <= t1:
                    up = np.asarray(nrm, float); up /= np.linalg.norm(up)
                    fwd = Ry(yaw)[:3, :3] @ np.array([0, 0, 1.0]); fwd = fwd - up * np.dot(fwd, up); fwd /= np.linalg.norm(fwd)
                    x = np.cross(up, fwd)
                    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = up; m[:3, 2] = fwd
                    m[:3, 3] = np.asarray(pp, float) + up * 0.0072
                    # settle: wings fold to a tent; slow fan in the middle of the perch
                    fan = 0.35 * bump(t, t0 + 0.25, t1 - 0.15)
                    wing = -0.25 + fan + 0.9 * math.exp(-(t - t0) * 9) * math.cos((t - t0) * 40)
                    return m, wing, True
        p = self.pos(t)
        dt = 1 / 240
        v = (self.pos(t + dt) - self.pos(t - dt)) / (2 * dt)
        a = (self.pos(t + dt) - 2 * p + self.pos(t - dt)) / (dt * dt)
        sp = np.linalg.norm(v)
        fwd = v / sp if sp > 1e-4 else np.array([0, 0, 1.0])
        flat = fwd.copy(); flat[1] *= 0.5; flat /= np.linalg.norm(flat)
        up = np.array([0, 1.0, 0])
        x = np.cross(up, flat); x /= np.linalg.norm(x)
        bank = float(np.clip(np.dot(a, x) * 0.04, -0.7, 0.7))
        u = np.cross(flat, x)
        m = np.eye(4); m[:3, 0] = x; m[:3, 1] = -u if np.dot(-u, up) > 0 else u; m[:3, 2] = flat
        m[:3, 0] = np.cross(m[:3, 1], m[:3, 2])
        m = m @ Rz(-bank) @ Rx(-0.35)
        ph = 2 * math.pi * self.flap * t
        wing = 0.15 + 1.0 * math.sin(ph)
        # body bobs against the wingbeat
        m[:3, 3] = p + np.array([0, -0.004 * math.sin(ph), 0])
        return m, wing, False


MOTH_SCALE = 1.6


def moth_parts(m, wing):
    """World matrices for the moth parts given body matrix and wing angle (radians up from flat)."""
    m = m @ S(MOTH_SCALE)
    W = {"moth_fuzz": m, "moth_eyes": m, "moth_ant": m}
    W["moth_wingL"] = m @ T(0.002, 0.0015, 0.002) @ Rz(wing) @ Ry(-0.1)
    W["moth_wingR"] = m @ T(-0.002, 0.0015, 0.002) @ Rz(-wing) @ Ry(0.1)
    return W


# ------------------------------------------------------------------ shots
CRATE_BEFORE = [(SP.CRATE_POS, 0.05), SC.CRATE1_BEFORE, (np.array([1.15, 0, -5.3]), 0.3)]
CRATE_AFTER = [(SP.CRATE_POS, 0.05), SC.CRATE1_AFTER, (np.array([1.15, 0, -5.3]), 0.3)]
LAMP = SP.LAMP
LANT_Y = SP.LAMP_H
ARM_Y = SP.BAR_Y
ARM_TOP = ARM_Y + SP.BAR_R
PIPE_X = SP.PIPE[0]; PIPE_Z = SP.PIPE[2]
END1 = (-0.62, -3.03)        # where Pip stops at the lamp's foot
SIT = (0.52, -2.02)          # where Pip lands after the fall


def shot1():
    """Arrival: wide, low. Pip hops in from the right through the blue fog and stops at the lamp's foot, looks up."""
    dur = 3.25
    pts = [(1.32, -1.05), (1.06, -1.3), (0.8, -1.52), (0.53, -1.7), (0.25, -1.83), (-0.04, -1.9), (-0.33, -1.93), (-0.6, -2.0),
           (-0.77, -2.3), (-0.72, -2.66), END1]
    yaw_path = math.atan2(-(END1[0] - 1.32), -(END1[1] + 1.05))  # facing along travel
    yaw0 = math.atan2(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    hops = []
    t = 0.12
    for i, q in enumerate(pts[1:]):
        prevq = pts[i]
        yaw = math.atan2(q[0] - prevq[0], q[1] - prevq[1])
        hops.append((t, q, yaw))
        t += 0.27
    last_t = t
    H = Hops(pts[0], yaw0, hops, air=0.19, apex=0.06)
    look_yaw = math.atan2(LAMP[0] - END1[0], LAMP[2] - END1[1])

    def pose(t):
        p = A.Pose()(t)
        H.pose(p, t)
        # after arriving: settle, turn to the lamp, tilt back and look up
        if t > last_t:
            u = win(t, last_t + 0.05, last_t + 0.45)
            y0 = p['yaw']; y1 = turn_toward(y0, look_yaw)
            p['yaw'] = y0 + (y1 - y0) * ease('smooth', u)
            # the feet step round with him, left then right: each lifts off its spot at the arrival heading and
            # plants at the lamp heading, so a planted foot neither slides nor twists
            for s, sg, a in (("L", 1, 0.0), ("R", -1, 0.4)):
                v = win(u, a, a + 0.5)
                fy = y0 + (y1 - y0) * ease('smooth', v)
                p['fyaw' + s] = fy - p['yaw']
                if v <= 0:
                    continue
                at = y0 if v < 0.5 else y1
                off = Ry(at)[:3, :3] @ np.array([sg * RB.HIP[0], 0, 0])
                fx, fz = END1[0] + off[0], END1[1] + off[2]
                p['f' + s + 'W'] = np.array([fx, foot_ground(fx, fz, at), fz])
                if v < 1:
                    p['f' + s + 'w'] = math.cos(math.pi * v) ** 2
                    p['f' + s] = np.array([sg * RB.HIP[0], -RB.STAND_H + 0.015 * math.sin(math.pi * v), 0.0])
            look = ease('smooth', win(t, last_t + 0.15, last_t + 0.6))
            p['pitch'] = p['pitch'] - 0.42 * look
            p['gaze'] = np.array([0.0, 0.018 * look])
            p['hL'] = lerp(p['hL'], [0.165, -0.1, 0.03], look); p['hR'] = lerp(p['hR'], [-0.165, -0.1, 0.03], look)
        p['lid'] = 0.18
        p['flame'] = 0.85 + 0.08 * math.sin(t * 23) * math.sin(t * 7.1)
        return p
    return {"name": "s1", "dur": dur, "pose": pose, "moth": None, "crates": CRATE_BEFORE,
            "cam": (C((0, [-1.25, 0.32, 0.55]), (dur, [-1.2, 0.36, 0.15], 'smooth')),
                    C((0, [0.15, 0.55, -2.4]), (1.6, [-0.25, 0.6, -2.8]), (dur, [-0.55, 0.95, -3.1], 'smooth')), const(30), 4.0, None),
            "lamp": const(0.0), "eye": const(4.0), "fogphase": (0.0, 0.25)}


def shot2():
    """Too tall: low behind Pip looking up the post to the dark lantern in the fog; a futile hop-and-reach."""
    dur = 1.5
    x, z = END1
    yaw = math.atan2(LAMP[0] - x, LAMP[2] - z)

    def pose(t):
        p = A.Pose()(t)
        standing(p, x, z, yaw)
        p['pitch'] = -0.42
        p['gaze'] = np.array([0.0, 0.02])
        # hop straight up with the right arm shooting up (telescoping) toward the lantern
        c = win(t, 0.25, 0.4); a = win(t, 0.4, 0.9); l = t - 0.9
        if 0.25 <= t < 0.4:
            d = ease('smooth', c); p['pos'] = p['pos'] + [0, -0.03 * d, 0]; p['sq'] = 1 - 0.1 * d
        elif 0.4 <= t < 0.9:
            h = 0.11 * 4 * a * (1 - a)
            p['pos'] = p['pos'] + [0, -0.03 * (1 - a) * (1 - min(a * 6, 1)) + h, 0]
            p['sq'] = 1 + 0.12 * (1 - ease('out', min(a * 2.5, 1))) + 0.03 * ease('in', max(0, a - 0.75) / 0.25)
            for s in ("L", "R"):
                p['f' + s + 'w'] = 1 - ease('smooth', a / 0.15) if a < 0.5 else ease('smooth', (a - 0.86) / 0.14)
                p['f' + s] = np.array([RB.HIP[0] * (1 if s == "L" else -1), -RB.STAND_H + 0.015 * math.sin(math.pi * a), 0])
        elif t >= 0.9:
            p['sq'] = 1 - 0.12 * math.exp(-l * 15) * math.cos(l * 28)
            p['pos'] = p['pos'] + [0, -0.02 * math.exp(-l * 12) * max(math.cos(l * 24), -0.3), 0]
        reach = ease('out', win(t, 0.38, 0.62)) * (1 - ease('smooth', win(t, 0.95, 1.35)))
        up_local = np.array([-0.05, 0.75, 0.25])
        p['hR'] = lerp([-0.165, -0.1, 0.03], up_local, reach)
        p['hL'] = lerp([0.165, -0.1, 0.03], [0.17, -0.02, 0.06], reach * 0.6)
        p['lid'] = 0.12 + 0.25 * win(t, 1.05, 1.45)
        p['flame'] = 0.9
        return p
    cpos = np.array([-0.42, 0.3, 0.45]); ctgt = np.array([-0.84, 1.6, -3.05])
    return {"name": "s2", "dur": dur, "pose": pose, "moth": None, "crates": CRATE_BEFORE,
            "cam": (C((0, cpos), (dur, cpos + [-0.03, 0.01, -0.12], 'smooth')), C((0, ctgt), (dur, ctgt + [0, -0.03, 0], 'smooth')),
                    const(17), 5.6, None),
            "lamp": const(0.0), "eye": const(4.0), "fogphase": (0.25, 0.4)}


def crate_top_matrix(theta, pivot_side):
    """Top crate placement rocking by theta about one bottom edge (x = +-half in its own frame)."""
    pos, yaw = SC.CRATE1_AFTER
    h = SP.CRATE / 2
    piv = np.array([pivot_side * h, 0, 0])
    M = T(*pos) @ Ry(yaw) @ T(*piv) @ Rz(theta) @ T(*(-piv))
    return M


def shot3():
    """On the stacked crates: stretch everything (legs and arms telescope) - still far short. Wobble, flail, fall."""
    dur = 2.5
    top = SC.CRATE1_AFTER[0] + np.array([0, SP.CRATE, 0])
    yaw = 0.35

    def theta(t):
        # rocking of the top crate about its bottom edges (positive tilts toward +x)
        if t < 1.25:
            return 0.0
        u = t - 1.25
        th = 0.05 * math.sin(2 * math.pi * 2.0 * u) * min(u * 2.5, 1.0) * (1 + 0.6 * u)
        if t > 2.05:
            v = t - 2.05
            th = th * math.exp(-v * 3) + 0.12 * math.sin(min(v / 0.25, 1) * math.pi / 2) * math.exp(-max(v - 0.25, 0) * 4)
        return th

    def crate_m(t):
        th = theta(t)
        return crate_top_matrix(th, 1 if th >= 0 else -1)

    def pose(t):
        p = A.Pose()(t)
        M = crate_m(t)
        local_c = np.array([-0.02, SP.CRATE, 0.02])       # Pip's spot on the crate top (crate frame)
        stand = (M @ np.r_[local_c, 1])[:3]
        Rc = M[:3, :3]
        p['yaw'] = yaw
        ext = ease('smooth', win(t, 0.4, 0.85)) * (1 - ease('smooth', win(t, 1.35, 1.65)))
        legL = RB.LEG_REST + (RB.LEG_MAX - 0.01 - RB.LEG_REST) * ext
        crouch = 0.03 * bump(t, 0.0, 0.5) * (t < 0.42)
        body = stand + Rc @ np.array([0, RB.STAND_H + (legL - RB.LEG_REST) - crouch, 0])
        p['pos'] = body
        tremble = 0.004 * math.sin(t * 70) * bump(t, 0.85, 1.4)
        p['pos'] = p['pos'] + np.array([tremble, 0, 0])
        p['sq'] = 1 + 0.1 * ext - 0.08 * (crouch / 0.03 if crouch else 0)
        p['pitch'] = -0.35 * ease('smooth', win(t, 0.1, 0.6))
        p['roll'] = -math.atan2(Rc[0, 1], Rc[1, 1]) * 0.6
        cyaw = SC.CRATE1_AFTER[1]
        for s, sg in (("L", 1), ("R", -1)):
            off_c = Ry(yaw - cyaw)[:3, :3] @ np.array([sg * RB.HIP[0], 0, 0])
            fp = (M @ np.r_[local_c + off_c, 1])[:3]
            p['f' + s + 'W'] = fp; p['f' + s + 'w'] = 1.0
            p['frot' + s] = Rc @ Ry(yaw - cyaw)[:3, :3]
        # arms: reach straight up, telescoped; then windmill
        up = ease('out', win(t, 0.45, 0.85)) * (1 - ease('smooth', win(t, 1.2, 1.45)))
        for s, sg in (("L", 1), ("R", -1)):
            rest = np.array([sg * 0.165, -0.1, 0.03])
            reach = np.array([sg * 0.09, 0.82, 0.12])
            h = lerp(rest, reach, up)
            if t > 1.3:
                w = ease('smooth', win(t, 1.3, 1.45))
                ang = (t - 1.3) * 2 * math.pi * 2.6 * sg + (0 if sg > 0 else math.pi)
                circ = np.array([sg * 0.21, 0.12 + 0.1 * math.sin(ang), 0.1 * math.cos(ang)])
                h = lerp(h, circ, w)
            p['h' + s] = h
        p['lid'] = 0.1 if t < 1.3 else 0.0
        p['gaze'] = np.array([0.0, 0.02 * (1 - win(t, 1.3, 1.5))]) + np.array([0.006 * math.sin(t * 17), -0.01 * win(t, 1.3, 1.5)])
        # the fall: from 2.15 the feet lose the crate; Pip arcs back and down toward +x out of frame
        if t > 2.12:
            u = t - 2.12
            g = 9.0
            v0 = np.array([1.25, 1.25, 0.55])
            p0 = body
            p['pos'] = p0 + v0 * u + np.array([0, -0.5 * g * u * u, 0])
            p['pitch'] = p['pitch'] - 4.5 * u
            p['roll'] = p['roll'] - 1.2 * u
            for s in ("L", "R"):
                p['f' + s + 'w'] = max(0.0, 1 - u / 0.06)
                p['frot' + s] = None
                p['f' + s] = np.array([RB.HIP[0] * (1 if s == "L" else -1), -RB.STAND_H + 0.02, 0.05])
            p['lid'] = 0.0
            p['sq'] = 1.05
            up = ease('out', win(u, 0.0, 0.15))
            side = Ry(yaw)[:3, :3] @ np.array([1.0, 0, 0])
            for s_, sg in (("L", 1), ("R", -1)):
                p['h' + s_ + 'W'] = p['pos'] + side * sg * 0.2 + np.array([0, 0.28, 0]); p['h' + s_ + 'w'] = up
        p['flame'] = 0.95 + 0.25 * bump(t, 0.5, 1.2)
        return p
    cpos = np.array([1.05, 0.5, -0.62])
    return {"name": "s3", "dur": dur, "pose": pose, "moth": None, "crates": CRATE_AFTER, "crate_anim": (1, crate_m),
            "cam": (C((0, cpos), (dur, cpos + [0.04, 0.05, 0.04], 'smooth')),
                    C((0, [-0.4, 1.85, -2.65]), (0.9, [-0.45, 2.1, -2.7]), (1.7, [-0.35, 1.9, -2.6]), (dur, [-0.2, 1.65, -2.5], 'smooth')),
                    const(24), 5.6, None),
            "lamp": const(0.0), "eye": const(4.5), "fogphase": (0.4, 0.65)}


def sit_pose(p, x, z, yaw, slump=1.0):
    """Sitting on the cobbles: the body's lowest point on the ground, legs forward."""
    g = gh(x, z, 0.08)
    p['pos'] = np.array([x, g + RB.R * RB.EGG * 0.985, z])
    p['yaw'] = yaw
    p['pitch'] = 0.08 * slump
    for s, sg in (("L", 1), ("R", -1)):
        off = Ry(yaw)[:3, :3] @ np.array([sg * 0.08, 0, 0.15])
        fx, fz = x + off[0], z + off[2]
        p['f' + s + 'W'] = np.array([fx, foot_ground(fx, fz, yaw), fz]); p['f' + s + 'w'] = 1.0
        p['fpitch' + s] = 0.0
        ho = Ry(yaw)[:3, :3] @ np.array([sg * 0.215, 0, 0.04])
        hx, hz = x + ho[0], z + ho[2]
        p['h' + s + 'W'] = np.array([hx, gh(hx, hz, 0.03) + 0.05, hz]); p['h' + s + 'w'] = 1.0
        p['h' + s] = np.array([sg * 0.2, -0.1, 0.05])
    return p


def shot4():
    """The landing: low and close on the cobbles. Pip drops in, lands on its bottom, bounces, slumps."""
    dur = 1.25
    x, z = SIT
    yaw = 0.95
    t_hit = 0.2

    def pose(t):
        p = A.Pose()(t)
        sit_pose(p, x, z, yaw)
        rest = p['pos'].copy()
        if t < t_hit:
            u = t_hit - t
            p['pos'] = rest + np.array([-0.35 * u, 4.2 * u - 0.5 * 2.0 * u * u * 0, -0.1 * u])
            p['pitch'] = -0.9 * u / t_hit
            p['sq'] = 1.08
            for s in ("L", "R"):
                p['f' + s + 'w'] = 0.0
                p['f' + s] = np.array([RB.HIP[0] * (1 if s == "L" else -1) * 1.2, -0.11, 0.15])
                p['h' + s] = np.array([0.2 * (1 if s == "L" else -1), 0.12, -0.02])
                p['h' + s + 'w'] = 0.0
            p['lid'] = 0.0
        else:
            u = t - t_hit
            for s_ in ("L", "R"):
                p['f' + s_ + 'w'] = ease('smooth', win(u, 0.0, 0.06))
                p['f' + s_] = np.array([RB.HIP[0] * (1 if s_ == "L" else -1) * 1.2, -0.11, 0.15])
            # impact squash, a small bounce at 0.18 s, settle
            b = 0.035 * max(0.0, math.sin(min(u, 0.3) / 0.3 * math.pi)) if u < 0.3 else 0.0
            p['pos'] = rest + np.array([0, b, 0])
            sq = 1 - 0.24 * math.exp(-u * 14) * math.cos(u * 24) if u < 0.3 else 1 - 0.08 * math.exp(-(u - 0.3) * 12) * math.cos((u - 0.3) * 30)
            p['sq'] = sq
            pass
            p['lid'] = 1.0 if u < 0.25 else 1.0 - 0.45 * ease('smooth', win(t, t_hit + 0.4, t_hit + 0.9))
            # arms flop down onto the ground
            fl = ease('out', win(u, 0, 0.3))
            for s, sg in (("L", 1), ("R", -1)):
                p['h' + s] = np.array([sg * 0.2, 0.12, -0.02])
                p['h' + s + 'w'] = fl
            p['pitch'] = 0.08 + 0.1 * ease('smooth', win(t, t_hit + 0.5, dur))
        p['flame'] = 1.0 - 0.6 * ease('smooth', win(t, t_hit, t_hit + 0.6))
        return p
    cpos = np.array([1.12, 0.16, -1.42])
    return {"name": "s4", "dur": dur, "pose": pose, "moth": None, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + [-0.02, 0.0, -0.03], 'smooth')),
                    C((0, [0.5, 0.2, -2.05]), (dur, [0.5, 0.17, -2.05], 'smooth')), const(35), 4.0, None),
            "lamp": const(0.0), "eye": C((0, 4.5), (0.2, 4.5), (0.8, 1.8, 'smooth')), "fogphase": (0.65, 0.75)}


def eye_world(p):
    W, K = A.pose_parts(p)
    return K['eye']


def shot5():
    """The moth: close on slumped Pip, flame low. A moth drifts in, lands on the glass. Pip lights up and follows it."""
    dur = 3.5
    x, z = SIT
    yaw = 0.95
    t_land, t_off = 1.75, 2.6
    target_yaw = math.atan2(PIPE_X - x, PIPE_Z - z)
    h0 = math.sqrt(0.08 ** 2 - RB.DOME_R ** 2)
    pdir = np.array([0.0, 0.62, 0.78]); pdir /= np.linalg.norm(pdir)

    def core(t):
        """Pip's pose without the moth-driven gaze."""
        p = A.Pose()(t)
        sit_pose(p, x, z, yaw, slump=1.0)
        breathe(p, t, 0.004, 0.4)
        sigh = bump(t, 0.1, 1.0)
        p['pos'] = p['pos'] + np.array([0, 0.008 * sigh, 0])
        p['lid'] = 0.55 - 0.1 * sigh
        p['flame'] = 0.4
        if t > t_land:
            u = t - t_land
            p['lid'] = float(lerp(p['lid'], -0.05, ease('out', win(u, 0.05, 0.18))))
            p['flame'] = 0.4 + 0.85 * ease('smooth', win(u, 0.1, 0.6))
            p['sq'] = p['sq'] * (1 + 0.06 * math.exp(-u * 8) * math.sin(u * 30) * (u > 0.08))
            p['pos'] = p['pos'] + np.array([0, 0.012 * bump(u, 0.08, 0.35), 0])
            p['pitch'] = p['pitch'] - 0.25 * ease('smooth', win(u, 0.1, 0.4))
        if t > 2.75:
            # stand up: feet step under the hips (lifted), body rises, turn toward the drainpipe
            u = ease('smooth', win(t, 2.85, 3.3))
            yy = yaw + (target_yaw - yaw) * ease('smooth', win(t, 2.75, 3.4))
            sp = A.Pose()(t)
            standing(sp, x - 0.02, z - 0.02, yaw + (target_yaw - yaw) * 0.6)
            p['pos'] = lerp(p['pos'], sp['pos'], u)
            p['yaw'] = yy
            st = win(t, 2.92, 3.18)
            for s in ("L", "R"):
                a0 = p['f' + s + 'W']; a1 = sp['f' + s + 'W']
                p['f' + s + 'W'] = lerp(a0, a1, ease('smooth', st)) + np.array([0, 0.03 * math.sin(math.pi * st), 0])
                p['f' + s + 'w'] = 1.0 if (st <= 0 or st >= 1) else 0.995
                p['fyaw' + s] = (yaw + (target_yaw - yaw) * 0.6 - yy) * ease('smooth', st) if st < 1 else (yaw + (target_yaw - yaw) * 0.6 - yy)
                p['h' + s + 'w'] = 1 - ease('smooth', win(t, 2.8, 3.0))
                p['h' + s] = np.array([0.17 * (1 if s == "L" else -1), -0.08, 0.04])
            p['pitch'] = p['pitch'] * (1 - u) - 0.15 * u
        return p

    def perch_frame(t):
        E = A.pose_parts(core(t))[1]['eye']
        c = (E @ np.array([0, 0, -h0 + 0.006, 1]))[:3]
        n = E[:3, :3] @ pdir
        return c + n * 0.08, n

    def perched(t):
        pos, n = perch_frame(t)
        fwd = Ry(yaw + 2.2)[:3, :3] @ np.array([0, 0, 1.0])
        fwd = fwd - n * np.dot(fwd, n); fwd /= np.linalg.norm(fwd)
        xx = np.cross(n, fwd)
        m = np.eye(4); m[:3, 0] = xx; m[:3, 1] = n; m[:3, 2] = fwd; m[:3, 3] = pos + n * 0.0072 * MOTH_SCALE
        u = t - t_land
        fan = 0.35 * bump(t, t_land + 0.25, t_off - 0.1)
        wing = -0.25 + fan + 0.9 * math.exp(-u * 9) * math.cos(u * 40)
        return m, wing, True

    land_pt = perch_frame(t_land)
    off_pt = perch_frame(t_off)
    way = [(0.35, [x + 0.5, 1.0, z - 1.1]), (0.8, [x + 0.2, 0.62, z - 0.42]), (1.15, [x + 0.12, 0.42, z + 0.05]),
           (1.45, [x - 0.05, 0.36, z + 0.25]), (t_land, land_pt[0] + land_pt[1] * 0.0072 * MOTH_SCALE)]
    way2 = [(t_off, off_pt[0] + off_pt[1] * 0.0072 * MOTH_SCALE), (2.8, off_pt[0] + np.array([-0.06, 0.12, 0.0])), (3.1, [x - 0.3, 0.75, z - 0.25]),
            (3.5, [0.05, 1.25, -2.3])]
    M1 = MothPath(way); M2 = MothPath(way2)

    def moth(t):
        if t < 0.35:
            return None
        if t < t_land:
            return M1.state(t)
        if t <= t_off:
            return perched(t)
        return M2.state(t)

    def pose(t):
        p = core(t)
        mo = moth(t)
        if mo is not None:
            W, K = A.pose_parts(core(t))
            E = K['eye']
            mp = np.linalg.inv(E) @ np.r_[mo[0][:3, 3], 1]
            g = mp[:2] / max(np.linalg.norm(mp[:3]), 1e-3) * 0.02
            follow = ease('smooth', win(t, 0.6, 1.0))
            p['gaze'] = np.clip(g, -0.02, 0.022) * follow
        if t > 2.9:
            p['gaze'] = lerp(p['gaze'], [0.004, 0.012], ease('smooth', win(t, 2.9, 3.3)))
        return p
    E0 = A.pose_parts(core(0.0))[1]['eye']
    cam_target = (E0 @ np.array([0, 0.0, 0, 1]))[:3]
    fwd = np.array([math.sin(yaw), 0, math.cos(yaw)])
    side = np.array([math.cos(yaw), 0, -math.sin(yaw)])
    cpos = cam_target + fwd * 0.85 + side * -0.2 + np.array([0, 0.05, 0])
    return {"name": "s5", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + fwd * -0.06 + [0, 0.02, 0], 'smooth')),
                    C((0, cam_target + [0, 0.02, 0]), (2.6, cam_target + [0, 0.03, 0]), (dur, cam_target + [-0.08, 0.08, -0.05], 'smooth')),
                    const(40), 2.8, None),
            "lamp": const(0.0), "eye": C((0, 1.8), (t_land + 0.1, 1.8), (t_land + 0.6, 2.8, 'smooth')), "fogphase": (0.75, 1.0)}


def collar_grip(y, s):
    """World hand target on the drainpipe collar at height y; s = +1 Pip's left (world +z), -1 right."""
    return np.array([PIPE_X + 0.086, y + 0.0, PIPE_Z + s * 0.07])


def hang_pos(y_collar, k=1.0):
    """Body centre hanging under a collar with the arm telescopes closed (k=1) or extended."""
    return np.array([PIPE_X + 0.235, y_collar - 0.15, PIPE_Z])


def shot6a():
    """The climb begins: low by the pipe. Pip grapples the first collar with telescoping arms and winches up."""
    dur = 1.5
    yaw = -math.pi / 2
    x0 = PIPE_X + 0.24
    c1 = 0.9; c2 = 1.8

    def pose(t):
        p = A.Pose()(t)
        standing(p, x0, PIPE_Z, yaw)
        p['pitch'] = -0.35 * ease('smooth', win(t, 0.0, 0.25))
        p['gaze'] = np.array([0, 0.02])
        p['poleL'] = np.array([1.0, 0.1, -0.2]); p['poleR'] = np.array([-1.0, 0.1, -0.2])
        # shoot both arms up to collar 1 (world targets)
        g = ease('out', win(t, 0.18, 0.42))
        for s, sg in (("L", 1), ("R", -1)):
            p['h' + s + 'W'] = collar_grip(c1, sg); p['h' + s + 'w'] = g
            p['h' + s] = np.array([sg * 0.12, 0.25, 0.1])
        # winch: body rises to hang under the collar, feet leave the ground
        w = ease('smooth', win(t, 0.5, 1.05))
        if t > 0.5:
            hp = hang_pos(c1)
            p['pos'] = lerp(p['pos'], hp, w)
            for s in ("L", "R"):
                p['f' + s + 'w'] = 1 - ease('smooth', win(t, 0.5, 0.62))
                p['f' + s] = np.array([RB.HIP[0] * (1 if s == "L" else -1), -RB.STAND_H + 0.0, -0.02])
            p['sq'] = 1 + 0.06 * bump(t, 0.5, 1.05)
        # re-grapple higher: arms shoot to collar 2 at the end
        if t > 1.1:
            g2 = ease('out', win(t, 1.12, 1.36))
            for s, sg in (("L", 1), ("R", -1)):
                p['h' + s + 'W'] = lerp(collar_grip(c1, sg), collar_grip(c2, sg), g2)
            p['pos'] = p['pos'] + np.array([0, -0.02 * bump(t, 1.08, 1.3), 0])
        # legs dangle with a little kick
        if t > 0.6:
            for s, sg in (("L", 1), ("R", -1)):
                p['f' + s] = np.array([sg * (RB.HIP[0] + 0.01), -RB.STAND_H - 0.01, -0.03 + 0.025 * math.sin(t * 9 + sg)])
        p['lid'] = 0.0
        p['flame'] = 1.25
        return p

    def moth(t):
        M = MothPath([(0.0, [PIPE_X + 0.35, 1.0, PIPE_Z + 0.4]), (0.6, [PIPE_X + 0.2, 1.45, PIPE_Z + 0.15]),
                      (1.1, [PIPE_X + 0.3, 1.85, PIPE_Z - 0.1]), (1.5, [PIPE_X + 0.18, 2.3, PIPE_Z + 0.12])])
        return M.state(t)
    cpos = np.array([-0.3, 0.55, -4.75])
    return {"name": "s6a", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + [0.02, 0.22, 0.04], 'smooth')),
                    C((0, [-1.42, 0.62, -3.35]), (dur, [-1.42, 1.1, -3.35], 'smooth')), const(28), 4.0, None),
            "lamp": const(0.0), "eye": const(5.0), "fogphase": (1.0, 1.2)}


def shot6b():
    """High on the pipe: the last winch to the collar beside the lamp, then a hop across onto the ladder bar."""
    dur = 1.75
    c = 3.6
    yaw0 = -math.pi / 2
    land = np.array([SP.LAMP[0] - 0.38, ARM_TOP, SP.LAMP[2]])

    def pose(t):
        p = A.Pose()(t)
        p['yaw'] = yaw0
        w = ease('smooth', win(t, 0.0, 0.55))
        start = hang_pos(c) + np.array([0, -0.6, 0])
        p['pos'] = lerp(start, hang_pos(c), w)
        for s, sg in (("L", 1), ("R", -1)):
            p['h' + s + 'W'] = collar_grip(c, sg); p['h' + s + 'w'] = 1.0
            p['f' + s] = np.array([sg * (RB.HIP[0] + 0.01), -RB.STAND_H - 0.01, -0.03 + 0.025 * math.sin(t * 9 + sg)])
            p['f' + s + 'w'] = 0.0
        p['pitch'] = -0.2
        p['gaze'] = np.array([0.012, 0.01])
        p['poleL'] = np.array([1.0, 0.1, -0.2]); p['poleR'] = np.array([-1.0, 0.1, -0.2])
        # look at the bar, swing, hop across (release hands), land on the bar facing +z
        if t > 0.6:
            p['gaze'] = np.array([0.02 * ease('smooth', win(t, 0.6, 0.8)), 0.0])
            sw = 0.03 * math.sin((t - 0.6) * 9) * (1 - win(t, 0.6, 1.0))
            p['pos'] = p['pos'] + np.array([0, 0, sw])
        if t > 0.95:
            u = win(t, 0.95, 1.3)
            a = hang_pos(c); b = land + np.array([0, RB.STAND_H, 0])
            p['pos'] = arc(a, b, 0.1, ease('lin', u))
            p['yaw'] = yaw0 + (0.0 - yaw0) * ease('smooth', u)
            for s, sg in (("L", 1), ("R", -1)):
                p['h' + s + 'w'] = 1 - ease('smooth', win(t, 0.88, 0.97))
                p['h' + s] = np.array([sg * 0.19, 0.0, 0.0])
                p['f' + s] = np.array([sg * RB.HIP[0], -RB.STAND_H + 0.012 * (1 - u) + 0.003 * u + 0.012 * math.sin(math.pi * u), 0.0])
            p['sq'] = 1 + 0.1 * (1 - ease('out', min(u * 2, 1)))
            p['pitch'] = -0.2 * (1 - u)
            if u >= 1:
                pass
        if t >= 1.3:
            l = t - 1.3
            p['pos'] = land + np.array([0, RB.STAND_H, 0])
            p['yaw'] = 0.0
            for s, sg in (("L", 1), ("R", -1)):
                p['f' + s + 'W'] = np.array([land[0] + sg * RB.HIP[0], ARM_TOP + 0.0025, land[2]]); p['f' + s + 'w'] = 1.0
                p['h' + s] = np.array([sg * (0.2 + 0.03 * math.sin(l * 20) * math.exp(-l * 4)), 0.02 + 0.04 * math.exp(-l * 5), 0.0])
            p['sq'] = 1 - 0.12 * math.exp(-l * 14) * math.cos(l * 26)
            p['roll'] = 0.12 * math.exp(-l * 5) * math.sin(l * 16)
            p['pos'] = p['pos'] + np.array([0, -0.015 * math.exp(-l * 12), 0])
        p['lid'] = 0.0
        p['flame'] = 1.25
        return p

    def moth(t):
        M = MothPath([(0.0, [-1.3, 3.5, -2.95]), (0.5, [-1.0, 3.48, -2.6]), (1.0, [-0.6, 3.8, -3.0]), (1.4, [-0.95, 4.35, -3.3]),
                      (1.75, [-1.35, 4.0, -2.85])])
        return M.state(t)
    cpos = np.array([-0.3, 3.0, -1.55])
    return {"name": "s6b", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + [0.05, 0.12, 0.02], 'smooth')),
                    C((0, [-1.3, 3.5, -3.2]), (dur, [-1.2, 3.65, -3.05], 'smooth')), const(28), 4.0, None),
            "lamp": const(0.0), "eye": const(5.0), "fogphase": (1.2, 1.4)}


def shot7():
    """The lighting: Pip shuffles along the bar, turns its eye up to the lantern, the flame flares and an ember jumps."""
    dur = 2.5
    x0 = SP.LAMP[0] - 0.38; x1 = SP.LAMP[0] - 0.3
    z = SP.LAMP[2]
    t_fire, t_catch = 1.25, 1.62
    mantle = SP.lamp()["mantle_pos"] if False else np.array([SP.LAMP[0], SP.LAMP_H + 0.195, SP.LAMP[2]])

    def pose(t):
        p = A.Pose()(t)
        # two small sideways hops along the bar
        u1 = win(t, 0.1, 0.32); u2 = win(t, 0.42, 0.64)
        xa = x0 + (x1 - x0) * 0.5 * (ease('smooth', u1) + ease('smooth', u2))
        hop = 0.025 * (math.sin(math.pi * u1) + math.sin(math.pi * u2))
        yaw = 1.05 * ease('smooth', win(t, 0.6, 1.0))
        p['pos'] = np.array([xa, ARM_TOP + RB.STAND_H + hop, z])
        p['yaw'] = yaw
        for s, sg in (("L", 1), ("R", -1)):
            fx = xa + sg * RB.HIP[0]
            p['f' + s + 'W'] = np.array([fx, ARM_TOP, z]); p['f' + s + 'w'] = 1.0 if (u1 in (0.0, 1.0) and u2 in (0.0, 1.0)) else 0.0
            p['f' + s] = np.array([sg * RB.HIP[0], -RB.STAND_H + hop * 0.3, 0])
            p['fyaw' + s] = -yaw
            # hold the lamp post with one hand for balance (left hand on the column)
        p['pitch'] = -0.55 * ease('smooth', win(t, 0.7, 1.1))
        p['gaze'] = np.array([0.0, 0.02 * ease('smooth', win(t, 0.7, 1.0))])
        p['lid'] = 0.12 - 0.17 * ease('out', win(t, 1.0, 1.15))
        fl = 1.2 + 1.0 * bump(t, 1.0, 1.45)
        p['flame'] = fl
        # anticipation squash before the ember, recoil and delight after the catch
        p['sq'] = 1 - 0.08 * bump(t, 1.0, 1.25) + 0.1 * bump(t, 1.22, 1.4)
        if t > t_catch:
            u = t - t_catch
            p['pitch'] = p['pitch'] + 0.25 * math.exp(-u * 5) * math.sin(min(u * 10, math.pi / 2))
            p['sq'] = p['sq'] * (1 + 0.07 * math.sin(u * 22) * math.exp(-u * 4))
            p['pos'] = p['pos'] + np.array([0, 0.03 * bump(u, 0.35, 0.65), 0])
            for s in ("L", "R"):
                p['f' + s + 'w'] = 1.0 if not (0.35 < u < 0.65) else 0.0
            p['flame'] = 1.25
        hands = ease('smooth', win(t, 1.75, 2.1))
        for s, sg in (("L", 1), ("R", -1)):
            p['h' + s] = lerp([sg * 0.17, -0.11, -0.03], [sg * 0.2, 0.13, -0.02], hands)

        return p

    def ember(t):
        if not (t_fire <= t <= t_catch):
            return None
        p = pose(t_fire)
        start = A.pose_parts(p)[1]['flame_world']
        u = win(t, t_fire, t_catch)
        return arc(start, mantle, 0.08, ease('smooth', u))

    def moth(t):
        M = MothPath([(0.0, [-0.62, 3.85, -2.66]), (0.8, [-0.64, 4.05, -3.38]), (1.6, [-1.36, 4.0, -3.3]), (2.5, [-1.0, 4.4, -2.6])])
        return M.state(t)
    cpos = np.array([-1.12, 3.42, -1.75])
    return {"name": "s7", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER, "ember": ember,
            "cam": (C((0, cpos), (dur, cpos + [-0.08, 0.04, 0.12], 'smooth')),
                    C((0, [-1.18, 3.62, -3.0]), (1.3, [-1.14, 3.7, -3.0]), (dur, [-1.12, 3.68, -3.0], 'smooth')), const(35), 4.0, None),
            "lamp": lambda t: float(np.clip((t - t_catch) / 0.12, 0, 1)), "eye": C((0, 5.0), (1.0, 5.0), (1.3, 9.0), (1.7, 5.0)),
            "fogphase": (1.4, 1.65), "lights_after": (t_catch, {"far": 0.4, "skyslot": 0.45, "sky": 0.6})}


def shot8():
    """Warmth: wide down the alley. Golden light pours through the fog; Pip sits on the bar, the moth circles the lamp."""
    dur = 3.25
    x = SP.LAMP[0] - 0.3; z = SP.LAMP[2]

    def pose(t):
        p = A.Pose()(t)
        p['pos'] = np.array([x, ARM_TOP + 0.02 + RB.R * RB.EGG * 0.9, z])
        p['yaw'] = 0.35
        p['pitch'] = -0.15
        for s, sg in (("L", 1), ("R", -1)):
            swing = 0.05 * math.sin(t * 3.2 + sg * 1.4)
            p['f' + s] = np.array([sg * 0.07, -0.22, 0.09 + swing]); p['f' + s + 'w'] = 0.0
            p['fpitch' + s] = 0.3
            p['h' + s + 'W'] = np.array([x + sg * 0.17, ARM_TOP + 0.05, z + 0.01]); p['h' + s + 'w'] = 1.0
        breathe(p, t, 0.004, 0.5)
        p['gaze'] = np.array([0.012 * math.sin(t * 1.3), 0.018])
        p['lid'] = 0.08
        p['flame'] = 1.2
        return p

    def moth(t):
        c = np.array([SP.LAMP[0], SP.LAMP_H + 0.3, SP.LAMP[2]])
        a = t * 2.4
        pos = c + np.array([0.32 * math.cos(a), 0.06 * math.sin(a * 2.3), 0.32 * math.sin(a)])
        M = MothPath([(t - 0.01, c + np.array([0.32 * math.cos(a - 0.024), 0.06 * math.sin((a - 0.024) * 2.3), 0.32 * math.sin(a - 0.024)])),
                      (t, pos), (t + 0.01, c + np.array([0.32 * math.cos(a + 0.024), 0.06 * math.sin((a + 0.024) * 2.3), 0.32 * math.sin(a + 0.024)]))])
        return M.state(t)
    return {"name": "s8", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER,
            "cam": (C((0, [0.35, 3.05, -0.45]), (dur, [0.5, 3.25, 0.25], 'smooth')),
                    C((0, [-0.95, 2.75, -3.15]), (dur, [-0.9, 2.62, -3.2], 'smooth')), const(24), 5.6, None),
            "lamp": const(1.0), "eye": const(5.0), "fogphase": (1.65, 1.95), "lights": {"far": 0.25, "skyslot": 0.3, "sky": 0.5, "moon": 0.5}, "rim": 0.25, "downlight": 700.0}


ALL = [shot1, shot2, shot3, shot4, shot5, shot6a, shot6b, shot7, shot8]
