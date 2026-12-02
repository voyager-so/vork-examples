"""Lamplighter: the newer shots and the drizzle over the shots in shots.py.

New: s1b (the mouse and the focus pull), s5r (rain on Pip, the flame gutters), s8 (the plop onto the bar),
s9 (the lamp's cone in the rain: the last image). The shots.py shots get rain and restaging where noted.
"""
import math
import numpy as np
import anim as A
import robot as RB
import setpiece as SP
import scene as SC
import mouse as MS
import shots as SH
from anim import C, const, arc
from shots import (gh, foot_ground, ease, lerp, win, bump, wobble, standing, breathe, sit_pose, MothPath, Hops,
                   CRATE_BEFORE, CRATE_AFTER, LAMP, END1, SIT, ARM_TOP, PIPE_X, PIPE_Z, MOTH_SCALE)
from mesh import T, S, Rx, Ry, Rz

ALLEY = (-1.66, 1.66)


def rain(box, density=55.0, **kw):
    d = {"box": box, "density": density}
    d.update(kw)
    return d


def sills_near(z0, z1):
    """Drip sources: window sills and the lamp's arm ends inside a z range."""
    out = []
    for side in (-1, 1):
        for (a, b, y0, y1) in SP.facade_openings(side):
            if y0 > 0.01 and z0 < (a + b) / 2 < z1 and y0 < 4.5:
                x = side * (SP.WALL_X - 0.09)
                out.append(([x, y0 - 0.03, (a + b) / 2 + 0.15], 0.9))
                out.append(([x, y0 - 0.03, (a + b) / 2 - 0.2], 1.3))
    if z0 < LAMP[2] < z1:
        out.append(([LAMP[0] - 0.42, SP.LAMP_H - 0.35, LAMP[2]], 0.7))
        out.append(([LAMP[0] + 0.42, SP.LAMP_H - 0.35, LAMP[2]], 1.1))
        out.append(([LAMP[0] + 0.12, SP.LAMP_H - 0.01, LAMP[2] + 0.12], 1.6))
    return out


def with_extras(fn, **extra):
    def f():
        d = fn()
        d.update(extra)
        return d
    f.__name__ = fn.__name__
    return f


# ------------------------------------------------------------------ s1b: the mouse
def shot1b():
    """Low on the cobbles near the cat's bowl. A mouse scurries in, stops a hand's width from the lens, sniffs, rears
    up toward the small robot under the lamp, then darts away: focus swaps from the mouse to Pip, alone."""
    dur = 3.0
    x, z = END1
    yaw = math.atan2(LAMP[0] - x, LAMP[2] - z)
    cam = np.array([-0.5, 0.062, -1.18])
    pip_eye = np.array([x, 0.33, z])
    fwd = pip_eye - cam; fwd[1] = 0; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)

    def at(f, r):
        q = cam + fwd * f + right * r
        return (float(q[0]), float(q[2]))
    stop = at(0.34, -0.01)
    way = [(0.0, at(0.46, -0.42)), (0.2, at(0.39, -0.28)), (0.42, at(0.34, -0.11)), (0.56, stop), (1.72, stop),
           (1.95, at(0.39, 0.1)), (2.2, at(0.52, 0.36)), (2.6, at(0.8, 0.85))]
    to_cam = math.atan2(cam[0] - stop[0], cam[2] - stop[1])

    to_pip = math.atan2(x - stop[0], z - stop[1])

    def acts(t, st):
        o = {}
        if 0.56 <= t <= 1.8:
            u = t - 0.56
            # skid to a stop, then sniff (nose and whiskers at 8 Hz), ears flick, rear up and look at Pip
            o['sniff'] = 0.6 * (0.5 + 0.5 * math.sin(t * 2 * math.pi * 8)) * bump(t, 0.6, 1.75)
            o['whisk'] = 0.12 * math.sin(t * 2 * math.pi * 8 + 0.4) * bump(t, 0.6, 1.75)
            o['hp'] = -0.12 * math.exp(-u * 10) + 0.05 * math.sin(t * 2 * math.pi * 4) * bump(t, 0.62, 0.95)
            rear = ease('smooth', win(t, 0.9, 1.08)) * (1 - ease('smooth', win(t, 1.45, 1.62)))
            o['rear'] = 0.55 * rear
            # first a look at the lens (0.62-0.9), then up toward Pip while rearing
            lc = bump(t, 0.6, 0.95)
            dc = (to_cam - st['yaw'] + math.pi) % (2 * math.pi) - math.pi
            look = ease('smooth', win(t, 0.95, 1.15)) * (1 - ease('smooth', win(t, 1.5, 1.7)))
            dy = (to_pip - st['yaw'] + math.pi) % (2 * math.pi) - math.pi
            o['hy'] = float(np.clip(dy, -0.9, 0.9)) * look + float(np.clip(dc, -1.25, 1.25)) * lc
            o['hp'] = o['hp'] + 0.35 * rear
            o['earflick'] = bump(t, 1.18, 1.3) + 0.6 * bump(t, 0.7, 0.8)
            o['tailwave'] = t * 3.0
            o['tailamp'] = 0.3
            # anticipation: a crouch before the dash
            o['bob'] = -0.003 * bump(t, 1.6, 1.8)
        return o
    M = MS.Scurry(way, acts)

    def pose(t):
        p = A.Pose()(t)
        standing(p, x, z, yaw)
        breathe(p, t, 0.004, 0.4)
        sigh = ease('smooth', win(t, 2.15, 2.75))
        p['pitch'] = -0.42 + 0.22 * sigh
        p['gaze'] = np.array([0.0, 0.018 - 0.012 * sigh])
        p['lid'] = 0.2 + 0.2 * sigh
        p['flame'] = 0.85 - 0.15 * sigh + 0.05 * math.sin(t * 19) * math.sin(t * 6.3)
        return p

    def focus(t, samples):
        mst = M.state(t)
        W = MS.pose_parts(mst, lambda a, b: gh(a, b, 0.0))
        mp = (W['head'] @ np.array([0, 0.004, 0.012, 1]))[:3]
        i = int(round(t * 96)); i = min(max(i, 0), len(samples) - 1)
        pe = samples[i][3]['eye'][:3, 3]
        # rack in from Pip to the mouse as it arrives, hold on it, rack back out as it darts away
        k = 1 - ease('smooth', win(t, 0.22, 0.6)) + ease('smooth', win(t, 1.86, 2.42))
        # rack in depth (not position): blend the two subjects' depths along the moving camera's forward axis
        c = cam_pos(t); f = cam_tgt(t) - c; f /= np.linalg.norm(f)
        dm = np.dot(mp - c, f); dp = np.dot(pe - c, f)
        return c + f * (dm + (dp - dm) * k)
    tgt0 = cam + fwd * 1.0 + right * 0.08 + np.array([0, 0.07, 0])
    cam_pos = C((0, cam), (dur, cam + fwd * 0.03 + [0, 0.004, 0], 'smooth'))
    cam_tgt = C((0, tgt0), (dur, tgt0 + [0, 0.012, 0], 'smooth'))
    return {"name": "s1b", "dur": dur, "pose": pose, "moth": None, "crates": CRATE_BEFORE, "mouse": M,
            "cam": (cam_pos, cam_tgt, const(60), 2.4, focus),
            "clip_start": 0.02, "blades": 7,
            "lamp": const(0.0), "eye": const(3.6), "fogphase": (0.3, 0.42),
            "rain": rain((-1.66, 1.66, 0.0, 4.5, -6.5, -0.7), 70.0, ripples=((-0.2, 1.0, -2.2, -1.0), 7.0),
                         ground=((0.2, 1.3, -1.9, -1.15), 3.0), drips=sills_near(-4.5, -1.0))}


# ------------------------------------------------------------------ s5r: rain on Pip
def shot5r():
    """Close on Pip slumped on the cobbles, flame low. Drizzle taps on the tin and the glass. A fat drop hits the
    glass over the flame: it gutters; Pip flinches and lowers his lid to shield it. """
    dur = 2.5
    x, z = SIT
    yaw = 0.95
    t_big = 1.2

    def pose(t):
        p = A.Pose()(t)
        sit_pose(p, x, z, yaw, slump=1.0)
        breathe(p, t, 0.004, 0.4)
        p['pitch'] = p['pitch'] + 0.05
        p['lid'] = 0.3
        fl = 0.42 + 0.04 * math.sin(t * 17) * math.sin(t * 5.3)
        if t > t_big:
            u = t - t_big
            # gutter: the flame ducks and shivers, then crawls back
            fl = fl * (1 - 0.75 * math.exp(-u * 5.0) * (1 + 0.3 * math.sin(u * 60)))
            p['lid'] = 0.3 + 0.3 * ease('out', win(u, 0.04, 0.16)) - 0.06 * ease('smooth', win(u, 0.3, 1.0))
            p['sq'] = p['sq'] * (1 - 0.05 * math.exp(-u * 12) * math.sin(u * 40) * (u > 0.03))
            p['pitch'] = p['pitch'] + 0.06 * ease('smooth', win(u, 0.05, 0.4))
            p['pos'] = p['pos'] + np.array([0, -0.004 * bump(u, 0.02, 0.25), 0])
            # a shiver
            p['roll'] = 0.02 * math.sin(u * 50) * bump(u, 0.05, 0.5)
        p['flame'] = fl
        p['gaze'] = np.array([0.0, -0.004])
        return p

    E0 = A.pose_parts(pose(0.0))[1]['eye']
    eye = (E0 @ np.array([0, 0, 0, 1]))[:3]
    fwd = np.array([math.sin(yaw), 0, math.cos(yaw)]); side = np.array([math.cos(yaw), 0, -math.sin(yaw)])
    cpos = eye + fwd * 0.72 + side * 0.22 + np.array([0, 0.3, 0])
    ctgt = eye + np.array([0, 0.04, 0]) + side * 0.02
    # the fat drop: on the glass, upper middle, over the flame
    capr = 0.08; h0 = math.sqrt(capr ** 2 - RB.DOME_R ** 2)
    q = np.array([0.008, -0.004, 0.0]); q[2] = (-h0 + 0.006) + math.sqrt(capr ** 2 - q[0] ** 2 - q[1] ** 2)
    nq = (q - np.array([0, 0, -h0 + 0.006])) / capr
    return {"name": "s5r", "dur": dur, "pose": pose, "moth": None, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + fwd * -0.03 + [0, -0.005, 0], 'smooth')), C((0, ctgt), (dur, ctgt + [0, -0.01, 0], 'smooth')),
                    const(50), 4.0, None),
            "lamp": const(0.0), "eye": C((0, 1.9), (t_big, 1.9), (t_big + 0.05, 0.6), (t_big + 0.8, 1.7, 'smooth')), "fogphase": (0.75, 0.85),
            "clip_start": 0.03, "blades": 7,
            "rain": rain((-1.66, 1.66, 0.0, 3.5, -3.6, -0.9), 120.0, hits=(6.0, 0.05, dur), shelter=0.22,
                         hit_extra=[(t_big, ("eye", q, nq))], ripples=((-0.6, 1.0, -2.6, -1.0), 7.0),
                         ground=((0.0, 1.2, -2.6, -1.4), 5.0))}


# ------------------------------------------------------------------ s8: the plop
def sit_bar_height(pitch, roll, sq, yaw=0.0):
    a = RB.R / math.sqrt(sq); b = RB.R * RB.EGG * sq
    Rm = (Ry(yaw) @ Rx(pitch) @ Rz(roll))[:3, :3]
    row = Rm[1]
    return math.sqrt((row[0] * a) ** 2 + (row[1] * b) ** 2 + (row[2] * a) ** 2)


BAR_X = LAMP[0] - 0.34


def sitting_on_bar(p, t, x, yaw, sq=1.0, roll=0.0, pitch=-0.12, swing=1.0):
    p['yaw'] = yaw; p['pitch'] = pitch; p['roll'] = roll; p['sq'] = sq
    p['pos'] = np.array([x, ARM_TOP + sit_bar_height(pitch, roll, sq, 0.0) - 0.0015, LAMP[2]])
    for s, sg in (("L", 1), ("R", -1)):
        sw = 0.05 * math.sin(t * 3.4 + sg * 1.5) * swing
        p['f' + s] = np.array([sg * 0.072, -0.215, 0.085 + sw]); p['f' + s + 'w'] = 0.0
        p['fpitch' + s] = 0.35 + 0.3 * sw
    return p


def shot8():
    """The plop: on the bar beside the lit lantern Pip looks up at what he did, turns to us, lets out a breath,
    telescopes his legs in, scoots his feet off the bar and drops onto it: squash, a wobble for balance, hands
    grab, settle, legs swing."""
    dur = 3.0
    x = BAR_X
    z = LAMP[2]
    t_pull = 0.98                     # legs start to telescope in
    t_tel = 0.11                      # how long the telescope takes
    y_stand = ARM_TOP + RB.STAND_H
    y_low = y_stand - (RB.LEG_REST - RB.LEG_MIN) + 0.01
    yaw_end = 0.3
    sit_y = ARM_TOP + sit_bar_height(-0.12, 0.0, 1.0) - 0.0015
    t_slip = t_pull + t_tel
    t_fall = math.sqrt(2 * (y_low - sit_y) / 9.81)
    t_hit = t_slip + 0.035 + t_fall
    SOLE_Y = ARM_TOP + 0.0025

    def feet_world(p, yaw, t):
        """During the telescope and the slip: feet planted, then scooting forward off the bar before they drop."""
        for s, sg in (("L", 1), ("R", -1)):
            fx = x + sg * RB.HIP[0]
            if t < t_slip:
                p['f' + s + 'W'] = np.array([fx, SOLE_Y, z]); p['f' + s + 'w'] = 1.0
            else:
                u = win(t, t_slip, t_hit + 0.06)
                fz = 0.11 * (1 - (1 - u) ** 2.2)
                body_y = p['pos'][1]
                natural = body_y - 0.205
                fy = natural if fz > 0.088 else max(natural, SOLE_Y + 0.004 * math.sin(math.pi * min(fz / 0.088, 1)))
                p['f' + s + 'W'] = np.array([fx + sg * 0.008 * u, fy, z + fz]); p['f' + s + 'w'] = 0.998
            p['fyaw' + s] = -yaw + 0.0
            p['fpitch' + s] = 0.25 * win(t, t_slip, t_hit) if t >= t_slip else 0.0

    def pose(t):
        p = A.Pose()(t)
        yaw = 1.05 + (yaw_end - 1.05) * ease('smooth', win(t, 0.25, 0.75))
        p['yaw'] = yaw
        look = 1 - ease('smooth', win(t, 0.3, 0.75))
        p['pitch'] = -0.5 * look - 0.05
        p['gaze'] = np.array([0.0, 0.018 * look])
        p['lid'] = 0.1
        p['flame'] = 1.2
        if t < t_hit:
            ex = bump(t, 0.5, 0.85)                       # the exhale
            tel = ease('smoother', win(t, t_pull, t_slip))
            y = y_stand - 0.006 * ex + (y_low - y_stand) * tel
            if t > t_slip + 0.035:
                u = t - (t_slip + 0.035)
                y = y_low - 0.5 * 9.81 * u * u
            p['pos'] = np.array([x, y, z])
            p['sq'] = 1 - 0.04 * ex * (1 - tel) + 0.05 * (t >= t_slip)
            feet_world(p, yaw, t)
            for s, sg in (("L", 1), ("R", -1)):
                p['h' + s] = np.array([sg * 0.17, -0.1 + 0.05 * win(t, t_slip, t_hit), 0.02 + 0.04 * win(t, t_slip, t_hit)])
            p['lid'] = 0.1 + 0.25 * ex + 0.1 * win(t, t_pull, t_hit)
        else:
            u = t - t_hit
            sq = 1 - 0.2 * math.exp(-u * 13) * math.cos(u * 25)
            roll = 0.11 * math.exp(-u * 3.2) * math.sin(u * 8.5) * (u > 0.12)
            pitch = -0.12 + 0.06 * math.exp(-u * 6) * math.sin(u * 14)
            sitting_on_bar(p, t, x, yaw, sq=sq, roll=roll, pitch=pitch, swing=ease('smooth', win(u, 0.45, 1.2)))
            p['pos'] = p['pos'] + np.array([0, 0.008 * max(0.0, math.sin(min(u, 0.22) / 0.22 * math.pi)) * (u < 0.22), 0])
            # feet: from where they landed (world) blending into the free dangle
            q = A.Pose()(t); q['pos'] = p['pos'].copy(); q['yaw'] = yaw
            feet_world(q, yaw, t_hit + 0.06)
            k = ease('smooth', win(u, 0.0, 0.3))
            for s in ("L", "R"):
                p['f' + s + 'W'] = q['f' + s + 'W']; p['f' + s + 'w'] = (1 - k) * 0.998
                p['fyaw' + s] = q['fyaw' + s] * (1 - k)
            # arms fly up and forward on impact, then come down and grab the bar
            fly = math.exp(-u * 7) * (1 - math.exp(-u * 40))
            grab = ease('smooth', win(u, 0.32, 0.55))
            for s, sg in (("L", 1), ("R", -1)):
                p['h' + s] = (np.array([0.17, -0.11 + 0.15 * fly, 0.11 + 0.08 * fly]) if sg > 0 else np.array([-0.205, -0.06 + 0.15 * fly, 0.05 + 0.12 * fly]))
                p['h' + s + 'W'] = np.array([x + sg * 0.168, ARM_TOP + 0.04, z + 0.014]); p['h' + s + 'w'] = grab
            # blink on impact, then a contented look up at the light
            p['lid'] = 0.2 + 0.75 * bump(u, 0.0, 0.3)
            up = ease('smooth', win(u, 0.9, 1.5))
            p['pitch'] = p['pitch'] - 0.2 * up
            p['gaze'] = np.array([0.006 * math.sin(t * 1.3), 0.016 * up])
            breathe(p, t, 0.003, 0.45)
        return p

    def moth(t):
        c = np.array([LAMP[0], SP.LAMP_H + 0.3, LAMP[2]])
        def at(tt):
            a = tt * 2.2 + 1.0
            return c + np.array([0.33 * math.cos(a), 0.07 * math.sin(a * 2.3), 0.33 * math.sin(a)])
        M = MothPath([(t - 0.01, at(t - 0.01)), (t, at(t)), (t + 0.01, at(t + 0.01))])
        return M.state(t)
    cpos = np.array([-0.45, 3.45, -1.62])
    ctgt = np.array([-1.14, 3.66, -3.0])
    return {"name": "s8", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + [0.02, -0.01, 0.06], 'smooth')), C((0, ctgt), (dur, ctgt + [0, -0.02, 0], 'smooth')),
                    const(30), 4.0, None),
            "lamp": const(1.0), "eye": const(5.0), "fogphase": (1.65, 1.85),
            "lights": {"far": 0.2, "skyslot": 0.2, "sky": 0.35, "moon": 0.3}, "rim": 0.6,
            "beam": {"energy": 250.0, "size": 1.1, "blend": 0.15}, "fog": {"lamp_mist": 0.03, "anisotropy": 0.25}, "lampw": 22.0,
            "rain": rain((-1.66, 0.4, 2.2, 5.5, -4.2, -2.3), 80.0, shelter=0.3, shelters=[(LAMP[0], LAMP[2], 0.2)],
                         drips=sills_near(-3.6, -2.4))}


# ------------------------------------------------------------------ s9: the cone (last image)
def shot9():
    """Wide and low: the lamp's cone falling through fog and drizzle onto the wet cobbles; Pip sits on the bar
    beside the lantern, legs swinging, the moth wheeling in the light. The camera cranes up."""
    dur = 3.5
    x = BAR_X

    def pose(t):
        p = A.Pose()(t + 3.0)
        sitting_on_bar(p, t + 3.0, x, 0.3)
        for s, sg in (("L", 1), ("R", -1)):
            p['h' + s + 'W'] = np.array([x + sg * 0.172, ARM_TOP + 0.04, LAMP[2] + 0.012]); p['h' + s + 'w'] = 1.0
        p['pitch'] = -0.32
        p['gaze'] = np.array([0.006 * math.sin(t * 1.3), 0.016])
        p['lid'] = 0.12
        p['flame'] = 1.2
        breathe(p, t, 0.003, 0.45)
        return p

    def moth(t):
        c = np.array([LAMP[0], SP.LAMP_H + 0.3, LAMP[2]])
        def at(tt):
            a = tt * 2.2 + 7.6
            return c + np.array([0.33 * math.cos(a), 0.07 * math.sin(a * 2.3), 0.33 * math.sin(a)])
        M = MothPath([(t - 0.01, at(t - 0.01)), (t, at(t)), (t + 0.01, at(t + 0.01))])
        return M.state(t)
    cpos = np.array([0.6, 1.1, -0.4])
    ctgt = np.array([-0.88, 2.45, -3.1])
    return {"name": "s9", "dur": dur, "pose": pose, "moth": moth, "crates": CRATE_AFTER,
            "cam": (C((0, cpos), (dur, cpos + [0.05, 0.45, 0.35], 'smooth')), C((0, ctgt), (dur, ctgt + [0, 0.2, 0], 'smooth')),
                    const(20), 5.6, None),
            "lamp": const(1.0), "eye": const(5.0), "fogphase": (1.85, 2.1),
            "lights": {"far": 0.15, "skyslot": 0.12, "sky": 0.25, "moon": 0.2, "farlamp": 0.5}, "rim": 0.5,
            "beam": {"energy": 400.0, "size": 1.1, "blend": 0.15}, "fog": {"lamp_mist": 0.12, "anisotropy": 0.25}, "lampw": 40.0,
            "rain": rain((-1.66, 1.66, 0.0, 6.0, -9.0, 0.3), 55.0, shelter=0.28, shelters=[(LAMP[0], LAMP[2], 0.2)],
                         ripples=((-1.6, 1.6, -5.0, 0.2), 6.0), ground=((-0.3, 1.2, -1.6, -0.5), 2.0), drips=sills_near(-6.0, 0.0))}


# ------------------------------------------------------------------ shots.py shots with rain
WIDE_RAIN = rain((-1.66, 1.66, 0.0, 6.0, -10.0, 0.6), 55.0, ripples=((-1.6, 1.6, -5.0, 0.6), 6.0), drips=sills_near(-8.0, 0.6))
shot1 = with_extras(SH.shot1, rain=WIDE_RAIN)
shot2 = with_extras(SH.shot2, rain=rain((-1.66, 1.66, 0.0, 5.0, -4.2, -2.0), 60.0, drips=sills_near(-4.2, -2.0)))
shot3 = with_extras(SH.shot3, rain=rain((-1.66, 1.66, 0.0, 4.5, -4.0, -0.4), 60.0, ripples=((-1.6, 1.6, -4.0, -0.4), 6.0), drips=sills_near(-4.0, -0.4)))
shot4 = with_extras(SH.shot4, rain=rain((-1.0, 1.66, 0.0, 3.0, -3.2, -1.2), 90.0, ripples=((-0.6, 1.6, -3.2, -1.2), 7.0), ground=((0.0, 1.2, -2.6, -1.5), 5.0)))
shot5 = with_extras(SH.shot5, rain=rain((-1.66, 1.66, 0.0, 3.5, -3.6, -0.9), 110.0, shelter=0.22, hits=(3.0, 0.0, 3.5),
                                        ripples=((-0.6, 1.0, -2.6, -1.0), 7.0)))
shot6a = with_extras(SH.shot6a, rain=rain((-1.66, 1.0, 0.0, 4.0, -6.5, -2.5), 60.0, drips=sills_near(-6.5, -2.5)))
shot6b = with_extras(SH.shot6b, rain=rain((-1.66, 0.6, 2.0, 5.5, -4.5, -1.8), 60.0, drips=sills_near(-4.5, -1.8)))
shot7 = with_extras(SH.shot7, rain=rain((-1.66, 0.4, 2.4, 5.5, -4.2, -1.9), 60.0, shelters=[(LAMP[0], LAMP[2], 0.2)], drips=sills_near(-4.0, -2.0)),
                    beam={"energy": 400.0, "size": 1.1, "blend": 0.15, "ramp": 1.62}, fog={"lamp_mist": 0.04, "anisotropy": 0.25}, lampw=40.0)

ALL = [shot1, shot1b, shot2, shot3, shot4, shot5r, shot5, shot6a, shot6b, shot7, shot8, shot9]
