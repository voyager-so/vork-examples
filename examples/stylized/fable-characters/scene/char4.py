"""Robot geometry, rig and three-second pose cycle."""

import math

import numpy as np

from kit import (
    Builder,
    Pose,
    Rig,
    TAU,
    Y,
    kf,
    leg_ik,
    lerp,
    q,
    q_from_to,
    qrot,
    rx,
    ry,
    rz,
    smooth,
    v3,
)

r = Rig("bot_")
r.add("root", None, (0, 0, 0))
r.add("hips", "root", (0, 1.0, 0)); r.add("waist", "hips", (0, 1.12, 0)); r.add("chest", "waist", (0, 1.28, 0))
r.add("head", "chest", (0, 1.66, 0)); r.add("head_top", "head", (0, 1.92, 0))
AX = 0.34; LX = 0.14
for s, sx in (("L", 1), ("R", -1)):
    r.add(s + "uarm", "chest", (sx * 0.32, 1.52, 0)); r.add(s + "farm", s + "uarm", (sx * AX, 1.2, 0)); r.add(s + "hand", s + "farm", (sx * AX, 0.9, 0))
    r.add(s + "hand_end", s + "hand", (sx * AX, 0.76, 0))
    r.add(s + "thigh", "hips", (sx * LX, 0.98, 0)); r.add(s + "shin", s + "thigh", (sx * LX, 0.53, 0)); r.add(s + "foot", s + "shin", (sx * LX, 0.085, 0))
    r.add(s + "toe_end", s + "foot", (sx * LX, 0.03, 0.2))
    r.add(s + "jet", "chest", (sx * 0.1, 1.27, -0.24))
    r.add(s + "fjet", s + "foot", (sx * LX, 0.0, -0.02))
    r.add(s + "fin", "chest", (sx * 0.17, 1.55, -0.27)); r.add(s + "fin_end", s + "fin", (sx * 0.5, 1.8, -0.42))
r.add("antenna", "head", (-0.115, 1.8, -0.02)); r.add("antenna_end", "antenna", (-0.125, 2.02, -0.06))
L1 = 0.45; L2 = 0.445
b = Builder(r)
WHITE = (0.82, 0.83, 0.85); ORANGE = (0.9, 0.28, 0.02); DARK = (0.06, 0.065, 0.075); STEEL = (0.35, 0.36, 0.38)
b.mat("armor", vcol=True, specular_roughness=0.28, coat_weight=1.0, coat_roughness=0.08)
b.mat("metal", vcol=True, base_metalness=1.0, specular_roughness=0.32)
b.mat("glow", base_color=[0, 0, 0], emission_color=[0.1, 0.8, 1.0], emission_luminance=7.0)
b.mat("flame", base_color=[0, 0, 0], specular_weight=0.0, vcol_emit=True, emission_luminance=2.0, geometry_opacity=0.9, _node={"visible_shadow": False})

# torso
b.box("metal", (0, 1.0, 0), (0.34, 0.15, 0.22), "hips", color=DARK)
b.box("armor", (0, 0.985, 0.105), (0.15, 0.2, 0.07), "hips", color=WHITE)
b.box("armor", (0, 1.0, -0.11), (0.26, 0.14, 0.05), "hips", color=ORANGE)
for sx in (1, -1):
    b.cyl("metal", (sx * 0.05, 0.98, 0), (sx * 0.235, 0.98, 0), 0.078, "hips", color=STEEL)
    b.box("armor", (sx * 0.2, 1.02, 0), (0.06, 0.2, 0.2), "hips", color=WHITE, rot=rz(sx * 0.15))
b.cyl("metal", (0, 1.05, 0), (0, 1.26, 0), 0.105, "waist", color=DARK)
for k in range(3):
    b.cyl("metal", (0, 1.085 + k * 0.055, 0), (0, 1.11 + k * 0.055, 0), 0.122, "waist", color=STEEL, nseg=24)
b.box("armor", (0, 1.15, 0.1), (0.16, 0.16, 0.06), "waist", color=WHITE)
b.box("armor", (0, 1.45, 0), (0.54, 0.34, 0.3), "chest", color=WHITE, bevel=0.2)
b.box("armor", (0, 1.47, 0.14), (0.36, 0.22, 0.08), "chest", color=ORANGE, bevel=0.25)
b.box("armor", (0, 1.305, 0.08), (0.3, 0.1, 0.2), "chest", color=WHITE, rot=rx(0.3))
b.cyl("metal", (0, 1.47, 0.17), (0, 1.47, 0.19), 0.068, "chest", color=DARK, nseg=24)
b.cyl("glow", (0, 1.47, 0.185), (0, 1.47, 0.196), 0.048, "chest", nseg=24)
b.box("metal", (0, 1.63, 0), (0.22, 0.06, 0.22), "chest", color=DARK)
b.cyl("metal", (0, 1.6, 0), (0, 1.7, 0), 0.06, "head", color=STEEL)
b.box("metal", (0, 1.45, -0.2), (0.38, 0.32, 0.14), "chest", color=DARK)
b.box("armor", (0, 1.52, -0.275), (0.26, 0.12, 0.03), "chest", color=ORANGE)
for sx in (1, -1):
    b.cyl("metal", (sx * 0.1, 1.38, -0.24), (sx * 0.1, 1.27, -0.24), 0.045, "chest", color=STEEL, r2=0.062)
    b.box("glow", (sx * 0.19, 1.36, 0.152), (0.08, 0.02, 0.01), "chest")
    b.box("glow", (sx * 0.19, 1.33, 0.152), (0.08, 0.02, 0.01), "chest")
# head
b.box("armor", (0, 1.78, 0), (0.21, 0.2, 0.23), "head", color=WHITE, bevel=0.3)
b.box("metal", (0, 1.785, 0.1), (0.19, 0.075, 0.05), "head", color=DARK)
b.box("glow", (0, 1.785, 0.124), (0.165, 0.035, 0.012), "head")
b.box("armor", (0, 1.885, -0.01), (0.07, 0.04, 0.2), "head", color=ORANGE)
b.box("metal", (0, 1.7, 0.09), (0.12, 0.05, 0.06), "head", color=STEEL)
for sx in (1, -1):
    b.cyl("metal", (sx * 0.1, 1.78, -0.02), (sx * 0.125, 1.78, -0.02), 0.045, "head", color=STEEL)
b.tube("metal", [((-0.115, 1.8, -0.02), 0.008, "antenna"), ((-0.12, 1.9, -0.04), 0.006, "antenna"), ((-0.125, 2.02, -0.06), 0.004, "antenna")], nseg=6, sub=2, color=STEEL)
b.ball("glow", (-0.125, 2.025, -0.06), 0.012, "antenna", seg=8, rings=6)
for s, sx in (("L", 1), ("R", -1)):
    # arm
    b.ball("metal", (sx * 0.32, 1.52, 0), 0.085, s + "uarm", seg=16, rings=10, color=STEEL)
    b.box("armor", (sx * 0.365, 1.585, 0), (0.2, 0.1, 0.24), s + "uarm", color=ORANGE, rot=rz(sx * -0.35), bevel=0.3)
    b.box("armor", (sx * 0.335, 1.36, 0), (0.12, 0.24, 0.13), s + "uarm", color=WHITE)
    b.cyl("metal", (sx * (AX - 0.075), 1.2, 0), (sx * (AX + 0.075), 1.2, 0), 0.058, s + "farm", color=STEEL)
    b.box("armor", (sx * AX, 1.03, 0), (0.145, 0.27, 0.16), s + "farm", color=WHITE, bevel=0.2)
    b.box("armor", (sx * (AX + 0.07), 1.03, 0), (0.03, 0.2, 0.1), s + "farm", color=ORANGE)
    b.box("glow", (sx * (AX + 0.087), 1.03, 0), (0.008, 0.14, 0.03), s + "farm")
    b.cyl("metal", (sx * AX, 0.93, 0), (sx * AX, 0.87, 0), 0.045, s + "hand", color=DARK)
    b.box("metal", (sx * AX, 0.81, 0.005), (0.1, 0.13, 0.12), s + "hand", color=DARK, bevel=0.3)
    for k in range(4):
        b.box("metal", (sx * AX + 0.0, 0.775, -0.04 + k * 0.03), (0.105, 0.07, 0.024), s + "hand", color=STEEL, bevel=0.3)
    # leg
    b.box("armor", (sx * LX, 0.76, 0.005), (0.165, 0.34, 0.19), s + "thigh", color=WHITE, bevel=0.2)
    b.box("armor", (sx * LX, 0.8, 0.1), (0.1, 0.2, 0.03), s + "thigh", color=ORANGE)
    b.box("glow", (sx * (LX + sx * 0.0) + sx * 0.085, 0.76, 0), (0.008, 0.2, 0.03), s + "thigh")
    b.cyl("metal", (sx * (LX - 0.09), 0.53, 0), (sx * (LX + 0.09), 0.53, 0), 0.068, s + "shin", color=STEEL)
    b.box("armor", (sx * LX, 0.53, 0.085), (0.12, 0.13, 0.06), s + "shin", color=ORANGE, bevel=0.3)
    b.box("armor", (sx * LX, 0.3, -0.005), (0.155, 0.36, 0.2), s + "shin", color=WHITE, bevel=0.2)
    b.box("metal", (sx * LX, 0.33, -0.11), (0.1, 0.24, 0.05), s + "shin", color=DARK)
    b.cyl("metal", (sx * (LX - 0.08), 0.085, 0), (sx * (LX + 0.08), 0.085, 0), 0.05, s + "foot", color=STEEL)
    b.box("metal", (sx * LX, 0.045, 0.04), (0.16, 0.09, 0.32), s + "foot", color=DARK, bevel=0.25)
    b.box("armor", (sx * LX, 0.075, 0.13), (0.14, 0.07, 0.14), s + "foot", color=ORANGE, rot=rx(0.25), bevel=0.3)
    if s == "L":
        b.cyl("metal", (sx * (AX + 0.03), 1.12, 0.1), (sx * (AX + 0.03), 0.9, 0.1), 0.035, s + "farm", color=DARK, nseg=14)
        b.cyl("glow", (sx * (AX + 0.03), 0.9, 0.1), (sx * (AX + 0.03), 0.893, 0.1), 0.024, s + "farm", nseg=14)
    # jet flame (unit cone pointing down from the nozzle; scaled by its joint)
    jp = r.p(s + "jet")

    def fcol(V, uv):
        f = np.clip((jp[1] - V[:, 1]) / 0.5, 0, 1)[:, None]
        return lerp(np.array([0.25, 0.55, 1.0]), np.array([1.0, 0.22, 0.02]), np.clip(f * 1.6, 0, 1))
    b.tube("flame", [(jp, 0.05, s + "jet"), (jp + v3(0, -0.12, 0), 0.075, s + "jet"), (jp + v3(0, -0.3, 0), 0.05, s + "jet"), (jp + v3(0, -0.5, 0), 0.004, s + "jet")], nseg=10, sub=4, color=fcol)
    fp = r.p(s + "fjet")

    def fcol2(V, uv, fp=fp):
        f = np.clip((fp[1] - V[:, 1]) / 0.4, 0, 1)[:, None]
        return lerp(np.array([0.25, 0.55, 1.0]), np.array([1.0, 0.22, 0.02]), np.clip(f * 1.6, 0, 1))
    b.tube("flame", [(fp, 0.05, s + "fjet"), (fp + v3(0, -0.1, 0), 0.06, s + "fjet"), (fp + v3(0, -0.25, 0), 0.035, s + "fjet"), (fp + v3(0, -0.4, 0), 0.003, s + "fjet")], nseg=10, sub=4, color=fcol2)
    b.cyl("metal", (sx * LX, 0.05, -0.02), (sx * LX, 0.0, -0.02), 0.04, s + "foot", color=STEEL, r2=0.055)
    # back fins that flare open in flight
    fa = r.p(s + "fin"); fe = r.p(s + "fin_end"); fd = fe - fa
    b.box("armor", fa + fd * 0.5, (0.06, np.linalg.norm(fd), 0.2), s + "fin", color=ORANGE, rot=q_from_to(Y, fd), bevel=0.3)
    b.box("armor", fa + fd * 0.95, (0.065, 0.1, 0.24), s + "fin", color=WHITE, rot=q_from_to(Y, fd), bevel=0.3)
    b.box("glow", fa + fd * 0.5 + v3(0, 0, -0.105), (0.02, np.linalg.norm(fd) * 0.7, 0.01), s + "fin", rot=q_from_to(Y, fd))
    b.cyl("metal", fa + v3(0, 0, -0.06), fa + v3(0, 0, 0.06), 0.045, "chest", color=STEEL)
    # pistons and panel detail
    b.cyl("metal", (sx * LX, 0.5, -0.1), (sx * LX, 0.16, -0.085), 0.018, s + "shin", color=STEEL, nseg=10)
    b.cyl("metal", (sx * (LX + 0.05), 0.92, 0.06), (sx * (LX + 0.05), 0.62, 0.085), 0.016, s + "thigh", color=STEEL, nseg=10)
    b.box("metal", (sx * LX, 0.3, 0.098), (0.09, 0.2, 0.012), s + "shin", color=DARK)
    b.box("metal", (sx * 0.2, 1.52, 0.152), (0.1, 0.012, 0.01), "chest", color=DARK)
    b.box("metal", (sx * 0.2, 1.55, 0.152), (0.1, 0.012, 0.01), "chest", color=DARK)
    b.box("metal", (sx * 0.335, 1.36, 0.067), (0.08, 0.16, 0.012), s + "uarm", color=DARK)

STAND = 1.0 - 0.02; CROUCH = 0.62
T0 = 1.17; T1 = 1.95; TA = T1 - T0; G = 9.81; V0 = G * TA / 2


def pose(t):
    p = Pose(r)
    air = T0 <= t <= T1
    tau = min(max(t - T0, 0), TA)
    hy = float(kf(t, [(0, STAND), (0.5, STAND), (0.95, CROUCH), (T0, STAND + 0.03), (T1, STAND - 0.02), (2.3, CROUCH - 0.04), (2.75, STAND + 0.01), (2.9, STAND)]))
    if air: hy = STAND + 0.03 + (V0 * tau - 0.5 * G * tau * tau) + (-0.05) * (tau / TA)
    e = tau / TA
    th = -TAU * (0.35 * e + 0.65 * smooth(e)) if t >= T0 else 0.0
    if t > T1: th = 0.0
    lean = float(kf(t, [(0, 0.03), (0.5, 0.03), (0.95, 0.5), (T0, -0.15), (1.5, 0.5), (T1, 0.35), (2.3, 0.62), (2.8, 0.0), (2.95, 0.03)]))
    hz = float(kf(t, [(0, 0), (0.5, 0), (0.95, -0.08), (T0, 0.02), (T1, -0.03), (2.3, -0.1), (2.9, 0)]))
    p.move("hips", (0, hy - 1.0, hz))
    Rb = rx(th)
    p.set("hips", q(Rb, rx(lean * 0.5)))
    p.set("waist", rx(lean * 0.35)); p.set("chest", rx(lean * 0.35))
    hd = float(kf(t, [(0, 0), (0.5, 0.0), (0.95, 0.25), (T0, -0.5), (1.5, 0.3), (T1, 0.1), (2.3, -0.45), (2.9, 0)]))
    look = float(kf(t, [(0, 0), (0.18, 0.5), (0.4, -0.35), (0.6, 0.0), (2.85, 0.0)]))
    p.set("head", q(rx(hd), ry(look)))
    p.set("antenna", rx(float(kf(t, [(0, 0), (0.95, -0.2), (1.15, 0.5), (1.6, 0.3), (2.05, -0.5), (2.4, 0.3), (2.7, -0.1), (2.9, 0)]))))
    tuck = smooth(e / 0.4) * (1 - smooth((e - 0.62) / 0.3)) if air else 0.0
    w = smooth((t - T0) / 0.06) * (1 - smooth((t - (T1 - 0.05)) / 0.05)) if air or abs(t - T1) < 0.06 else 0.0
    hips_w = p.wrot("hips")
    for s, sx in (("L", 1), ("R", -1)):
        hip = p.wpos(s + "thigh")
        ground = v3(sx * (LX + 0.03), 0.085, 0.0)
        off = lerp(v3(0, -0.885, 0.0), v3(sx * 0.03, -0.42, 0.3), tuck)
        airt = hip + qrot(hips_w, off)
        tgt = lerp(ground, airt, w)
        pole = qrot(Rb, v3(sx * 0.12, 0, 1))
        leg_ik(p, s + "thigh", s + "shin", hip, tgt, L1, L2, pole)
        fq_air = q(hips_w, rx(0.5 * (1 - tuck) * 1.0))
        fq_g = q(ry(sx * 0.12))
        p.setw(s + "foot", fq_g if w < 0.5 else fq_air)
        # arms
        if s == "R":
            sw = kf(t, [(0, 0.05), (0.5, 0.05), (0.95, 1.0), (T0 + 0.05, -1.75), (1.45, -1.3), (1.75, -1.5), (T1, -0.9), (2.3, -0.75), (2.75, 0.1), (2.9, 0.05)])
            el = kf(t, [(0, 0.2), (0.5, 0.2), (0.95, 0.5), (T0 + 0.05, 0.2), (1.45, 1.5), (1.75, 1.2), (T1, 0.6), (2.3, 0.15), (2.75, 0.4), (2.9, 0.2)])
            ab = kf(t, [(0, 0.1), (0.95, 0.25), (T0 + 0.05, 0.2), (1.45, 0.1), (T1, 0.4), (2.3, 0.1), (2.9, 0.1)])
        else:
            sw = kf(t, [(0, 0.05), (0.5, 0.05), (0.95, 1.0), (T0 + 0.05, -1.75), (1.45, -1.3), (1.75, -1.5), (T1, -0.6), (2.3, 1.5), (2.75, 0.2), (2.9, 0.05)])
            el = kf(t, [(0, 0.2), (0.5, 0.2), (0.95, 0.5), (T0 + 0.05, 0.2), (1.45, 1.5), (1.75, 1.2), (T1, 0.6), (2.3, 0.3), (2.75, 0.4), (2.9, 0.2)])
            ab = kf(t, [(0, 0.1), (0.95, 0.25), (T0 + 0.05, 0.2), (1.45, 0.1), (T1, 0.5), (2.3, 0.7), (2.9, 0.1)])
        p.set(s + "uarm", q(rz(sx * float(ab)), rx(float(sw))))
        p.set(s + "farm", rx(-float(el)))
        p.set(s + "hand", rx(-0.1))
        fin = float(kf(t, [(0, 0), (0.6, 0.0), (0.95, 0.5), (T0 + 0.1, 1.0), (T1 - 0.1, 1.0), (2.3, 0.6), (2.8, 0.0)]))
        p.set(s + "fin", q(rz(sx * (0.55 - 0.9 * fin)), rx(-0.25 * fin)))
        thr = float(kf(t, [(0, 0.02), (0.85, 0.02), (1.0, 1.6), (1.25, 1.0), (1.5, 0.45), (1.8, 0.5), (1.95, 1.3), (2.15, 0.1), (2.4, 0.02)]))
        thr *= 1 + 0.18 * math.sin(t * 90 + sx)
        p.scale(s + "jet", (max(thr, 0.02) ** 0.5, max(thr, 0.02) * 1.5, max(thr, 0.02) ** 0.5))
        ft = thr if air or abs(t - T0) < 0.12 or abs(t - T1) < 0.1 else 0.02
        ft = ft * (smooth((t - (T0 - 0.1)) / 0.1) * (1 - smooth((t - T1) / 0.08)))
        p.scale(s + "fjet", (max(ft, 0.02) ** 0.5, max(ft, 0.02) * 1.6, max(ft, 0.02) ** 0.5))
    return p
