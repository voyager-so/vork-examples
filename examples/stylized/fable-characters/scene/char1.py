"""Human geometry, rig and three-second pose cycle."""

import math

import numpy as np

from kit import (
    Builder,
    Pose,
    Rig,
    TAU,
    X,
    Y,
    fbm,
    leg_ik,
    lerp,
    q,
    qrot,
    rx,
    ry,
    rz,
    smooth,
    v3,
)

r = Rig("hum_")
r.add("root", None, (0, 0, 0))
r.add("hips", "root", (0, 0.95, 0))
r.add("spine", "hips", (0, 1.08, 0)); r.add("chest", "spine", (0, 1.25, 0)); r.add("neck", "chest", (0, 1.47, 0))
r.add("head", "neck", (0, 1.56, 0)); r.add("head_top", "head", (0, 1.79, 0))
LX = 0.095
for s, sx in (("L", 1), ("R", -1)):
    r.add(s + "clav", "chest", (sx * 0.05, 1.43, 0)); r.add(s + "uarm", s + "clav", (sx * 0.19, 1.42, 0))
    r.add(s + "farm", s + "uarm", (sx * 0.20, 1.14, 0)); r.add(s + "hand", s + "farm", (sx * 0.21, 0.88, 0))
    r.add(s + "hand_end", s + "hand", (sx * 0.21, 0.77, 0))
    r.add(s + "thigh", "hips", (sx * LX, 0.93, 0)); r.add(s + "shin", s + "thigh", (sx * LX, 0.50, 0))
    r.add(s + "foot", s + "shin", (sx * LX, 0.085, 0)); r.add(s + "toe", s + "foot", (sx * LX, 0.02, 0.13))
    r.add(s + "toe_end", s + "toe", (sx * LX, 0.02, 0.23))
r.add("bag", "hips", (-0.19, 1.0, -0.02)); r.add("bag_end", "bag", (-0.23, 0.78, -0.02))
prev = "chest"
for k in range(5):
    r.add(f"scarf{k}", prev, (0.07, 1.47 - 0.085 * k, -0.115 - 0.012 * k)); prev = f"scarf{k}"
L1 = 0.43; L2 = 0.415

b = Builder(r)
SKIN = np.array([0.78, 0.5, 0.38])
b.mat("skin", vcol=True, specular_roughness=0.45, subsurface_weight=0.35, subsurface_color=[0.8, 0.45, 0.33], subsurface_radius=0.012)
b.mat("jacket", vcol=True, specular_roughness=0.75, fuzz_weight=0.5, fuzz_color=[0.6, 0.7, 0.8])
b.mat("pants", vcol=True, specular_roughness=0.8, fuzz_weight=0.3)
b.mat("shoe", vcol=True, specular_roughness=0.4, coat_weight=0.3)
b.mat("hair", vcol=True, specular_roughness=0.35, specular_roughness_anisotropy=0.6)
b.mat("eye", vcol=True, specular_roughness=0.08, coat_weight=1.0)


def jacket_col(V, uv):
    n = fbm(V, 60)[:, None]
    c = np.array([0.72, 0.2, 0.06]) * (1 + 0.12 * n)
    zip_ = (np.abs(V[:, 0]) < 0.007) & (V[:, 2] > 0.02) & (V[:, 1] > 0.86)
    c[zip_] = (0.75, 0.75, 0.78)
    hem = (V[:, 1] < 0.88) & (np.abs(V[:, 0]) < 0.19)
    c[hem] = np.array([0.1, 0.1, 0.12])
    c[(np.abs(V[:, 1] - 1.33) < 0.035) & (np.abs(V[:, 0]) < 0.3)] = np.array([0.08, 0.1, 0.16])
    c[(V[:, 1] > 1.485)] = np.array([0.08, 0.1, 0.16])
    return c


def pants_col(V, uv):
    n = fbm(V, 90)[:, None]; n2 = fbm(V, 14, 3)[:, None]
    return np.array([0.07, 0.11, 0.22]) * (1 + 0.25 * n + 0.2 * n2)


def skin_col(V, uv):
    n = fbm(V, 40)[:, None]
    return SKIN * (1 + 0.06 * n)


b.mat("bag", vcol=True, specular_roughness=0.55)
b.mat("scarf", vcol=True, specular_roughness=0.9, fuzz_weight=0.8, fuzz_color=[1.0, 0.9, 0.6])
SC = lambda V, uv: np.where((np.sin(uv[:, 1:2] * 60) > 0.6), np.array([0.5, 0.33, 0.04]), np.array([0.75, 0.52, 0.08])) * (1 + 0.15 * fbm(V, 120)[:, None])
# scarf: wrapped ring + tail down the back
for yy, rr, a0 in ((1.498, 0.078, math.pi), (1.528, 0.068, math.pi + 0.5)):
    ring = [((rr * math.sin(a), yy + 0.01 * math.cos(2 * a), rr * 0.95 * math.cos(a) - 0.004), (0.02, 0.026), "neck") for a in np.linspace(a0, a0 + TAU, 15)]
    b.tube("scarf", ring, nseg=10, sub=3, color=SC, cap=False, up=Y, weights={'bones': ["chest", "neck"], 'k': 2, 'power': 2})
b.tube("scarf", [((0.07, 1.5, -0.085), (0.045, 0.014), "chest")] + [(r.p(f"scarf{k}"), (0.05, 0.012), f"scarf{k}") for k in range(5)] + [((0.07, 1.47 - 0.085 * 4.6, -0.17), (0.052, 0.01), "scarf4")],
       nseg=10, sub=3, color=SC)
# hood resting on the back
b.ball("jacket", (0, 1.455, -0.115), (0.115, 0.085, 0.06), "chest", seg=18, rings=10, color=lambda V, uv: np.array([0.5, 0.13, 0.04]) * (1 + 0.15 * fbm(V, 60)[:, None]))
# messenger bag + strap
BAGC = lambda V, uv: np.array([0.1, 0.12, 0.09]) * (1 + 0.3 * fbm(V, 70)[:, None])
b.ball("bag", (-0.235, 0.86, -0.03), (0.055, 0.13, 0.16), "bag", seg=18, rings=12, power=0.55, color=BAGC)
b.ball("bag", (-0.275, 0.9, -0.03), (0.02, 0.08, 0.15), "bag", seg=14, rings=8, power=0.6, color=lambda V, uv: np.array([0.16, 0.18, 0.13]))
b.ball("eye", (-0.297, 0.86, -0.03), (0.006, 0.014, 0.02), "bag", seg=8, rings=6, color=(0.7, 0.7, 0.72))
strap = [((-0.2, 0.99, -0.02), "hips"), ((-0.15, 1.1, 0.085), "spine"), ((-0.03, 1.27, 0.14), "chest"), ((0.09, 1.42, 0.115), "chest"), ((0.14, 1.485, 0.0), "chest"),
         ((0.09, 1.4, -0.125), "chest"), ((-0.03, 1.24, -0.135), "chest"), ((-0.15, 1.08, -0.115), "spine"), ((-0.2, 0.99, -0.02), "hips")]
b.tube("bag", [(pp, (0.006, 0.022), j) for pp, j in strap], nseg=6, sub=5, color=(0.06, 0.07, 0.05), cap=False, up=X)
# jacket pockets + hair fringe
b.ball("hair", (0.01, 1.778, 0.055), (0.078, 0.04, 0.06), "head", seg=16, rings=10, color=np.array([0.07, 0.04, 0.025]) * 1.2, rot=rz(-0.15),
       deform=lambda V: V * (1 + 0.12 * fbm(V, 6, 2)[:, None]))
def wr(k, amp, seed=0.0):
    return lambda a, v: 1 + amp * (math.sin(v * k + 2.5 * math.sin(a * 2 + seed)) * 0.6 + 0.4 * math.sin(v * k * 2.3 + a * 3 + seed))


# torso (jacket)
b.tube("jacket", [((0, 0.87, 0), (0.2, 0.145), "hips"), ((0, 0.95, 0), (0.185, 0.128), "hips"), ((0, 1.08, 0.005), (0.165, 0.115), "spine"),
                  ((0, 1.25, 0.012), (0.172, 0.128), "chest"), ((0, 1.39, 0.008), (0.215, 0.122), "chest"), ((0, 1.452, 0), (0.185, 0.1), "chest"),
                  ((0, 1.49, -0.005), (0.068, 0.068), "neck"), ((0, 1.515, -0.008), (0.064, 0.066), "neck")], nseg=48, sub=6, color=jacket_col, shape=wr(34, 0.016))
# pelvis
b.tube("pants", [((0, 1.0, 0), (0.158, 0.11), "hips"), ((0, 0.91, 0), (0.165, 0.117), "hips"), ((0, 0.83, 0), (0.13, 0.105), "hips"), ((0, 0.79, 0), (0.05, 0.05), "hips")],
       nseg=24, sub=4, color=pants_col)
b.tube("skin", [((0, 1.46, -0.005), 0.05, "neck"), ((0, 1.52, 0), 0.047, "neck"), ((0, 1.58, 0.005), 0.048, "head"), ((0, 1.62, 0.008), 0.05, "head")], nseg=16, color=skin_col)


def head_def(V):
    V = V.copy()
    lo = np.clip(-V[:, 1], 0, 1)
    V[:, 0] *= 1 - 0.2 * lo ** 1.3
    V[:, 1] = np.maximum(V[:, 1], -0.9 - 0.06 * V[:, 2])
    fr = V[:, 2] > 0
    V[:, 2] += 0.16 * lo * fr * (1 - np.abs(V[:, 0]))      # jaw/chin forward
    V[:, 2] *= np.where(V[:, 2] < 0, 1.1, 1.0)
    for sx in (1, -1):                                       # eye sockets
        d2 = (V[:, 0] - sx * 0.4) ** 2 / 0.05 + (V[:, 1] - 0.1) ** 2 / 0.02
        V[:, 2] -= 0.1 * np.exp(-d2) * fr
    V[:, 2] += 0.05 * np.exp(-((V[:, 1] - 0.3) ** 2) / 0.01 - V[:, 0] ** 2 / 0.4) * fr   # brow ridge
    V[:, 2] += 0.05 * np.exp(-((V[:, 1] + 0.42) ** 2) / 0.02 - V[:, 0] ** 2 / 0.08) * fr  # mouth mound
    return V


HC = v3(0, 1.672, 0.012); HR = v3(0.08, 0.116, 0.097)
HV = b.ball("skin", HC, HR, "head", seg=40, rings=30, color=skin_col, deform=head_def)


def hz(x, y):
    m = HV[:, 2] > HC[2]
    d = (HV[m, 0] - x) ** 2 + (HV[m, 1] - y) ** 2
    return HV[m][np.argmin(d), 2]


HAIRC = np.array([0.07, 0.04, 0.025])
b.tube("skin", [((0, 1.695, hz(0, 1.695) - 0.006), 0.009, "head"), ((0, 1.668, hz(0, 1.668) + 0.004), 0.0105, "head"),
                ((0, 1.648, hz(0, 1.648) + 0.014), 0.0145, "head"), ((0, 1.638, hz(0, 1.638) + 0.002), 0.012, "head")], nseg=10, sub=3, color=SKIN * 0.97)
for sx in (1, -1):
    b.ball("skin", (sx * 0.082, 1.668, -0.004), (0.009, 0.03, 0.018), "head", seg=10, rings=8, color=SKIN * 0.95, rot=ry(sx * -0.4))
    ez = hz(sx * 0.032, 1.684)
    b.ball("eye", (sx * 0.032, 1.684, ez - 0.006), (0.0145, 0.0095, 0.012), "head", seg=14, rings=10, color=(0.88, 0.88, 0.86))
    b.ball("eye", (sx * 0.032, 1.684, ez + 0.0035), (0.0062, 0.0062, 0.0035), "head", seg=10, rings=6, color=(0.16, 0.09, 0.04))
    b.ball("eye", (sx * 0.032, 1.684, ez + 0.006), (0.003, 0.003, 0.002), "head", seg=8, rings=6, color=(0.01, 0.01, 0.01))
    b.tube("hair", [((sx * 0.012, 1.702, hz(sx * 0.012, 1.702) + 0.001), 0.0045, "head"), ((sx * 0.034, 1.707, hz(sx * 0.034, 1.707) + 0.002), 0.0048, "head"),
                    ((sx * 0.056, 1.701, hz(sx * 0.056, 1.701) + 0.001), 0.0035, "head")], nseg=6, sub=3, color=HAIRC)
    b.tube("eye", [((0.001 * sx, 1.612, hz(0, 1.612) + 0.0015), 0.0045, "head"), ((sx * 0.012, 1.612, hz(sx * 0.012, 1.612) + 0.001), 0.0042, "head"),
                   ((sx * 0.024, 1.613, hz(sx * 0.024, 1.613) - 0.001), 0.002, "head")], nseg=6, sub=3, color=(0.5, 0.2, 0.17))


def hair_def(V):
    V = V.copy()
    front = (V[:, 2] > 0.25) & (V[:, 1] < 0.45)
    V[front, 2] = 0.25 - (V[front, 2] - 0.25) * 0.3
    low = V[:, 1] < -0.35
    V[low, 1] = -0.35 + (V[low, 1] + 0.35) * 0.1
    tuft = fbm(V, 9, 5) * 0.035
    return V * (1 + tuft[:, None])


b.ball("hair", (0, 1.70, -0.008), (0.092, 0.108, 0.108), "head", seg=36, rings=24, deform=hair_def,
       color=lambda V, uv: np.array([0.07, 0.04, 0.025]) * (1 + 0.5 * fbm(V * np.array([1, 0.15, 1]), 120)[:, None]))

for s, sx in (("L", 1), ("R", -1)):
    x = sx * LX
    b.tube("pants", [((x, 0.93, 0), 0.09, s + "thigh"), ((x, 0.85, 0), 0.09, s + "thigh"), ((x, 0.72, 0.005), 0.08, s + "thigh"), ((x, 0.58, 0.005), 0.064, s + "thigh"),
                     ((x, 0.5, 0.004), 0.061, s + "shin"), ((x, 0.42, -0.004), 0.06, s + "shin"), ((x, 0.3, -0.008), 0.056, s + "shin"),
                     ((x, 0.17, 0), 0.05, s + "shin"), ((x, 0.105, 0), 0.052, s + "shin")], nseg=18, sub=6, color=pants_col, shape=wr(46, 0.028, sx),
           weights={'bones': ["hips", s + "thigh", s + "shin"], 'power': 5, 'k': 2})
    # shoe
    fb = [(s + "foot", r.p(s + "foot"), r.p(s + "toe")), (s + "toe", r.p(s + "toe"), r.p(s + "toe_end"))]

    def shoe_def(V):
        V = V.copy(); V[:, 1] = np.maximum(V[:, 1], -0.75)
        V[:, 1] *= np.where(V[:, 2] > 0, 1 - 0.45 * V[:, 2], 1)
        V[:, 0] *= 1 - 0.25 * np.clip(-V[:, 2], 0, 1)
        return V

    def shoe_col(V, uv):
        c = np.tile(np.array([0.85, 0.85, 0.82]), (len(V), 1))
        c[V[:, 1] < 0.03] = (0.05, 0.05, 0.055)
        c[(np.abs(V[:, 1] - 0.062) < 0.008)] = (0.72, 0.2, 0.06)
        return c
    b.ball("shoe", (x, 0.058, 0.075), (0.052, 0.075, 0.15), {'bones': fb, 'power': 6, 'k': 2}, seg=20, rings=14, deform=shoe_def, color=shoe_col)
    b.tube("shoe", [((x, 0.06, -0.005), 0.047, s + "foot"), ((x, 0.125, -0.003), 0.05, s + "foot")], nseg=14, sub=2, color=(0.85, 0.85, 0.82))
    # arm
    ax = lambda y: sx * (0.19 + 0.02 * (1.42 - y) / 0.54)
    b.ball("jacket", (sx * 0.19, 1.405, 0), (0.06, 0.056, 0.064), {'bones': ["chest", s + "uarm"], 'power': 3, 'k': 2}, seg=16, rings=10, color=jacket_col)
    b.tube("jacket", [((ax(1.43), 1.415, 0), 0.06, s + "uarm"), ((ax(1.32), 1.32, 0), 0.06, s + "uarm"), ((ax(1.19), 1.19, 0), 0.052, s + "uarm"),
                      ((ax(1.10), 1.10, 0), 0.051, s + "farm"), ((ax(1.0), 1.0, 0.003), 0.047, s + "farm"), ((ax(0.92), 0.92, 0.003), 0.04, s + "farm"),
                      ((ax(0.905), 0.905, 0.003), 0.043, s + "farm")], nseg=16, sub=6, color=jacket_col, shape=wr(40, 0.03, sx))
    b.tube("skin", [((sx * 0.21, 0.93, 0.003), 0.03, s + "farm"), ((sx * 0.21, 0.885, 0.003), 0.028, s + "hand"), ((sx * 0.21, 0.86, 0.005), 0.03, s + "hand")], nseg=12, sub=2, color=SKIN)
    b.ball("skin", (sx * 0.21, 0.825, 0.008), (0.024, 0.055, 0.046), s + "hand", seg=14, rings=10, color=skin_col)
    for k in range(4):
        fz = -0.022 + k * 0.016
        b.tube("skin", [((sx * 0.21, 0.80, fz + 0.008), 0.0085, s + "hand"), ((sx * 0.212, 0.765, fz + 0.012), 0.008, s + "hand"),
                        ((sx * 0.205, 0.74 + 0.006 * abs(k - 1.5), fz + 0.02), 0.007, s + "hand")], nseg=6, sub=2, color=SKIN)
    b.tube("skin", [((sx * 0.205, 0.85, 0.035), 0.011, s + "hand"), ((sx * 0.2, 0.815, 0.055), 0.0095, s + "hand"), ((sx * 0.198, 0.79, 0.06), 0.008, s + "hand")], nseg=6, sub=2, color=SKIN)


def pose(t):
    p = Pose(r)
    ph = t / 1.0
    S = 0.56; DS = 0.62
    c = math.cos(TAU * ph); sn = math.sin(TAU * ph)
    yaw = -0.10 * c; roll = 0.045 * math.sin(TAU * ph - 0.2)
    p.move("hips", (0.02 * math.sin(TAU * ph - 0.3), -0.028 - 0.02 * math.cos(2 * TAU * ph - 0.25), 0.008 * math.sin(2 * TAU * ph)))
    p.set("hips", q(ry(yaw), rz(roll), rx(0.035)))
    p.set("spine", q(ry(-yaw * 0.9), rz(-roll * 0.8), rx(0.03)))
    p.set("chest", q(ry(-yaw * 1.1), rz(-roll * 0.5), rx(0.01 + 0.012 * math.cos(2 * TAU * ph))))
    p.set("neck", q(ry(yaw * 0.6), rx(-0.03)))
    p.set("head", q(ry(yaw * 0.4), rz(roll * 0.3), rx(-0.045 + 0.012 * math.cos(2 * TAU * ph + 0.6))))
    for s, sx, off in (("L", 1, 0.0), ("R", -1, 0.5)):
        f = (ph + off) % 1.0
        if f < DS:
            u = f / DS; z0 = S / 2 - S * u; lift = 0.0
            pitch = 0.32 * (1 - smooth(u / 0.16)) - 0.75 * smooth((u - 0.58) / 0.42) ** 1.3
            toe_k = 0.0
        else:
            u = (f - DS) / (1 - DS); z0 = -S / 2 + S * (0.5 - 0.5 * math.cos(math.pi * u)); lift = 0.035 * math.sin(math.pi * u) ** 2
            pitch = lerp(-0.75, 0.32, smooth(u * 1.15) ** 0.8)
            toe_k = smooth(u * 4)
        if pitch < 0: piv = v3(0, 0, z0 + 0.13); rel = v3(0, 0.085, -0.13)
        else: piv = v3(0, 0, z0 - 0.045); rel = v3(0, 0.085, 0.045)
        fq = rx(-pitch)
        tgt = piv + qrot(fq, rel) + v3(sx * 0.1, lift, 0)
        hip = p.wpos(s + "thigh")
        leg_ik(p, s + "thigh", s + "shin", hip, tgt, L1, L2, v3(sx * 0.06, 0, 1))
        p.setw(s + "foot", q(ry(sx * 0.1), fq))
        tp = pitch if pitch > 0 else pitch * toe_k
        p.setw(s + "toe", q(ry(sx * 0.1), rx(-tp)))
        a = sx * 0.4 * math.cos(TAU * ph - 0.25)
        p.set(s + "clav", q(rx(a * 0.12)))
        p.set(s + "uarm", q(rz(sx * 0.085), rx(a + 0.06), ry(sx * -0.15)))
        p.set(s + "farm", rx(-(0.42 - 0.6 * a)))
        p.set(s + "hand", q(rx(-0.12), rz(sx * -0.05)))
    p.set("bag", q(rx(0.1 * math.sin(2 * TAU * ph - 1.2) + 0.05), rz(-0.05 + 0.05 * math.sin(TAU * ph - 0.8))))
    for k in range(5):
        p.set(f"scarf{k}", q(rx((0.1 if k else 0.05) + 0.09 * math.sin(2 * TAU * ph - 1.0 - 0.7 * k)), rz(0.07 * math.sin(TAU * ph - 0.6 * k - 0.5))))
    return p
