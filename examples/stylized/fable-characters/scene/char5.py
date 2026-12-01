"""Creature with a cape geometry, rig and three-second pose cycle."""

import math

import numpy as np

from kit import (
    Builder,
    Pose,
    Rig,
    TAU,
    Y,
    aim_q,
    fbm,
    ik2,
    leg_ik,
    lerp,
    m2q,
    norm,
    q,
    qinv,
    qmul,
    qrot,
    rx,
    ry,
    rz,
    smooth,
    v3,
)

r = Rig("bst_")
r.add("root", None, (0, 0, 0))
r.add("hips", "root", (0, 1.02, 0)); r.add("spine", "hips", (0, 1.18, 0)); r.add("chest", "spine", (0, 1.36, 0))
r.add("neck", "chest", (0, 1.6, 0.03)); r.add("head", "neck", (0, 1.72, 0.07)); r.add("snout", "head", (0, 1.68, 0.36))
r.add("jaw", "head", (0, 1.67, 0.1)); r.add("jaw_end", "jaw", (0, 1.61, 0.32))
AX = 0.3; LX = 0.14
for s, sx in (("L", 1), ("R", -1)):
    r.add(s + "uarm", "chest", (sx * 0.27, 1.55, 0)); r.add(s + "farm", s + "uarm", (sx * AX, 1.22, 0)); r.add(s + "hand", s + "farm", (sx * AX, 0.9, 0))
    r.add(s + "hand_end", s + "hand", (sx * AX, 0.76, 0))
    r.add(s + "thigh", "hips", (sx * LX, 1.0, 0)); r.add(s + "shin", s + "thigh", (sx * LX, 0.54, 0)); r.add(s + "foot", s + "shin", (sx * LX, 0.09, 0))
    r.add(s + "toe_end", s + "foot", (sx * LX, 0.03, 0.22))
    r.add(s + "ear", "head", (sx * 0.1, 1.82, 0.02)); r.add(s + "ear_end", s + "ear", (sx * 0.2, 1.86, -0.04))
L1 = 0.46; L2 = 0.45; UA = math.dist((AX, 1.22, 0), (0.27, 1.55, 0)); FA = 0.32
STAFF0 = v3(-0.52, 0, 0.3)
r.add("staff", "root", STAFF0); r.add("staff_top", "staff", STAFF0 + v3(0, 2.25, 0))
prev = "hips"
for k in range(6):
    r.add(f"tail{k}", prev, (0, 0.98 - 0.1 * k, -0.14 - 0.15 * k)); prev = f"tail{k}"
r.add("tail_end", "tail5", (0, 0.4, -1.05))

# ---- cloth panels driven by joint chains
CL = {}


def cloth_def(name, parent, attach, rest_dir, rows, seg):
    attach = [np.array(a, float) for a in attach]; rest_dir = norm(rest_dir)
    for c, a in enumerate(attach):
        prev = parent
        for k in range(rows):
            nm = f"{name}_{c}_{k}"
            r.add(nm, prev, a + rest_dir * seg * k); prev = nm
    CL[name] = dict(parent=parent, attach=attach, rest_dir=rest_dir, rows=rows, seg=seg, cols=len(attach))


CAPE_ATT = [(0.3 * math.sin(a), 1.585 - 0.05 * (1 - math.cos(a)), -0.13 * math.cos(a) + 0.03) for a in np.linspace(-1.35, 1.35, 7)]
cloth_def("cape", "chest", CAPE_ATT, (0, -1, 0), 10, 0.18)
cloth_def("tab", "hips", [(-0.1, 0.98, 0.15), (0.1, 0.98, 0.15)], (0, -1, 0), 5, 0.13)
cloth_def("flag", "staff", [STAFF0 + v3(0, 2.15, 0), STAFF0 + v3(0, 1.95, 0), STAFF0 + v3(0, 1.75, 0)], (1, 0, 0), 6, 0.13)

b = Builder(r)
b.mat("fur", vcol=True, specular_roughness=0.7, fuzz_weight=0.4, fuzz_color=[0.25, 0.25, 0.3], fuzz_roughness=0.6)
b.mat("cape", vcol=True, specular_roughness=0.8, fuzz_weight=0.6, fuzz_color=[0.9, 0.3, 0.25])
b.mat("leather", vcol=True, specular_roughness=0.5)
b.mat("gold", vcol=True, base_metalness=1.0, specular_roughness=0.3)
b.mat("horn", vcol=True, specular_roughness=0.3, coat_weight=0.5)
b.mat("eye", base_color=[0, 0, 0], emission_color=[1.0, 0.75, 0.2], emission_luminance=5.0)
FUR = np.array([0.06, 0.05, 0.055]); FUR2 = np.array([0.015, 0.013, 0.016]); ASH = np.array([0.32, 0.3, 0.3])


def fur_col(V, uv):
    n = fbm(V * np.array([1, 0.25, 1]), 55)[:, None]; n2 = fbm(V, 6, 4)[:, None]
    return lerp(FUR, FUR2, np.clip(0.5 + 0.6 * n2, 0, 1)) * (1 + 0.45 * n)


def tuft(mat, base, d, length, rad, joint, color, weights=None):
    d = norm(d)
    b.tube(mat, [(base, rad, joint), (base + d * length * 0.5 + v3(0, -0.15 * length, 0), rad * 0.6, joint), (base + d * length + v3(0, -0.4 * length, 0), 0.002, joint)],
           nseg=5, sub=2, color=color, cap=False, weights=weights)


# torso
TV = b.tube("fur", [((0, 0.9, 0), (0.16, 0.13), "hips"), ((0, 1.02, 0), (0.2, 0.15), "hips"), ((0, 1.18, 0.005), (0.19, 0.14), "spine"), ((0, 1.36, 0.02), (0.25, 0.18), "chest"),
               ((0, 1.5, 0.01), (0.27, 0.19), "chest"), ((0, 1.6, 0.01), (0.2, 0.16), "chest"), ((0, 1.66, 0.04), (0.11, 0.11), "neck"), ((0, 1.72, 0.06), (0.1, 0.1), "head")],
       nseg=32, sub=6, color=fur_col)
rng0 = np.random.default_rng(11)


def fur_on(V, bones, n, lean=(0.5, -0.6, -0.3), ln=(0.05, 0.1), rad=0.016, axis_x=0.0):
    for i in rng0.choice(len(V), n, replace=False):
        v = V[i]; out = norm(v3(v[0] - axis_x, 0, v[2]))
        c = lerp(FUR, FUR2, rng0.uniform(0, 1)) * rng0.uniform(0.8, 1.6)
        tuft("fur", v - out * 0.01, out + v3(*lean), rng0.uniform(*ln), rad, bones[0], c, weights={'bones': bones, 'k': 2, 'power': 5})


fur_on(TV[TV[:, 1] < 1.5], ["hips", "spine", "chest"], 260, ln=(0.05, 0.11))
# head: skull + snout + jaw
b.ball("fur", (0, 1.76, 0.07), (0.115, 0.12, 0.13), "head", seg=22, rings=14, color=fur_col)
b.tube("fur", [((0, 1.75, 0.12), (0.095, 0.085), "head"), ((0, 1.725, 0.24), (0.07, 0.06), "head"), ((0, 1.705, 0.33), (0.058, 0.048), "head"), ((0, 1.7, 0.375), (0.03, 0.025), "head")],
       nseg=16, sub=4, color=fur_col, up=Y)
b.ball("leather", (0, 1.712, 0.375), (0.03, 0.022, 0.02), "head", seg=10, rings=6, color=(0.02, 0.015, 0.015))
b.tube("fur", [((0, 1.675, 0.1), (0.075, 0.035), "jaw"), ((0, 1.655, 0.24), (0.055, 0.028), "jaw"), ((0, 1.65, 0.33), (0.04, 0.02), "jaw"), ((0, 1.652, 0.355), (0.015, 0.01), "jaw")],
       nseg=12, sub=4, color=lambda V, uv: FUR * 1.5, up=Y)
for sx in (1, -1):
    b.ball("eye", (sx * 0.062, 1.785, 0.165), (0.014, 0.011, 0.012), "head", seg=10, rings=6)
    b.ball("fur", (sx * 0.06, 1.805, 0.16), (0.03, 0.014, 0.03), "head", seg=10, rings=6, color=FUR2, rot=rz(sx * -0.35))
    # horns: big sweeping
    b.tube("horn", [((sx * 0.08, 1.84, 0.04), 0.045, "head"), ((sx * 0.2, 1.93, 0.0), 0.04, "head"), ((sx * 0.33, 1.98, 0.03), 0.03, "head"), ((sx * 0.4, 2.08, 0.1), 0.018, "head"),
                    ((sx * 0.38, 2.2, 0.16), 0.003, "head")], nseg=10, sub=6,
           color=lambda V, uv: lerp(np.array([0.08, 0.06, 0.05]), np.array([0.75, 0.68, 0.5]), uv[:, 1:2] ** 1.5) * (0.85 + 0.15 * np.sin(uv[:, 1:2] * 70)))
    # ears
    b.ball("fur", (sx * 0.15, 1.84, -0.01), (0.07, 0.03, 0.02), {'bones': [("head", (0, 1.8, 0), (sx * 0.08, 1.82, 0)), (("L" if sx > 0 else "R") + "ear", (sx * 0.12, 1.83, 0), (sx * 0.2, 1.86, -0.04))], 'k': 2},
           seg=10, rings=8, color=FUR, rot=rz(sx * 0.3))
    for k in range(4):
        z = 0.2 + 0.04 * k
        b.tube("horn", [((sx * 0.045, 1.7, z), 0.008, "head"), ((sx * 0.046, 1.67, z + 0.004), 0.001, "head")], nseg=5, sub=2, color=(0.9, 0.88, 0.78))
    b.tube("horn", [((sx * 0.032, 1.665, 0.31), 0.009, "jaw"), ((sx * 0.034, 1.71, 0.315), 0.001, "jaw")], nseg=5, sub=2, color=(0.9, 0.88, 0.78))
# mane / fur collar: tufts around neck & shoulders
rng = np.random.default_rng(3)
for i in range(260):
    a = rng.uniform(0, TAU); h = rng.uniform(0, 1)
    rad = lerp(0.3, 0.13, h); y = lerp(1.52, 1.74, h)
    base = v3(math.sin(a) * rad * 0.95, y, math.cos(a) * rad * 0.62 + 0.01)
    if base[2] > 0.1 and h > 0.75: continue
    d = v3(math.sin(a), -0.5, math.cos(a) * 0.8) + v3(0.5, 0, -0.3)
    c = lerp(FUR, ASH, rng.uniform(0, 1) ** 2) * rng.uniform(0.8, 1.3)
    tuft("fur", base, d, rng.uniform(0.12, 0.24), rng.uniform(0.02, 0.035), "chest", c, weights={'bones': ["chest", "neck"], 'k': 2})
for i in range(60):   # back of head / cheeks
    a = rng.uniform(0.6, TAU - 0.6); y = rng.uniform(1.68, 1.86)
    base = v3(math.sin(a) * 0.105, y, -math.cos(a) * 0.12 + 0.06)
    tuft("fur", base, v3(math.sin(a) + 0.6, -0.3, -math.cos(a) - 0.3), rng.uniform(0.06, 0.12), 0.02, "head", lerp(FUR, FUR2, rng.uniform(0, 1)))
for s, sx in (("L", 1), ("R", -1)):
    # arms
    b.ball("fur", (sx * 0.27, 1.55, 0), (0.1, 0.095, 0.1), {'bones': ["chest", s + "uarm"], 'k': 2, 'power': 3}, seg=14, rings=10, color=fur_col)
    AV = b.tube("fur", [((sx * 0.27, 1.55, 0), 0.085, s + "uarm"), ((sx * 0.285, 1.4, 0), 0.085, s + "uarm"), ((sx * 0.295, 1.27, 0), 0.062, s + "uarm"), ((sx * AX, 1.18, 0), 0.062, s + "farm"),
                   ((sx * AX, 1.08, 0.005), 0.068, s + "farm"), ((sx * AX, 0.95, 0), 0.045, s + "farm"), ((sx * AX, 0.9, 0), 0.043, s + "hand")], nseg=14, sub=4, color=fur_col)
    fur_on(AV[AV[:, 1] > 1.16], [s + "uarm", s + "farm"], 70, axis_x=sx * 0.285, ln=(0.04, 0.08), rad=0.013)
    b.tube("leather", [((sx * AX, 1.13, 0), 0.071, s + "farm"), ((sx * AX, 1.0, 0.003), 0.066, s + "farm"), ((sx * AX, 0.94, 0), 0.052, s + "farm")], nseg=14, sub=3,
           color=lambda V, uv: np.array([0.12, 0.06, 0.03]) * (1 + 0.3 * fbm(V, 80)[:, None]))
    b.tube("gold", [((sx * AX, 1.14, 0), 0.074, s + "farm"), ((sx * AX, 1.12, 0), 0.074, s + "farm")], nseg=14, sub=1, color=(0.9, 0.6, 0.2))
    b.ball("fur", (sx * AX, 0.84, 0.005), (0.035, 0.065, 0.05), s + "hand", seg=12, rings=8, color=FUR2)
    for k in range(4):
        fz = -0.03 + 0.02 * k
        b.tube("horn", [((sx * AX, 0.8, fz), 0.012, s + "hand"), ((sx * AX - sx * 0.01, 0.75, fz + 0.01), 0.01, s + "hand"), ((sx * AX - sx * 0.04, 0.715, fz + 0.012), 0.002, s + "hand")],
               nseg=5, sub=2, color=(0.05, 0.04, 0.04))
    # legs
    x = sx * LX
    LV = b.tube("fur", [((x, 1.0, 0), 0.12, s + "thigh"), ((x, 0.86, 0.005), 0.115, s + "thigh"), ((x, 0.66, 0.005), 0.085, s + "thigh"), ((x, 0.54, 0.005), 0.075, s + "shin"),
                   ((x, 0.42, -0.012), 0.08, s + "shin"), ((x, 0.22, 0), 0.052, s + "shin"), ((x, 0.1, 0), 0.05, s + "shin")], nseg=16, sub=4, color=fur_col,
           weights={'bones': ["hips", s + "thigh", s + "shin"], 'power': 5, 'k': 2})
    fur_on(LV[LV[:, 1] > 0.33], [s + "thigh", s + "shin"], 110, axis_x=x, ln=(0.04, 0.09), rad=0.014)
    b.tube("leather", [((x, 0.3, 0), 0.07, s + "shin"), ((x, 0.12, 0), 0.062, s + "shin"), ((x, 0.07, 0.0), 0.06, s + "foot")], nseg=14, sub=3, color=(0.07, 0.04, 0.025))
    b.tube("gold", [((x, 0.31, 0), 0.073, s + "shin"), ((x, 0.285, 0), 0.073, s + "shin")], nseg=14, sub=1, color=(0.9, 0.6, 0.2))
    b.ball("leather", (x, 0.055, 0.07), (0.07, 0.07, 0.17), s + "foot", seg=16, rings=10, color=(0.07, 0.04, 0.025),
           deform=lambda V: np.stack([V[:, 0], np.maximum(V[:, 1], -0.75), V[:, 2]], 1))
# belt + harness
b.tube("leather", [((0, 1.07, 0), (0.205, 0.158), "hips"), ((0, 0.99, 0), (0.205, 0.158), "hips")], nseg=28, sub=2, color=(0.1, 0.05, 0.025), cap=False)
b.ball("gold", (0, 1.03, 0.155), (0.06, 0.05, 0.02), "hips", seg=12, rings=8, color=(0.9, 0.6, 0.2))
b.ball("gold", (0, 1.6, 0.155), (0.055, 0.055, 0.025), "chest", seg=14, rings=8, color=(0.9, 0.6, 0.2))   # cape clasp
for sx in (1, -1):
    b.tube("gold", [((sx * 0.02, 1.6, 0.15), 0.012, "chest"), ((sx * 0.14, 1.64, 0.1), 0.012, "chest"), ((sx * 0.25, 1.63, 0.0), 0.012, "chest")], nseg=6, sub=3, color=(0.9, 0.6, 0.2))
    b.ball("leather", (sx * 0.29, 1.62, 0), (0.13, 0.075, 0.14), {'bones': ["chest", ("L" if sx > 0 else "R") + "uarm"], 'k': 2, 'power': 2}, seg=14, rings=8, color=(0.1, 0.05, 0.03), rot=rz(sx * -0.4))
    b.ball("gold", (sx * 0.31, 1.655, 0), (0.1, 0.05, 0.11), {'bones': ["chest", ("L" if sx > 0 else "R") + "uarm"], 'k': 2, 'power': 2}, seg=14, rings=8, color=(0.9, 0.6, 0.2), rot=rz(sx * -0.4))
    b.tube("horn", [((sx * 0.34, 1.69, 0), 0.03, "chest"), ((sx * 0.42, 1.78, 0), 0.016, "chest"), ((sx * 0.47, 1.9, 0.0), 0.002, "chest")], nseg=7, sub=3, color=(0.75, 0.68, 0.5),
           weights={'bones': ["chest", ("L" if sx > 0 else "R") + "uarm"], 'k': 2, 'power': 2})
# tail
ctrl = [((0, 1.0, -0.1), 0.06, "hips")] + [(r.p(f"tail{k}"), 0.05 - 0.006 * k, f"tail{k}") for k in range(6)] + [(r.p("tail_end"), 0.012, "tail5")]
b.tube("fur", ctrl, nseg=10, sub=4, color=fur_col)
for i in range(14):
    a = rng.uniform(0, TAU)
    tuft("fur", r.p("tail_end") + v3(math.sin(a) * 0.02, math.cos(a) * 0.02, 0.05), v3(math.sin(a) * 0.5, math.cos(a) * 0.5 + 0.3, -1), rng.uniform(0.15, 0.25), 0.02, "tail5", FUR2)
# staff
b.tube("leather", [(STAFF0, 0.022, "staff"), (STAFF0 + v3(0, 1.1, 0), 0.02, "staff"), (STAFF0 + v3(0, 2.2, 0), 0.018, "staff")], nseg=8, sub=4,
       color=lambda V, uv: np.array([0.16, 0.09, 0.04]) * (1 + 0.4 * fbm(V * np.array([1, 0.1, 1]), 150)[:, None]))
b.tube("gold", [(STAFF0 + v3(0, 2.18, 0), 0.03, "staff"), (STAFF0 + v3(0, 2.25, 0), 0.035, "staff"), (STAFF0 + v3(0, 2.36, 0), 0.02, "staff"), (STAFF0 + v3(0, 2.52, 0), 0.002, "staff")],
       nseg=8, sub=4, color=(0.9, 0.6, 0.2))
b.tube("gold", [(STAFF0 + v3(0, 0.0, 0), 0.028, "staff"), (STAFF0 + v3(0, 0.08, 0), 0.026, "staff")], nseg=8, sub=1, color=(0.9, 0.6, 0.2))


# cloth meshes
def cloth_mesh(name, mat, color, fine=4, taper=None):
    c = CL[name]; cols, rows = c['cols'], c['rows']
    m = (cols - 1) * fine + 1; n = (rows - 1) * fine + 1
    Pg = np.zeros((m, n, 3)); J = np.zeros((m * n, 4), int); Wt = np.zeros((m * n, 4))
    for i in range(m):
        ci = min(i // fine, cols - 2); fu = (i - ci * fine) / fine
        for j in range(n):
            kj = min(j // fine, rows - 2); fv = (j - kj * fine) / fine
            pts = [];
            for (cc, kk, w) in ((ci, kj, (1 - fu) * (1 - fv)), (ci + 1, kj, fu * (1 - fv)), (ci, kj + 1, (1 - fu) * fv), (ci + 1, kj + 1, fu * fv)):
                pts.append((r.idx[f"{name}_{cc}_{kk}"], w))
            pos = sum(r.pos[jj] * w for jj, w in pts)
            if taper is not None and j == n - 1: pos = pos - c['rest_dir'] * taper(i / (m - 1))
            Pg[i, j] = pos
            for q_, (jj, w) in enumerate(pts): J[i * n + j, q_] = jj; Wt[i * n + j, q_] = w
    b.surf(mat, Pg, (J, Wt), color=color)


def cape_col(V, uv):
    n = fbm(V, 9)[:, None]; n2 = fbm(V, 70, 2)[:, None]
    c = np.array([0.42, 0.02, 0.03]) * (1 + 0.25 * n + 0.15 * n2)
    edge = (np.abs(uv[:, 1] - 0.5) > 0.455)[:, None] | ((uv[:, 0] > 0.93) & (uv[:, 0] < 0.965))[:, None]
    c = np.where(edge, np.array([0.75, 0.5, 0.12]), c)
    dirt = np.clip((uv[:, 0] - 0.75) * 3, 0, 1)[:, None] * (0.5 + 0.5 * n)
    return c * (1 - 0.5 * dirt)


cloth_mesh("cape", "cape", cape_col, fine=5, taper=lambda u: 0.07 * abs(math.sin(u * 37.0)) + 0.05 * abs(math.sin(u * 11.0)))
cloth_mesh("tab", "cape", lambda V, uv: np.array([0.42, 0.02, 0.03]) * (1 + 0.2 * fbm(V, 40)[:, None]) * np.where((np.abs(uv[:, 1:2] - 0.5) > 0.4), 1.6, 1.0), fine=4)
cloth_mesh("flag", "cape", lambda V, uv: np.where((np.abs(uv[:, 1:2] - 0.5) < 0.12) | (uv[:, 0:1] > 0.9), np.array([0.75, 0.5, 0.12]), np.array([0.05, 0.05, 0.07])), fine=4,
           taper=lambda u: -0.12 * abs(u - 0.5) * 2 + 0.1)

WD = norm(v3(0.86, 0.0, -0.5))
WN = norm(np.cross(WD, Y))


FAN_U = norm(v3(-0.15, 1.0, 0.1))


def cloth_pose(p, name, t, hang, turn, lift, amp, f1, f2, kap, phc, wind_w=1.0, fan=0.0):
    c = CL[name]; M = p.fk(); pi = r.idx[c['parent']]
    Mp = M[pi]; pq = p.wrot(c['parent']); pp = Mp[:3, 3]
    cols, rows, seg = c['cols'], c['rows'], c['seg']
    Wp = np.zeros((cols, rows, 3))
    for ci in range(cols):
        pos = (Mp @ np.append(c['attach'][ci], 1.0))[:3] if False else pp + qrot(pq, c['attach'][ci] - r.pos[pi])
        Wp[ci, 0] = pos
        for k in range(1, rows):
            u = k / (rows - 1)
            gust = 1 + 0.3 * math.sin(TAU * t / 3 + 0.25 * ci) + 0.18 * math.sin(TAU * t / 3 * 2 + 1.3 - 0.3 * k)
            a = smooth(u / turn) * wind_w
            base = norm(lerp(hang, WD * gust + Y * (lift + 0.12 * math.sin(TAU * t / 3 * 2 + 0.4 * ci)), a))
            ph = TAU * f1 * t - kap * k + phc * ci
            ph2 = TAU * f2 * t - kap * 1.7 * k - phc * 0.6 * ci + 1.0
            wave = WN * (amp * (0.3 + u) * math.sin(ph) + amp * 0.5 * u * math.sin(ph2)) + Y * (amp * 0.7 * u * math.sin(ph + 1.4) + amp * 0.35 * u * math.sin(ph2 + 0.5))
            fanv = (FAN_U * fan * ((ci - (cols - 1) / 2) / max((cols - 1) / 2, 1)) * a) if fan else 0.0
            pos = pos + seg * norm(base + fanv + wave * a + wave * 0.15)
            Wp[ci, k] = pos
    rd = c['rest_dir']; ra = norm(c['attach'][-1] - c['attach'][0]); ra = norm(ra - rd * np.dot(ra, rd))
    Fr = np.stack([ra, -rd, np.cross(ra, -rd)], 1)
    for ci in range(cols):
        pw, pqq = pp, pq
        for k in range(rows):
            dn = Wp[ci, min(k + 1, rows - 1)] - Wp[ci, max(k - 1, 0)]
            ac = Wp[min(ci + 1, cols - 1), k] - Wp[max(ci - 1, 0), k]
            ya = norm(-dn); xa = norm(ac - ya * np.dot(ac, ya)); F = np.stack([xa, ya, np.cross(xa, ya)], 1)
            qw = m2q(F @ Fr.T)
            nm = f"{name}_{ci}_{k}"
            p.rot[nm] = qmul(qinv(pqq), qw)
            p.tr[nm] = qrot(qinv(pqq), Wp[ci, k] - pw)
            pw, pqq = Wp[ci, k], qw


def pose(t):
    p = Pose(r)
    s1 = math.sin(TAU * t / 3); s2 = math.sin(TAU * t / 3 * 2 + 0.9); s3 = math.sin(TAU * t + 0.4)
    gust = 0.5 + 0.5 * math.sin(TAU * t / 3 - 0.6)
    # braced, leaning into the wind (wind blows toward +x,-z)
    p.move("hips", (-0.05 - 0.03 * gust + 0.008 * s3, -0.09 - 0.02 * gust, 0.03 + 0.02 * s2))
    p.set("hips", q(ry(0.25), rz(0.07 + 0.04 * gust), rx(0.08 + 0.03 * s2)))
    p.set("spine", q(rz(0.05 + 0.03 * gust + 0.01 * s3), rx(0.07), ry(0.06 * s1)))
    p.set("chest", q(rz(0.04 + 0.03 * gust), rx(0.05 + 0.02 * s2), ry(0.08 * s1 + 0.1)))
    p.set("neck", q(ry(0.25 + 0.1 * s1), rx(0.1)))
    p.set("head", q(ry(0.3 + 0.12 * s2), rx(0.05 + 0.08 * gust), rz(-0.08 * s1)))
    p.set("jaw", rx(0.1 + 0.22 * smooth((gust - 0.6) / 0.4)))
    for s, sx in (("L", 1), ("R", -1)):
        hip = p.wpos(s + "thigh")
        tgt = v3(0.3, 0.09, -0.22) if s == "L" else v3(-0.25, 0.09, 0.22)
        leg_ik(p, s + "thigh", s + "shin", hip, tgt, L1, L2, v3(sx * 0.3, 0, 1))
        p.setw(s + "foot", ry(sx * 0.35 + 0.25))
        p.set(s + "ear", q(ry(sx * -0.2 + 0.5 * 1 + 0.25 * math.sin(TAU * t * 3 + sx)), rz(0.15 * math.sin(TAU * t * 2 + sx))))
    # staff planted, slight flex; right hand grips it
    p.set("staff", q(rz(-0.06 - 0.03 * gust + 0.008 * s3), rx(0.03 * s2)))
    Ms = p.fk()[r.idx["staff"]]
    grip = (Ms @ np.array([0, 1.38, 0, 1.0]))[:3]
    sh = p.wpos("Ruarm")
    el, hd, pp_ = ik2(sh, grip, UA, FA, v3(-0.6, -0.5, -0.6))
    xh = np.cross(norm(sh - el), pp_)
    p.setw("Ruarm", aim_q(sh - el, xh)); p.setw("Rfarm", aim_q(el - hd, xh))
    p.set("Rhand", rx(-0.5))
    # left arm: shields the face when the gust peaks
    k = smooth((gust - 0.45) / 0.45)
    p.set("Luarm", q(rz(lerp(0.25, 0.5, k)), rx(lerp(-0.15, -1.25, k)), ry(lerp(0, -0.5, k))))
    p.set("Lfarm", q(rx(lerp(-0.45, -1.7, k))))
    p.set("Lhand", rx(-0.3 + 0.1 * s3))
    for i in range(6):
        p.set(f"tail{i}", q(ry(0.3 + 0.12 * math.sin(TAU * t * 4 / 3 - i * 0.8)) if i < 4 else ry(0.25 * math.sin(TAU * t * 4 / 3 - i * 0.8)),
                            rx(-0.12 + 0.1 * math.sin(TAU * t * 5 / 3 - i * 0.7))))
    cloth_pose(p, "cape", t, hang=v3(0.1, -1, -0.35), turn=0.4, lift=0.0, amp=0.42, f1=5 / 3, f2=8 / 3, kap=0.95, phc=0.5, fan=0.42)
    cloth_pose(p, "tab", t, hang=v3(0, -1, 0.05), turn=0.9, lift=-0.9, amp=0.3, f1=5 / 3, f2=8 / 3, kap=0.9, phc=0.8, wind_w=0.75)
    cloth_pose(p, "flag", t, hang=norm(WD), turn=0.2, lift=-0.05, amp=0.5, f1=6 / 3, f2=10 / 3, kap=1.1, phc=0.35)
    return p
