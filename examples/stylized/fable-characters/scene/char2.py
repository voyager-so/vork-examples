"""Tripod alien geometry, rig and three-second pose cycle."""

import math

import numpy as np

from kit import Builder, Pose, QI, Rig, TAU, Y, fbm, lerp, q, qaxis, rx, ry, rz, v3

r = Rig("aln_")
r.add("root", None, (0, 0, 0))
r.add("pelvis", "root", (0, 1.04, 0)); r.add("core", "pelvis", (0, 1.05, 0)); r.add("thorax", "core", (0, 1.3, 0))
NN = 5
prev = "thorax"
for k in range(NN):
    r.add(f"neck{k}", prev, (0, 1.42 + 0.1 * k, 0.02 * k)); prev = f"neck{k}"
r.add("head", prev, (0, 1.92, 0.1)); r.add("head_end", "head", (0, 2.02, 0.32))
NL = 3; LS = 6
for i in range(NL):
    a = TAU * i / NL + 0.5; d = v3(math.sin(a), 0, math.cos(a)); prev = "pelvis"
    pts = [v3(0, 1.06, 0) + d * 0.3, v3(0, 1.25, 0) + d * 0.55, v3(0, 0.95, 0) + d * 0.85, v3(0, 0.55, 0) + d * 0.95, v3(0, 0.2, 0) + d * 1.0, v3(0, 0.03, 0) + d * 1.08, v3(0, 0.02, 0) + d * 1.2]
    for k in range(LS + 1):
        r.add(f"leg{i}_{k}", prev, pts[k]); prev = f"leg{i}_{k}"
NT = 4; TS = 7
for i in range(NT):
    a = TAU * i / NT + 0.8; d = v3(math.sin(a), 0, math.cos(a)); prev = "thorax"
    for k in range(TS + 1):
        r.add(f"arm{i}_{k}", prev, v3(0, 1.38 - 0.04 * k, 0) + d * (0.14 + 0.13 * k)); prev = f"arm{i}_{k}"
NF_ = 12; FS = 5
for i in range(NF_):
    a = TAU * i / NF_; d = v3(math.sin(a), 0, math.cos(a)); prev = "core"
    for k in range(FS + 1):
        r.add(f"fil{i}_{k}", prev, v3(0, 0.93 - 0.13 * k, 0) + d * (0.2 + 0.035 * k)); prev = f"fil{i}_{k}"
b = Builder(r)
b.mat("skin", vcol=True, specular_roughness=0.22, coat_weight=1.0, coat_roughness=0.1, thin_film_weight=0.6, thin_film_thickness=0.45, subsurface_weight=0.3, subsurface_color=[0.6, 0.1, 0.5], subsurface_radius=0.02)
b.mat("glow", base_color=[0, 0, 0], vcol_emit=True, emission_luminance=1.8)
b.mat("veil", vcol=True, vcol_sss=True, geometry_thin_walled=True, subsurface_weight=0.9, subsurface_scatter_anisotropy=0.6, specular_roughness=0.3, thin_film_weight=0.8, thin_film_thickness=0.5)
b.mat("eye", base_color=[0, 0, 0], emission_color=[1.0, 0.15, 0.6], emission_luminance=2.0, specular_roughness=0.05)
A = np.array([0.025, 0.01, 0.07]); B2 = np.array([0.3, 0.03, 0.22])


def skin(V, uv):
    n = fbm(V, 14)[:, None]; sp = (fbm(V, 55, 3)[:, None] > 0.45)
    c = lerp(A, B2, np.clip(0.5 + 0.9 * n, 0, 1))
    return np.where(sp, np.array([0.95, 0.55, 0.45]), c)


# body: bulbous core + ribbed thorax + neck
ctrl = [((0, 0.86, 0), 0.05, "core"), ((0, 0.95, 0), 0.22, "core"), ((0, 1.1, 0), 0.27, "core"), ((0, 1.24, 0), 0.17, "thorax"), ((0, 1.36, 0), 0.2, "thorax"), ((0, 1.43, 0), 0.1, "neck0")]
ctrl += [(r.p(f"neck{k}"), 0.07 - 0.004 * k, f"neck{k}") for k in range(1, NN)] + [(r.p("head") + v3(0, -0.02, -0.02), 0.06, "head")]
b.tube("skin", ctrl, nseg=28, sub=6, color=skin, shape=lambda a, v: 1 + 0.06 * math.sin(a * 6) + 0.04 * math.sin(v * 90))
# head: elongated cranium sweeping back, many eyes
b.ball("skin", r.p("head") + v3(0, 0.06, -0.08), (0.11, 0.1, 0.3), "head", seg=22, rings=14, color=skin, rot=rx(-0.5),
       deform=lambda V: V * np.stack([1 - 0.4 * np.clip(-V[:, 2], 0, 1), 1 - 0.3 * np.clip(-V[:, 2], 0, 1), np.ones(len(V))], 1))
for sx in (1, -1):
    for k in range(3):
        b.ball("eye", r.p("head") + v3(sx * (0.075 - 0.012 * k), 0.1 - 0.035 * k, 0.1 + 0.035 * k), 0.03 - 0.005 * k, "head", seg=10, rings=8)
    b.tube("skin", [(r.p("head") + v3(sx * 0.04, -0.03, 0.14), 0.02, "head"), (r.p("head") + v3(sx * 0.06, -0.14, 0.2), 0.012, "head"), (r.p("head") + v3(sx * 0.03, -0.24, 0.18), 0.003, "head")], nseg=6, sub=3, color=B2)
ringc = [((0.3 * math.sin(a), 1.06, 0.3 * math.cos(a)), (0.035, 0.05), "pelvis") for a in np.linspace(0, TAU, 25)]
b.tube("skin", ringc, nseg=10, sub=2, color=lambda V, uv: A * 0.6 + 0.02, cap=False, up=Y, weights="pelvis")
for i in range(NL):
    a = TAU * i / NL + 0.5
    b.ball("skin", (0.31 * math.sin(a), 1.07, 0.31 * math.cos(a)), 0.1, "pelvis", seg=14, rings=10, color=skin)
gl = lambda V, uv: lerp(np.array([0.02, 0.9, 1.0]), np.array([1.0, 0.08, 0.7]), np.clip(0.5 + fbm(V, 5)[:, None], 0, 1))
for k in range(8):   # bioluminescent sacs around the core
    a = TAU * k / 8
    b.ball("glow", v3(math.sin(a) * 0.235, 1.08 + 0.05 * math.sin(3 * a), math.cos(a) * 0.235), 0.045, "core", seg=10, rings=6, color=gl)
for i in range(NL):
    ctrl = [(r.p(f"leg{i}_{k}"), [0.085, 0.07, 0.06, 0.05, 0.042, 0.035, 0.012][k], f"leg{i}_{k}") for k in range(LS + 1)]
    b.tube("skin", ctrl, nseg=12, sub=5, color=skin, shape=lambda a, v: 1 + 0.1 * math.sin(v * 70))
    b.ball("glow", r.p(f"leg{i}_1"), 0.05, f"leg{i}_1", seg=10, rings=6, color=gl)
for i in range(NT):
    ctrl = [(r.p(f"arm{i}_{k}"), 0.045 - 0.0052 * k, f"arm{i}_{k}") for k in range(TS + 1)]
    b.tube("skin", ctrl, nseg=10, sub=5, color=skin)
    b.ball("glow", r.p(f"arm{i}_{TS}"), 0.022, f"arm{i}_{TS}", seg=8, rings=6, color=gl)


# veil: a translucent skirt hung between the filaments
M_ = NF_ * 4; Pg = np.zeros((M_ + 1, FS * 3 + 1, 3)); Jv = np.zeros(((M_ + 1) * (FS * 3 + 1), 4), int); Wv = np.zeros(((M_ + 1) * (FS * 3 + 1), 4))
for i in range(M_ + 1):
    fi = (i / 4) % NF_; i0 = int(fi) % NF_; i1 = (i0 + 1) % NF_; fu = fi - int(fi)
    for j in range(FS * 3 + 1):
        k0 = min(j // 3, FS - 1); fv = (j - k0 * 3) / 3
        pts = [(r.idx[f"fil{i0}_{k0}"], (1 - fu) * (1 - fv)), (r.idx[f"fil{i1}_{k0}"], fu * (1 - fv)), (r.idx[f"fil{i0}_{k0+1}"], (1 - fu) * fv), (r.idx[f"fil{i1}_{k0+1}"], fu * fv)]
        pos = sum(r.pos[jj] * w for jj, w in pts)
        rad = math.hypot(pos[0], pos[2]); ang = TAU * (i / M_)
        rr = rad * (1 + 0.05 * math.sin(ang * NF_))      # scalloped
        Pg[i, j] = (math.sin(ang) * rr, pos[1], math.cos(ang) * rr)
        for q_, (jj, w) in enumerate(pts): Jv[i * (FS * 3 + 1) + j, q_] = jj; Wv[i * (FS * 3 + 1) + j, q_] = w
b.surf("veil", Pg, (Jv, Wv), color=lambda V, uv: lerp(np.array([0.9, 0.2, 0.7]), np.array([0.1, 0.8, 0.9]), uv[:, 1:2]) * (0.6 + 0.4 * np.abs(np.sin(uv[:, 0:1] * math.pi * NF_))))
for i in range(NF_):
    b.tube("skin", [(r.p(f"fil{i}_{k}"), 0.014 - 0.002 * k, f"fil{i}_{k}") for k in range(FS + 1)], nseg=6, sub=3, color=B2)
    b.ball("glow", r.p(f"fil{i}_{FS}"), 0.018, f"fil{i}_{FS}", seg=8, rings=6, color=gl)


def pose(t):
    p = Pose(r)
    w = TAU * t / 3
    # the core spins a full turn every loop while the head stays locked on the viewer
    spin = w
    p.move("core", (0, 0.07 * math.sin(2 * w), 0))
    p.set("pelvis", q(rx(0.03 * math.sin(2 * w + 1)), rz(0.03 * math.cos(2 * w + 1))))
    p.set("core", ry(spin))
    p.set("thorax", q(ry(-2 * spin), rx(0.12 * math.sin(2 * w))))      # counter-rotates twice as fast
    for k in range(NN):
        p.set(f"neck{k}", q(ry(spin / NN), rx(0.28 * math.sin(2 * w - 0.9 * k)), rz(0.28 * math.cos(2 * w - 0.9 * k))))
    p.set("head", q(rx(0.2 * math.sin(4 * w)), rz(0.5 * math.sin(2 * w + 1))))
    for i in range(NL):
        # legs stay planted in world while the core spins: counter-rotate the first joint, then ripple
        ph = 2 * w + TAU * i / NL
        lift = max(0.0, math.sin(ph))
        p.set(f"leg{i}_0", QI)
        a = TAU * i / NL + 0.5; ax = v3(math.cos(a), 0, -math.sin(a))   # hinge axis perpendicular to leg direction
        p.set(f"leg{i}_1", qaxis(ax, -0.35 * lift + 0.1 * math.sin(2 * w)))
        p.set(f"leg{i}_2", qaxis(ax, 0.5 * lift - 0.2 * math.sin(2 * w)))
        p.set(f"leg{i}_3", qaxis(ax, -0.3 * lift + 0.1 * math.sin(2 * w)))
        p.set(f"leg{i}_4", q(qaxis(ax, 0.25 * lift), ry(0.3 * lift)))
        p.set(f"leg{i}_5", qaxis(ax, 0.4 * lift))
    for i in range(NF_):
        a = TAU * i / NF_; ax = v3(math.cos(a), 0, -math.sin(a))
        for k in range(FS):
            flare = -0.38 * (0.5 + 0.5 * math.sin(2 * w + 0.6)) if k == 0 else 0.0
            p.set(f"fil{i}_{k}", q(qaxis(ax, flare + 0.22 * math.sin(4 * w - 0.9 * k + a * 2)), ry(0.12 * (k + 1) * 0.5 + 0.1 * math.sin(2 * w - k))))
    for i in range(NT):
        a = TAU * i / NT + 0.8; ax = v3(math.cos(a), 0, -math.sin(a))
        for k in range(TS):
            ph = 3 * w - 0.8 * k + i * 1.57
            p.set(f"arm{i}_{k}", q(qaxis(ax, (0.32 if k else -0.5) * math.sin(ph) - (0.25 if k == 0 else 0.0)), ry(0.3 * math.cos(ph))))
    return p
