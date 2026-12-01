"""Dragon geometry, rig and three-second pose cycle."""

import math

import numpy as np

from kit import Builder, Pose, Rig, TAU, Y, fbm, lerp, norm, q, rx, ry, rz, smooth, v3

DY = -0.42


def P(x, y, z): return v3(x, y + DY, z)


r = Rig("drg_")
r.add("root", None, (0, 0, 0))
r.add("body", "root", P(0, 1.5, 0))
r.add("chest", "body", P(0, 1.56, 0.4))
NECK = [P(0, 1.72, 0.7), P(0, 1.95, 0.9), P(0, 2.18, 1.02), P(0, 2.34, 1.2)]
prev = "chest"
for i, pp in enumerate(NECK):
    r.add(f"n{i+1}", prev, pp); prev = f"n{i+1}"
r.add("head", "n4", P(0, 2.38, 1.42)); r.add("snout", "head", P(0, 2.32, 1.96))
r.add("jaw", "head", P(0, 2.32, 1.4)); r.add("jaw_end", "jaw", P(0, 2.25, 1.9))
r.add("hip", "body", P(0, 1.45, -0.45))
TAIL = [P(0, 1.42 - 0.012 * k * k * 0.4, -0.45 - 0.24 * (k + 1)) for k in range(8)]
prev = "hip"
for i, pp in enumerate(TAIL):
    r.add(f"t{i+1}", prev, pp); prev = f"t{i+1}"
W = {}
for s, sx in (("L", 1), ("R", -1)):
    W[s] = dict(sh=P(sx * 0.2, 1.78, 0.35), el=P(sx * 0.8, 2.0, 0.2), wr=P(sx * 1.3, 1.9, 0.45),
                f1m=P(sx * 1.7, 1.88, 0.5), f1t=P(sx * 2.05, 1.8, 0.35), f2m=P(sx * 1.6, 1.82, 0.0), f2t=P(sx * 1.85, 1.72, -0.45),
                f3m=P(sx * 1.3, 1.78, -0.25), f3t=P(sx * 1.25, 1.68, -0.9))
    w = W[s]
    r.add(s + "wsh", "chest", w['sh']); r.add(s + "wel", s + "wsh", w['el']); r.add(s + "wwr", s + "wel", w['wr'])
    for f in ("f1", "f2", "f3"):
        r.add(s + f + "a", s + "wwr", w['wr'] + v3(0, 0, 0.001)); r.add(s + f + "b", s + f + "a", w[f + 'm']); r.add(s + f + "e", s + f + "b", w[f + 't'])
    r.add(s + "thigh", "hip", P(sx * 0.2, 1.38, -0.45)); r.add(s + "shin", s + "thigh", P(sx * 0.36, 1.08, -0.25))
    r.add(s + "foot", s + "shin", P(sx * 0.36, 0.85, -0.6)); r.add(s + "toes", s + "foot", P(sx * 0.36, 0.66, -0.45)); r.add(s + "toes_end", s + "toes", P(sx * 0.36, 0.58, -0.28))
    r.add(s + "arm", "chest", P(sx * 0.22, 1.4, 0.42)); r.add(s + "farm", s + "arm", P(sx * 0.3, 1.15, 0.3))
    r.add(s + "hand", s + "farm", P(sx * 0.3, 0.98, 0.52)); r.add(s + "hand_end", s + "hand", P(sx * 0.3, 0.9, 0.64))
NP = 26
MOUTH = P(0, 2.285, 1.9)
for k in range(NP):
    r.add(f"fire{k}", "head", MOUTH + v3(0, 0, 0.001 * k))

b = Builder(r)
b.mat("scales", vcol=True, specular_roughness=0.32, coat_weight=0.7, coat_roughness=0.15, base_metalness=0.25)
b.mat("membrane", vcol=True, vcol_sss=True, specular_roughness=0.5, geometry_thin_walled=True, subsurface_weight=0.85, subsurface_scatter_anisotropy=0.5)
b.mat("horn", vcol=True, specular_roughness=0.25, coat_weight=0.5)
b.mat("eye", emission_color=[1.0, 0.55, 0.05], emission_luminance=6.0, base_color=[1, 0.6, 0.1])
b.mat("fire_core", base_color=[0,0,0], specular_weight=0.0, vcol_emit=True, emission_luminance=1.5, geometry_opacity=1.0, _node={"visible_shadow": False})
b.mat("fire_out", base_color=[0,0,0], specular_weight=0.0, vcol_emit=True, emission_luminance=1.1, geometry_opacity=0.7, _node={"visible_shadow": False})

BACK = np.array([0.02, 0.16, 0.14]); BACK2 = np.array([0.01, 0.05, 0.09]); BELLY = np.array([0.75, 0.5, 0.16])


def scale_col(V, uv):
    u = uv[:, 0]; v = uv[:, 1]
    up = np.cos(u * TAU)              # 1 = back, -1 = belly
    pat = np.sin(u * TAU * 22 + np.floor(v * 150) * math.pi) * np.sin(v * math.pi * 150)
    n = fbm(V, 7)[:, None]
    c = lerp(BACK, BACK2, (0.5 + 0.5 * n)) * (0.8 + 0.35 * pat[:, None])
    bel = np.clip((-up - 0.45) / 0.2, 0, 1)[:, None]
    bc = BELLY * (0.75 + 0.25 * np.sign(np.sin(v * 140))[:, None])
    c = lerp(c, bc, bel)
    stripe = np.clip((up - 0.9) / 0.08, 0, 1)[:, None]
    return lerp(c, np.array([0.02, 0.02, 0.03]), stripe * 0.7)


def limb_col(V, uv):
    n = fbm(V, 60)[:, None]; n2 = fbm(V, 9, 2)[:, None]
    return lerp(BACK, BACK2, 0.5 + 0.5 * n2) * (0.85 + 0.3 * n)


# body: tail tip -> head base
ctrl = []
tr = [0.018, 0.035, 0.05, 0.065, 0.082, 0.1, 0.122, 0.15]
for k in range(8, 0, -1):
    ctrl.append((r.p(f"t{k}"), tr[8 - k], f"t{k}"))
ctrl += [(r.p("hip"), (0.2, 0.2), "hip"), (r.p("body") + v3(0, -0.02, 0), (0.27, 0.28), "body"), (r.p("chest") + v3(0, -0.02, 0), (0.25, 0.28), "chest"),
         (r.p("n1"), (0.15, 0.18), "n1"), (r.p("n2"), (0.118, 0.135), "n2"), (r.p("n3"), (0.1, 0.11), "n3"), (r.p("n4"), (0.092, 0.1), "n4"),
         (P(0, 2.37, 1.36), (0.095, 0.095), "head")]
b.tube("scales", ctrl, nseg=44, sub=10, color=scale_col, up=Y)
# tail spade
b.ball("horn", r.p("t8") + v3(0, 0, -0.14), (0.11, 0.012, 0.2), "t8", seg=14, rings=10, color=(0.05, 0.03, 0.03),
       deform=lambda V: V * np.stack([1 - 0.9 * np.clip(-V[:, 2], 0, 1) ** 2, np.ones(len(V)), np.ones(len(V))], 1))
# spikes along the back
chain = ["t6", "t5", "t4", "t3", "t2", "t1", "hip", "body", "chest", "n1", "n2", "n3", "n4"]
dep = [0.065, 0.082, 0.1, 0.122, 0.15, 0.2, 0.2, 0.28, 0.28, 0.18, 0.135, 0.11, 0.1]
for i in range(len(chain) - 1):
    for f in (0.0, 0.5):
        a = r.p(chain[i]); c = r.p(chain[i + 1]); pos = lerp(a, c, f); d = lerp(dep[i], dep[i + 1], f)
        t = norm(c - a); upv = norm(Y - t * t[1])
        h = 0.07 + d * 0.55
        base = pos + upv * d * 0.8
        b.tube("horn", [(base, 0.022 + d * 0.1, chain[i]), (base + upv * h * 0.6 - t * h * 0.25, 0.012 + d * 0.04, chain[i]), (base + upv * h - t * h * 0.7, 0.002, chain[i])],
               nseg=7, sub=3, color=(0.04, 0.03, 0.035), weights=chain[i] if f < 0.5 else chain[i + 1])
# head
HEADC = lambda V, uv: lerp(BACK, BACK2, 0.5 + 0.5 * fbm(V, 25)[:, None]) * (0.9 + 0.3 * fbm(V, 90)[:, None])
b.tube("scales", [(P(0, 2.36, 1.3), (0.1, 0.095), "head"), (P(0, 2.405, 1.46), (0.135, 0.105), "head"), (P(0, 2.385, 1.62), (0.105, 0.075), "head"),
                  (P(0, 2.36, 1.8), (0.078, 0.05), "head"), (P(0, 2.35, 1.93), (0.068, 0.042), "head"), (P(0, 2.335, 1.985), (0.03, 0.02), "head")],
       nseg=20, sub=5, color=HEADC, up=Y)
b.tube("scales", [(P(0, 2.31, 1.34), (0.09, 0.045), "jaw"), (P(0, 2.275, 1.6), (0.085, 0.035), "jaw"), (P(0, 2.265, 1.8), (0.064, 0.028), "jaw"),
                  (P(0, 2.265, 1.92), (0.048, 0.022), "jaw"), (P(0, 2.268, 1.95), (0.02, 0.012), "jaw")], nseg=16, sub=4, color=lambda V, uv: BELLY * 0.7, up=Y)
b.ball("fire_out", P(0, 2.3, 1.6), (0.05, 0.02, 0.25), "jaw", seg=10, rings=8, color=(1, 0.3, 0.05))   # glowing throat
for sx in (1, -1):
    b.tube("horn", [(P(sx * 0.07, 2.47, 1.4), 0.04, "head"), (P(sx * 0.13, 2.6, 1.2), 0.03, "head"), (P(sx * 0.17, 2.75, 1.0), 0.018, "head"), (P(sx * 0.16, 2.9, 0.86), 0.003, "head")],
           nseg=10, sub=5, color=lambda V, uv: np.array([0.5, 0.42, 0.3]) * (0.5 + 0.5 * np.sin(uv[:, 1] * 60)[:, None] * 0.4 + 0.2))
    b.tube("horn", [(P(sx * 0.11, 2.36, 1.38), 0.03, "head"), (P(sx * 0.2, 2.38, 1.22), 0.02, "head"), (P(sx * 0.27, 2.42, 1.1), 0.003, "head")], nseg=8, sub=4, color=(0.35, 0.3, 0.22))
    b.ball("eye", P(sx * 0.108, 2.435, 1.55), (0.016, 0.022, 0.03), "head", seg=10, rings=8)
    b.ball("scales", P(sx * 0.1, 2.465, 1.54), (0.03, 0.02, 0.06), "head", seg=10, rings=8, color=BACK2)  # brow
    for k in range(7):
        z = 1.58 + 0.055 * k; wd = 0.092 - 0.006 * k
        b.tube("horn", [(P(sx * wd * 0.8, 2.345, z), 0.011, "head"), (P(sx * wd * 0.82, 2.295, z + 0.006), 0.002, "head")], nseg=5, sub=2, color=(0.9, 0.88, 0.75))
        b.tube("horn", [(P(sx * wd * 0.72, 2.285, z + 0.027), 0.009, "jaw"), (P(sx * wd * 0.74, 2.325, z + 0.03), 0.002, "jaw")], nseg=5, sub=2, color=(0.9, 0.88, 0.75))
# legs
for s, sx in (("L", 1), ("R", -1)):
    pj = lambda n: r.p(s + n)
    b.tube("scales", [(pj("thigh") + v3(-sx * 0.05, 0.05, 0), 0.14, "hip"), (lerp(pj("thigh"), pj("shin"), 0.4), 0.12, s + "thigh"), (pj("shin"), 0.075, s + "thigh"),
                      (lerp(pj("shin"), pj("foot"), 0.5), 0.062, s + "shin"), (pj("foot"), 0.045, s + "shin"), (lerp(pj("foot"), pj("toes"), 0.6), 0.04, s + "foot"),
                      (pj("toes"), 0.05, s + "toes")], nseg=14, sub=4, color=limb_col)
    b.tube("scales", [(pj("arm") + v3(-sx * 0.04, 0.04, 0), 0.085, "chest"), (lerp(pj("arm"), pj("farm"), 0.5), 0.07, s + "arm"), (pj("farm"), 0.05, s + "arm"),
                      (lerp(pj("farm"), pj("hand"), 0.5), 0.042, s + "farm"), (pj("hand"), 0.04, s + "hand")], nseg=12, sub=4, color=limb_col)
    for base, end, jn, sc in ((pj("toes"), pj("toes_end"), s + "toes", 1.0), (pj("hand"), pj("hand_end"), s + "hand", 0.75)):
        d = norm(end - base)
        for k in (-1, 0, 1):
            side = v3(k * 0.045 * sc, 0, 0)
            b.tube("horn", [(base + side * 0.6, 0.022 * sc, jn), (base + d * 0.12 * sc + side * 1.6, 0.016 * sc, jn), (base + d * 0.2 * sc + side * 2 + v3(0, -0.06 * sc, 0), 0.002, jn)],
                   nseg=6, sub=3, color=(0.05, 0.04, 0.04))
    # wing bones
    w = W[s]
    b.tube("scales", [(w['sh'] + v3(-sx * 0.08, -0.1, 0), 0.1, "chest"), (lerp(w['sh'], w['el'], 0.3), 0.065, s + "wsh"), (w['el'], 0.045, s + "wsh"),
                      (lerp(w['el'], w['wr'], 0.5), 0.038, s + "wel"), (w['wr'], 0.035, s + "wel")], nseg=10, sub=4, color=limb_col)
    b.tube("horn", [(w['wr'], 0.03, s + "wwr"), (w['wr'] + v3(sx * 0.05, 0.08, 0.14), 0.016, s + "wwr"), (w['wr'] + v3(sx * 0.04, 0.06, 0.25), 0.002, s + "wwr")], nseg=6, sub=3, color=(0.05, 0.04, 0.04))
    for f in ("f1", "f2", "f3"):
        b.tube("scales", [(w['wr'], 0.028, s + f + "a"), (lerp(w['wr'], w[f + 'm'], 0.6), 0.02, s + f + "a"), (w[f + 'm'], 0.016, s + f + "b"),
                          (lerp(w[f + 'm'], w[f + 't'], 0.6), 0.011, s + f + "b"), (w[f + 't'], 0.003, s + f + "b")], nseg=7, sub=4, color=limb_col)
    # membrane panels between spokes
    SP = [[(w['wr'], s + "f1a"), (w['f1m'], s + "f1b"), (w['f1t'], s + "f1b")],
          [(w['wr'], s + "f2a"), (w['f2m'], s + "f2b"), (w['f2t'], s + "f2b")],
          [(w['wr'], s + "f3a"), (w['f3m'], s + "f3b"), (w['f3t'], s + "f3b")],
          [(w['el'], s + "wel"), (lerp(w['el'], P(sx * 0.3, 1.5, -0.75), 0.5) + v3(0, 0.03, 0), s + "wsh"), (P(sx * 0.24, 1.5, -0.8), "hip")],
          [(w['sh'], s + "wsh"), (P(sx * 0.22, 1.66, 0.0), "body"), (P(sx * 0.2, 1.58, -0.4), "hip")]]

    def samp(S, t):
        n = len(S) - 1; x = min(t * n, n - 1e-9); i = int(x); f = x - i
        return lerp(S[i][0], S[i + 1][0], f), [(S[i][1], 1 - f), (S[i + 1][1], f)]
    M = 12; N = 16
    for a in range(4):
        Pg = np.zeros((M + 1, N + 1, 3)); J = np.zeros(((M + 1) * (N + 1), 4), int); Wt = np.zeros(((M + 1) * (N + 1), 4))
        for i in range(M + 1):
            g = i / M
            for j in range(N + 1):
                t0 = j / N
                t = t0 * (1 - 0.22 * math.sin(math.pi * g) * t0 ** 2)
                pa, wa = samp(SP[a], t); pb, wb = samp(SP[a + 1], t)
                Pg[i, j] = lerp(pa, pb, g) + v3(0, -0.07 * math.sin(math.pi * g) * t0, 0)
                ws = {}
                for (jn, ww) in wa: ws[jn] = ws.get(jn, 0) + ww * (1 - g)
                for (jn, ww) in wb: ws[jn] = ws.get(jn, 0) + ww * g
                items = sorted(ws.items(), key=lambda kv: -kv[1])[:4]; tot = sum(kv[1] for kv in items)
                for c, (jn, ww) in enumerate(items):
                    J[i * (N + 1) + j, c] = r.idx[jn]; Wt[i * (N + 1) + j, c] = ww / tot

        def mem_col(V, uv):
            vein = np.abs(np.sin(uv[:, 1] * math.pi * 3.0)) ** 8
            n = fbm(V, 6)[:, None]
            c = np.array([0.55, 0.08, 0.05]) * (0.8 + 0.3 * n)
            c = lerp(c, np.array([0.12, 0.02, 0.03]), np.clip(vein + (uv[:, 0] > 0.93) * 0.7, 0, 1)[:, None])
            return c
        b.surf("membrane", Pg if sx > 0 else Pg[::-1], (J.reshape(M + 1, N + 1, 4)[::(1 if sx > 0 else -1)].reshape(-1, 4), Wt.reshape(M + 1, N + 1, 4)[::(1 if sx > 0 else -1)].reshape(-1, 4)), color=mem_col)
# fire puffs
for k in range(NP):
    core = k % 2 == 0
    cen = r.p(f"fire{k}")

    def lump(V, k=k):
        return V * (1 + 0.28 * fbm(V, 2.6, k)[:, None])
    col = (lambda V, uv: lerp(np.array([1.0, 0.42, 0.03]), np.array([1.0, 0.25, 0.015]), np.clip(0.5 + 0.8 * fbm(V, 30, 1), 0, 1)[:, None])) if core else \
          (lambda V, uv: lerp(np.array([1.0, 0.15, 0.01]), np.array([0.7, 0.04, 0.005]), np.clip(0.5 + 0.8 * fbm(V, 30, 2), 0, 1)[:, None]))
    b.ball("fire_core" if core else "fire_out", cen, (0.1, 0.1, 0.16) if core else (0.14, 0.14, 0.2), f"fire{k}", seg=14, rings=10, deform=lump, color=col)

FD = norm(v3(0, -0.05, 1))


def pose(t):
    p = Pose(r)
    p.scale('root', 0.86)
    ph = TAU * t          # 1 Hz wingbeat
    sl = TAU * t / 3      # slow 3 s cycle
    g = smooth((t - 0.55) / 0.3) * (1 - smooth((t - 2.3) / 0.35))    # fire envelope
    rear = smooth((t - 0.1) / 0.4) * (1 - smooth((t - 0.5) / 0.25))  # wind-up
    p.move("body", (0.05 * math.sin(sl), -0.1 * math.sin(ph), 0.05 * math.sin(sl * 2 + 1)))
    p.set("body", q(ry(0.3 * math.sin(sl)), rx(-0.2 + 0.05 * math.sin(ph + 1.2)), rz(0.04 * math.sin(sl + 1))))
    p.set("chest", rx(-0.1 + 0.04 * math.sin(ph + 0.6)))
    nb = [0.1, 0.22, 0.26, 0.26]
    for i in range(4):
        sw = 0.07 * math.sin(sl * 2 - i * 0.7)
        p.set(f"n{i+1}", q(ry(sw + 0.05 * math.sin(sl - i * 0.5)), rx(nb[i] - 0.07 * rear + 0.1 * g + 0.035 * math.sin(ph - 0.5 * i + 2.5))))
    p.set("head", q(ry(0.12 * math.sin(sl * 2 - 2.6) * (1 - g) + 0.1 * g * math.sin(sl * 4)), rx(-0.4 - 0.25 * rear + 0.0 * g + 0.03 * math.sin(ph + 1))))
    p.set("jaw", rx(0.06 + 0.5 * g + 0.03 * math.sin(ph * 3) * g + 0.15 * rear))
    p.set("hip", rx(0.12 + 0.05 * math.sin(ph + 2.0)))
    for i in range(8):
        a = 0.6 * i
        p.set(f"t{i+1}", q(rx(0.07 + 0.06 * math.sin(ph + 2.0 - a) * (0.5 + i * 0.12)), ry(0.11 * math.sin(sl * 2 - a * 0.9 + 0.8) * (0.6 + 0.1 * i))))
    for s, sx in (("L", 1), ("R", -1)):
        th = 0.05 + 0.6 * math.sin(ph)
        e = 0.5 + 0.5 * math.cos(ph - 0.7); e2 = 0.5 + 0.5 * math.cos(ph - 1.2)
        p.set(s + "wsh", q(rz(sx * th), rx(0.22 * -math.cos(ph) + 0.1), ry(sx * (0.12 * math.sin(ph + 0.5)))))
        p.set(s + "wel", q(rz(-sx * 0.55 * e), ry(sx * 0.35 * e)))
        p.set(s + "wwr", q(rz(-sx * 0.45 * e2), ry(sx * 0.25 * e2)))
        bend = -0.32 * math.cos(ph - 0.6)
        for f, k in (("f1", 0.6), ("f2", 1.0), ("f3", 0.9)):
            p.set(s + f + "a", q(rz(sx * bend * 0.5 * k), ry(sx * 0.18 * e2 * k)))
            p.set(s + f + "b", rz(sx * bend * k))
        # dangling legs
        p.set(s + "thigh", q(rx(-1.1 + 0.08 * math.sin(ph + 2.2)), rz(sx * 0.05)))
        p.set(s + "shin", rx(1.35 + 0.1 * math.sin(ph + 1.6)))
        p.set(s + "foot", rx(-0.5 + 0.12 * math.sin(ph + 1.0)))
        p.set(s + "toes", rx(0.25 + 0.15 * math.sin(ph + 0.4)))
        p.set(s + "arm", q(rx(0.1 + 0.08 * math.sin(ph + 2.4) - 0.25 * g), rz(sx * 0.04)))
        p.set(s + "farm", rx(-0.2 + 0.1 * math.sin(ph + 1.8) - 0.3 * g))
        p.set(s + "hand", rx(0.2 + 0.2 * math.sin(ph + 1.2) + 0.3 * g))
    for k in range(NP):
        s_ = (t / 0.6 + k / NP + 0.37 * (k % 3)) % 1.0
        dist = 0.08 + 1.75 * s_ ** 0.8
        wob = v3(math.sin(k * 2.4 + 5 * s_) * 0.16 * s_, math.cos(k * 1.7 + 4 * s_) * 0.12 * s_ + 0.25 * s_ * s_, 0)
        p.move(f"fire{k}", (FD * dist + wob) * min(1.0, g * 4) + v3(0, 0.03, -0.25) * (1 - min(1.0, g * 4)))
        sc = max(g, 0) * (0.3 + 2.1 * s_) * (1 - s_ ** 3) * min(1, s_ * 12) * (0.75 + 0.5 * ((k * 7) % 5) / 4)
        sc = max(sc, 1e-3); p.scale(f"fire{k}", (sc * 0.8, sc * 0.8, sc * 1.8))
        p.set(f"fire{k}", q(rx(0.2 * math.sin(k)), ry(0.2 * math.cos(k * 1.7)), rz(k * 1.3 + 3 * s_)))
    return p
