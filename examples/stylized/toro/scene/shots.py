"""The seven shots of "Toro: A Place on the River".

  python scene/shots.py            # every shot: generated/shot_s1.json ... shot_s7.json, set.bin, toro.bin, tex/,
                                   # water.slang, mist.slang and a geometry audit per shot (audit_s*.txt)
  python scene/shots.py s2 s6      # only these shots (the set and Toro are still rebuilt)

Story order and frame counts are in SHOTS."""
import math, os, sys, json
import numpy as np
import toro as TR
import setpiece as SP
import film as F
import audit as A
from act import Act, BIG, SMALL, keyed
from common import write_shot, light, track, r6, ss, Rx, Ry, Rz, quat, spring, FPS, BUILD
from mesh import sphere

HZ = 96
s0, s1_, s2_, s3_ = SP.STONES
COOL = F.COOL
G0 = s0.c + np.array([0.02, -0.03])                 # Toro's spot on the bank stone
GC = s3_.c + np.array([-0.02, -0.075])              # his spot at the edge of the last stone
YAW_EDGE = 3.2                                      # facing out over the river from the last stone
STONE_V = np.vstack([s.mesh().p for s in SP.STONES]).astype(float)


def yaw_of(d):
    return math.atan2(d[0], d[1])


# ------------------------------------------------------------------ shared pieces
def sway_tracks(ts, amp, lean=None):
    """Reed sway: two morphs a quarter-cycle apart make a travelling wave through the clumps; lean is a gust."""
    w = 2 * math.pi * 0.55
    out = []
    for node in ("reeds1", "reeds2", "stalks", "cattails"):
        for nm, fn in (("a", lambda t: amp(t) * math.cos(w * t)), ("b", lambda t: amp(t) * math.sin(w * t)), ("lean", lean or (lambda t: 0.0))):
            out.append(track(["nodes", node, "morph_weights", nm], [[round(float(t), 6), round(float(fn(float(t))), 5)] for t in ts[::4]]))
    return out


def cam_tracks(ts, pos, aim, focus):
    return [track(["nodes", "cam", "translation"], [[round(float(t), 6), r6(p)] for t, p in zip(ts[::2], pos[::2])]),
            track(["nodes", "camtarget", "translation"], [[round(float(t), 6), r6(p)] for t, p in zip(ts[::2], aim[::2])]),
            track(["materials", "lens", "inputs", "focus_distance"], [[round(float(t), 6), round(float(f), 5)] for t, f in zip(ts[::2], focus[::2])])]


def lantern_xz(l, t):
    return np.array([l["x"] + l["v"] * t, l["z"]])


def check_fleet(name, L, ts, raft=None):
    """Rafts must not touch each other, the stones, or Toro's raft."""
    worst = 9.0; worst_s = 9.0; worst_r = 9.0
    for t in ts[::24]:
        P = np.array([lantern_xz(l, float(t)) for l in L]) if L else np.zeros((0, 2))
        near = P[(np.abs(P[:, 0]) < 8)] if len(P) else P
        if len(near) > 1:
            d = np.linalg.norm(near[:, None] - near[None], axis=2) + np.eye(len(near)) * 9; worst = min(worst, d.min())
        for s in SP.STONES + SP.ROCKS:
            if len(P): worst_s = min(worst_s, (np.linalg.norm(P - s.c, axis=1) - s.r * 1.12).min())
        if raft is not None and len(P):
            rp = raft(float(t))[0]; worst_r = min(worst_r, np.linalg.norm(P - rp[[0, 2]], axis=1).min())
    ok = worst > 0.27 and worst_s > 0.135 and worst_r > 0.27
    print(f"fleet {name}: rafts apart >= {worst:.2f} m (want > 0.27), clear of stones by {worst_s - 0.135:.2f} m, of Toro's raft {worst_r:.2f} m -> {'PASS' if ok else 'FAIL'}")
    return ok


def emit(name, act, cam, lights, lanterns=(), flies=None, raft_node=False, sway=(lambda t: 0.3), lean=None, water=None,
         src0=None, drops=(), exposure=0.0, res=(1920, 1080), hide=()):
    """cam: dict(pos(ts, P) -> (N,3), aim(ts, P) -> (N,3), lens, fstop, focus optional fn). src0: fn t -> (x, amp, z)."""
    S, T_ = F.kits()
    ts = np.arange(0, act.dur + 1e-9, 1.0 / HZ)
    P = act.poses(ts)
    tracks, D = TR.bake(ts, P)
    nodes = [n for n in S.nodes if n["name"] not in hide] + list(T_.nodes) + [F.moon_node()] + list(lights)
    ln, lt = F.lantern_nodes_tracks(S, lanterns, ts)
    nodes += ln; tracks += lt
    if raft_node:
        nodes.append(SP.lantern_node(S, "raft0", None))
        kt, kr = [], []; prev = None
        for t in ts:
            pos, R = act.raft(float(t)); q = quat(R)
            if prev is not None and np.dot(prev, q) < 0: q = -q
            prev = q
            kt.append([round(float(t), 6), r6(pos)]); kr.append([round(float(t), 6), [round(float(v), 7) for v in q]])
        tracks += [track(["nodes", "raft0", "translation"], kt), track(["nodes", "raft0", "rotation"], kr)]
    if flies:
        fn, ft = F.fireflies(S.mats, flies[0], flies[1], flies[2], ts)
        nodes += fn; tracks += ft
    campos = np.asarray(cam["pos"](ts, P), float); aim = np.asarray(cam["aim"](ts, P), float)
    foc = cam["focus"](ts, P) if "focus" in cam else np.linalg.norm(P["org"] - campos, axis=1)
    tracks += cam_tracks(ts, campos, aim, foc) + sway_tracks(ts, sway, lean)
    # the water: ripples from Toro's raft or stone (src0) and from the lanterns nearest him (src1..)
    winp = dict(water or {})
    mid = P["org"][len(ts) // 2]
    order = sorted(lanterns, key=lambda l: np.linalg.norm(lantern_xz(l, act.dur / 2) - mid[[0, 2]]))[:SP.N_SRC - 1]
    def src_track(i, fn):
        winp[f"src{i}"] = [float(v) for v in fn(0.0)]
        return track(["materials", "water", "inputs", f"src{i}"], [[round(float(t), 6), r6(fn(float(t)))] for t in ts[::4]])
    if src0:
        tracks.append(src_track(0, src0))
    for i, l in enumerate(order):
        tracks.append(src_track(i + 1, lambda t, l=l: (l["x"] + l["v"] * t, 0.0005, l["z"])))
    mats = {"water": {"program": "water", "inputs": winp}}
    # splash drops: beads of water on ballistic arcs, shown only while they fly
    if drops:
        # beads of churned water: half clear, half white, so they catch Toro's light against the dark river
        mats["dropwater"] = {"inputs": {"base_color": [0.85, 0.9, 0.95], "transmission_weight": 0.45, "specular_ior": 1.333, "specular_roughness": 0.05,
                                        "subsurface_weight": 0.6, "subsurface_color": [0.9, 0.95, 1.0], "subsurface_radius": 0.003}}
        for i, (t0, p0, v0, r) in enumerate(drops):
            nm = f"drop{i:02d}"
            T = (v0[1] + math.sqrt(v0[1] ** 2 + 2 * G_ * max(p0[1] - SP.WL, 0))) / G_
            kt = [[round(t0 + u, 6), r6(p0 + v0 * u + np.array([0, -0.5 * G_ * u * u, 0]))] for u in np.linspace(0, T, 14)]
            nodes.append({"type": "mesh", "name": nm, "geometry": "drop", "materials": ["dropwater"], "visible_shadow": False,
                          "translation": r6(p0), "scale": [r] * 3, "visible": False})
            tracks.append(track(["nodes", nm, "translation"], kt))
            f0 = (math.ceil(t0 * FPS) - 0.5) / FPS; f1 = (math.floor((t0 + T) * FPS) + 0.5) / FPS
            tracks.append(track(["nodes", nm, "visible"], [[0.0, False], [round(f0, 6), True], [round(f1, 6), False]], "STEP"))
    c0 = dict(pos=campos[0], target=aim[0], lens=cam.get("lens", 50), fstop=cam.get("fstop", 2.8), focus=float(foc[0]))
    write_shot("shot_" + name, [S, T_], nodes, tracks, c0, act.dur, res=res, exposure=exposure, mats=mats)
    w, ok = A.audit(name, ts, P, D, T_, raft=act.raft, stone_verts=STONE_V if act.raft else None, out=os.path.join(BUILD, f"audit_{name}.txt"))
    ok2 = check_fleet(name, list(lanterns), ts, act.raft)
    return ok and ok2


G_ = 9.81


def follow(ts, P, off, f=0.9, yk=0.45):
    return spring(P["org"] * np.array([1, yk, 1]) + np.asarray(off), 1.0 / HZ, f, 1.0)


def fixed(v):
    return lambda ts, P: np.tile(np.asarray(v, float), (len(ts), 1))


# ------------------------------------------------------------------ shot 1: the river (3.5 s)
def s1():
    yaw0 = yaw_of((0.5, -0.87)); yaw1 = 4.2
    hops = [dict(c0=1.62, l=1.74, to=1.78, T=0.19), dict(c0=2.55, l=2.64, to=2.68, T=0.13), dict(c0=2.95, l=3.04, to=3.08, T=0.13)]
    stands = [dict(kind="stone", g=G0, yaw=yaw0), dict(kind="stone", g=G0, yaw=yaw1), dict(kind="stone", g=G0, yaw=yaw1), dict(kind="stone", g=G0, yaw=yaw1)]
    act = Act(3.5, stands, hops,
              eyes=[(0, "open"), (1.28, "wide"), (2.3, "open")], blinks=[0.45], mouth=[(0, "small"), (1.3, "o"), (2.1, "smile"), (2.6, "grin")],
              twist=[(0, 0.0), (1.25, 0.0), (1.55, 0.55), (1.78, 0.55), (1.97, 0.0)], dart=[(0, 0), (1.15, 0), (1.22, 0.14), (1.5, 0.1), (1.8, 0)],
              bow=[(0, 0.06), (1.2, 0.06), (1.4, -0.03), (2.1, -0.08), (3.5, -0.06)], rise=[(0, 0), (2.02, 0), (2.3, 0.008), (2.5, 0.006), (2.55, 0.0)],
              sag=[(0, 0.985), (1.25, 0.985), (1.4, 1.03), (2.0, 1.0), (2.3, 1.05), (2.55, 1.0)],
              glow=[(0, 0.8), (1.3, 0.8), (2.0, 1.0), (2.5, 1.15), (2.75, 1.3), (3.0, 1.15), (3.15, 1.3), (3.5, 1.2)])
    far = F.procession(n=34, seed=9, x0=-34.0, x1=-12.5)
    d = np.array(F.CAM_WIDE["target"]) - np.array(F.CAM_WIDE["pos"]); d /= np.linalg.norm(d)
    cam = dict(pos=lambda ts, P: np.array(F.CAM_WIDE["pos"])[None] + np.outer(ss(-0.5, 4.5, ts), d * 0.16),
               aim=fixed(F.CAM_WIDE["target"]), lens=30, fstop=5.6, focus=lambda ts, P: np.full(len(ts), 3.0))
    return emit("s1", act, cam, F.base_lights(), lanterns=far, flies=(14, 6, ((-3.0, 0.2), (0.1, 0.7), (0.6, 1.6))),
                src0=lambda t: (s0.c[0], 0.0, s0.c[1]))


# ------------------------------------------------------------------ shot 2: they come (3.0 s)
def s2():
    yaw = 4.2
    stands = [dict(kind="stone", g=G0, yaw=yaw), dict(kind="stone", g=G0, yaw=yaw)]
    hops = [dict(c0=1.02, l=1.14, to=1.18, T=0.15)]
    act = Act(3.0, stands, hops,
              eyes=[(0, "wide"), (0.92, "happy"), (1.75, "open"), (2.3, "wide")], mouth=[(0, "o"), (0.92, "grin"), (1.8, "smile")],
              twist=[(0, 0), (1.18, 0), (1.33, 0.0), (1.9, 0.0), (2.35, -0.55), (3.0, -0.62)], dart=[(0, 0.05), (0.5, -0.06), (0.9, 0), (1.8, 0), (1.87, -0.13), (2.3, -0.1), (2.5, 0)],
              bow=[(0, -0.05), (0.9, 0.04), (1.8, 0.0), (2.5, 0.05), (3.0, -0.12)], rise=[(0, 0.006), (0.9, 0.0), (2.6, 0.0), (3.0, -0.007)],
              sag=[(0, 1.04), (0.9, 1.0), (2.6, 1.0), (3.0, 0.88)], side=[(0, 0.0), (0.4, 0.07), (0.9, 0.0), (1.5, 0.0), (1.75, -0.06), (2.2, 0.0)],
              glow=[(0, 1.1), (0.9, 1.35), (1.33, 1.6), (1.7, 1.4), (3.0, 1.35)])
    f_t = np.array([-0.6, -0.8])
    camp = np.array([G0[0] + 2.1 * f_t[0], 0.22, G0[1] + 2.1 * f_t[1]])
    fc = np.array([-f_t[0], 0, -f_t[1]]); rc = np.array([-fc[2], 0, fc[0]])
    L = []
    for i, (d, lat, mo) in enumerate([(0.62, 0.02, "maple"), (0.85, 0.34, "sun"), (1.05, -0.16, "plain"), (0.75, -0.42, "waves"), (1.1, 0.62, "stripes"),
                                       (0.5, 0.52, "plain"), (0.95, -0.72, "sun"), (0.7, 0.95, "maple")]):
        p = camp + fc * d + rc * lat
        L.append({"name": f"lan{i:02d}", "x": float(p[0]) - 0.24 * 1.4, "z": float(p[2]), "v": 0.24, "yaw": 0.4 + 1.3 * i, "spin": 0.04, "motif": mo, "watts": 1.3})
    cam = dict(pos=lambda ts, P: camp[None] + np.outer(ss(-0.5, 3.5, ts), [0.05, 0.0, 0.03]), aim=lambda ts, P: follow(ts, P, (0, 0.085, 0), 0.8),
               lens=100, fstop=2.8)
    lights = F.base_lights() + [F.rect("rim", (G0[0] + 0.7, 0.75, G0[1] + 0.9), (G0[0], 0.12, G0[1]), (0.5, 0.5), 10.0, COOL)]
    return emit("s2", act, cam, lights, lanterns=L, flies=(16, 5, ((-2.4, 0.4), (0.12, 0.6), (0.75, 1.9))), src0=lambda t: (s0.c[0], 0.0, s0.c[1]))


# ------------------------------------------------------------------ shot 3: the stones (3.0 s)
def s3():
    pts = [G0, s1_.c, s2_.c + np.array([0.0, 0.0]), GC]
    yaws = [yaw_of(pts[i + 1] - pts[i]) for i in range(3)] + [yaw_of(pts[3] - pts[2])]
    stands = [dict(kind="stone", g=p, yaw=y) for p, y in zip(pts, yaws)]
    hops = [dict(c0=0.04, l=0.20, to=0.25, T=0.29, p=BIG), dict(c0=0.66, l=0.80, to=0.85, T=0.30, p=BIG), dict(c0=1.27, l=1.41, to=1.46, T=0.33, p=BIG)]
    tl = 1.79
    act = Act(3.0, stands, hops,
              eyes=[(0, "open"), (0.25, "happy"), (0.6, "open"), (0.85, "happy"), (1.2, "open"), (tl + 0.02, "tight"), (tl + 0.2, "wide")],
              mouth=[(0, "grin"), (tl, "o")],
              bow=[(0, 0), (tl, 0.0), (tl + 0.22, 0.30), (tl + 0.52, -0.14), (tl + 0.8, 0.10), (tl + 1.05, 0.0), (3.0, 0.03)],
              side=[(0, 0), (tl, 0), (tl + 0.3, 0.10), (tl + 0.6, -0.08), (tl + 0.9, 0.03), (3.0, 0.0)],
              twist=[(0, 0), (tl, 0.0), (tl + 0.9, 0.0), (3.0, YAW_EDGE - yaws[3])],
              glow=[(0, 1.35), (0.54, 1.35), (0.6, 1.6), (0.8, 1.35), (1.15, 1.35), (1.21, 1.6), (1.4, 1.35), (tl, 1.35), (tl + 0.06, 1.6), (tl + 0.4, 1.2), (3.0, 1.3)])
    mid = 0.5 * (G0 + GC); n = np.array([0.57, 0.82])
    camp = np.array([0.30, 0.20, 0.85])
    PR = F.procession(n=46, seed=4, x0=-7.0, x1=6.0, z0=-2.4, z1=-1.05)
    cam = dict(pos=lambda ts, P: camp[None] + np.outer(ss(0, 3.0, ts), [0.10, 0.0, -0.05]), aim=lambda ts, P: spring(P["org"] * np.array([0.4, 0.25, 0.4]) + np.array([0.6 * mid[0] + 0.05, 0.085, 0.6 * mid[1]]), 1.0 / HZ, 0.8, 1.0),
               lens=22, fstop=2.8)       # wide and nearly still: he crosses the frame, so the lanterns behind stay sharp
    lights = F.base_lights() + [F.rect("fill", (0.9, 0.6, 1.3), (mid[0], 0.1, mid[1]), (1.2, 0.8), 5.0, COOL)]
    return emit("s3", act, cam, lights, lanterns=PR, flies=(10, 12, ((-1.6, 0.9), (0.1, 0.5), (-0.6, 0.6))), src0=lambda t: (s3_.c[0], 0.0003, s3_.c[1]))


# ------------------------------------------------------------------ shot 4: out of stones (3.0 s)
def s4():
    stands = [dict(kind="stone", g=GC, yaw=YAW_EDGE), dict(kind="stone", g=GC, yaw=YAW_EDGE)]
    hops = [dict(c0=1.52, l=1.62, to=1.66, T=0.13)]
    act = Act(3.0, stands, hops,
              eyes=[(0, "wide"), (2.45, "open"), (2.8, "half")], blinks=[0.95], mouth=[(0, "o"), (2.3, "small"), (2.8, "frown")],
              bow=[(0, 0.10), (0.25, -0.08), (0.5, 0.05), (0.8, 0.14), (1.5, 0.20), (1.9, 0.22), (2.4, 0.16), (3.0, 0.08)],
              side=[(0, -0.05), (0.3, 0.05), (0.6, 0.0), (1.0, 0.09), (2.0, 0.05), (2.6, -0.04), (3.0, 0.0)],
              rise=[(0, 0), (0.8, 0.0), (1.2, 0.007), (1.5, 0.006), (1.52, 0.0), (1.85, 0.0), (2.0, 0.007), (2.4, 0.004), (3.0, 0.0)],
              sag=[(0, 1.0), (0.8, 1.0), (1.2, 1.06), (1.5, 1.05), (1.85, 1.0), (2.0, 1.06), (2.5, 1.02), (3.0, 0.98)],
              dart=[(0, -0.10), (0.9, -0.06), (1.4, 0.0), (2.0, 0.06), (2.6, 0.13), (3.0, 0.13)],
              glow=[(0, 1.3), (1.2, 1.4), (1.8, 1.45), (2.3, 1.2), (3.0, 0.95)])
    camc = np.array([0.30, 0.27, -2.30]); fc = np.array([GC[0], 0.0, GC[1]]) - camc * [1, 0, 1]; fc /= np.linalg.norm(fc)
    rc = np.array([-fc[2], 0, fc[0]])
    L = []
    for i, (d, lat, mo) in enumerate([(0.70, -0.05, "maple"), (0.92, 0.47, "sun"), (1.10, -0.52, "plain"), (0.80, 0.95, "waves"), (1.15, 1.25, "stripes"),
                                       (1.50, -0.58, "plain"), (1.70, -1.0, "maple"), (1.60, 0.78, "sun"), (1.80, 1.2, "waves"), (1.45, 1.55, "plain")]):
        p = camc + fc * d + rc * lat
        L.append({"name": f"lan{i:02d}", "x": float(p[0]) - 0.24 * 1.3, "z": float(p[2]), "v": 0.24, "yaw": 0.3 + 1.1 * i, "spin": 0.03, "motif": mo, "watts": 1.3})
    cam = dict(pos=lambda ts, P: camc[None] + np.outer(ss(-0.5, 3.5, ts), [-0.04, 0.0, 0.06]), aim=lambda ts, P: follow(ts, P, (0, 0.045, 0), 0.8), lens=70, fstop=2.0)
    lights = F.base_lights() + [F.rect("rim", (GC[0] - 0.5, 0.7, GC[1] + 1.0), (GC[0], 0.12, GC[1]), (0.5, 0.5), 9.0, COOL)]
    return emit("s4", act, cam, lights, lanterns=L, flies=(12, 7, ((-1.5, 1.5), (0.12, 0.6), (0.75, 1.9))), src0=lambda t: (s3_.c[0], 0.0003, s3_.c[1]))


# ------------------------------------------------------------------ shot 5: gone (3.5 s)
def s5():
    stands = [dict(kind="stone", g=GC, yaw=YAW_EDGE)]
    gut = lambda t: 0.0 if t < 1.2 else math.exp(-(t - 1.2) * 2.2) * (0.5 + 0.5 * math.sin(31 * t) * math.sin(17 * t))
    gk = [(0, 0.95), (1.0, 0.72), (1.2, 0.70), (1.34, 0.22), (1.5, 0.34), (1.62, 0.18), (1.85, 0.30), (2.3, 0.42), (3.5, 0.40)]
    act = Act(3.5, stands, [],
              eyes=[(0, "open"), (0.9, "half"), (1.27, "tight"), (1.95, "half"), (2.9, "shut")], mouth=[(0, "small"), (1.27, "frown")],
              twist=[(0, -0.72), (1.2, -0.72), (1.4, -0.5), (2.0, -0.55), (2.9, 0.0)], dart=[(0, -0.12), (1.2, -0.12), (1.3, 0), (2.0, -0.1), (2.6, 0)],
              bow=[(0, 0.08), (1.2, 0.06), (1.38, 0.22), (1.9, 0.10), (2.4, 0.05), (3.1, 0.12)], side=[(0, 0), (1.25, 0), (1.45, -0.07), (2.0, 0.0)],
              rise=[(0, 0.004), (1.0, 0.0)], sag=[(0, 1.02), (1.0, 1.0), (1.25, 1.0), (1.4, 0.93), (2.0, 0.97), (2.6, 0.97), (3.1, 0.945)], glow=gk)
    gone = F.procession(n=34, seed=4, x0=3.6, x1=14.0, z0=-1.35, z1=-0.25)
    camp = np.array([-0.65, 0.12, -0.85]); tgt = np.array([0.9, 0.09, -0.25])
    cam = dict(pos=lambda ts, P: camp[None] + np.outer(ss(-0.5, 4.0, ts), [0.10, 0.0, 0.03]), aim=fixed(tgt), lens=35, fstop=2.8)
    gust = lambda t: 0.3 + 0.9 * math.exp(-((t - 1.45) / 0.55) ** 2)
    lean = lambda t: 1.1 * math.exp(-((t - 1.4) / 0.5) ** 2)
    return emit("s5", act, cam, F.base_lights(), lanterns=gone, sway=gust, lean=lean, src0=lambda t: (s3_.c[0], 0.0003, s3_.c[1]))


# ------------------------------------------------------------------ shot 6: the hop aboard (6.0 s)
D_R = np.array([-0.6, -0.8])                       # from the stone's centre toward where the raft comes to rest
PSI = math.atan2(-D_R[0], -D_R[1])                 # raft yaw at rest: its +z side lies against the stone
S3V = s3_.mesh().p.astype(float)


def raft_pen(xz, yaw, y):
    loc = (S3V - np.array([xz[0], y, xz[1]])) @ Ry(yaw); hw = SP.RAFT_W / 2
    ins = (np.abs(loc[:, 0]) < hw) & (np.abs(loc[:, 2]) < hw) & (loc[:, 1] < 0) & (loc[:, 1] > -0.012)
    if not ins.any(): return 0.0
    l = loc[ins]
    return float(np.minimum.reduce([hw - np.abs(l[:, 0]), hw - np.abs(l[:, 2]), -l[:, 1], l[:, 1] + 0.012]).max())


_d = 0.2
while raft_pen(s3_.c + D_R * _d, PSI, SP.WL + SP.RAFT_TOP - 0.004) > 0.0:      # back off until the planks just clear the stone
    _d += 0.0002
RC = s3_.c + D_R * (_d + 0.0003)
T_BUMP, T_LAND = 1.2, 3.63
T_L3, T_L4 = 4.83, 5.30
P0 = RC + np.array([-0.235, -0.060]); P1 = RC + D_R * 0.11


def raft6(t):
    if t < T_BUMP:
        u = t / T_BUMP; s = u * (1.15 - 0.15 * u)
        xz = (1 - s) ** 2 * P0 + 2 * s * (1 - s) * P1 + s * s * RC; yaw = PSI - 0.38 * (1 - s) ** 2
    else:
        tau = t - T_BUMP; gap = 0.013 * math.exp(-3.4 * tau) * abs(math.sin(7.0 * tau))
        xz = RC + D_R * gap; yaw = PSI + 3.0 * gap * math.cos(4.0 * tau)
    load = dip = pit = rol = 0.0
    if t >= T_BUMP:
        rol += 0.035 * math.exp(-3.0 * (t - T_BUMP)) * math.sin(9.0 * (t - T_BUMP))
    if t >= T_LAND:
        tau = t - T_LAND
        load = 0.0035 * (1 - math.exp(-7 * tau)); dip += 0.0045 * math.exp(-2.4 * tau) * math.sin(2 * math.pi * 1.9 * tau)
        pit += -0.060 * math.exp(-2.2 * tau) * math.sin(2 * math.pi * 1.45 * tau)
        rol += 0.022 * math.exp(-2.0 * tau) * math.sin(2 * math.pi * 1.2 * tau + 0.6)
        xz = RC + D_R * 0.13 * (1 - math.exp(-tau / 0.6)) + np.array([0.25, -0.075]) * (tau - 0.9 * (1 - math.exp(-tau / 0.9)))
        yaw = PSI + 0.10 * (tau - 0.7 * (1 - math.exp(-tau / 0.7)))
    for tl in (T_L3, T_L4):
        if t >= tl:
            tau = t - tl
            dip += 0.002 * math.exp(-3.0 * tau) * math.sin(2 * math.pi * 2.0 * tau); rol += 0.022 * math.exp(-2.6 * tau) * math.sin(2 * math.pi * 1.5 * tau)
    h = float(SP.water_h(xz[0], xz[1], t)); gx, gz = SP.water_slope(xz[0], xz[1], t)
    return np.array([xz[0], SP.WL + SP.RAFT_TOP - load - dip + 0.15 * h, xz[1]]), Ry(yaw) @ Rx(pit + 0.5 * float(gz)) @ Rz(rol - 0.5 * float(gx))


def s6():
    YAW_B = yaw_of(D_R) + 2 * math.pi
    YAW_D = yaw_of((0.62, -0.78)); YAW_C2 = 0.5 * (YAW_B + YAW_D)
    GB = s3_.c + D_R * 0.062
    stands = [dict(kind="stone", g=GC, yaw=YAW_EDGE), dict(kind="stone", g=GB, yaw=YAW_B), dict(kind="raft", g=np.zeros(2), yaw=YAW_B),
              dict(kind="raft", g=np.zeros(2), yaw=YAW_C2, sway=0.03), dict(kind="raft", g=np.zeros(2), yaw=YAW_D, sway=0.03)]
    hops = [dict(c0=2.62, l=2.74, to=2.78, T=0.16), dict(c0=3.05, l=3.30, to=3.36, T=T_LAND - 3.36, p=BIG),
            dict(c0=4.50, l=4.60, to=4.64, T=T_L3 - 4.64), dict(c0=4.97, l=5.07, to=5.11, T=T_L4 - 5.11)]
    dB = YAW_B - YAW_EDGE
    act = Act(6.0, stands, hops, raft=raft6,
              eyes=[(0, "shut"), (1.42, "open"), (2.46, "wide"), (3.06, "open"), (3.36, "wide"), (T_LAND, "tight"), (3.76, "wide"), (4.25, "open"),
                    (4.42, "happy"), (5.55, "open"), (5.85, "happy")], blinks=[1.96],
              mouth=[(0, "frown"), (1.42, "small"), (2.12, "o"), (2.46, "smile"), (3.36, "o"), (T_LAND, "small"), (3.76, "o"), (4.34, "grin"), (5.55, "smile"), (5.85, "grin")],
              twist=[(0, 0.0), (1.50, 0.0), (1.90, 0.45), (2.08, 0.45), (2.38, -0.70), (2.46, -0.70), (2.62, 0.30), (2.78, 0.40), (2.94, 0.0),
                     (4.28, 0.0), (4.50, -0.36), (4.64, -0.36), (T_L3, 0.0), (4.90, 0.0), (5.07, -0.34), (5.11, -0.34), (T_L4, 0.0)],
              bow=[(0, 0.12), (1.36, 0.12), (1.46, -0.03), (1.6, 0.02), (1.92, 0.30), (2.08, 0.30), (2.40, -0.07), (2.46, -0.07), (2.62, 0.10), (3.0, 0.05),
                   (3.7, 0.02), (3.9, 0.16), (4.2, 0.12), (4.4, -0.05), (5.0, -0.06), (6.0, -0.04)],
              sag=[(0, 0.945), (1.34, 0.945), (1.44, 1.035), (1.58, 1.0), (6.0, 1.0)],
              dart=[(0, 0.0), (1.40, 0.0), (1.47, 0.13), (1.9, 0.10), (2.08, 0.0), (2.14, -0.12), (2.42, -0.10), (2.47, 0.12), (2.7, 0.0), (6.0, 0.0)],
              glow=[(0, 0.40), (1.3, 0.40), (1.6, 0.58), (2.1, 0.62), (2.5, 0.92), (3.05, 1.0), (3.28, 0.80), (3.40, 1.2), (T_LAND, 1.2), (T_LAND + 0.10, 1.9),
                    (4.2, 1.4), (4.5, 1.45), (T_L3 + 0.08, 1.65), (5.0, 1.45), (T_L4 + 0.08, 1.65), (5.7, 1.45), (6.0, 1.5)])
    cam0 = np.array([-0.20, 0.135, -1.62])
    cam = dict(pos=lambda ts, P: cam0[None] + np.outer(ss(0.0, 3.0, ts), [0.04, 0.0, 0.0]) + np.outer(ss(T_LAND - 0.2, 6.6, ts), [0.34, 0.012, -0.03]),
               aim=lambda ts, P: follow(ts, P, (-0.03, 0.074, 0.0)), lens=50, fstop=2.8)
    p_l, R_l = raft6(T_LAND); bump = RC - D_R * (SP.RAFT_W / 2)
    p3, _ = raft6(T_L3)
    water = {"ring0": [float(p_l[0]), T_LAND, float(p_l[2])], "ring0_amp": 0.0048, "ring1": [float(bump[0]), T_BUMP, float(bump[1])], "ring1_amp": 0.0008,
             "ring2": [float(p3[0]), T_L3, float(p3[2])], "ring2_amp": 0.0009}
    def src0(t):
        p, _ = raft6(t)
        a = 0.0004 + (0.0036 * math.exp(-(t - T_LAND) * 1.3) if t >= T_LAND else 0.0) + (0.0007 * math.exp(-(t - T_BUMP) * 2.0) if t >= T_BUMP else 0.0)
        return (p[0], a, p[2])
    rng = np.random.default_rng(8); drops = []
    for i in range(40):       # the landing throws beads of water out from under the raft's edges
        a = rng.uniform(0, 2 * math.pi); e = np.array([math.cos(a), 0, math.sin(a)]); hw = SP.RAFT_W / 2 / max(abs(math.cos(a - PSI)), abs(math.sin(a - PSI)))
        p0 = p_l + e * (hw + 0.006); p0[1] = SP.WL + 0.003
        v0 = e * rng.uniform(0.25, 0.7) + np.array([0, rng.uniform(0.8, 1.6), 0])
        drops.append((T_LAND + rng.uniform(0.01, 0.06), p0, v0, rng.uniform(0.0022, 0.0048)))
    c = s3_.c
    lights = F.base_lights() + [F.rect("rim", (c[0] + 0.5, 0.8, c[1] + 1.1), (c[0], 0.1, c[1] - 0.1), (0.6, 0.6), 12.0, COOL),
                                F.rect("fill", (c[0] - 0.9, 0.5, c[1] - 1.3), (c[0], 0.1, c[1]), (1.2, 0.8), 0.6, COOL)]
    return emit("s6", act, cam, lights, raft_node=True, flies=(14, 8, ((-1.6, 1.4), (0.12, 0.6), (0.75, 1.9))), water=water, src0=src0, drops=drops)


# ------------------------------------------------------------------ shot 7: among them (4.0 s)
T7H = 1.92 + 0.15


def raft7(t):
    x = -0.45 + 0.24 * t; z = -0.80
    pos, (pit, rol) = SP.raft_pose(x, z, t + 40.0, load=0.0035)
    dip = 0.0
    if t >= T7H:
        tau = t - T7H; dip = 0.003 * math.exp(-2.6 * tau) * math.sin(2 * math.pi * 1.9 * tau); rol += 0.02 * math.exp(-2.4 * tau) * math.sin(2 * math.pi * 1.4 * tau)
    pos[1] -= dip
    return pos, Ry(0.2 + 0.03 * t) @ Rx(pit) @ Rz(rol)


def s7():
    yaw = 1.30
    stands = [dict(kind="raft", g=np.zeros(2), yaw=yaw), dict(kind="raft", g=np.zeros(2), yaw=yaw + 0.25, sway=0.04)]
    hops = [dict(c0=1.74, l=1.87, to=1.92, T=0.15)]
    act = Act(4.0, stands, hops, raft=raft7,
              eyes=[(0, "happy"), (0.5, "open"), (1.7, "happy"), (2.6, "open"), (3.3, "happy")], blinks=[1.1], mouth=[(0, "grin"), (0.5, "smile"), (1.7, "grin")],
              dart=[(0, 0), (0.5, 0), (0.58, 0.13), (1.0, 0.12), (1.25, -0.12), (1.6, -0.08), (1.75, 0), (2.6, 0), (2.68, 0.1), (3.2, 0.0)],
              twist=[(0, 0), (0.55, 0), (0.9, 0.3), (1.2, 0.3), (1.5, -0.2), (1.74, 0.0), (2.07, 0.0), (2.6, 0.0), (3.0, 0.2), (4.0, 0.1)],
              bow=[(0, -0.05), (1.7, -0.03), (2.3, -0.08), (4.0, -0.06)], side=[(0, 0.03), (0.8, -0.03), (1.6, 0.02), (2.8, 0.04), (4.0, -0.02)],
              glow=[(0, 1.4), (1.9, 1.45), (T7H + 0.08, 1.7), (2.6, 1.5), (4.0, 1.55)])
    full = F.procession(n=110, seed=11, x0=-36.0, x1=-0.4, z0=-3.0, z1=-0.45)
    keep = []
    for l in full:
        d = min(np.hypot(l["x"] + l["v"] * t - (-0.45 + 0.24 * t), l["z"] + 0.80) for t in np.linspace(0, 4, 9))
        ds = min(np.hypot(l["x"] + l["v"] * t - s.c[0], l["z"] - s.c[1]) - s.r * 1.12 for t in np.linspace(0, 4, 9) for s in SP.STONES)
        if d > 0.42 and ds > 0.16: keep.append(l)
    d = np.array(F.CAM_WIDE["target"]) - np.array(F.CAM_WIDE["pos"])
    cam = dict(pos=lambda ts, P: np.array(F.CAM_WIDE["pos"])[None] + np.outer(ss(-0.3, 4.6, ts), [0.0, 0.42, 0.0]),
               aim=lambda ts, P: np.array(F.CAM_WIDE["target"])[None] + np.outer(ss(-0.3, 4.6, ts), [0.0, -0.32, 0.0]),
               lens=30, fstop=5.6, focus=lambda ts, P: np.linalg.norm(P["org"] - np.array(F.CAM_WIDE["pos"]), axis=1) * 1.25)
    def src0(t):
        p, _ = raft7(t); return (p[0], 0.0006 + (0.001 * math.exp(-(t - T7H) * 1.5) if t >= T7H else 0), p[2])
    p_h, _ = raft7(T7H)
    return emit("s7", act, cam, F.base_lights(moon=0.35), lanterns=keep, raft_node=True, flies=(14, 6, ((-3.0, 0.2), (0.1, 0.7), (0.6, 1.6))),
                src0=src0, water={"ring0": [float(p_h[0]), T7H, float(p_h[2])], "ring0_amp": 0.0009})


SHOTS = [("s1", s1, 84), ("s2", s2, 72), ("s3", s3, 72), ("s4", s4, 72), ("s5", s5, 84), ("s6", s6, 144), ("s7", s7, 96)]

if __name__ == "__main__":
    want = sys.argv[1:] or [n for n, _, _ in SHOTS]
    res = {n: fn() for n, fn, _ in SHOTS if n in want}
    print({k: ("PASS" if v else "FAIL") for k, v in res.items()})
