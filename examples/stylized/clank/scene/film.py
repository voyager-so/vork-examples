"""One More Turn: the film. Three continuous performances, cut into nine shots by camera.

    python scene/film.py            # generated/p1.bin p2.bin p3.bin, shot_s1..s9.json, audit_p*.txt, events.json

p1 "arrive" (7.5 s): s1 the desk, s2 his friend, s3 the idea.
p2 "wind"   (10.5 s): s4 winding, s5 winding down, s6 Peep wakes.
p3 "turn"   (11.0 s): s7 nothing, s8 one more turn, s9 together.
Each shot JSON carries its whole performance's tracks and its own camera; render it over its own frame range
(printed below and listed in the README). `python scene/film.py p1` rebuilds one performance and its three shots.
"""
import math, sys, json, os
import numpy as np
from mesh import T, S, Rx, Ry, Rz
from common import Scene, Anim, keyed, ease, spring, align_y, BUILD
import clank as CL
import peep as PP
import room as RM
import rig as RG
import audit as AU
from rig import Clank, Peep, L1, L2, C_GRIP, C_SHOULDER
from staging import (G, ROOT_C, ROOT_P, CLANK_YAW, PEEP_YAW, BOW, LEGUP, SLEEP, K, new_scene, clank_torso, shoulder, peep_body,
                  grip_point, solve_bow, look_at_local, hang_arm)

FPS = 24
EVENTS = []          # (film seconds, name, value) for the sound
SHOTS = []           # (shot, perf, first frame, last frame, film start seconds)
REST = dict(a=0.12, f=0.15, e=0.5)


def ev(off, t, name, v=1.0):
    EVENTS.append((round(off + float(t), 4), name, float(v)))


def bump(t, t0, keys):
    """Additive keyed bump in local time (0 outside its keys)."""
    return K(t - t0, [(keys[0][0] - 1e-3, 0.0)] + list(keys) + [(keys[-1][0] + 1e-3, 0.0)])


def head_look(torso_m, p, k=1.0):
    yw, pt = look_at_local(torso_m @ T(*RG.C_NECK), p)
    return yw * k, (pt - 0.06) * k


def write_json(sc, name):
    scene = {"version": 2, "render": sc.render, "programs": sc.programs, "buffers": sc.blob.buffers, "geometry": sc.geo,
             "images": sc.imgs, "materials": sc.mats, "nodes": sc.nodes, "animation": sc.animation, "composition": sc.composition}
    with open(os.path.join(BUILD, "shot_" + name + ".json"), "w") as f:
        json.dump(scene, f, separators=(",", ":"))


def emit(sc, A, perf, shot, t0, t1, cam, film_off):
    """Write shot JSON: the performance with this shot's camera. cam(t) -> dict(pos (n,3), target (n,3), lens, fstop, focus (n,))."""
    sc.nodes = [nd for nd in sc.nodes if nd["name"] not in ("cam", "camtarget")]
    t = A.times; n = len(t)
    c = cam(t)
    pos = np.asarray(c["pos"], float); tg = np.asarray(c["target"], float)
    pos = np.tile(pos, (n, 1)) if pos.ndim == 1 else pos; tg = np.tile(tg, (n, 1)) if tg.ndim == 1 else tg
    fd = RG.arr(c["focus"], n) if "focus" in c else np.linalg.norm(tg - pos, axis=1)
    sc.camera(pos=pos[0], target=tg[0], lens=c.get("lens", 50), fstop=c.get("fstop", 4.0), focus=float(fd[0]), clip_start=0.02)
    A.node("cam", [T(*p) for p in pos], parts=("translation",))
    A.node("camtarget", [T(*p) for p in tg], parts=("translation",))
    A.scalar(["materials", "lens", "inputs", "focus_distance"], fd)
    sc.animation = [A.layer()]
    write_json(sc, shot)
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS)) - 1
    SHOTS.append((shot, perf, f0, f1, film_off + t0))
    print(f"shot {shot}: {perf} frames {f0}-{f1} ({f1 - f0 + 1})")


def track(pa, pb, u):
    u = np.asarray(u, float)[:, None]
    return np.asarray(pa, float) * (1 - u) + np.asarray(pb, float) * u


def az_pos(target, az, dist, h):
    return np.asarray(target, float) + dist * np.array([math.sin(az), 0, math.cos(az)]) + np.array([0, h, 0])


# ------------------------------------------------------------------ Peep hops
def hop_track(t, pos0, yaw0, hops):
    """hops: [(t0, dur, dx, dz, dyaw, H)]. Ballistic hops; position and facing change only while the feet are in the
    air. Returns roots, air, spring squash y, wing flap drive, landing times."""
    n = len(t); pos = np.tile(np.asarray(pos0, float), (n, 1)); yaw = np.full(n, float(yaw0)); air = np.zeros(n)
    y = np.zeros(n); wing = np.zeros(n)
    for (t0, d, dx, dz, dyaw, H) in hops:
        u = np.clip((t - t0) / d, 0, 1); uh = np.clip((u - 0.07) / 0.86, 0, 1)        # travel only once the feet are clear
        pos[:, 0] += dx * uh; pos[:, 2] += dz * uh; yaw += dyaw * uh
        inair = (t >= t0) & (t <= t0 + d)
        air = np.where(inair, 4 * H * u * (1 - u), air)
        y += bump(t, t0, [(-0.2, 0.0), (-0.04, -0.0042), (0.0, 0.0012), (d, 0.0008), (d + 0.07, -0.0046), (d + 0.2, 0.0012), (d + 0.33, -0.0008), (d + 0.5, 0.0)])
        wing += bump(t, t0, [(-0.02, 0.0), (0.08, 1.1), (d * 0.55, 0.3), (d * 0.8, 1.0), (d, 0.2), (d + 0.12, 0.5), (d + 0.3, 0.0)])
    roots = [T(pos[i, 0], G, pos[i, 2]) @ Ry(yaw[i]) for i in range(n)]
    return roots, air, y, wing, pos, yaw


def blend_m(Ma, Mb, u):
    """Blend two rigid frames (position lerp, rotation by re-orthonormalised lerp; fine for < 100 degrees)."""
    M = Ma * (1 - u) + Mb * u
    x = M[:3, 0]; yv = M[:3, 1]
    x = x / np.linalg.norm(x); yv = yv - x * np.dot(x, yv); yv = yv / np.linalg.norm(yv)
    M[:3, 0] = x; M[:3, 1] = yv; M[:3, 2] = np.cross(x, yv)
    return M


# ================================================================== p1: arrive
def perf_arrive(off=0.0):
    dur = 7.5
    sc, ck, pp = new_scene("p1", dur)
    A = Anim(dur); t = A.times; n = len(t); dt = A.dt
    # ---- the walk: feet slide fore and aft on their cams; the planted foot stays where it is on the paper
    D, TW, N = 0.125, 2.9, 12
    u = np.clip(t / TW, 0, 1); g = 1 - (1 - u) ** 1.5
    phase = N * math.pi * g; s = D * g
    amp = 0.07 * K(t, [(0, 1.0), (TW - 0.4, 1.0), (TW, 0.0)])
    roll = amp * np.sin(phase) + np.where(t > TW, 0.012 * np.exp(-(t - TW) / 0.16) * np.sin(2 * math.pi * 3.4 * (t - TW)), 0.0)
    w = lambda k: D if k >= N - 2 else D * (k + 0.5) / N
    fdz = {-1: np.zeros(n), 1: np.zeros(n)}
    for i in range(n):
        k = min(int(phase[i] / math.pi), N - 1); fr = min(phase[i] / math.pi - k, 1.0)
        st = -1 if k % 2 == 0 else 1
        fdz[st][i] = w(k) - s[i]
        fdz[-st][i] = w(k - 1) + (w(k + 1) - w(k - 1)) * float(ease((fr - 0.15) / 0.7)) - s[i]
    for k in range(N):
        tk = TW * (1 - (1 - (k + 1) / N) ** (1 / 1.5))
        ev(off, tk, "step", 1.0 - 0.3 * (k % 2))
    root = [ROOT_C @ T(0, 0, s[i] - D) for i in range(n)]
    peep_head = (peep_body(ROOT_P, **SLEEP) @ np.r_[PP.HEAD_C, 1.0])[:3]
    # ---- body
    T_TAP1, T_TAP2 = 4.6, 4.86
    tp = K(t, [(0, 0.03), (TW, 0.05), (3.4, 0.08), (4.1, 0.1), (4.45, 0.17), (5.0, 0.17), (5.4, 0.1), (dur, 0.08)])
    cy = K(t, [(0, 0), (4.1, 0), (4.45, 0.0025), (5.0, 0.0025), (5.4, 0.0), (7.0, 0.0), (7.1, -0.002), (7.22, 0.0015), (7.36, 0.0)])
    torso = [clank_torso(root[i], cy[i], tp[i]) for i in range(n)]
    lk = np.array([head_look(torso[i], peep_head) for i in range(n)])
    wlook = K(t, [(0, 0.55), (TW, 0.8), (3.3, 1.0), (5.55, 1.0), (6.05, 0.0), (6.65, 0.0), (7.0, 1.0), (dur, 1.0)])
    back = K(t, [(0, 0), (5.6, 0), (6.1, 1.0), (6.6, 1.0), (7.0, 0.0), (dur, 0)])
    hyaw = spring(np.clip(lk[:, 0], -0.6, 0.6) * wlook + 1.0 * back + 0.25 * roll / 0.07 * 0.3, dt, 3.5, 0.55)
    hpit = spring(np.clip(lk[:, 1], -0.2, 0.44) * wlook + 0.12 * back + K(t, [(0, 0), (7.02, 0.0), (7.12, 0.1), (7.26, -0.1), (7.4, 0.0)]), dt, 3.5, 0.5)
    hrol = spring(K(t, [(0, 0), (3.3, 0.0), (3.7, 0.22), (4.1, 0.22), (4.4, 0.08), (5.5, 0.1), (6.1, -0.1), (6.6, -0.1), (7.0, 0.12), (dur, 0.12)]) + 0.6 * roll, dt, 3.5, 0.4)
    twist = K(t, [(0, 0), (5.65, 0), (6.1, 0.14), (6.6, 0.14), (7.0, 0.0), (dur, 0)])
    gaze = np.stack([K(t, [(0, -0.35), (TW, -0.6), (5.55, -0.75), (6.0, 0.95), (6.6, 0.95), (6.95, -0.75), (dur, -0.75)]),
                     K(t, [(0, -0.5), (TW, -0.7), (5.55, -0.75), (6.0, -0.2), (6.6, -0.2), (6.95, -0.75), (dur, -0.75)])], 1)
    lamp = K(t, [(0, 1.0), (7.0, 1.0), (7.12, 1.9), (7.3, 1.5), (dur, 1.6)])
    ev(off, 7.05, "idea"); ev(off, 3.5, "hmm"); ev(off, 6.1, "lookback")
    kspeed = K(t, [(0, 2.4), (dur, 2.2)]); ckey = np.cumsum(kspeed) * dt * 2 * math.pi
    for i in range(0, n, 4):
        pass
    # ---- arms: counter-swing in the walk; the right claw taps Peep's head twice
    sw = 0.3 * np.sin(phase) * amp / 0.07
    aL = dict(a=0.12, f=0.15 + sw, e=0.5)
    tgt_n = np.array([0.0, 0.86, 0.0]) + 0.5 * (ROOT_C[:3, 3] - ROOT_P[:3, 3]) / np.linalg.norm(ROOT_C[:3, 3] - ROOT_P[:3, 3])
    tgt_n[1] = 0.86; tgt_n = tgt_n / np.linalg.norm(tgt_n)
    b = K(t, [(0, 0), (4.05, 0), (4.45, 1), (5.0, 1), (5.45, 0), (dur, 0)])
    hov = K(t, [(0, 1), (4.5, 1.0), (T_TAP1, 0.0), (4.73, 0.65), (T_TAP2, 0.0), (5.0, 1.0), (dur, 1)])
    ev(off, T_TAP1, "tink", 1.0); ev(off, T_TAP2, "tink", 0.8)
    imp = bump(t, T_TAP1, [(0, 0.0), (0.03, -0.0016), (0.1, 0.0)]) + bump(t, T_TAP2, [(0, 0.0), (0.03, -0.0013), (0.1, 0.0)])
    py = SLEEP["y"] + spring(imp, dt, 6.5, 0.22)
    ppit = SLEEP["pitch"] + spring(-imp * 30, dt, 5.0, 0.25)
    U_r, F_r, reach = [], [], 0.0
    for i in range(n):
        S_ = (torso[i] @ np.r_[C_SHOULDER[-1], 1.0])[:3]
        near = float(ease((t[i] - 1.2) / 1.2))          # near Peep the right arm is held out and back, clear of it
        Uh, Fh = Clank.arm_fk(torso[i], -1, 0.2 + 0.14 * near, (0.15 - sw[i]) * (1 - near) - 0.1 * near, 0.5 - 0.2 * near)
        Wh = (Fh @ np.array([0, -L2, 0, 1.0]))[:3]; Eh = Fh[:3, 3]
        if b[i] <= 0:
            U_r.append(Uh); F_r.append(Fh); continue
        hc = (peep_body(ROOT_P, py[i], ppit[i]) @ np.r_[PP.HEAD_C, 1.0])[:3]
        tip = hc + tgt_n * (PP.HEAD_R + 0.0004 + 0.011 * hov[i])
        Wt = tip + tgt_n * 0.0178
        Wt = Wh * (1 - b[i]) + Wt * b[i] - ROOT_C[:3, 0] * 0.018 * math.sin(math.pi * b[i])
        pole = Eh * (1 - b[i]) + (S_ + np.array([0, 0.03, 0]) + 0.02 * torso[i][:3, 2]) * b[i]
        U_, F_, re = RG.arm_to_point(S_, Wt, pole, hint=torso[i][:3, 2]); reach = max(reach, re)
        U_r.append(U_); F_r.append(F_)
    co = ck.bake(A, dict(root=root, roll=roll, y=cy, tpitch=tp, twist=twist, hyaw=hyaw, hpitch=hpit, hroll=hrol, gaze=gaze, key=ckey, lamp=lamp,
                         foot_dz=fdz, arms={-1: dict(U=U_r, F=F_r), 1: aL}), lamp_w=0.3)
    hacc = np.gradient(np.gradient(np.array([h[:3, 3] for h in co["head"]]), dt, axis=0), dt, axis=0)
    ap = spring(np.clip(-hacc[:, 1] * 0.012, -0.5, 0.5), dt, 6.0, 0.1); ar = spring(np.clip(hacc[:, 0] * 0.012, -0.5, 0.5), dt, 6.0, 0.1)
    A.node("ch_antenna", [co["head"][i] @ T(*RG.C_ANT) @ Rx(ap[i]) @ Rz(ar[i]) for i in range(n)])
    po = pp.bake(A, dict(root=ROOT_P, y=py, pitch=ppit, hpitch=0.5, hroll=0.12, hyaw=0.1, gaze=(0.0, -0.6), lid=1.0))
    print(f"p1: tap reach error max {reach * 1000:.2f} mm")
    AU.report("p1", sc, A, co, po)
    # ---- cameras
    face = np.array([(h @ np.array([0, 0.034, 0.03, 1.0]))[:3] for h in co["head"]])
    def cam1(t):
        uu = ease(t / 3.0)
        pos = track((-0.3, 0.2, 0.62), (-0.24, 0.17, 0.56), uu); tg = track((0.14, 0.2, -0.2), (0.13, 0.17, -0.2), uu)
        return dict(pos=pos, target=tg, lens=28, fstop=5.6, focus=np.linalg.norm(face - pos, axis=1))
    def cam2(t):
        uu = ease((t - 3.0) / 2.5)
        tg = track((0.03, 0.098, 0.03), (0.028, 0.092, 0.035), uu)
        pos = tg + np.array([math.sin(0.84), 0, math.cos(0.84)]) * (0.62 - 0.05 * uu[:, None] if False else 0.6) + np.array([0, 0.02, 0])
        return dict(pos=pos, target=tg, lens=45, fstop=4.0, focus=np.linalg.norm(face - pos, axis=1))
    def cam3(t):
        uu = ease((t - 5.5) / 2.0)
        c0 = face[int(5.5 * 96)] - [0, 0.006, 0]
        tg = np.tile(c0, (len(t), 1))
        pos = tg + np.array([math.sin(0.75), 0, math.cos(0.75)]) * (0.66 - 0.05 * uu[:, None]) + np.array([0, -0.005, 0])
        return dict(pos=pos, target=tg, lens=85, fstop=5.6, focus=np.linalg.norm(face - pos, axis=1) - 0.008)
    emit(sc, A, "p1", "s1", 0.0, 3.0, cam1, off); emit(sc, A, "p1", "s2", 3.0, 5.5, cam2, off); emit(sc, A, "p1", "s3", 5.5, 7.5, cam3, off)
    sc.blob.write(os.path.join(BUILD, "p1.bin"))
    return dur


# ================================================================== p2: wind
def perf_wind(off):
    dur = 10.5; OFF = 4.5
    sc, ck, pp = new_scene("p2", dur)
    A = Anim(dur); t = A.times; n = len(t); dt = A.dt
    T_REL = OFF + 1.62; T_WAKE = OFF + 3.3
    psi = K(t, [(0, 0.0), (0.95, 0.0), (1.3, 0.9), (1.42, 0.95), (1.8, math.pi), (1.95, math.pi), (2.45, 0.0), (2.55, 0.0), (2.95, 0.8), (3.1, 0.86),
                (3.45, 2.0), (3.6, 2.06), (3.9, math.pi), (4.02, math.pi), (4.6, 0.0), (OFF + 0.25, 0.0), (OFF + 0.6, 0.85), (OFF + 0.74, 0.9),
                (OFF + 1.05, 2.05), (OFF + 1.17, 2.1), (OFF + 1.5, math.pi), (T_REL, math.pi - 0.05)])
    lift = K(t, [(0, 0.022), (0.5, 0.018), (0.92, 0.0), (1.82, 0.0), (1.94, 0.011), (2.46, 0.011), (2.55, 0.0), (3.92, 0.0), (4.02, 0.011), (4.6, 0.011),
                 (4.73, 0.0), (T_REL, 0.0)])
    grip_on = (lift < 1e-5) & (t <= T_REL)
    dpsi = np.diff(psi, prepend=psi[0])
    kturn = np.cumsum(np.where(grip_on, dpsi, 0.0))
    for a_, b_ in ((0.95, 1.8), (2.55, 3.9), (OFF + 0.25, OFF + 1.5)):
        ev(off, a_, "wind", b_ - a_)
    for tc in (1.3, 1.8, 2.95, 3.45, 3.9, OFF + 0.6, OFF + 1.05, OFF + 1.5):
        ev(off, tc, "click")
    kspeed = K(t, [(0, 0.0), (T_WAKE, 0.0), (T_WAKE + 0.25, 1.2), (T_WAKE + 0.7, 3.4), (OFF + 4.6, 3.0), (dur, 3.0)])
    pkey = kturn - np.cumsum(kspeed) * dt * 2 * math.pi
    ev(off, T_WAKE, "peepkey_on")
    kacc = np.gradient(np.gradient(kturn, dt), dt)
    shiver = np.sin(2 * math.pi * 13 * (t - T_WAKE)) * K(t, [(0, 0), (T_WAKE, 0.0), (T_WAKE + 0.12, 1.0), (T_WAKE + 0.75, 0.0)])
    T0, T1, H = OFF + 4.42, OFF + 4.72, 0.016
    ev(off, T_WAKE + 0.6, "chirp", 1.0); ev(off, T0, "hop", 1.0); ev(off, T1, "land", 0.6); ev(off, OFF + 5.4, "chirp", 0.6); ev(off, OFF + 5.56, "chirp", 0.5)
    air = np.where((t >= T0) & (t <= T1), 4 * H * ((t - T0) / (T1 - T0)) * (1 - (t - T0) / (T1 - T0)), 0.0)
    o = OFF
    py = K(t, [(0, -0.0012), (T_WAKE, -0.0012), (o + 3.75, -0.0018), (o + 3.95, 0.0006), (o + 4.1, 0.0), (o + 4.22, 0.0), (o + 4.38, -0.0042), (T0, 0.0012),
               (T1, 0.0008), (T1 + 0.07, -0.0046), (T1 + 0.2, 0.0012), (T1 + 0.33, -0.0008), (T1 + 0.5, 0.0)]) + 0.0006 * shiver
    ppitch = K(t, [(0, 0.14), (T_WAKE, 0.14), (o + 3.9, -0.06), (o + 4.2, 0.0), (o + 4.38, 0.1), (T0 + 0.1, -0.12), (T1, 0.04), (T1 + 0.1, 0.1), (o + 5.1, 0.0),
                   (o + 5.5, -0.16), (dur, -0.16)])
    proll = 0.045 * shiver + spring(np.clip(-kacc * 0.0006, -0.06, 0.06), dt, 5.0, 0.3)
    pyaw = spring(np.clip(kacc * 0.0009, -0.1, 0.1), dt, 4.0, 0.35)
    hopu = ease((t - T0) / (T1 - T0))
    away = ROOT_P[:3, 3] - ROOT_C[:3, 3]; away[1] = 0; away = away / np.linalg.norm(away)
    TURN = 0.6
    root_p = [T(*(away * 0.02 * hopu[i])) @ ROOT_P @ Ry(TURN * hopu[i]) for i in range(n)]
    head_c_world = (ROOT_C @ np.array([0.0, 0.15, 0.03, 1.0]))[:3]
    yw_c, _ = look_at_local(root_p[-1] @ T(*PP.HEAD_C), head_c_world); yw_c = float(np.clip(yw_c, -0.4, 0.4))
    phyaw = spring(K(t, [(0, 0.1), (T_WAKE, 0.1), (o + 3.95, -0.25), (o + 4.25, 0.0), (o + 5.0, 0.0), (o + 5.3, yw_c), (dur, yw_c)]), dt, 4.0, 0.5)
    phpitch = spring(K(t, [(0, 0.5), (T_WAKE + 0.2, 0.5), (o + 3.78, -0.14), (o + 3.95, -0.03), (o + 4.3, 0.0), (o + 4.4, 0.18), (T0 + 0.12, -0.15), (T1 + 0.08, 0.2),
                           (o + 5.0, 0.0), (o + 5.3, -0.2), (dur, -0.2)]), dt, 5.0, 0.6)
    phroll = spring(K(t, [(0, 0.12), (T_WAKE + 0.2, 0.12), (o + 3.8, 0.0), (o + 5.45, 0.0), (o + 5.65, -0.22), (dur, -0.22)]), dt, 4.5, 0.5)
    beak = K(t, [(0, 0), (o + 3.84, 0), (o + 3.92, 1.0), (o + 4.04, 0.9), (o + 4.12, 0), (T0 + 0.03, 0), (T0 + 0.1, 0.8), (T1 - 0.05, 0.6), (T1 + 0.05, 0), (o + 5.36, 0),
                 (o + 5.42, 0.7), (o + 5.5, 0.0), (o + 5.56, 0.5), (o + 5.64, 0.0)])
    wing = spring(K(t, [(0, 0), (T_WAKE + 0.1, 0), (o + 3.6, 0.5), (o + 3.75, 0.05), (o + 3.9, 0.45), (o + 4.05, 0), (o + 4.38, 0.0), (T0 + 0.08, 1.1), (T0 + 0.17, 0.3),
                        (T0 + 0.24, 1.0), (T1, 0.2), (T1 + 0.12, 0.5), (T1 + 0.3, 0.0)]), dt, 9.0, 0.5)
    lid = K(t, [(0, 1.0), (T_WAKE + 0.15, 1.0), (T_WAKE + 0.3, 0.55), (T_WAKE + 0.4, 0.9), (T_WAKE + 0.55, 0.0), (o + 4.2, 0.0), (o + 4.26, 1.0), (o + 4.34, 0.0),
                (T1 + 0.04, 0.0), (T1 + 0.1, 0.8), (T1 + 0.2, 0.0), (o + 5.75, 0.0), (o + 5.8, 1.0), (o + 5.88, 0.0)])
    pgaze = np.stack([K(t, [(0, 0.0), (o + 5.0, 0.0), (o + 5.3, -0.5 * np.sign(yw_c)), (dur, -0.5 * np.sign(yw_c))]),
                      K(t, [(0, -0.6), (T_WAKE + 0.3, -0.6), (o + 3.8, 0.15), (o + 5.0, 0.1), (o + 5.3, 0.8), (dur, 0.8)])], 1)
    po = pp.bake(A, dict(root=root_p, y=py, air=air, pitch=ppitch, roll=proll, yaw=pyaw, hyaw=phyaw, hpitch=phpitch, hroll=phroll,
                         beak=beak, wing=wing, key=pkey, gaze=pgaze, lid=lid))
    # ---------------- Clank
    cy = K(t, [(0, 0.0), (0.8, LEGUP), (T_REL + 0.1, LEGUP), (T_REL + 0.9, 0.003), (T_REL + 1.0, 0.0022), (dur, 0.0022)])
    grip = [grip_point(po["body"][i], psi[i]) for i in range(n)]
    tp_grip = np.array([solve_bow(ROOT_C, cy[i], grip[i][0] + grip[i][2] * lift[i], grip[i][2]) for i in range(n)])
    kk = np.exp(-0.5 * (np.arange(-36, 37) / 11.0) ** 2); kk /= kk.sum()
    tp_grip = np.convolve(np.pad(tp_grip, 36, mode="edge"), kk, mode="valid")
    w_in = ease(t / 0.8)
    tp_free = K(t, [(0, BOW), (T_REL, BOW), (T_REL + 0.5, 0.29), (T_REL + 1.0, 0.315), (dur, 0.315)])
    w_out = ease((t - T_REL) / 0.3)
    tp = (0.08 * (1 - w_in) + tp_grip * w_in) * (1 - w_out) + tp_free * w_out
    effort = K(t, [(0, 0), (1.0, 0.6), (1.8, 0.2), (2.6, 0.8), (3.9, 0.3), (OFF + 0.3, 1), (OFF + 1.4, 1), (OFF + 1.7, 0)])
    tp = tp + 0.012 * np.sin(2 * math.pi * 3.1 * t) * effort
    hyaw_k = spring(K(t, [(0, -0.5), (o + 1.6, -0.55), (o + 2.5, -0.4), (dur, -0.4)]), dt, 3.0, 0.5)
    hp_k = spring(K(t, [(0, 0.3), (0.9, 0.22), (1.35, 0.28), (1.8, 0.2), (2.2, 0.14), (2.6, 0.22), (3.0, 0.28), (3.9, 0.2), (4.3, 0.12), (o, 0.2), (o + 0.55, 0.26), (o + 0.75, 0.2),
                         (o + 1.1, 0.28), (o + 1.3, 0.22), (o + 1.7, 0.3), (o + 1.95, 0.2), (o + 2.15, 0.32), (o + 2.7, 0.44), (dur, 0.44)]), dt, 3.2, 0.55)
    hr_k = spring(K(t, [(0, 0.12), (o + 1.7, 0.1), (o + 2.75, 0.27), (dur, 0.27)]), dt, 3.0, 0.45)
    lamp = K(t, [(0, 1.6), (0.9, 1.3), (1.3, 1.1), (1.42, 1.25), (1.8, 1.05), (2.5, 1.1), (2.95, 0.85), (3.1, 1.0), (3.9, 0.8), (4.4, 0.9), (o, 0.85), (o + 0.5, 0.6),
                 (o + 0.62, 0.8), (o + 1.0, 0.45), (o + 1.1, 0.62), (o + 1.5, 0.32), (o + 1.68, 0.5), (o + 1.85, 0.14), (o + 1.93, 0.42),
                 (o + 2.03, 0.08), (o + 2.17, 0.24), (o + 2.3, 0.0), (dur, 0.0)])
    for tf in (o + 1.85, o + 2.03, o + 2.3):
        ev(off, tf, "flicker")
    ev(off, o + 2.3, "lamp_out"); ev(off, T_REL + 0.95, "clunk")
    ckspeed = K(t, [(0, 2.2), (1.8, 1.9), (3.9, 1.5), (o, 1.3), (o + 0.9, 0.7), (o + 1.6, 0.25), (o + 2.1, 0.0), (dur, 0.0)])
    ckey = np.cumsum(ckspeed) * dt * 2 * math.pi
    EVENTS.append((off, "ckey_curve", [float(x) for x in ckspeed[::24]]))
    cgaze = np.stack([K(t, [(0, -0.75), (o + 1.9, -0.75), (o + 2.7, -0.3), (dur, -0.3)]), K(t, [(0, -0.7), (o + 1.9, -0.7), (o + 2.7, -0.95), (dur, -0.95)])], 1)
    torso = [clank_torso(ROOT_C, cy[i], tp[i]) for i in range(n)]
    swing = spring(K(t, [(0, 0.0), (T_REL + 0.5, 0.0), (T_REL + 0.51, 1.0), (dur, 1.0)]), dt, 1.9, 0.16)
    U_r, F_r, grip_log = [], [], []
    LIFT_T, LIFT_H = 0.24, 0.011
    for i in range(n):
        S_ = (torso[i] @ np.r_[C_SHOULDER[-1], 1.0])[:3]
        C, npl, kup = grip[i]; tz = torso[i][:3, 2]
        lf = lift[i] + (LIFT_H * float(ease((t[i] - T_REL) / LIFT_T)) if t[i] > T_REL else 0.0)
        Ug, Fg, derr, tilt = RG.arm_to_grip(S_, C + kup * lf, npl, up=kup, hint_pole=tz)
        if t[i] < 0.75:                                   # the arm comes up from rest onto the key
            Uh, Fh = Clank.arm_fk(torso[i], -1, 0.34, -0.1, 0.3)
            ub = float(ease(t[i] / 0.75))
            Wg = (Fg @ np.array([0, -L2, 0, 1.0]))[:3]; Wh = (Fh @ np.array([0, -L2, 0, 1.0]))[:3]
            Wb = Wh + np.array([0, 0.045, 0]) + 0.3 * (Wg - Wh) * np.array([1, 0, 1])       # up first, then across above the key
            u1 = float(ease(t[i] / 0.32)); u2 = float(ease((t[i] - 0.28) / 0.47))
            Wt = (Wh * (1 - u1) + Wb * u1) * (1 - u2) + Wg * u2
            hint = tz * (1 - ub) + npl * ub
            U_, F_, _ = RG.arm_to_point(S_, Wt, Fh[:3, 3] * (1 - ub) + Fg[:3, 3] * ub + np.array([0, 0.02, 0]) * math.sin(math.pi * ub), hint=hint / np.linalg.norm(hint))
            U_r.append(U_); F_r.append(F_); continue
        if t[i] <= T_REL + LIFT_T:
            U_r.append(Ug); F_r.append(Fg)
            if grip_on[i]:
                grip_log.append((derr, tilt, abs(np.dot(Fg[:3, 1], npl))))
            continue
        Wg = (Fg @ np.array([0, -L2, 0, 1.0]))[:3]; Eg = Fg[:3, 3]
        Uh, Fh = hang_arm(torso[i], -1, a=0.16 + 0.12 * (1 - swing[i]), f=-tp[i] * 0.9 - 0.2 * (1 - swing[i]), e=0.1 + 0.25 * (1 - swing[i]))
        Wh = (Fh @ np.array([0, -L2, 0, 1.0]))[:3]; Eh = Fh[:3, 3]
        ub = float(ease((t[i] - T_REL - LIFT_T) / 0.6))
        Wt = Wg * (1 - ub) + Wh * ub + np.array([0, 0.014, 0]) * math.sin(math.pi * min(ub * 1.5, 1.0))
        hint = npl * (1 - ub) + tz * ub
        U_, F_, _ = RG.arm_to_point(S_, Wt, Eg * (1 - ub) + Eh * ub, hint=hint / np.linalg.norm(hint))
        U_r.append(U_); F_r.append(F_)
    co = ck.bake(A, dict(root=ROOT_C, y=cy, tpitch=tp, hyaw=hyaw_k, hpitch=hp_k, hroll=hr_k, key=ckey, lamp=lamp, gaze=cgaze,
                         arms={-1: dict(U=U_r, F=F_r), 1: dict(a=0.1, f=K(t, [(0, 0.15), (0.8, 0.25), (o + 1.7, 0.25), (o + 2.6, -0.26), (dur, -0.26)]),
                                                                e=K(t, [(0, 0.5), (o + 1.7, 0.55), (o + 2.6, 0.1), (dur, 0.1)]))}), lamp_w=0.3)
    hacc = np.gradient(np.gradient(np.array([h[:3, 3] for h in co["head"]]), dt, axis=0), dt, axis=0)
    flop = K(t, [(0, 0), (T_REL + 0.4, 0.0), (T_REL + 1.3, 0.55), (dur, 0.55)])
    ap = spring(np.clip(-hacc[:, 1] * 0.012, -0.5, 0.5) + flop, dt, 6.0, 0.1); ar = spring(np.clip(hacc[:, 0] * 0.012, -0.5, 0.5), dt, 6.0, 0.1)
    A.node("ch_antenna", [co["head"][i] @ T(*RG.C_ANT) @ Rx(ap[i]) @ Rz(ar[i]) for i in range(n)])
    A.scalar(["nodes", "moon", "energy"], sc.nodes_by["moon"]["energy"] * K(t, [(0, 1.0), (o + 1.8, 1.0), (o + 2.8, 0.72), (o + 3.4, 0.72), (o + 4.4, 1.05), (dur, 1.05)]))
    AU.report("p2", sc, A, co, po, dict(grip=grip_log, t_rel=T_REL, t_spin=T_WAKE, grip_mask=grip_on))
    face = np.array([(h @ np.array([0, 0.036, 0.03, 1.0]))[:3] for h in co["head"]])
    pface = np.array([(h @ np.array([0, 0.0, 0.015, 1.0]))[:3] for h in po["head"]])
    def cam4(t):
        uu = ease(t / 4.5)
        tg = track((0.03, 0.09, 0.03), (0.026, 0.084, 0.034), uu)
        pos = tg + np.array([math.sin(0.84), 0, math.cos(0.84)]) * (0.6 - 0.07 * uu[:, None]) + np.array([0, 0.03, 0])
        return dict(pos=pos, target=tg, lens=45, fstop=4.0, focus=np.linalg.norm(face - pos, axis=1))
    def cam5(t):
        uu = ease((t - 4.5) / 3.1)
        tg = track((0.036, 0.108, 0.035), (0.034, 0.102, 0.04), uu)
        pos = tg + np.array([math.sin(0.62), 0, math.cos(0.62)]) * (0.56 - 0.05 * uu[:, None]) + np.array([0, 0.0, 0])
        return dict(pos=pos, target=tg, lens=45, fstop=4.0, focus=np.linalg.norm(face - pos, axis=1))
    def cam6(t):
        uu = ease((t - 7.6) / 2.9)
        tg = track((0.018, 0.088, 0.045), (0.014, 0.084, 0.05), uu)
        pos = tg + np.array([math.sin(1.0), 0, math.cos(1.0)]) * (0.44 - 0.04 * uu[:, None]) + np.array([0, -0.04, 0])
        return dict(pos=pos, target=tg, lens=40, fstop=4.0, focus=np.linalg.norm(pface - pos, axis=1))
    emit(sc, A, "p2", "s4", 0.0, 4.5, cam4, off); emit(sc, A, "p2", "s5", 4.5, 7.6, cam5, off); emit(sc, A, "p2", "s6", 7.6, 10.5, cam6, off)
    sc.blob.write(os.path.join(BUILD, "p2.bin"))
    end = dict(peep_pos=root_p[-1][:3, 3].copy(), peep_yaw=PEEP_YAW + TURN, tp=float(tp[-1]), cy=float(cy[-1]), hyaw=float(hyaw_k[-1]), hp=float(hp_k[-1]),
               hr=float(hr_k[-1]), ant=float(ap[-1]), arm_f=float(-tp[-1] * 0.9))
    return dur, end


# ================================================================== p3: turn
def wing_low_point(Km, lobe):
    W = lobe @ Km[:3, :3].T + Km[:3, 3]
    return W[W[:, 1].argmin()]


def perf_turn(off, st):
    dur = 11.0
    sc, ck, pp = new_scene("p3", dur)
    A = Anim(dur); t = A.times; n = len(t); dt = A.dt
    tp0, cy0 = st["tp"], st["cy"]
    # ---------------- Clank: run down until 6.0, then back to life
    T_ON = 6.05; TH0, TH1, HH = 7.42, 7.68, 0.024; NEWYAW = -0.2
    CL1, CL2, CL3 = 3.75, 4.3, 4.85                      # the key gives, three clicks
    kstep = lambda tc: ease((t - tc) / 0.2)
    theta = 0.85 * (0.3 * kstep(CL1) + 0.33 * kstep(CL2) + 0.37 * kstep(CL3))      # key angle under Peep's weight
    creak = 0.02 * bump(t, 3.25, [(0, 0), (0.1, 1), (0.25, 0.3), (0.38, 1), (0.5, 0.5)])
    kspin = K(t, [(0, 0.0), (T_ON + 0.1, 0.0), (T_ON + 0.5, 2.0), (T_ON + 1.2, 3.2), (dur, 2.8)])
    KA0 = -0.6
    ckey = KA0 - theta - creak - np.cumsum(kspin) * dt * 2 * math.pi
    for tc, v in ((CL1, 0.3), (CL2, 0.5), (CL3, 0.8)):
        ev(off, tc, "ratchet", v); ev(off, tc + 0.05, "flicker")
    ev(off, 3.25, "creak"); ev(off, T_ON, "lamp_on"); ev(off, TH0, "chop"); ev(off, TH1, "cland")
    lamp = K(t, [(0, 0.0), (CL1, 0.0), (CL1 + 0.05, 0.3), (CL1 + 0.16, 0.0), (CL2, 0.0), (CL2 + 0.05, 0.5), (CL2 + 0.2, 0.03), (CL3, 0.03), (CL3 + 0.05, 0.8), (CL3 + 0.22, 0.1),
                 (5.6, 0.08), (T_ON, 0.12), (T_ON + 0.08, 0.7), (T_ON + 0.16, 0.25), (T_ON + 0.3, 0.9), (T_ON + 0.42, 0.5), (T_ON + 0.6, 1.2), (TH0, 1.3),
                 (TH0 + 0.12, 2.4), (8.2, 1.6), (9.2, 2.0), (9.8, 2.4), (dur, 2.4)])
    jolt = sum(bump(t, tc, [(0, 0.0), (0.04, 1.0), (0.12, 0.0)]) for tc in (CL1, CL2, CL3))
    tp = K(t, [(0, tp0), (T_ON + 0.2, tp0), (T_ON + 0.9, 0.0), (7.2, 0.02), (TH0 - 0.04, 0.1), (TH0 + 0.06, -0.06), (TH1, 0.02), (TH1 + 0.09, 0.07), (8.0, 0.0), (8.75, 0.02),
               (9.5, 0.25), (dur, 0.25)]) + 0.01 * spring(jolt, dt, 7.0, 0.2)
    cy = K(t, [(0, cy0), (T_ON + 0.2, cy0), (T_ON + 0.9, 0.0), (7.18, -0.001), (TH0 - 0.03, -0.0095), (TH0, 0.0), (TH1, 0.0), (TH1 + 0.07, -0.0085), (TH1 + 0.21, 0.0015),
               (TH1 + 0.33, -0.0012), (TH1 + 0.46, 0.0), (8.75, 0.0), (9.5, 0.003), (dur, 0.003)])
    hu = np.clip((t - TH0) / (TH1 - TH0), 0, 1)
    air = np.where((t >= TH0) & (t <= TH1), 4 * HH * hu * (1 - hu), 0.0)
    yawc = CLANK_YAW + (NEWYAW - CLANK_YAW) * np.clip((hu - 0.07) / 0.86, 0, 1)
    root = [T(ROOT_C[0, 3], G, ROOT_C[2, 3]) @ Ry(yawc[i]) for i in range(n)]
    ROOT_C2 = root[-1]
    # ---------------- Peep's path
    c_right = -ROOT_C[:3, 0]; c_fwd = ROOT_C[:3, 2]; cpos = ROOT_C[:3, 3]
    loc = lambda x, z: cpos + (-x) * c_right + z * c_fwd if False else cpos + x * ROOT_C[:3, 0] + z * c_fwd       # Clank-local (x, z) -> world
    p0 = st["peep_pos"]; yaw0 = st["peep_yaw"]
    # peck spot: Peep taps the wrist of his hanging right arm from the outside; found by sliding in until the beak touches
    Uh_, Fh_ = hang_arm(clank_torso(ROOT_C, cy0, tp0), -1, a=0.16, f=st["arm_f"], e=0.1)
    wrist = (Fh_ @ np.array([0, -L2, 0, 1.0]))[:3]
    out = -ROOT_C[:3, 0]
    q0 = np.array([wrist[0], G, wrist[2]]) + out * 0.12; dline = -out; Ld = 0.12
    yaw_peck = math.atan2(dline[0], dline[2])
    PECK = dict(pitch=0.2, hpitch=0.1, y=-0.001)
    def tip_gap(d):
        Rm = T(*(q0 + dline * d)) @ Ry(yaw_peck); Rm[1, 3] = G
        Bm = peep_body(Rm, PECK["y"], PECK["pitch"]) @ T(*PP.HEAD_C) @ Rx(PECK["hpitch"]) @ align_y(PP.BEAK_AT, [0, 1, 0], hint=PP.BEAK_DIR)
        tip = (Bm @ np.array([0, 0, PP.BEAK_LEN, 1.0]))[:3]
        return np.linalg.norm((tip - wrist)[[0, 2]]) - 0.0096
    lo, hi = 0.0, Ld
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if tip_gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    p_peck = q0 + dline * lo
    # under the key, behind him: standing below the lower wing, facing his back
    lobe = CL.key_mesh().p.astype(float); lobe = lobe[(lobe[:, 0] > 0.003) & (lobe[:, 2] < -0.019)]
    torso_d = clank_torso(ROOT_C, cy0, tp0)
    def hang_frame(i, swing=0.0):
        Km = clank_torso(ROOT_C, cy[i], tp[i]) @ T(*RG.C_KEY) @ Rz(0.5 + ckey[i]) @ S(*RG.C_KEY_S)
        low = wing_low_point(Km, lobe)
        yb = -torso_d[:3, 2]; yb = yb / np.linalg.norm(yb)
        up = np.array([0, 1.0, 0]); xb = np.cross(yb, up); xb /= np.linalg.norm(xb); zb = np.cross(xb, yb)
        Bt = np.eye(4); Bt[:3, 0] = xb; Bt[:3, 1] = yb; Bt[:3, 2] = zb; Bt[:3, 3] = low + np.array([0, 0.0015 - 0.0055, 0])
        return Bt @ Ry(swing)
    HP = dict(y=0.001, pitch=0.0, hpitch=-0.5)
    head_l = peep_body(np.eye(4), HP["y"], HP["pitch"]) @ T(*PP.HEAD_C) @ Rx(HP["hpitch"])
    beak_l_inv = np.linalg.inv(head_l @ align_y(PP.BEAK_AT, [0, 1, 0], hint=PP.BEAK_DIR))
    i_catch = int(3.2 * 96)
    H0 = hang_frame(i_catch)
    yaw_b = CLANK_YAW
    stand_xz = H0[:3, 3] - (Ry(yaw_b) @ np.r_[PP.HEAD_C, 1.0])[:3] - 0.014 * c_fwd
    p_under = np.array([stand_xz[0], G, stand_xz[2]])
    p_side = loc(-0.14, -0.05)
    dA = p_peck - p0; dB = p_side - p_peck; dC = p_under - p_side
    T_J0, T_CATCH, T_DROP, T_LAND = 2.95, 3.2, 5.24, 5.4
    hopsA = [(0.15, 0.27, dA[0], dA[2], yaw_peck - yaw0, 0.012), (1.72, 0.28, dB[0], dB[2], (yaw_b + 0.9) - yaw_peck, 0.016),
             (2.05, 0.28, dC[0], dC[2], -0.9, 0.014)]
    rootsA, airA, yA, wingA, _, _ = hop_track(t, [p0[0], G, p0[2]], yaw0, hopsA)
    for (h0, hd, *_r) in hopsA:
        ev(off, h0, "hop", 0.8); ev(off, h0 + hd, "land", 0.5)
    # after the drop: round his right side to the front
    i_land = int(T_LAND * 96)
    Hl = hang_frame(int(T_DROP * 96))
    bcw = (Hl @ beak_l_inv @ np.r_[PP.BODY_C, 1.0])[:3] - (Ry(yaw_b) @ np.r_[PP.BODY_C, 1.0])[:3] - 0.03 * c_fwd
    p_land = np.array([bcw[0], G, bcw[2]])
    p_out = p_land - 0.035 * c_fwd
    p_s2 = loc(-0.125, -0.095)
    locn = lambda x, z: cpos + x * ROOT_C2[:3, 0] + z * ROOT_C2[:3, 2]
    p_s3 = locn(-0.145, -0.005); p_fin = locn(-0.1, 0.04)
    az9 = -0.6
    yaw_fin = az9 + 0.35
    wrap = lambda a_: (a_ + math.pi) % (2 * math.pi) - math.pi
    hopsB = [(5.68, 0.25, *(p_out - p_land)[[0, 2]], 0.0, 0.012), (7.75, 0.27, *(p_s2 - p_out)[[0, 2]], 0.7, 0.014),
             (8.15, 0.27, *(p_s3 - p_s2)[[0, 2]], 0.6, 0.014), (8.55, 0.27, *(p_fin - p_s3)[[0, 2]], wrap(yaw_fin - yaw_b - 1.3), 0.013)]
    rootsB, airB, yB, wingB, _, _ = hop_track(t, p_land, yaw_b, hopsB)
    for (h0, hd, *_r) in hopsB:
        ev(off, h0, "hop", 0.8); ev(off, h0 + hd, "land", 0.5)
    # ---------------- Peep's roots through the jump, hang, drop
    stand = rootsA[int(T_J0 * 96)]
    pend = 0.22 * np.exp(-(t - T_CATCH) / 0.9) * np.cos(2 * math.pi * 2.3 * (t - T_CATCH)) + 0.05 * spring(jolt, dt, 2.3, 0.15)
    root_p, air_p = [], np.zeros(n)
    for i in range(n):
        if t[i] < T_J0:
            root_p.append(rootsA[i]); air_p[i] = airA[i]
        elif t[i] < T_CATCH:
            uj = (t[i] - T_J0) / (T_CATCH - T_J0); ur = float(ease((uj - 0.15) / 0.85))
            Hh = hang_frame(i_catch, pend[i_catch]) @ beak_l_inv
            up0 = stand.copy(); up0[1, 3] += 0.004 * min(uj / 0.15, 1.0)
            root_p.append(blend_m(up0, Hh, ur)); air_p[i] = 0.01
        elif t[i] < T_DROP:
            root_p.append(hang_frame(i, pend[i]) @ beak_l_inv); air_p[i] = 0.01
        elif t[i] < T_LAND:
            ud = (t[i] - T_DROP) / (T_LAND - T_DROP)
            Hh = hang_frame(int(T_DROP * 96), pend[int(T_DROP * 96)]) @ beak_l_inv
            dn = rootsB[i_land].copy(); dn[1, 3] += 0.004 * (1 - max((ud - 0.8) / 0.2, 0.0))
            root_p.append(blend_m(Hh, dn, float(ease(min(ud / 0.8, 1.0))))); air_p[i] = 0.01
        else:
            root_p.append(rootsB[i]); air_p[i] = airB[i]
    ev(off, T_J0, "hop", 1.0); ev(off, T_CATCH, "bite"); ev(off, T_LAND, "land", 0.7)
    hang_w = K(t, [(0, 0), (T_J0, 0), (T_CATCH, 1), (T_DROP, 1), (T_LAND + 0.1, 0), (dur, 0)])     # 1 = hanging pose
    # peck, wait, look
    T_P1, T_P2 = 0.72, 0.98
    ev(off, T_P1, "tink", 0.6); ev(off, T_P2, "tink", 0.5)
    peck = bump(t, T_P1, [(-0.12, 0.0), (0.0, 1.0), (0.1, 0.25)]) + bump(t, T_P2, [(-0.14, 0.25), (0.0, 1.0), (0.14, 0.0)])
    pk_hold = K(t, [(0, 0), (0.45, 0), (0.6, 0.35), (1.15, 0.35), (1.3, 0), (dur, 0)])
    pw = np.clip(peck + pk_hold * (1 - np.clip(peck, 0, 1)), 0, 1)
    lookup = K(t, [(0, 1.0), (0.12, 0.3), (1.2, 0.0), (1.35, 1.0), (1.62, 1.0), (1.72, 0.0), (2.35, 0.0), (2.55, 1.0), (2.82, 1.0), (2.92, 0.2), (T_LAND, 0.2), (T_LAND + 0.3, 1.0),
                      (7.6, 1.0), (7.75, 0.0), (8.9, 0.0), (9.3, 1.0), (dur, 1.0)])
    py = yA * (t < T_J0) + yB * (t >= T_LAND) + PECK["y"] * pw * (t < 1.5) + bump(t, T_J0, [(-0.22, 0.0), (-0.04, -0.0046), (0.0, 0.0015), (0.1, 0.001)]) \
        + HP["y"] * hang_w + bump(t, T_LAND, [(0, 0.0), (0.06, -0.0046), (0.2, 0.0012), (0.33, -0.0008), (0.5, 0.0)]) + 0.0012 * K(t, [(0, 0), (9.2, 0), (9.6, 1), (dur, 1)])
    kick = np.sin(2 * math.pi * 6.5 * t) * K(t, [(0, 0), (T_CATCH, 0), (T_CATCH + 0.1, 1), (T_DROP - 0.2, 0.6), (T_DROP, 0)])
    py = py + 0.0012 * kick
    ppit = PECK["pitch"] * pw * (t < 1.5) - 0.16 * lookup * (1 - hang_w) * (1 - pw)
    php = spring(PECK["hpitch"] * pw * (t < 1.5) - 0.22 * lookup * (1 - hang_w) * (1 - pw), dt, 6.0, 0.6) * (1 - hang_w) + HP["hpitch"] * hang_w
    final_i = -1
    hc_fin = (ROOT_C2 @ np.array([0, 0.145, 0.05, 1.0]))[:3]
    yw_f, _ = look_at_local(rootsB[-1] @ T(*PP.HEAD_C), hc_fin); yw_f = float(np.clip(yw_f, -0.6, 0.6))
    phy = spring(K(t, [(0, 0.3), (0.2, 0.0), (1.62, 0.0), (1.7, 0.35), (2.0, 0.0), (8.9, 0.0), (9.3, yw_f), (dur, yw_f)]), dt, 4.0, 0.6) * (1 - hang_w)
    phr = spring(K(t, [(0, -0.22), (0.15, 0.0), (1.35, 0.0), (1.5, 0.25), (1.7, 0.0), (9.6, 0.0), (9.9, 0.2), (dur, 0.2)]), dt, 4.5, 0.5) * (1 - hang_w)
    beak = K(t, [(0, 0), (1.42, 0), (1.48, 0.7), (1.56, 0), (T_J0 + 0.05, 0.0), (T_J0 + 0.15, 1.0), (T_CATCH - 0.02, 1.0), (T_CATCH + 0.03, 0.62), (T_DROP - 0.02, 0.62),
                 (T_DROP + 0.04, 0.0), (5.75, 0), (5.82, 0.8), (5.9, 0), (9.35, 0.0), (9.42, 0.9), (9.52, 0.2), (9.6, 0.8), (9.72, 0.0), (10.3, 0.0), (10.36, 0.6), (10.46, 0.0)])
    for tc in (1.48, 5.82, 9.42, 9.6, 10.36):
        ev(off, tc, "chirp", 0.8)
    flap = np.abs(np.sin(2 * math.pi * 7.5 * t)) * K(t, [(0, 0), (T_J0, 0), (T_J0 + 0.06, 1), (T_DROP - 0.15, 0.85), (T_LAND, 0.3), (T_LAND + 0.25, 0)])
    wing = spring(wingA * (t < T_J0) + wingB * (t >= T_LAND) + 0.5 * K(t, [(0, 0), (9.3, 0), (9.45, 1), (9.6, 0.2), (9.75, 1), (10.0, 0.3), (dur, 0.3)]), dt, 9.0, 0.5) + 1.0 * flap
    ev(off, T_J0 + 0.06, "flutter", T_DROP - T_J0)
    lid = K(t, [(0, 0), (0.5, 0), (0.56, 1), (0.64, 0), (1.25, 0.0), (1.31, 1.0), (1.39, 0.0), (2.6, 0.0), (2.66, 1.0), (2.74, 0.0), (T_CATCH - 0.05, 0.0), (T_CATCH + 0.02, 1.0),
                (T_CATCH + 0.4, 0.85), (CL3 + 0.1, 0.9), (T_DROP, 0.4), (T_LAND + 0.05, 1.0), (T_LAND + 0.2, 0.0), (9.0, 0.0), (9.06, 1.0), (9.14, 0.0), (10.1, 0.0), (10.16, 1.0), (10.24, 0.0)])
    pgz = np.stack([K(t, [(0, 0.0), (9.0, 0.0), (9.3, -0.5 * np.sign(yw_f)), (dur, -0.5 * np.sign(yw_f))]), 0.8 * lookup - 0.5 * pw], 1)
    pkey = -np.cumsum(K(t, [(0, 3.0), (T_CATCH, 3.0), (T_CATCH + 0.3, 2.2), (dur, 2.6)])) * dt * 2 * math.pi
    po = pp.bake(A, dict(root=root_p, y=py, air=air_p, pitch=ppit, hyaw=phy, hpitch=php, hroll=phr, beak=beak, wing=wing, key=pkey, gaze=pgz, lid=lid,
                         beak_sym=True))
    # ---------------- Clank's acting
    peep_h = np.array([h[:3, 3] for h in po["head"]])
    torso = [clank_torso(root[i] @ T(0, air[i], 0), cy[i], tp[i]) for i in range(n)]
    lk = np.array([head_look(torso[i], peep_h[i]) for i in range(n)])
    wl = K(t, [(0, 0), (8.75, 0.0), (9.3, 1.0), (dur, 1.0)])
    search = K(t, [(0, 0), (7.9, 0.0), (8.15, -0.7), (8.4, -0.7), (8.65, 0.55), (8.9, 0.3), (9.2, 0.0), (dur, 0)])
    alive = K(t, [(0, 0), (T_ON + 0.25, 0.0), (T_ON + 0.8, 1.0), (dur, 1.0)])
    hyaw = spring(st["hyaw"] * (1 - alive) + search + np.clip(lk[:, 0], -0.6, 0.6) * wl, dt, 3.2, 0.5)
    hpit = spring(st["hp"] * (1 - alive) + alive * K(t, [(0, -0.08), (7.2, -0.02), (TH0, 0.1), (TH0 + 0.1, -0.12), (TH1 + 0.1, 0.12), (8.0, 0.0), (dur, 0.0)]) + np.clip(lk[:, 1], -0.1, 0.42) * wl
                  + 0.03 * spring(jolt, dt, 6.0, 0.2), dt, 3.4, 0.42)
    hrol = spring(st["hr"] * (1 - alive) + K(t, [(0, 0), (9.4, 0.0), (9.8, -0.16), (dur, -0.16)]), dt, 3.0, 0.4)
    gz = np.stack([-0.3 * (1 - alive) + 0.9 * np.sign(search) * np.minimum(np.abs(search) / 0.5, 1) * alive * (1 - wl) + np.clip(-lk[:, 0] * 1.2, -0.9, 0.9) * wl * 0,
                   -0.95 * (1 - alive) + 0.1 * alive * (1 - wl) - 0.8 * wl], 1)
    gz[:, 0] += np.clip(lk[:, 0], -0.8, 0.8) * wl
    tapsw = spring(-0.09 * (bump(t, 0.72, [(0, 0.0), (0.04, 1.0), (0.12, 0.0)]) + 0.8 * bump(t, 0.98, [(0, 0.0), (0.04, 1.0), (0.12, 0.0)])), dt, 2.2, 0.14)
    armf = lambda sx: dict(a=(tapsw if sx < 0 else 0) + K(t, [(0, 0.16 if sx < 0 else 0.1), (T_ON + 0.3, 0.14), (TH0 - 0.04, 0.25), (TH0 + 0.1, 0.6), (TH1 + 0.1, 0.3), (8.1, 0.14), (9.3, 0.14), (9.8, 0.45), (dur, 0.42)]),
                           f=spring(K(t, [(0, st["arm_f"]), (T_ON + 0.3, st["arm_f"]), (T_ON + 0.9, 0.1), (TH0 - 0.04, -0.5), (TH0 + 0.1, 0.6), (TH1 + 0.2, 0.2), (9.3, 0.15), (9.8, 0.4), (dur, 0.38)]), dt, 3.5, 0.4),
                           e=spring(K(t, [(0, 0.1), (T_ON + 0.3, 0.1), (T_ON + 0.9, 0.5), (TH0 - 0.04, 0.3), (TH0 + 0.1, 0.9), (TH1 + 0.3, 0.55), (9.3, 0.5), (9.8, 0.8), (dur, 0.78)]), dt, 4.5, 0.4))
    co = ck.bake(A, dict(root=root, y=cy, air=air, tpitch=tp, hyaw=hyaw, hpitch=hpit, hroll=hrol, gaze=gz, key=ckey, lamp=lamp, arms={-1: armf(-1), 1: armf(1)}), lamp_w=0.34)
    hacc = np.gradient(np.gradient(np.array([h[:3, 3] for h in co["head"]]), dt, axis=0), dt, axis=0)
    flop = st["ant"] * (1 - alive)
    ap = spring(np.clip(-hacc[:, 1] * 0.012, -0.5, 0.5) + flop, dt, 6.0, 0.1); ar = spring(np.clip(hacc[:, 0] * 0.012, -0.5, 0.5), dt, 6.0, 0.1)
    A.node("ch_antenna", [co["head"][i] @ T(*RG.C_ANT) @ Rx(ap[i]) @ Rz(ar[i]) for i in range(n)])
    # the lamp's light back off the paper, onto their faces
    A.scalar(["nodes", "glow", "energy"], 0.3 * np.clip(lamp - 0.9, 0, 3) * K(t, [(0, 0), (8.6, 0.0), (9.6, 1.0), (dur, 1.0)]))
    gp = 0.5 * (p_fin + cpos) + np.array([0, 0.012, 0]) + 0.05 * np.array([math.sin(az9), 0, math.cos(az9)])
    sc.nodes_by["glow"]["translation"] = [float(x) for x in gp]
    sc.nodes_by["glow"]["target"] = [float(x) for x in (0.5 * (p_fin + cpos) + np.array([0, 0.11, 0]))]
    sc.nodes_by["rim"]["translation"] = [0.5, 0.45, -0.3]
    A.scalar(["nodes", "rim", "energy"], sc.nodes_by["rim"]["energy"] * K(t, [(0, 1.0), (dur, 1.0)]))
    AU.report("p3", sc, A, co, po, dict(t_spin=0.0, hang=(T_CATCH, T_DROP)))
    face = np.array([(h @ np.array([0, 0.036, 0.03, 1.0]))[:3] for h in co["head"]])
    pface = np.array([(h @ np.array([0, 0.0, 0.015, 1.0]))[:3] for h in po["head"]])
    def cam7(t):
        uu = ease(t / 2.0)
        tg = track(pface[int(0.5 * 96)] + [0.01, 0.012, 0], pface[int(0.5 * 96)] + [0.012, 0.03, -0.01], uu)
        pos = tg + np.array([math.sin(0.62), 0, math.cos(0.62)]) * 0.34 + np.array([0, -0.02, 0])
        return dict(pos=pos, target=tg, lens=50, fstop=4.0, focus=np.linalg.norm(pface - pos, axis=1))
    kc = (clank_torso(ROOT_C, cy0, tp0) @ np.r_[RG.C_KEY + np.array([0, 0, -0.026]), 1.0])[:3]
    def cam8(t):
        uu = ease((t - 2.0) / 4.0)
        tg = track(kc + [0, 0.012, 0], kc + [0, 0.018, 0], uu)
        azb = CLANK_YAW + math.pi - 1.05
        pos = tg + np.array([math.sin(azb), 0, math.cos(azb)]) * (0.34 - 0.03 * uu[:, None]) + np.array([0, 0.012, 0])
        return dict(pos=pos, target=tg, lens=36, fstop=4.0, focus=np.linalg.norm(kc - pos, axis=1))
    def cam9(t):
        uu = ease((t - 9.9) / 1.1); ua = ease((t - 6.0) / 2.5)
        mid = 0.5 * (p_fin + cpos)
        tg = track(cpos + [0, 0.112, 0.0], mid + [0.01, 0.098, 0], ua); tg = tg + uu[:, None] * np.array([0, 0.012, 0])
        dist = 0.56 + 0.05 * ua + 0.14 * uu
        pos = tg + np.array([math.sin(az9), 0, math.cos(az9)]) * dist[:, None] + np.array([0, -0.03, 0]) + uu[:, None] * np.array([0, 0.03, 0])
        return dict(pos=pos, target=tg, lens=50, fstop=4.5, focus=np.linalg.norm(face - pos, axis=1))
    emit(sc, A, "p3", "s7", 0.0, 2.0, cam7, off); emit(sc, A, "p3", "s8", 2.0, 6.0, cam8, off); emit(sc, A, "p3", "s9", 6.0, 11.0, cam9, off)
    sc.blob.write(os.path.join(BUILD, "p3.bin"))
    return dur


if __name__ == "__main__":
    which = sys.argv[1:] or ["p1", "p2", "p3"]
    d1 = 7.5; d2 = 10.5
    if "p1" in which:
        perf_arrive(0.0)
    if "p2" in which or "p3" in which:
        _, st = perf_wind(d1)
    if "p3" in which:
        perf_turn(d1 + d2, st)
    if which == ["p1", "p2", "p3"] or len(which) == 3:
        json.dump(dict(events=EVENTS, shots=SHOTS, total=d1 + d2 + 11.0), open(os.path.join(BUILD, "events.json"), "w"))
        print("film:", d1 + d2 + 11.0, "s,", int((d1 + d2 + 11.0) * FPS), "frames")
