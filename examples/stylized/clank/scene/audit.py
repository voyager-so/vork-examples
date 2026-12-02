"""Per-sample geometry audit (96 Hz, 4 samples a frame) on the same matrices that go into the scene.

Measures, in millimetres: every sole against the ground (penetration, gap while planted, slide per frame), every
part of one toy against the solids of the other and of itself (rounded-box and ellipsoid distance fields), the
claw on the key (bite depth, forearm tilt, jaws against the key's wing), and the largest per-frame jumps.
"""
import math, os
import numpy as np
from mesh import T, Ry
import peep as PP
import room as RM
from common import BUILD

G = RM.PAPER_Y


def to_local(M, P):
    Mi = np.linalg.inv(M)
    return P @ Mi[:3, :3].T + Mi[:3, 3]


def world(M, P):
    return P @ M[:3, :3].T + M[:3, 3]


def sd_rbox(P, half, r):
    """Signed distance to a rounded box centred at the origin (negative inside)."""
    q = np.abs(P) - (np.asarray(half) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def sd_ellipsoid(P, rad):
    k0 = np.linalg.norm(P / rad, axis=1); k1 = np.linalg.norm(P / (np.asarray(rad) ** 2), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


def clank_solids(co, i):
    """[(name, world matrix of the solid's frame, sdf)]"""
    out = [("torso", co["torso"][i] @ T(0, 0.034 + 0.044, 0), lambda P: sd_rbox(P, (0.044, 0.044, 0.032), 0.013)),
           ("waist", co["torso"][i] @ T(0, 0.041, 0), lambda P: sd_rbox(P, (0.0455, 0.0055, 0.0335), 0.0055)),
           ("head", co["head"][i] @ T(0, 0.031, 0), lambda P: sd_rbox(P, (0.04, 0.031, 0.03), 0.016))]
    for sx in (-1, 1):
        out.append((f"foot{sx}", co["feet"][sx][i] @ T(0, 0.01, 0) @ Ry(sx * 0.12), lambda P: sd_rbox(P, (0.018, 0.01, 0.027), 0.008)))
    return out


def peep_solids(po, i):
    return [("pbody", po["body"][i] @ T(*PP.BODY_C), lambda P: sd_ellipsoid(P, np.array([0.0182, 0.0168, 0.0208]))),
            ("phead", po["head"][i], lambda P: np.linalg.norm(P, axis=1) - PP.HEAD_R)]


def report(name, sc, A, co, po, info=None, every=1):
    md = sc.meshdata; mats = A.mats; n = len(A.times); L = []
    say = lambda s: (L.append(s), print(s))
    say(f"== audit {name}: {n} samples at {round(1 / A.dt)} Hz, {A.times[-1]:.2f} s, ground y = {G * 1000:.2f} mm")
    sub = {k: md[k].p[:: max(1, len(md[k].p) // 2500)].astype(float) for k in md}
    # ---- soles
    for k in ("c_foot-1", "c_foot1", "p_foot-1", "p_foot1"):
        P0 = md[k].p.astype(float); low = np.zeros(n); Ws = []
        for i in range(n):
            W = world(np.asarray(mats[k][i]), P0); Ws.append(W); low[i] = W[:, 1].min() - G
        down = low < 0.0006
        slide = 0.0
        for i in range(n - 1):
            c = (Ws[i][:, 1] - G < 0.0003) & (Ws[i + 1][:, 1] - G < 0.0003)
            if c.any():
                slide = max(slide, np.linalg.norm(Ws[i + 1][c][:, [0, 2]] - Ws[i][c][:, [0, 2]], axis=1).max() * 1000 * 4)
        say(f"sole {k}: deepest {low.min() * 1000:+.3f} mm, planted {down.mean() * 100:.0f}% of samples, max gap while planted "
            f"{(low[down].max() * 1000 if down.any() else 0):.3f} mm, max slide {slide:.3f} mm/frame")
    # ---- one toy's parts against the other's solids, and self checks
    cparts = [k for k in md if k.startswith(("c_", "ch_"))]
    pparts = [k for k in md if k.startswith("p_")]
    worst = {}
    def test(part, solid_name, M, sdf, i):
        d = sdf(to_local(M, world(np.asarray(mats[part][i]), sub[part]))).min()
        key = (part, solid_name)
        if d < worst.get(key, (0.0, 0))[0]:
            worst[key] = (d, i)
    self_c = {"head": ("c_claw-1", "c_claw1", "c_fore-1", "c_fore1"), "torso": ("c_claw-1", "c_claw1", "c_fore-1", "c_fore1", "ch_head"),
              "waist": ("c_foot-1", "c_foot1", "c_claw-1", "c_claw1"), "foot-1": ("c_body", "c_band", "c_claw-1", "c_claw1"),
              "foot1": ("c_body", "c_band", "c_claw-1", "c_claw1")}
    for i in range(0, n, every):
        for sn, M, sdf in clank_solids(co, i):
            for k in pparts:
                test(k, sn, M, sdf, i)
            for k in self_c.get(sn, ()):
                test(k, sn, M, sdf, i)
        for sn, M, sdf in peep_solids(po, i):
            for k in cparts:
                test(k, sn, M, sdf, i)
        # Peep's head furniture against the sweep of its own key (a cylinder round the shaft)
        Kb = po["body"][i] @ T(*PP.KEY_BASE)
        for k in ("p_crest", "p_head", "p_bezels", "p_beak_up") + (tuple(cparts) if info and A.times[i] > info.get("t_spin", 1e9) else ()):
            q = to_local(Kb, world(np.asarray(mats[k][i]), sub[k]))
            rad = np.hypot(q[:, 0], q[:, 2]); inh = (q[:, 1] > PP.KEY_LOBE_Y - PP.KEY_LOBE_H - 0.0003) & (q[:, 1] < PP.KEY_LOBE_Y + PP.KEY_LOBE_H)
            d = (rad[inh] - (PP.KEY_LOBE_R + 0.0058)).min() if inh.any() else 1.0
            if d < worst.get((k, "key sweep"), (0.0, 0))[0]:
                worst[(k, "key sweep")] = (d, i)
        # everything below the ground
        for k in cparts + pparts:
            d = world(np.asarray(mats[k][i]), sub[k])[:, 1].min() - G
            if d < -0.00005 and d < worst.get((k, "ground"), (0.0, 0))[0]:
                worst[(k, "ground")] = (d, i)
    bad = {k: v for k, v in worst.items() if v[0] < -0.0002}
    if not bad:
        say("penetration: none deeper than 0.2 mm (toy against toy, self, ground)")
    for (a, b), (d, i) in sorted(bad.items(), key=lambda kv: kv[1][0]):
        say(f"PENETRATION {a} into {b}: {-d * 1000:.2f} mm at t={A.times[i]:.3f} s")
    # ---- the claw on the key
    if info and info.get("grip"):
        g = np.array(info["grip"])
        say(f"grip ({len(g)} samples): bite depth error {g[:, 0].min() * 1000:+.2f}..{g[:, 0].max() * 1000:+.2f} mm (ring cavity allows +-3), "
            f"forearm tilt from vertical max {math.degrees(g[:, 1].max()):.1f} deg, jaw tips off the wing's plane max {7.2 * g[:, 2].max():.2f} mm (gap allows 2.0)")
        # jaws against the wing: claw vertices inside the wing slab
        pen = 0
        n_static = int(np.searchsorted(A.times, info.get('t_spin', 0.0))) if info.get('t_spin') else len(g)
        for i in range(max(len(g), n_static)):
            Km = np.asarray(mats["p_key"][i])
            q = to_local(Km, world(np.asarray(mats["c_claw-1"][i]), md["c_claw-1"].p.astype(float)))
            ins = (np.abs(np.abs(q[:, 0]) - PP.KEY_LOBE_R) < 0.005) & (np.abs(q[:, 1] - PP.KEY_LOBE_Y) < 0.0045) & (np.abs(q[:, 2]) < 0.0006)
            pen = max(pen, int(ins.sum()))
            if ins.sum() and i % 3 == 0: print('  wing hit at', round(A.times[i], 2), int(ins.sum()))
        say(f"grip: claw vertices inside the key's wing: {pen}")
    # ---- pops: largest per-frame second difference of each part's origin
    acc = []
    for k, ms in mats.items():
        if k in ("cam", "camtarget", "c_lamp"):
            continue
        p = np.array([np.asarray(m)[:3, 3] for m in ms])[::4]
        if len(p) > 2:
            a = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1)
            acc.append((a.max() * 1000, k, (a.argmax() + 1) / 24))
    acc.sort(reverse=True)
    say("largest per-frame change of velocity (mm/frame^2): " + ", ".join(f"{k} {v:.2f} at {tt:.2f}s" for v, k, tt in acc[:5]))
    with open(os.path.join(BUILD, f"audit_{name}.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    return bad
