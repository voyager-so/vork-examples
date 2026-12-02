"""Per-frame geometry audit for every shot: contact, clearance, sliding, reach.

Works on the same sampled matrices that go into the scene (A.pose_parts), against the set's real geometry
(cobble heightfield from the instanced meshes, crate boxes, the lamp, the drainpipe, the walls).
Reports the worst value per check per shot with its time, and writes generated/audit.txt.
"""
import math, os
import numpy as np
import robot as RB
import setpiece as SP
import scene as SC
import anim as A
from mesh import T, Ry, Rz

PARTS = None
LAMP = None          # setpiece.lamp(), built on first use
LIMITS = {"foot_penetration": 0.0025, "planted_gap": 0.004, "slide_mm_per_frame": 0.5, "body_penetration": 0.003,
          "hand_in_body": 0.0, "grip_miss": 0.002, "hand_penetration": 0.006, "moth_perch_gap": 0.0015}


def _verts(name, n=400):
    m = PARTS[name][0]
    idx = np.linspace(0, len(m.p) - 1, min(n, len(m.p))).astype(int)
    return np.c_[m.p[idx], np.ones(len(idx))]


def lamp_parts():
    """setpiece.lamp(), built once."""
    global LAMP
    LAMP = SP.lamp() if LAMP is None else LAMP
    return LAMP


def lamp_radius(y):
    """Outer radius of the round lamp post (base, column, rings, capital) at heights y, -1 where there is none.
    Read off the meshes setpiece.lamp() renders: each revolved part's widest vertex on each of its rows,
    interpolated between rows the way its surface runs."""
    y = np.asarray(y, np.float64)
    if "rows" not in lamp_parts():
        rows = []
        for m in LAMP["post"]:
            r = np.hypot(m.p[:, 0] - SP.LAMP[0], m.p[:, 2] - SP.LAMP[2])
            ys, inv = np.unique(np.round(m.p[:, 1].astype(np.float64), 6), return_inverse=True)
            rmax = np.zeros(len(ys)); np.maximum.at(rmax, inv.reshape(-1), r)
            rows.append((ys, rmax))
        LAMP["rows"] = rows
    out = np.full(y.shape, -1.0)
    for ys, rmax in LAMP["rows"]:
        out = np.where((y >= ys[0]) & (y <= ys[-1]), np.maximum(out, np.interp(y, ys, rmax)), out)
    return out


def seg_dist(pw, pts, radius):
    """Distance from points to a polyline tube of the given radius."""
    best = np.full(len(pw), np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((pw - a) @ ab) / (ab @ ab), 0, 1)
        best = np.minimum(best, np.linalg.norm(pw - (a + t[:, None] * ab), axis=1))
    return best - radius


def crate_boxes(sh, t):
    out = []
    for i, (pos, yaw) in enumerate(sh["crates"]):
        M = T(*pos) @ Ry(yaw)
        if sh.get("crate_anim") and sh["crate_anim"][0] == i:
            M = sh["crate_anim"][1](t)
        out.append(M)
    return out


def sdf_box(pw, M, half):
    """Signed distance from world points to an oriented box whose bottom centre is M's origin."""
    L = (np.linalg.inv(M) @ np.c_[pw, np.ones(len(pw))].T).T[:, :3] - np.array([0, half, 0])
    q = np.abs(L) - half
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)


def sdf_scene(pw, sh, t, hf, skip_ground=False):
    """Min signed distance of points to the set (negative = inside). Returns (dist, what)."""
    d = {}
    x, y, z = pw[:, 0], pw[:, 1], pw[:, 2]
    if not skip_ground:
        g = np.array([SC.ground_h(hf, a, c, 0.0) if (-1.69 < a < 1.69 and -4.99 < c < 0.99) else 0.02 for a, c in zip(x, z)])
        d["ground"] = (y - g).min()
    d["wall"] = (SP.WALL_X - np.abs(x)).min()
    for i, M in enumerate(crate_boxes(sh, t)):
        d[f"crate{i}"] = sdf_box(pw, M, SP.CRATE / 2).min()
    r = np.hypot(x - SP.LAMP[0], z - SP.LAMP[2])
    lr = lamp_radius(y)
    dl = np.where(lr > 0, r - lr, 1.0)
    d["lamp_post"] = dl.min()
    for k, arm in enumerate(lamp_parts()["arms"]):
        d[f"lamp_arm{k}"] = seg_dist(pw, arm, SP.ARM_R).min()
    # lantern: a square frustum, the frame bars' radius outside the corners (setpiece.lamp)
    inl = (y > SP.LAMP_H - SP.LANTERN_FRAME_R) & (y < SP.LAMP_H + SP.LANTERN_H + SP.LANTERN_FRAME_R)
    if inl.any():
        f = np.clip((y - SP.LAMP_H) / SP.LANTERN_H, 0, 1)
        hw = SP.LANTERN_HB + (SP.LANTERN_HT - SP.LANTERN_HB) * f + SP.LANTERN_FRAME_R
        q = np.maximum(np.abs(x - SP.LAMP[0]) - hw, np.abs(z - SP.LAMP[2]) - hw)
        d["lantern"] = np.where(inl, q, 1.0).min()
    # ladder bar
    ax = np.clip(x, SP.LAMP[0] - SP.BAR_HALF, SP.LAMP[0] + SP.BAR_HALF)
    d["bar"] = (np.sqrt((x - ax) ** 2 + (y - SP.BAR_Y) ** 2 + (z - SP.LAMP[2]) ** 2) - SP.BAR_R).min()
    d["pipe"] = (np.hypot(x - SP.PIPE[0], z - SP.PIPE[2]) - (SP.PIPE_R + 0.011)).min()
    k = min(d, key=d.get)
    return d[k], k, d


def check(sh, samples, mstates, info):
    global PARTS
    PARTS = RB.build_parts() if PARTS is None else PARTS
    hf = info["hf"]
    body_v = _verts("body", 500); foot_v = _verts("footL", 200); dome_v = _verts("dome", 120)
    hand_v = _verts("handL", 120); lid_v = _verts("lid", 160); chim_v = _verts("chimney", 80)
    worst = {}

    def note(key, val, t, extra="", bigger_is_worse=True):
        cur = worst.get(key)
        if cur is None or (val > cur[0] if bigger_is_worse else val < cur[0]):
            worst[key] = (val, t, extra)

    prev = None
    for (t, p, W, K) in samples:
        crates = crate_boxes(sh, t)
        # feet: sole points vs supports
        for s in ("L", "R"):
            FM = W["foot" + s]
            pw = (FM @ foot_v.T).T[:, :3]
            sole = pw[pw[:, 1] - FM[1, 3] < 0.003]
            planted = p["f" + s + "w"] >= 0.999
            dist, what, dd = sdf_scene(sole, sh, t, hf)
            note("foot_penetration", -dist, t, f"{s} into {what}")
            if planted:
                if what == "bar" or dd.get("bar", 1) < 0.01:
                    dist = FM[1, 3] - (SP.BAR_Y + SP.BAR_R); what = "bar (sole above bar top)"
                note("planted_gap", dist, t, f"{s} above {what}")
            # leg length
            note("leg_too_long", K["leglen" + s] - RB.LEG_MAX, t, s)
            note("leg_too_short", RB.LEG_MIN - K["leglen" + s], t, s)
        # body and attached shells vs the set
        for nm, vv in (("body", body_v), ("dome", dome_v), ("lid", lid_v), ("chimney", chim_v)):
            pw = (W[nm] @ vv.T).T[:, :3]
            dist, what, dd = sdf_scene(pw, sh, t, hf)
            note(f"{nm}_penetration", -dist, t, f"into {what}")
        for s in ("L", "R"):
            pw = (W["hand" + s] @ hand_v.T).T[:, :3]
            dist, what, dd = sdf_scene(pw, sh, t, hf)
            grip = p["h" + s + "w"] >= 0.999
            note("hand_penetration", -dist, t, f"{s} into {what}{' (gripping)' if grip else ''}")
            # hands and forearms must stay out of the body
            Binv = np.linalg.inv(W["body"])
            for q, lab in ((K["handc" + s], "hand"), ((K["elbow" + s] + K["wrist" + s]) / 2, "forearm"), (K["wrist" + s], "wrist")):
                ql = (Binv @ np.r_[q, 1])[:3]
                rr = np.linalg.norm(ql / np.array([RB.R, RB.R * RB.EGG, RB.R]))
                rad = RB.HAND_R if lab == "hand" else 0.016
                note("limb_in_body", (1 + rad / RB.R * 0.85) - rr, t, f"{s} {lab}")
            if grip:
                note("grip_miss", np.linalg.norm(K["wrist" + s] - np.asarray(p["h" + s + "W"])), t, s)
            note("arm_overextend", K["ext" + s] - RB.FORE_EXT + 1e-4, t, s)
        # feet sliding while planted
        if prev is not None:
            pt, pp, pW, pK = prev
            dt = t - pt
            for s in ("L", "R"):
                if p["f" + s + "w"] >= 0.999 and pp["f" + s + "w"] >= 0.999:
                    a = pW["foot" + s][:3, 3]; b = W["foot" + s][:3, 3]
                    if sh.get("crate_anim"):
                        i, fn = sh["crate_anim"]
                        a = (np.linalg.inv(fn(pt)) @ np.r_[a, 1])[:3]; b = (np.linalg.inv(fn(t)) @ np.r_[b, 1])[:3]
                    note("slide_mm_per_frame", np.linalg.norm(b - a) * 1000 * (1 / 24) / dt, t, s)
        prev = (t, p, W, K)
    # moth: perched contact and clearance from Pip's parts
    if mstates:
        for (t, p, W, K), st in zip(samples, mstates):
            if st is None:
                continue
            m, wing, perched = st
            if perched:
                E = K["eye"]
                import shots as _S
                feet = (m @ np.array([0, -0.0072 * _S.MOTH_SCALE, 0, 1]))[:3]
                # dome surface: sphere of radius 0.08 centred at E @ (0, 0, -h0 + 0.006)
                h0 = math.sqrt(0.08 ** 2 - RB.DOME_R ** 2)
                c = (E @ np.array([0, 0, -h0 + 0.006, 1]))[:3]
                gap = np.linalg.norm(feet - c) - 0.08
                note("moth_perch_gap", abs(gap), t, f"signed {gap * 1000:.2f} mm")
            else:
                c = m[:3, 3]
                Binv = np.linalg.inv(W["body"])
                ql = (Binv @ np.r_[c, 1])[:3]
                rr = np.linalg.norm(ql / np.array([RB.R, RB.R * RB.EGG, RB.R]))
                note("moth_in_pip", 1.0 - rr, t, "")
                dist, what, dd = sdf_scene(c[None, :], sh, t, hf)
                note("moth_in_set", 0.015 - dist, t, what)
    return sh["name"], worst


def report(rep, path=None):
    path = path or os.path.join(SC.BUILD, "audit.txt")
    lines = []
    for name, worst in rep:
        lines.append(f"== {name}")
        for k in sorted(worst):
            v, t, ex = worst[k]
            lim = LIMITS.get(k, 0.0)
            flag = "FAIL" if v > lim + 1e-9 else "ok"
            unit = "" if k == "slide_mm_per_frame" else " m"
            lines.append(f"  {flag:4s} {k:22s} {v:+.4f}{unit}  at t={t:.3f}  {ex}")
    txt = "\n".join(lines)
    open(path, "w").write(txt + "\n")
    print(txt)
