"""Per-sample geometry audit for a Toro shot: contact, sliding, clearance and reach, measured on the real meshes.

Checks at every baked sample (96 Hz):
  sole      planted feet: lowest foot vertex against its support (stone top or raft deck), want |gap| <= 0.3 mm
  slide     planted feet: movement in the support's own frame between samples, want 0
  air       airborne feet and the body: clearance above stone, raft and water, want > 0
  reach     telescoping leg length inside [LEG_MIN, LEG_MAX]
  feet      the two feet apart from each other (centre distance)
  raft      Toro's raft against the stones: stone vertices inside the raft's planks, want none deeper than 0.5 mm
"""
import math
import numpy as np
import toro as TR
import setpiece as SP


def foot_world(mesh_p, pos, R):
    return mesh_p @ R.T + pos


def stone_top(x, z):
    y = np.full(np.shape(x), -np.inf)
    for s in SP.STONES + SP.ROCKS:
        y = np.maximum(y, s.top(x, z))
    return y


def audit(name, ts, P, D, toro_kit, raft=None, stone_verts=None, out=None):
    """P: the pose dict (with optional 'plantL'/'plantR': None for air, 'stone', or 'raft');
    raft: function t -> (pos, R) for Toro's raft or None. Returns a summary dict and writes a per-frame table."""
    foot_p = toro_kit.foot_mesh.p.astype(float)
    N = len(ts)
    rows = []
    worst = {"sole": 0.0, "slide": 0.0, "air": 1e9, "leg_min": 1e9, "leg_max": 0.0, "feet": 1e9, "raft_pen": 0.0, "body": 1e9}
    prev_local = {"L": None, "R": None}
    # body sample points: the bottom cap rim and the paper's widest ring, in the body frame
    th = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    rb = float(TR.paper_r(0.02)) + 0.006
    ring_lo = np.c_[rb * np.cos(th), np.full(48, TR.Y0 + 0.003 - 0.010 - TR.HIP_Y), rb * np.sin(th)]
    ring_mid = np.c_[TR.R * np.cos(th), np.full(48, TR.Y0 + 0.5 * TR.H - TR.HIP_Y), TR.R * np.sin(th)]
    body_pts = np.vstack([ring_lo, ring_mid])
    for i in range(N):
        t = float(ts[i])
        rp = raft(t) if raft else None
        def support(x, z, kind):
            if kind == "raft":
                pos, R = rp; n = R[:, 1]
                return pos[1] - (n[0] * (x - pos[0]) + n[2] * (z - pos[2])) / n[1]
            return stone_top(x, z)
        def any_support(x, z):
            y = np.maximum(stone_top(x, z), SP.WL)          # the drawn water is a flat sheet at WL
            if rp is not None:
                pos, R = rp
                loc = (np.c_[x - pos[0], np.zeros_like(x), z - pos[2]]) @ R
                inside = (np.abs(loc[:, 0]) < SP.RAFT_W / 2) & (np.abs(loc[:, 2]) < SP.RAFT_W / 2)
                y = np.where(inside, np.maximum(y, support(x, z, "raft")), y)
            return y
        row = [i, t]
        for sd in "LR":
            pos, Rf = D["foot"][sd][i]
            W = foot_world(foot_p, pos, Rf)
            kind = P.get("plant" + sd, ["stone"] * N)[i]
            if kind:
                gap = float((W[:, 1] - support(W[:, 0], W[:, 2], kind)).min())
                worst["sole"] = max(worst["sole"], abs(gap))
                if kind == "raft":
                    rpos, RR = rp; loc = RR.T @ (pos - rpos)
                else:
                    loc = pos.copy()
                pl = prev_local[sd]
                if pl is not None and pl[0] == kind:
                    worst["slide"] = max(worst["slide"], float(np.linalg.norm(loc - pl[1])))
                prev_local[sd] = (kind, loc)
                row.append(gap * 1000)
            else:
                prev_local[sd] = None
                cl = float((W[:, 1] - any_support(W[:, 0], W[:, 2])).min())
                worst["air"] = min(worst["air"], cl)
                row.append(cl * 1000)
            L = D["leg"][sd][i]
            worst["leg_min"] = min(worst["leg_min"], L); worst["leg_max"] = max(worst["leg_max"], L)
            row.append(L * 1000)
        fd = float(np.linalg.norm(D["foot"]["L"][i][0] - D["foot"]["R"][i][0]))
        worst["feet"] = min(worst["feet"], fd)
        Bw = (body_pts * D["S"][i]) @ D["R"][i].T + D["org"][i]
        bc = float((Bw[:, 1] - any_support(Bw[:, 0], Bw[:, 2])).min())
        # body against the feet: lowest body point over each foot's top
        worst["body"] = min(worst["body"], bc)
        row.append(bc * 1000)
        if rp is not None and stone_verts is not None:
            pos, R = rp
            loc = (stone_verts - pos) @ R
            hw = SP.RAFT_W / 2
            ins = (np.abs(loc[:, 0]) < hw) & (np.abs(loc[:, 2]) < hw) & (loc[:, 1] < 0) & (loc[:, 1] > -0.012)
            pen = 0.0
            if ins.any():
                l = loc[ins]
                pen = float(np.minimum.reduce([hw - np.abs(l[:, 0]), hw - np.abs(l[:, 2]), -l[:, 1], l[:, 1] + 0.012]).max())
            worst["raft_pen"] = max(worst["raft_pen"], pen)
            row.append(pen * 1000)
        rows.append(row)
    ok = (worst["sole"] <= 0.0003 and worst["slide"] <= 1e-6 and worst["air"] > -2e-5 and worst["leg_min"] >= TR.LEG_MIN - 1e-6
          and worst["leg_max"] <= TR.LEG_MAX + 1e-6 and worst["feet"] > 2 * TR.FOOT_R[0] and worst["raft_pen"] <= 0.0005 and worst["body"] > 0.004)
    lines = [f"audit {name}: {N} samples at 96 Hz  ->  {'PASS' if ok else 'FAIL'}",
             f"  planted sole gap, worst |gap|      {worst['sole'] * 1000:.3f} mm   (want <= 0.3)",
             f"  planted foot slide, worst          {worst['slide'] * 1000:.4f} mm  (want 0)",
             f"  airborne foot clearance, least     {worst['air'] * 1000:.1f} mm   (want >= 0; 0 is the instant of lift-off)" if worst["air"] < 1e8 else "  airborne foot clearance            (never airborne)",
             f"  leg length                         {worst['leg_min'] * 1000:.1f} .. {worst['leg_max'] * 1000:.1f} mm  (telescope allows {TR.LEG_MIN * 1000:.1f} .. {TR.LEG_MAX * 1000:.1f})",
             f"  foot centres apart, least          {worst['feet'] * 1000:.1f} mm   (feet are {2 * TR.FOOT_R[0] * 1000:.0f} mm wide)",
             f"  body over stone/raft/water, least  {worst['body'] * 1000:.1f} mm   (want > 4)",
             f"  raft into stone, deepest           {worst['raft_pen'] * 1000:.2f} mm   (want <= 0.5)"]
    txt = "\n".join(lines)
    if out:
        with open(out, "w") as f:
            f.write(txt + "\n\nsample  t  soleL/clrL_mm legL_mm soleR/clrR_mm legR_mm body_mm [raft_pen_mm]\n")
            for r in rows[::4]:
                f.write(" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print(txt)
    worst["rows"] = rows
    return worst, ok
