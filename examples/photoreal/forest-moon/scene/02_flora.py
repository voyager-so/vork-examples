"""Step 2: grow the flora prototypes.

The stalk: this moon's tree. A fifth of Earth's gravity and air four times as dense let a
hollow, jointed, water-stiffened tube stand forty metres on a trunk half a metre through.
Light here is dim and low (a small far sun, and the giant that never moves), so the plant
grows no flat leaves at all: the stem itself is the collector. Its wall is fluted, thick
ribs carrying the load and the plumbing, thin translucent membrane between them letting
light into the hollow core where it scatters and is used: against the light a stalk glows
in stripes. Each internode is closed by a solid diaphragm and wears a toothed papery
sheath; the foot is a holdfast of arching fingers gripping bare lava, as kelp grips rock
(there is no soil to root in). Its upper half carries parasols: whorls of ribs webbed
into one thin translucent membrane, a shallow funnel that drains mist-drip to the stem
and bows down toward its rim, metres across because the weight is a fifth and the air
holds it. They are the plant's only leaves, set well apart so each sees the low sun and
the giant; a spore cone stands at the tip. Parasols tear along their ribs, brown from
the rim, and at last hang shut against the stem like a furled umbrella; old stalks
lose turgor, fold and snap; young ones come up from the holdfast mat as sheathed spears.
(The same body plan, horsetail scaled to a tree, evolved on Earth once: Calamites.)

Every variant is grown from a seed by these rules (growth by node, radius by height,
parasol size by crown position, sag by span), then meshed at three levels of
detail. Also here: the small flora and the litter that are scattered by 03_scatter.py.

Writes generated/film/geo/flora.bin and generated/flora_protos.json.
  python scene/02_flora.py
"""
import math
import sys
import time

import numpy as np

from common import FILM, GEN, Pack, write_json
import flora_lib as F
from flora_lib import Mesh

GOLDEN = math.pi * (3 - math.sqrt(5))


# ----------------------------------------------------------------------------- the stalk skeleton
def grow_stalk(seed, kind):
    """Grows one plant: returns a dict describing axis, nodes, whorls, sheaths and roots."""
    rng = np.random.default_rng(seed)
    if kind == "mature":
        H = rng.uniform(28, 44); r0 = H * rng.uniform(0.0066, 0.0084) + 0.035
    elif kind == "old":
        H = rng.uniform(32, 46); r0 = H * rng.uniform(0.0066, 0.0082) + 0.04
    elif kind == "dead":
        H = rng.uniform(12, 30); r0 = H * rng.uniform(0.0060, 0.0078) + 0.03
    elif kind == "young":
        H = rng.uniform(3, 12); r0 = H * rng.uniform(0.0055, 0.007) + 0.012
    else:  # pole: thin mid-age stems that fill the clumps
        H = rng.uniform(14, 27); r0 = H * rng.uniform(0.0052, 0.0066) + 0.02
    # nodes: short internodes at the base and the top, long in the middle
    nodes = [0.0]
    while nodes[-1] < H - 0.25:
        f = nodes[-1] / H
        l = (0.25 + 1.35 * math.sin(math.pi * min(f * 1.15 + 0.06, 1.0)) ** 1.2) * (H / 36.0) ** 0.35 * rng.uniform(0.85, 1.15)
        nodes.append(nodes[-1] + max(l, 0.12))
    nodes = np.array(nodes[:-1])
    # axis: a lean, a slow wander, and a top that bows a little
    step = 0.05
    n = int(H / step) + 1
    h = np.arange(n) * step
    lean_az = rng.uniform(0, 2 * math.pi); lean = math.radians(rng.uniform(0.5, 4.0))
    d = np.array([math.sin(lean) * math.cos(lean_az), math.cos(lean), math.sin(lean) * math.sin(lean_az)])
    nod_az = lean_az + rng.uniform(-1.0, 1.0)
    nod = math.radians(rng.uniform(6, 30)) if kind != "dead" else 0.0
    nod_start = rng.uniform(0.6, 0.8)
    w1, w2 = rng.uniform(0.25, 0.6, 2); p1, p2 = rng.uniform(0, 6.28, 2)
    wander = math.radians(rng.uniform(1.0, 3.0)) * (1.6 if kind in ("old", "dead") else 1.0)
    pts = [np.zeros(3)]
    for i in range(1, n):
        f = h[i] / H
        bend = np.array([math.cos(p1 + h[i] * w1) + 0.5 * math.cos(p2 + h[i] * w2 * 2.3), 0.0,
                         math.sin(p1 + h[i] * w1) + 0.5 * math.sin(p2 + h[i] * w2 * 2.3)]) * wander * step * 0.35
        d = d + bend
        d[1] += 0.002 * (1 - f)
        if f > nod_start:
            k = (f - nod_start) / (1 - nod_start)
            d = d + np.array([math.cos(nod_az), -0.3 * k, math.sin(nod_az)]) * nod * step / (H * (1 - nod_start)) * (0.4 + 1.6 * k)
        d = d / np.linalg.norm(d)
        pts.append(pts[-1] + d * step)
    axis = np.array(pts)

    def radius(hh):
        f = np.clip(np.asarray(hh) / H, 0, 1)
        return r0 * (1 - 0.92 * f ** 1.2) * (1 + 0.30 * np.exp(-np.asarray(hh) / (2.2 * r0 + 0.12))) + 0.006

    # parasols: at intervals up the upper stem a whorl of ribs webbed into one thin
    # translucent membrane, a shallow funnel at the stem (it drains mist-drip inward) that
    # bows down toward its rim. This is the plant's only leaf. Low gravity and slow dense
    # air let a sheet metres across stand on a dozen ribs. Old ones tear along the ribs,
    # brown from the rim and at last hang shut against the stem.
    whorls = []
    crown0 = {"mature": rng.uniform(0.40, 0.55), "old": rng.uniform(0.55, 0.70), "pole": rng.uniform(0.45, 0.6),
              "young": rng.uniform(0.2, 0.35), "dead": rng.uniform(0.4, 0.7)}[kind]
    Rmax = {"mature": 0.085, "old": 0.08, "pole": 0.09, "young": 0.13, "dead": 0.07}[kind] * H * rng.uniform(0.85, 1.15)
    crown_nodes = [(ni, hn) for ni, hn in enumerate(nodes) if crown0 <= hn / H <= 0.965]
    gap = 0
    for ni, hn in crown_nodes:
        f = hn / H
        c = (f - crown0) / (1 - crown0)
        if gap > 0:
            gap -= 1
            continue
        gap = int(rng.integers(1, 4))                       # bare nodes between parasols
        dead_p = {"mature": 0.55 * (1 - c) ** 5, "old": 0.3 + 0.4 * (1 - c) ** 2, "pole": 0.4 * (1 - c) ** 5,
                  "young": 0.02, "dead": 1.0}[kind]
        dead = bool(rng.random() < dead_p)
        if kind == "dead" and rng.random() < 0.6:
            continue
        if dead and rng.random() < 0.45:
            continue                                         # long dead: rotted off and fallen
        size = (0.55 + 0.45 * math.sin(math.pi * min(max(c, 0.0), 1.0) ** 0.8)) * rng.uniform(0.6, 1.15)
        if c > 0.85:
            size *= 0.6
        n_ribs = int(rng.integers(9, 16))
        tears = []
        age = float(1.0 if dead else np.clip(0.65 * (1 - c) ** 1.3 + rng.uniform(-0.1, 0.15), 0.0, 0.8))
        for _ in range(int(rng.poisson(0.4 + 3.0 * age))):
            r0_ = int(rng.integers(0, n_ribs))
            tears.append((r0_, int(rng.integers(1, 3 + int(3 * age))), float(rng.uniform(0.15, 0.8))))   # first rib, ribs wide, depth from rim
        whorls.append({
            "h": float(hn), "c": float(c), "R": float(max(Rmax * size, 0.35) * (0.5 if dead else 1.0)), "ribs": n_ribs, "az": float(rng.uniform(0, 6.28)),
            "dead": dead, "age": age, "funnel": float(rng.uniform(0.10, 0.28) * (0.0 if dead else 1.0)),
            "droop": float(rng.uniform(0.2, 0.75) + (rng.uniform(2.2, 4.0) if dead else 0.0)),
            "sag": float(rng.uniform(0.05, 0.14)), "tilt": float(math.radians(rng.uniform(0, 9))), "tilt_az": float(rng.uniform(0, 6.28)),
            "tears": tears, "seed": int(rng.integers(1 << 30)),
        })
    roots = []
    n_roots = int(rng.integers(9, 16))
    for k in range(n_roots):
        roots.append({"az": k * 2 * math.pi / n_roots + rng.uniform(-0.3, 0.3), "h": float(rng.uniform(1.2, 5.0) * r0 + 0.05),
                      "reach": float(rng.uniform(3.0, 7.5) * r0 + 0.15), "r": float(rng.uniform(0.13, 0.26) * r0 + 0.004),
                      "seed": int(rng.integers(1 << 30)), "fork": bool(rng.random() < 0.7)})
    snap = None
    if kind == "dead":
        snap = {"h": float(H * rng.uniform(0.3, 0.9)), "hang": float(rng.uniform(1.5, 7.0) if rng.random() < 0.45 else 0.0), "az": float(rng.uniform(0, 6.28))}
    elif kind == "old" and rng.random() < 0.4:
        snap = {"h": float(H * rng.uniform(0.82, 0.93)), "hang": float(rng.uniform(1.0, 3.0)), "az": float(rng.uniform(0, 6.28))}
    cone = None
    if kind in ("mature", "old", "pole") and not snap and rng.random() < 0.85:
        cone = {"length": float(rng.uniform(0.55, 1.2) * (H / 36.0) ** 0.5), "fat": float(rng.uniform(2.6, 4.0)),
                "ripe": float(rng.random())}
    return {"seed": seed, "kind": kind, "H": float(H), "r0": float(r0), "axis": axis, "step": step, "nodes": nodes,
            "radius": radius, "whorls": whorls, "roots": roots, "snap": snap, "cone": cone,
            "ribs": int(rng.integers(10, 15)), "twist": float(rng.uniform(-0.12, 0.12)),
            "base_age": {"mature": 0.35, "old": 0.62, "dead": 1.0, "young": 0.05, "pole": 0.25}[kind],
            "rnd": float(rng.random())}


def axis_at(sk, hh):
    """Point and unit tangent on the axis at arc height hh (array)."""
    hh = np.atleast_1d(np.asarray(hh, float))
    i = np.clip(hh / sk["step"], 0, len(sk["axis"]) - 1.001)
    i0 = np.floor(i).astype(int); t = (i - i0)[:, None]
    p = sk["axis"][i0] * (1 - t) + sk["axis"][i0 + 1] * t
    d = sk["axis"][i0 + 1] - sk["axis"][i0]
    return p, d / np.linalg.norm(d, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- meshing a stalk
def mesh_stalk(sk, lod):
    m = Mesh()
    rng = np.random.default_rng(sk["seed"] + 77)
    H, r0, nodes = sk["H"], sk["r0"], sk["nodes"]
    top = sk["snap"]["h"] if sk["snap"] else H
    dead = sk["kind"] == "dead"
    # ---- stem rings
    if lod == 0:
        hs = [np.arange(0, top, 0.12)]
        for hn in nodes[nodes < top]:
            hs.append(hn + np.array([-0.07, -0.035, -0.014, 0.0, 0.014, 0.04, 0.085]))
        hs.append(np.array([0.02, 0.05, 0.1, 0.18, 0.3]) * (r0 / 0.16))
        around = sk["ribs"] * 4
    elif lod == 1:
        hs = [np.arange(0, top, 0.55), nodes[nodes < top][::2]]
        around = 14
    else:
        hs = [np.linspace(0, top, max(6, int(top / 3.2)))]
        around = 6
    hs = np.unique(np.clip(np.concatenate(hs + [[0.0, top]]), 0, top))
    hs = hs[np.concatenate([[True], np.diff(hs) > 0.004])]
    pts, _ = axis_at(sk, hs)
    rad = sk["radius"](hs)
    nd = hs[:, None] - nodes[None, :]
    k = np.argmin(np.abs(nd), axis=1)
    ndist = nd[np.arange(len(hs)), k]
    if lod < 2:
        rad = rad * (1 + 0.07 * np.exp(-(ndist / 0.022) ** 2) - 0.03 * np.exp(-((ndist + 0.06) / 0.05) ** 2))
    squash = 1.0
    noise = None
    if lod == 0:
        # walls are never perfect: slow bulges, and dents on old stems
        a = np.linspace(0, 2 * np.pi, around, endpoint=False)
        noise = 1 + 0.03 * np.sin(a[None, :] * 2 + hs[:, None] * 0.9 + sk["rnd"] * 6) + 0.015 * np.sin(a[None, :] * 5 - hs[:, None] * 2.3)
        if sk["kind"] in ("old", "dead"):
            noise = noise - 0.10 * np.clip(np.sin(a[None, :] * 1 + hs[:, None] * 0.35 + 2.0), 0.6, 1.0) + 0.06
    if dead:
        squash = 0.72
    ribs = sk["ribs"] if lod == 0 else 0
    p, n, uv, tri, ring = F.tube(pts, rad, around=around, ribs=ribs, rib_depth=0.17 if lod == 0 else 0.0,
                                 twist=sk["twist"], squash=squash, squash_dir=(1, 0, 0), radial_noise=noise,
                                 cap_end=True)
    hf = hs[ring] / H
    age = np.clip(sk["base_age"] + 0.35 * (1 - hf) ** 2 - 0.25 * hf, 0, 1)
    s0 = np.stack([age, hf, np.full(len(p), F.STEM), np.full(len(p), sk["rnd"])], 1)
    s1 = np.stack([ndist[ring], rad[ring], np.full(len(p), float(sk["ribs"])), hf ** 2], 1)
    m.add(p, n, uv, s0, s1, tri)

    # ---- the broken top hanging from its hinge
    if sk["snap"] and sk["snap"]["hang"] > 0.2 and lod < 2:
        sn = sk["snap"]
        base, tan = axis_at(sk, [top])
        base = base[0]
        side = np.array([math.cos(sn["az"]), 0.0, math.sin(sn["az"])])
        nseg = 14 if lod == 0 else 8
        t = np.linspace(0, 1, nseg)
        r_top = float(sk["radius"](top))
        hang = base[None] + side[None] * (r_top * 2.2 * np.sin(np.minimum(t * 3, 1) * math.pi / 2))[:, None] \
            + np.array([0, -1.0, 0])[None] * (sn["hang"] * t ** 1.2)[:, None] \
            + side[None] * (0.25 * np.sin(t * 5 + 1.0) * t)[:, None]
        hang[0] = base
        rr = r_top * (1 - 0.5 * t)
        p, n, uv, tri, ring = F.tube(hang, rr, around=14 if lod == 0 else 6, squash=0.45, squash_dir=side, cap_end=True, v0=top)
        s0 = np.stack([np.ones(len(p)), np.full(len(p), top / H), np.full(len(p), F.STEM), np.full(len(p), sk["rnd"])], 1)
        s1 = np.stack([np.full(len(p), 0.3), rr[ring], np.zeros(len(p)), np.full(len(p), (top / H) ** 2)], 1)
        m.add(p, n, uv, s0, s1, tri)
        if lod == 0:
            # fibres torn out at the break
            for _ in range(9):
                az = rng.uniform(0, 6.28)
                st = base + np.array([math.cos(az), 0, math.sin(az)]) * r_top * 0.8
                c = F.droop_curve(st, [math.cos(az) * 0.5, 0.9, math.sin(az) * 0.5], rng.uniform(0.25, 1.1), 8, 0.12, rng)
                pp, nn, uu, tt, fr = F.ribbon(c, 0.012 * (1 - 0.6 * np.linspace(0, 1, 8)), [math.cos(az), 0, math.sin(az)], fold=0.0, cols=2)
                m.add(pp, nn, uu, np.array([1.0, top / H, F.FIBRE, rng.random()], np.float32),
                      np.stack([np.zeros(len(pp)), np.full(len(pp), 0.01), fr, np.full(len(pp), (top / H) ** 2)], 1), tt)

    # ---- sheaths: a toothed papery collar at the nodes that still have one
    if lod < 2:
        s_around = 26 if lod == 0 else 8
        every = 1 if lod == 0 else 2
        for ni, hn in enumerate(nodes[1:], 1):
            if hn >= top - 0.05 or ni % every:
                continue
            f = hn / H
            # old nodes low on the stem have shed theirs (they lie on the ground below)
            keep_p = np.clip(0.12 + 1.6 * (f - 0.25) - 0.5 * (sk["base_age"] - 0.3), 0.06, 1.0)
            if sk["kind"] == "young":
                keep_p = 1.0
            if rng.random() > keep_p:
                continue
            r = float(sk["radius"](hn)) * 1.05
            length = (1.25 * r + 0.02) * rng.uniform(0.7, 1.35)
            c, tan = axis_at(sk, [hn, hn + length * 0.5, hn + length])
            a = np.linspace(0, 2 * np.pi, s_around, endpoint=False)
            teeth = int(rng.integers(9, 15))
            ragged = rng.random(s_around)
            sh_age = float(np.clip(sk["base_age"] + 0.5 * (1 - f) + rng.uniform(-0.15, 0.25), 0, 1))
            T, N, B = F.frames(c)
            rings = []
            for j, (flare, lift) in enumerate(((1.0, 0.0), (1.02 + 0.04 * sh_age, 0.5), (1.04 + 0.16 * sh_age, 1.0))):
                rr = r * flare * (1 + (0.03 * np.sin(a * teeth) if j == 2 else np.zeros(s_around)))
                hh = np.zeros(s_around)
                if j == 2 and lod == 0:
                    tooth = 0.5 + 0.5 * np.cos(a * teeth)
                    hh = length * (0.45 * tooth ** 3 - 0.45 * (ragged > 0.7) * sh_age - 0.1)
                ring_p = c[j][None] + (np.cos(a)[:, None] * N[j][None] + np.sin(a)[:, None] * B[j][None]) * rr[:, None] + T[j][None] * hh[:, None]
                rings.append(ring_p)
            P = np.array(rings)
            P = np.concatenate([P, P[:, :1]], 1)
            w = s_around + 1
            radial = P - c[:, None, :]
            Nn = radial / np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-9)
            i = (np.arange(2)[:, None] * w + np.arange(s_around)[None, :]).reshape(-1)
            tri = np.stack([i, i + 1, i + w, i + 1, i + w + 1, i + w], 1).reshape(-1, 3)
            uvv = np.stack([np.broadcast_to(np.linspace(0, 1, w), (3, w)), np.broadcast_to(np.array([0, 0.5, 1.0])[:, None], (3, w))], -1)
            kk = 3 * w
            m.add(P.reshape(-1, 3), Nn.reshape(-1, 3), uvv.reshape(-1, 2),
                  np.array([sh_age, f, F.SHEATH, rng.random()], np.float32),
                  np.stack([np.repeat([0.0, 0.5, 1.0], w) * length, np.full(kk, r), np.repeat([0.0, 0.5, 1.0], w), np.full(kk, f * f)], 1), tri)

    # ---- parasols
    for wi, wh in enumerate(sk["whorls"]):
        if wh["h"] >= top - 0.02:
            continue
        wrng = np.random.default_rng(wh["seed"])
        base, tan = axis_at(sk, [wh["h"]])
        base = base[0]; tan = tan[0]
        r_stem = float(sk["radius"](wh["h"]))
        f = wh["h"] / H
        nrib = wh["ribs"]
        per_rib = {0: 6, 1: 4, 2: 2}[lod]
        na = nrib * per_rib
        nr = {0: 11, 1: 7, 2: 4}[lod]
        th = np.linspace(0, 2 * np.pi, na + 1)
        rr = np.linspace(0, 1, nr)
        TH, RR = np.meshgrid(th, rr)
        ribpos = (TH / (2 * np.pi) * nrib) % 1.0
        between = 1 - np.abs(2 * ribpos - 1)                  # 0 on a rib, 1 midway between ribs
        Rw = wh["R"]
        # the rim scallops in between the ribs; the membrane sags between them
        rad = r_stem * 0.9 + (Rw - r_stem * 0.9) * RR * (1 - 0.07 * between ** 1.5 * RR ** 2)
        lop = 1 + (0.10 * np.sin(TH + wh["seed"] % 5) + 0.06 * np.sin(TH * 2 + wh["seed"] % 7) + 0.03 * np.sin(TH * 5 + wh["seed"] % 3)) * RR
        rad = rad * lop
        y = wh["funnel"] * Rw * (RR - RR ** 2 * 0.2) - wh["droop"] * Rw * RR ** 2.2 - wh["sag"] * Rw * between ** 1.3 * RR ** 1.5
        if lod == 0:
            y = y + 0.012 * Rw * np.sin(RR * 21.0 + TH * 5.0) * RR        # the sheet is never flat
        # holes: sectors torn out along the ribs
        alive = np.ones(TH.shape, bool)
        rib_index = np.floor(TH / (2 * np.pi) * nrib + 1e-6).astype(int) % nrib
        for (r_first, wide, depth) in wh["tears"]:
            in_sector = ((rib_index - r_first) % nrib) < wide
            alive &= ~(in_sector & (RR > 1 - depth))
        # frame: the parasol stands across the stem, a little off true
        ta = wh["tilt_az"]; tl = wh["tilt"]
        axis_w = tan + np.array([math.cos(ta), 0.0, math.sin(ta)]) * math.tan(tl)
        axis_w /= np.linalg.norm(axis_w)
        ex = np.cross(axis_w, [0.0, 0.0, 1.0]); ex /= max(np.linalg.norm(ex), 1e-9)
        ez = np.cross(ex, axis_w)
        ang = TH + wh["az"]
        P = base[None, None, :] + axis_w[None, None, :] * y[..., None] \
            + (np.cos(ang)[..., None] * ex[None, None, :] + np.sin(ang)[..., None] * ez[None, None, :]) * rad[..., None]
        dU = np.gradient(P, axis=1); dV = np.gradient(P, axis=0)
        Nn = np.cross(dU, dV); Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
        flip = np.einsum("ijk,k->ij", Nn, axis_w) < 0
        Nn[flip] *= -1
        w = na + 1
        i = (np.arange(nr - 1)[:, None] * w + np.arange(na)[None, :])
        cell_ok = (alive[:-1, :-1] & alive[1:, :-1] & alive[:-1, 1:] & alive[1:, 1:]).reshape(-1)
        i = i.reshape(-1)[cell_ok]
        tri = np.stack([i, i + 1, i + w, i + 1, i + w + 1, i + w], 1).reshape(-1, 3)
        kk = nr * w
        uvv = np.stack([(TH / (2 * np.pi) * nrib).reshape(-1), RR.reshape(-1)], 1)
        s0 = np.stack([np.clip(wh["age"] + 0.2 * RR.reshape(-1) ** 2, 0, 1), np.full(kk, f), np.full(kk, F.BLADE), np.full(kk, wrng.random())], 1)
        s1 = np.stack([RR.reshape(-1) * Rw, np.full(kk, Rw), RR.reshape(-1), np.full(kk, f * f)], 1)
        m.add(P.reshape(-1, 3), Nn.reshape(-1, 3), uvv, s0, s1, tri)
        # the ribs themselves, under the membrane
        if lod == 0:
            for rb in range(nrib):
                a_r = wh["az"] + rb * 2 * np.pi / nrib
                t = np.linspace(0, 1, 9)
                rad_r = r_stem * 0.9 + (Rw - r_stem * 0.9) * t
                y_r = wh["funnel"] * Rw * (t - t ** 2 * 0.2) - wh["droop"] * Rw * t ** 2.2 - 0.012
                pts = base[None] + axis_w[None] * y_r[:, None] + (math.cos(a_r) * ex + math.sin(a_r) * ez)[None] * rad_r[:, None]
                rr_ = (0.012 + 0.004 * Rw) * (1 - 0.75 * t)
                p, n, uv, tri2, ring = F.tube(pts, rr_, around=4, cap_end=False)
                m.add(p, n, uv, np.stack([np.full(len(p), min(1.0, wh["age"] + 0.2)), np.full(len(p), f), np.full(len(p), F.FIBRE), np.full(len(p), wrng.random())], 1),
                      np.stack([t[ring] * Rw, rr_[ring], t[ring], np.full(len(p), f * f)], 1), tri2)

    # ---- the spore cone at the tip
    if sk["cone"] and lod < 2:
        cn = sk["cone"]
        tip, tan = axis_at(sk, [H - 0.02])
        tip = tip[0]; tan = tan[0]
        nseg = 16 if lod == 0 else 6
        t = np.linspace(0, 1, nseg)
        cpts = tip[None] + tan[None] * (cn["length"] * t)[:, None]
        r_tip = float(sk["radius"](H))
        prof = r_tip * (1 + (cn["fat"] - 1) * np.sin(np.pi * np.clip(t * 1.08, 0, 1)) ** 0.7) * (1 - 0.9 * t ** 4)
        p, n, uv, tri, ring = F.tube(cpts, prof, around=14 if lod == 0 else 6, cap_end=True, v0=0.0)
        m.add(p, n, uv, np.stack([np.full(len(p), cn["ripe"]), np.ones(len(p)), np.full(len(p), F.TIP), np.full(len(p), sk["rnd"])], 1),
              np.stack([t[ring] * cn["length"], prof[ring], t[ring], np.ones(len(p))], 1), tri)

    # ---- holdfast: fingers gripping the rock
    if lod < 2:
        for rt in sk["roots"]:
            rr_rng = np.random.default_rng(rt["seed"])
            nseg = 12 if lod == 0 else 5
            t = np.linspace(0, 1, nseg)
            out = np.array([math.cos(rt["az"]), 0.0, math.sin(rt["az"])])
            side = np.array([-out[2], 0.0, out[0]])
            wig = rr_rng.uniform(-1, 1) * 0.3
            arch = rr_rng.uniform(0.0, 0.45)
            path = (out[None] * (float(sk["radius"](rt["h"])) * 0.6 + rt["reach"] * t ** 0.85)[:, None]
                    + side[None] * (wig * rt["reach"] * np.sin(t * 3.0))[:, None]
                    + np.array([0, 1.0, 0])[None] * (rt["h"] * (1 - t ** 1.6) * (1 + arch * np.sin(t * 3.1)) + 0.5 * rt["r"] - (0.2 + rt["r"]) * t ** 3)[:, None])
            rad = rt["r"] * (1 - 0.62 * t) * (1 + 0.22 * np.sin(t * 11 + rt["az"]) + 0.12 * np.sin(t * 29 + 2 * rt["az"]))
            p, n, uv, tri, ring = F.tube(path, rad, around=9 if lod == 0 else 5, cap_end=True)
            m.add(p, n, uv, np.array([min(1.0, sk["base_age"] + 0.45), 0.0, F.ROOT, rr_rng.random()], np.float32),
                  np.stack([np.zeros(len(p)), rad[ring], t[ring], np.zeros(len(p))], 1), tri)
            if rt["fork"] and lod == 0:
                j = nseg // 2
                d = path[j + 1] - path[j]; d /= np.linalg.norm(d)
                d2 = d + side * (0.8 if wig > 0 else -0.8); d2[1] -= 0.25; d2 /= np.linalg.norm(d2)
                tt = np.linspace(0, 1, 7)
                fork = path[j][None] + d2[None] * (rt["reach"] * 0.45 * tt)[:, None] + np.array([0, -1.0, 0])[None] * (0.12 * tt ** 2)[:, None]
                frad = rad[j] * 0.7 * (1 - 0.7 * tt)
                p, n, uv, tri, ring = F.tube(fork, frad, around=7, cap_end=True)
                m.add(p, n, uv, np.array([min(1.0, sk["base_age"] + 0.45), 0.0, F.ROOT, rr_rng.random()], np.float32),
                      np.stack([np.zeros(len(p)), frad[ring], tt[ring], np.zeros(len(p))], 1), tri)
    return m


# ----------------------------------------------------------------------------- young spears
def mesh_spear(seed, height):
    """A shoot before it unfurls: a tapered spear wrapped in overlapping pointed sheaths."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    r0 = height * rng.uniform(0.028, 0.045) + 0.004
    n = 14
    t = np.linspace(0, 1, n)
    bend = rng.uniform(-0.12, 0.12, 2) * height
    pts = np.stack([bend[0] * t ** 2, height * t, bend[1] * t ** 2], 1)
    rad = r0 * (1 - 0.93 * t ** 1.6) * (1 + 0.12 * np.sin(t * 18.0))
    p, nn, uv, tri, ring = F.tube(pts, rad, around=10, cap_end=True)
    age = rng.uniform(0.0, 0.2)
    m.add(p, nn, uv, np.stack([np.full(len(p), age), t[ring], np.full(len(p), F.TIP), np.full(len(p), rng.random())], 1),
          np.stack([np.full(len(p), 0.2), rad[ring], np.zeros(len(p)), t[ring] ** 2], 1), tri)
    az = rng.uniform(0, 6.28)
    for k in range(int(rng.integers(3, 7))):
        f = (k + 0.3) / 7.0
        az += GOLDEN
        base = pts[int(f * (n - 1))]
        out = np.array([math.cos(az), 0, math.sin(az)])
        L = height * rng.uniform(0.18, 0.3)
        c = base[None] + out[None] * (rad[int(f * (n - 1))] * (1.0 + 0.5 * np.linspace(0, 1, 6) ** 2))[:, None] + np.array([0, 1.0, 0])[None] * (L * np.linspace(0, 1, 6))[:, None]
        w = rad[int(f * (n - 1))] * 2.6 * np.sin(np.pi * np.linspace(0.12, 1, 6) ** 0.8)
        p, nn, uv, tri, fr = F.ribbon(c, w, out, fold=0.9, cols=3)
        m.add(p, nn, uv, np.array([age + 0.35, f, F.SHEATH, rng.random()], np.float32),
              np.stack([fr * L, np.full(len(p), r0), fr, np.full(len(p), f * f)], 1), tri)
    return m


# ----------------------------------------------------------------------------- small flora and litter
def mesh_moss_tuft(seed, n_leaf=90):
    """A cushion of pointed leaflets: gives the moss carpet a real edge against the light."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    R = 0.022
    for _ in range(n_leaf):
        a = rng.uniform(0, 6.28); rr = R * math.sqrt(rng.random())
        base = np.array([rr * math.cos(a), -0.003, rr * math.sin(a)])
        lean = rr / R
        d = np.array([math.cos(a) * lean * 0.9, 1.0, math.sin(a) * lean * 0.9]); d /= np.linalg.norm(d)
        L = rng.uniform(0.008, 0.02) * (1.2 - 0.5 * lean)
        t = np.linspace(0, 1, 3)
        c = base[None] + d[None] * (L * t)[:, None] + np.array([math.cos(a), 0, math.sin(a)])[None] * (0.3 * L * t ** 2)[:, None]
        w = 0.0022 * np.array([1.0, 0.75, 0.08])
        p, n, uv, tri, fr = F.ribbon(c, w, [math.cos(a + 1.3), 0.2, math.sin(a + 1.3)], fold=0.0, cols=2)
        m.add(p, n, uv, np.array([rng.uniform(0, 1), 0, F.BLADE, rng.random()], np.float32),
              np.stack([fr * L, np.full(len(p), 0.003), fr, np.zeros(len(p))], 1), tri)
    # spore stalks: hair-thin, each with a bead
    for _ in range(int(rng.integers(0, 4))):
        a = rng.uniform(0, 6.28); rr = R * 0.7 * math.sqrt(rng.random())
        base = np.array([rr * math.cos(a), 0, rr * math.sin(a)])
        L = rng.uniform(0.015, 0.04)
        t = np.linspace(0, 1, 5)
        lean = rng.uniform(-0.3, 0.3, 2)
        c = base[None] + np.stack([lean[0] * L * t ** 2, L * t, lean[1] * L * t ** 2], 1)
        rad = np.array([0.0004, 0.00035, 0.00035, 0.0008, 0.0012])
        p, n, uv, tri, ring = F.tube(c, rad, around=4, cap_end=True)
        m.add(p, n, uv, np.array([0.8, 1.0, F.FIBRE, rng.random()], np.float32),
              np.stack([np.zeros(len(p)), rad[ring], t[ring], np.zeros(len(p))], 1), tri)
    return m


def mesh_cup(seed):
    """A cluster of goblet growths: hollow trumpets a finger-joint tall, on rot and wet rock."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    for _ in range(int(rng.integers(3, 9))):
        a = rng.uniform(0, 6.28); rr = 0.03 * math.sqrt(rng.random())
        base = np.array([rr * math.cos(a), -0.002, rr * math.sin(a)])
        Hc = rng.uniform(0.008, 0.028); Rc = Hc * rng.uniform(0.35, 0.6)
        t = np.linspace(0, 1, 7)
        lean = rng.uniform(-0.25, 0.25, 2)
        c = base[None] + np.stack([lean[0] * Hc * t, Hc * t, lean[1] * Hc * t], 1)
        rad = Rc * (0.22 + 0.78 * t ** 2.4) * (1 + 0.08 * np.sin(t * 9))
        around = 10
        p, n, uv, tri, ring = F.tube(c, rad, around=around, cap_end=False)
        s0 = np.stack([np.full(len(p), rng.uniform(0, 1)), t[ring], np.full(len(p), F.CUP), np.full(len(p), rng.random())], 1)
        m.add(p, n, uv, s0, np.stack([np.zeros(len(p)), rad[ring], t[ring], np.zeros(len(p))], 1), tri)
        # the inside of the cup: a shallower cone, normals pointing in and up
        c2 = c[::-1].copy(); c2[:, 1] = c[-1, 1] - (Hc * 0.55) * np.linspace(0, 1, 7)
        rad2 = rad[::-1] * 0.9 * (1 - 0.92 * np.linspace(0, 1, 7) ** 1.2)
        p, n, uv, tri, ring = F.tube(c2, np.maximum(rad2, 1e-4), around=around, cap_end=True)
        s0 = np.stack([np.full(len(p), rng.uniform(0, 1)), np.ones(len(p)), np.full(len(p), F.CUP), np.full(len(p), rng.random())], 1)
        m.add(p, -n, uv, s0, np.stack([np.ones(len(p)), np.maximum(rad2, 1e-4)[ring], np.ones(len(p)), np.zeros(len(p))], 1), tri[:, ::-1])
    return m


def mesh_shelf(seed):
    """Bracket growths: stacked half-plates with banded upper faces, on standing and fallen stems.
    Local +Z is out of the host surface, +Y up."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    for k in range(int(rng.integers(1, 5))):
        R = rng.uniform(0.03, 0.11); y = k * rng.uniform(0.02, 0.05) + rng.uniform(-0.01, 0.01)
        x0 = rng.uniform(-0.05, 0.05)
        na, nr = 14, 5
        a = np.linspace(0, np.pi, na); r = np.linspace(0, 1, nr)
        A, Rr = np.meshgrid(a, r)
        lobes = 1 + 0.12 * np.sin(A * rng.integers(3, 7) + rng.uniform(0, 6))
        X = x0 + np.cos(A) * Rr * R * lobes; Zc = np.sin(A) * Rr * R * lobes * rng.uniform(0.7, 1.1)
        thick = R * 0.22
        for sign in (1.0, -1.0):
            Y = y + sign * thick * 0.5 * (1 - Rr ** 2) + 0.25 * R * Rr ** 2 * (1 if sign > 0 else 0.6) - 0.1 * R * Rr
            P = np.stack([X, Y, Zc], -1)
            dU = np.gradient(P, axis=1); dV = np.gradient(P, axis=0)
            N = np.cross(dU, dV); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
            N[N[..., 1] * sign < 0] *= -1
            i = (np.arange(nr - 1)[:, None] * na + np.arange(na - 1)[None, :]).reshape(-1)
            tri = np.stack([i, i + 1, i + na, i + 1, i + na + 1, i + na], 1).reshape(-1, 3)
            if sign < 0:
                tri = tri[:, ::-1]
            s0 = np.stack([np.full(P.size // 3, rng.uniform(0, 1)), Rr.reshape(-1), np.full(P.size // 3, F.SHELF), np.full(P.size // 3, rng.random())], 1)
            s1 = np.stack([Rr.reshape(-1) * R, np.full(P.size // 3, R), np.full(P.size // 3, 0.5 + 0.5 * sign), np.zeros(P.size // 3)], 1)
            m.add(P.reshape(-1, 3), N.reshape(-1, 3), np.stack([A / np.pi, Rr], -1).reshape(-1, 2), s0, s1, tri)
    return m


def mesh_litter_strap(seed):
    """A shed blade lying on the ground: a curled, twisted strap."""
    rng = np.random.default_rng(seed)
    L = rng.uniform(0.25, 1.1); w0 = rng.uniform(0.03, 0.08)
    n = 12
    t = np.linspace(0, 1, n)
    curl = rng.uniform(-2.5, 2.5)
    ang = curl * t + 0.5 * np.sin(t * 7 + rng.uniform(0, 6))
    x = np.cumsum(np.cos(ang)) * L / n; z = np.cumsum(np.sin(ang)) * L / n
    y = 0.004 + 0.02 * np.abs(np.sin(t * rng.uniform(4, 11) + rng.uniform(0, 6))) * rng.uniform(0.2, 1.4)
    c = np.stack([x - x.mean(), y, z - z.mean()], 1)
    width = w0 * (np.sin(np.pi * np.clip(t, 0.05, 0.97)) ** 0.5)
    x3 = np.linspace(-1, 1, 3)
    wave = (x3[None, :] * np.sin(t[:, None] * rng.uniform(3, 9) + rng.uniform(0, 6))) * w0 * 0.3
    p, nn, uv, tri, fr = F.ribbon(c, width, [0, 1, 0], fold=0.3, cols=3, wave=wave)
    m = Mesh()
    m.add(p, nn, uv, np.array([rng.uniform(0.75, 1.0), 0, F.BLADE, rng.random()], np.float32),
          np.stack([fr * L, np.full(len(p), w0), fr, np.zeros(len(p))], 1), tri)
    return m


def mesh_litter_scrap(seed):
    """A shed sheath: a curled papery scrap."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    R = rng.uniform(0.02, 0.07); L = rng.uniform(0.04, 0.14)
    arc = rng.uniform(1.2, 4.5)
    na, nl = 9, 4
    a = np.linspace(-arc / 2, arc / 2, na); l = np.linspace(0, 1, nl)
    A, Lv = np.meshgrid(a, l)
    rr = R * (1 + 0.25 * Lv)
    P = np.stack([np.sin(A) * rr, R * 0.95 - np.cos(A) * rr + 0.003, (Lv - 0.5) * L + 0.01 * np.sin(A * 3)], -1)
    tilt = rng.uniform(-0.5, 0.5)
    P = np.stack([P[..., 0], P[..., 1] + tilt * P[..., 2] * 0.3, P[..., 2]], -1)
    P[..., 1] = np.maximum(P[..., 1], 0.002)
    dU = np.gradient(P, axis=1); dV = np.gradient(P, axis=0)
    N = np.cross(dV, dU); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    i = (np.arange(nl - 1)[:, None] * na + np.arange(na - 1)[None, :]).reshape(-1)
    tri = np.stack([i, i + 1, i + na, i + 1, i + na + 1, i + na], 1).reshape(-1, 3)
    k = P.size // 3
    m.add(P.reshape(-1, 3), N.reshape(-1, 3), np.stack([A / arc + 0.5, Lv], -1).reshape(-1, 2),
          np.array([rng.uniform(0.7, 1.0), 0, F.SHEATH, rng.random()], np.float32),
          np.stack([Lv.reshape(-1) * L, np.full(k, R), Lv.reshape(-1), np.zeros(k)], 1), tri)
    return m


def mesh_litter_ring(seed):
    """A rotted-out node: a short broken hoop of stem wall."""
    rng = np.random.default_rng(seed)
    R = rng.uniform(0.04, 0.12)
    arc = rng.uniform(2.0, 6.0)
    n = 14
    a = np.linspace(0, arc, n)
    pts = np.stack([np.cos(a) * R, np.full(n, R * 0.25) + 0.01 * np.sin(a * 3), np.sin(a) * R * rng.uniform(0.6, 1.0)], 1)
    rad = R * 0.2 * (1 + 0.3 * np.sin(a * 5 + rng.uniform(0, 6)))
    p, nn, uv, tri, ring = F.tube(pts, rad, around=7, squash=0.5, cap_end=True, cap_start=True)
    m = Mesh()
    m.add(p, nn, uv, np.array([1.0, 0, F.STEM, rng.random()], np.float32),
          np.stack([np.full(len(p), 0.5), rad[ring], np.zeros(len(p)), np.zeros(len(p))], 1), tri)
    return m


def mesh_fibre_bundle(seed):
    """What is left of a stalk on the ground after the wall has gone: a sheaf of pale fibres."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    L = rng.uniform(0.3, 0.9)
    for _ in range(int(rng.integers(9, 20))):
        n = 7
        t = np.linspace(-0.5, 0.5, n)
        off = rng.uniform(-0.03, 0.03, 2)
        bow = rng.uniform(-0.06, 0.06)
        c = np.stack([t * L * rng.uniform(0.6, 1.0) + off[0], 0.004 + 0.012 * rng.random() + 0.02 * rng.random() * (0.25 - t * t),
                      off[1] + bow * (0.25 - t * t) * 4 + 0.02 * np.sin(t * 9 + rng.uniform(0, 6))], 1)
        p, nn, uv, tri, fr = F.ribbon(c, np.full(n, rng.uniform(0.003, 0.008)), [0, 1, 0], fold=0.0, cols=2)
        m.add(p, nn, uv, np.array([rng.uniform(0.8, 1.0), 0, F.FIBRE, rng.random()], np.float32),
              np.stack([fr * L, np.full(len(p), 0.005), fr, np.zeros(len(p))], 1), tri)
    return m


# ----------------------------------------------------------------------------- main
STALK_VARIANTS = [("mature", 7), ("pole", 5), ("old", 3), ("dead", 6), ("young", 5)]


def main():
    t0 = time.time()
    pack = Pack(FILM / "geo" / "flora.bin", rel="geo/flora.bin")
    protos = {"stalks": [], "geometry": {}, "small": {}}
    seed = 1000
    for kind, count in STALK_VARIANTS:
        for v in range(count):
            seed += 1
            sk = grow_stalk(seed, kind)
            rec = {"name": f"{kind}{v}", "kind": kind, "H": sk["H"], "r0": sk["r0"], "lods": []}
            for lod in (0, 1, 2):
                mm = mesh_stalk(sk, lod)
                gname = f"stalk_{kind}{v}_l{lod}"
                protos["geometry"][gname] = mm.pack(pack)
                rec["lods"].append({"geometry": gname, "triangles": mm.triangles})
            # reach of the crown, for spacing rules
            rec["root_reach"] = float(max([r["reach"] + r["r"] for r in sk["roots"]] + [0.3]) + sk["r0"])
            rec["crown_radius"] = float(max([w["R"] for w in sk["whorls"]] + [0.5]))
            protos["stalks"].append(rec)
            print(rec["name"], "H %.1f r0 %.3f" % (sk["H"], sk["r0"]), [l["triangles"] for l in rec["lods"]], flush=True)
    small = {
        "spear": [mesh_spear(2000 + i, h) for i, h in enumerate([0.12, 0.2, 0.33, 0.5, 0.8, 1.3, 2.1, 3.2])],
        "tuft": [mesh_moss_tuft(2100 + i) for i in range(6)],
        "cup": [mesh_cup(2200 + i) for i in range(6)],
        "shelf": [mesh_shelf(2300 + i) for i in range(6)],
        "strap": [mesh_litter_strap(2400 + i) for i in range(8)],
        "scrap": [mesh_litter_scrap(2500 + i) for i in range(8)],
        "ring": [mesh_litter_ring(2600 + i) for i in range(4)],
        "fibre": [mesh_fibre_bundle(2700 + i) for i in range(5)],
    }
    for kind, meshes in small.items():
        protos["small"][kind] = []
        for i, mm in enumerate(meshes):
            gname = f"{kind}{i}"
            protos["geometry"][gname] = mm.pack(pack)
            protos["small"][kind].append({"geometry": gname, "triangles": mm.triangles})
        print(kind, [mm.triangles for mm in meshes])
    import rocks
    r = rocks.load(pack)
    for pr in r["prototypes"]:
        protos["geometry"][pr["geometry"]] = pr.pop("record")
    protos["rocks"] = r
    print("rocks", [(pr["geometry"], pr["triangles"]) for pr in r["prototypes"]])
    pack.close()
    write_json(GEN / "flora_protos.json", protos)
    print("flora.bin %.1f MB in %.0f s" % (pack.offset / 1e6, time.time() - t0))


if __name__ == "__main__":
    main()
