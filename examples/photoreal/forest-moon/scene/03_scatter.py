"""Step 3: decide where everything grows, falls and lies.

Rules, not hand placement:
  - Stalks are clonal: a genet sends up stems from its holdfast mat, so they stand in
    clumps that share a colour drift and an age. Clumps avoid standing water, heat and
    mineral crust, crowd the moist lobes of the lava, and compete: no stem inside
    another's base. Along the margin of the travertine fan the hot, silica-laden runoff
    has killed them where they stood: a fringe of bleached snags.
  - Young stems and spears come up at the edge of their own clump.
  - Dead stalks fall. Each fallen one is laid along the real ground (and over whatever
    fell before it), flattened and broken according to how long it has lain.
  - Small things follow the surface they live on: moss tufts on the moss mask, cups and
    brackets on dead stalks and wet rock, shed sheaths, branchlets and fibre under the
    stems that dropped them, pumice in the hollows.
  - Level of detail follows the camera's take: full meshes near it, light ones far.

Step 3a (--stalks): stalk and fallen-stalk positions -> generated/stalks.npz, read by
01_terrain.py for holdfast mounds and litter aprons. Step 3b (after the terrain is
meshed): everything that sits on the final ground -> generated/flora.json,
generated/film/geo/inst.bin, generated/film/geo/fallen.bin.
  python scene/03_scatter.py --stalks
  python scene/03_scatter.py
"""
import json
import math
import sys
import time

import numpy as np

from common import FILM, GEN, Pack, fbm2, hash01, quat_axis_angle, quat_from_to, quat_mul, smoothstep, write_json
import camera as C
import flora_lib as F
import layout as L
import terrain as T

FOREST = (-270.0, 270.0, -430.0, 175.0)     # x0, x1, z0, z1 of the ground stalks are placed on
FAR_RING = (270.0, 1250.0)                  # light far forest out to here (from the origin)


def suitability(x, z):
    """0..1: how well a stalk does here, and how likely it is to have been killed by the
    fan's runoff (from the same fields the ground is drawn with)."""
    e = T.evaluate(x, z, 0.4)
    s = np.ones_like(x)
    s *= 1 - smoothstep(0.3, 0.65, e["thermal"])
    s *= 1 - smoothstep(0.45, 0.8, e["mineral"])
    s *= 1 - np.clip(e["puddle"] + e["chan_water"], 0, 1)
    s *= np.where(np.isnan(e["water"]), 1.0, 0.0)
    s *= 0.5 + 0.5 * smoothstep(-0.1, 0.35, e["lobe"])
    # thinner on the dry upper rise, with openings
    s *= 1 - 0.55 * e["rise"] * smoothstep(0.1, -0.3, fbm2(x / 55.0, z / 55.0, 3, seed=302))
    killed = np.maximum(smoothstep(-1.6, -0.3, e["over"]) * (1 - smoothstep(0.45, 0.8, e["mineral"])),
                        smoothstep(0.12, 0.3, np.maximum(e["thermal"], e["mineral"])))
    return s, killed, e


def place_stalks(protos, take):
    rng = np.random.default_rng(42)
    track = take.track
    x0, x1, z0, z1 = FOREST
    centres = []
    cell = 6.5
    for gx in np.arange(x0, x1, cell):
        for gz in np.arange(z0, z1, cell):
            if rng.random() < 0.85:
                centres.append((gx + rng.uniform(0, cell), gz + rng.uniform(0, cell)))
    centres = np.array(centres)
    fertile = 0.5 + 0.5 * fbm2(centres[:, 0] / 45.0, centres[:, 1] / 45.0, 3, seed=301)
    by_kind = {}
    for i, p in enumerate(protos["stalks"]):
        by_kind.setdefault(p["kind"], []).append(i)
    order_key = {"mature": 0, "old": 0, "dead": 1, "pole": 2, "young": 3}
    cx, cz, ck, cs, cg, co = [], [], [], [], [], []
    for gi, ((gx, gz), fert) in enumerate(zip(centres, fertile)):
        age_class = rng.random()
        n_stems = int(rng.integers(4, 9) + 12 * fert ** 1.5)
        radius = rng.uniform(1.6, 4.4)
        for k in range(n_stems):
            r = radius * abs(rng.normal(0, 0.55)); a = rng.uniform(0, 6.28)
            u = rng.random()
            if u < 0.40 - 0.2 * age_class:
                kind = "mature"
            elif u < 0.70 - 0.2 * age_class:
                kind = "pole"
            elif u < 0.80:
                kind = "old" if age_class > 0.35 else "mature"
            elif u < 0.85:
                kind = "dead" if age_class > 0.4 else "pole"
            else:
                kind = "young"
            if kind == "young":
                r = radius * rng.uniform(0.9, 1.5)
            cx.append(gx + r * math.cos(a)); cz.append(gz + r * math.sin(a)); ck.append(kind)
            cs.append(rng.uniform(0.86, 1.18)); cg.append(gi); co.append(order_key[kind] + rng.random())
    for _ in range(9000):
        kind = str(rng.choice(["pole", "young", "mature", "dead"], p=[0.42, 0.3, 0.22, 0.06]))
        cx.append(rng.uniform(x0, x1)); cz.append(rng.uniform(z0, z1)); ck.append(kind)
        cs.append(rng.uniform(0.8, 1.1)); cg.append(-1); co.append(4 + rng.random())
    order = np.argsort(co)
    sx = np.array(cx)[order]; sz = np.array(cz)[order]; kinds = np.array(ck)[order]
    scale = np.array(cs)[order]; genet = np.array(cg)[order]
    suit = np.empty(len(sx)); killed = np.empty(len(sx))
    for i in range(0, len(sx), 200000):
        suit[i:i + 200000], killed[i:i + 200000], _ = suitability(sx[i:i + 200000], sz[i:i + 200000])
    # the fan's fringe: stems that grew there are dead where they stand
    die = rng.random(len(sx)) < killed * 0.9
    kinds = np.where(die & (kinds != "young"), "dead", kinds)
    suit = np.where(die & (kinds == "young"), 0.0, suit)
    proto = np.array([int(rng.choice(by_kind[k])) for k in kinds])
    r_base = np.array([protos["stalks"][i]["r0"] for i in proto]) * scale
    d_track, s_track = track.distance(sx, sz, stride=4)
    keep = (rng.random(len(sx)) < suit * 1.2) & (sx > x0) & (sx < x1) & (sz > z0) & (sz < z1)
    # the camera needs a way through: nothing rooted within reach of the track
    reach = np.array([protos["stalks"][i]["root_reach"] for i in proto]) * scale
    keep &= d_track > 0.75 + reach
    # and no parasol hangs in the camera's way: low-crowned plants stand back by their crown's reach
    low = np.array([protos["stalks"][i]["kind"] in ("young", "pole", "dead") for i in proto])
    crown = np.array([protos["stalks"][i]["crown_radius"] for i in proto]) * scale
    keep &= ~low | (d_track > 1.0 + crown)
    grid = {}
    out = []
    for i in np.nonzero(keep)[0]:
        x, z, r = sx[i], sz[i], r_base[i]
        key = (int(x // 1.5), int(z // 1.5))
        ok = True
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for (ox, oz, orr) in grid.get((key[0] + dx, key[1] + dz), ()):
                    if (x - ox) ** 2 + (z - oz) ** 2 < (0.25 + 2.2 * (r + orr)) ** 2:
                        ok = False
        if ok:
            grid.setdefault(key, []).append((x, z, r))
            out.append(i)
    out = np.array(out)
    g = genet[out]
    n = len(out)
    hue = np.where(g >= 0, hash01(g, 11) - 0.5, hash01(np.arange(n), 12) - 0.5) + 0.5 * (hash01(np.arange(n), 16) - 0.5)
    age = np.where(g >= 0, (hash01(g, 13) - 0.5) * 0.3, 0.0) + (hash01(np.arange(n), 14) - 0.5) * 0.16
    age = age + 0.25 * killed[out]                       # bleached by the mineral water
    counts = {}
    for k in kinds[out]:
        counts[k] = counts.get(k, 0) + 1
    print("stalks placed:", n, counts)

    # ---- fallen stalks: where dead ones came down
    fallen = []
    stalk_x, stalk_z = sx[out], sz[out]
    d_near, _ = track.distance(stalk_x, stalk_z, stride=4)
    low_s = take.arc(15.0)
    tries = 0
    while len(fallen) < 520 and tries < 20000:
        tries += 1
        near_cam = rng.random() < 0.6
        if near_cam:
            s = rng.uniform(0, track.length); c, tan = track.at(np.array([s]))
            w = rng.normal(0, 9.0)
            px, pz = c[0, 0] - tan[0, 1] * w, c[0, 1] + tan[0, 0] * w
        else:
            px, pz = rng.uniform(-130, 130), rng.uniform(-60, 150)
        length = float(np.clip(rng.lognormal(2.2, 0.55), 2.5, 34.0))
        r0 = float(np.clip(length * rng.uniform(0.006, 0.011) + 0.03, 0.05, 0.30))
        az = rng.uniform(0, 6.28)
        t = np.arange(0, length, 0.25)
        bend = rng.uniform(-0.25, 0.25) / max(length, 4.0)
        ang = az + bend * t
        lx = px + np.cumsum(np.cos(ang)) * 0.25; lz = pz + np.cumsum(np.sin(ang)) * 0.25
        e = T.evaluate(lx, lz, 0.4)
        bad = (e["mineral"] > 0.45) | ~np.isnan(e["water"]) | (e["thermal"] > 0.5)
        if bad.mean() > 0.15 or e["q"].max() > 6.0:
            continue
        dt, st = track.distance(lx, lz, stride=4)
        crossing = dt < 0.75 + r0
        if crossing.any():
            # a log may lie across the route only where the camera rides well above it
            if (st[crossing] < low_s + 3.0).any() or r0 > 0.16 or (st[crossing] > take.arc(take.spring_time) - 4).any():
                continue
        age_state = rng.random()                         # 0 just down .. 1 nearly gone
        fallen.append({"x": lx, "z": lz, "r0": r0, "state": float(age_state), "seed": int(rng.integers(1 << 30)),
                       "near": float(dt.min())})
    print("fallen stalks:", len(fallen), "tries", tries)
    np.savez(GEN / "stalks.npz", x=stalk_x, z=stalk_z, r=r_base[out], proto=proto[out], scale=scale[out],
             genet=g, hue=hue, age=age, yaw=hash01(np.arange(n), 15) * 6.2832)
    np.save(GEN / "fallen.npy", np.array(fallen, dtype=object), allow_pickle=True)


# ----------------------------------------------------------------------------- helpers
def camera_distance(take, x, y, z):
    t = np.arange(0, 60.01, 0.25)
    pos, _ = take.pose(t)
    d = np.full(len(x), 1e9)
    for p in pos:
        d = np.minimum(d, np.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2))
    return d


def ground(x, z, stalks=None, spacing=0.025, normals=True, chunk=150000):
    """Final ground height, unit normal and the mask dict at points."""
    h = np.empty(len(x)); nrm = np.zeros((len(x), 3)); nrm[:, 1] = 1
    masks = {k: np.empty(len(x)) for k in ("moss", "mineral", "thermal", "gravel", "litter", "puddle", "wet", "q")}
    wet = np.zeros(len(x), bool)
    eps = 0.05
    for i in range(0, len(x), chunk):
        xs, zs = x[i:i + chunk], z[i:i + chunk]
        e = T.evaluate(xs, zs, spacing, stalks=stalks)
        h[i:i + chunk] = e["h"]
        for k in masks:
            masks[k][i:i + chunk] = e[k]
        wet[i:i + chunk] = ~np.isnan(e["water"]) & (e["water"] > e["h"])
        if normals:
            hx = T.evaluate(xs + eps, zs, spacing, stalks=stalks)["h"]
            hz = T.evaluate(xs, zs + eps, spacing, stalks=stalks)["h"]
            n = np.stack([-(hx - e["h"]) / eps, np.ones(len(xs)), -(hz - e["h"]) / eps], 1)
            # flatten the finest relief: things rest on the bumps, they do not follow them
            n[:, 0] *= 0.6; n[:, 2] *= 0.6
            nrm[i:i + chunk] = n / np.linalg.norm(n, axis=1, keepdims=True)
    masks["under"] = wet
    return h, nrm, masks


def orient(normal, yaw):
    up = np.tile([0.0, 1.0, 0.0], (len(yaw), 1))
    return quat_mul(quat_from_to(up, normal), quat_axis_angle(up, yaw))


class Instances:
    """Collects instances per prototype geometry and writes one node each."""

    def __init__(self, pack):
        self.pack = pack
        self.rows = {}

    def add(self, geometry, material, pos, quat, scale, it):
        scale = np.asarray(scale, float)
        if scale.ndim == 1:
            scale = np.repeat(scale[:, None], 3, 1)
        r = self.rows.setdefault((geometry, material), [[], [], [], []])
        r[0].append(np.asarray(pos, float)); r[1].append(np.asarray(quat, float)); r[2].append(scale); r[3].append(np.asarray(it, float))

    def nodes(self):
        out, stats = [], {}
        for (geometry, material), r in self.rows.items():
            pos = np.concatenate(r[0])
            if len(pos) == 0:
                continue
            inst = {"attributes": {"TRANSLATION": self.pack.add("vec3", pos), "ROTATION": self.pack.add("vec4", np.concatenate(r[1])),
                                   "SCALE": self.pack.add("vec3", np.concatenate(r[2])), "_IT": self.pack.add("vec4", np.concatenate(r[3]))}}
            out.append({"type": "mesh", "name": f"i_{geometry}", "geometry": geometry, "materials": [material], "instances": inst})
            stats[geometry] = int(len(pos))
        return out, stats


def it_rows(n, seed, hue=0.0, age=0.0):
    idx = np.arange(n)
    return np.stack([np.broadcast_to(hue, (n,)) + (hash01(idx, seed) - 0.5) * 0.2, np.broadcast_to(age, (n,)) + (hash01(idx, seed + 1) - 0.5) * 0.2,
                     hash01(idx, seed + 2), hash01(idx, seed + 3) * 6.2832], 1)


# ----------------------------------------------------------------------------- fallen stalks
def mesh_fallen(log, stalks, occupied, occ_origin, occ_cell, near_lod):
    """One fallen stalk laid on the ground and on whatever lies there already. Returns a
    Mesh and sample points along its top (for cups and brackets)."""
    rng = np.random.default_rng(log["seed"])
    m = F.Mesh()
    lx, lz = log["x"], log["z"]
    n = len(lx)
    state = log["state"]
    t = np.linspace(0, 1, n)
    rad = log["r0"] * (1 - 0.72 * t ** 1.1)
    squash = float(np.clip(1.0 - 0.75 * state + rng.uniform(-0.1, 0.1), 0.28, 1.0))
    e = T.evaluate(lx, lz, 0.05, stalks=stalks)
    base = e["h"].copy()
    ci = np.clip(((lx - occ_origin[0]) / occ_cell).astype(int), 0, occupied.shape[1] - 1)
    cj = np.clip(((lz - occ_origin[1]) / occ_cell).astype(int), 0, occupied.shape[0] - 1)
    inside = (lx > occ_origin[0]) & (lz > occ_origin[1]) & (lx < occ_origin[0] + occupied.shape[1] * occ_cell) & (lz < occ_origin[1] + occupied.shape[0] * occ_cell)
    base = np.where(inside, np.maximum(base, occupied[cj, ci]), base)
    y = base + rad * squash * (0.92 - 0.45 * state)        # old ones have sunk in
    # a stalk is a beam: it bridges hollows shorter than about a metre and a half
    win = 3 if state > 0.6 else 6
    ypad = np.pad(y, win, mode="edge")
    ymax = np.max(np.lib.stride_tricks.sliding_window_view(ypad, 2 * win + 1), axis=1)
    k = np.ones(2 * win + 1) / (2 * win + 1)
    y = np.maximum(np.convolve(np.pad(ymax, win, mode="edge"), k, mode="valid"), y)
    pts = np.stack([lx, y, lz], 1)
    occupied[cj[inside], ci[inside]] = np.maximum(occupied[cj[inside], ci[inside]], (y + rad * squash)[inside])
    # nodes along the stem
    nodes = np.cumsum(rng.uniform(0.6, 1.4, 60)); arc = np.arange(n) * 0.25
    ndist = arc[:, None] - nodes[None, :]
    ndist = ndist[np.arange(n), np.argmin(np.abs(ndist), axis=1)]
    # break it into pieces: more and shorter the longer it has lain
    n_breaks = int(rng.integers(0, 2) + state * 4)
    cuts = sorted(set([0, n] + [int(c) for c in rng.integers(6, max(n - 6, 7), n_breaks)]))
    ribs = int(rng.integers(10, 15))
    around = (ribs * 3 if near_lod else 9)
    age = float(np.clip(0.72 + 0.28 * state + rng.uniform(-0.05, 0.05), 0.5, 1.0))
    rnd = float(rng.random())
    tops = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        a2 = a + (1 if a > 0 else 0); b2 = b - (1 if b < n else 0)        # a gap at each break
        if b2 - a2 < 4:
            continue
        seg = pts[a2:b2].copy()
        seg[:, 0] += rng.normal(0, 0.03); seg[:, 2] += rng.normal(0, 0.03)
        if near_lod:
            seg = F.resample(seg, max(4, int((b2 - a2) * 2.5)))
        s_arc = np.linspace(arc[a2], arc[b2 - 1], len(seg))
        r_seg = np.interp(s_arc, arc, rad)
        nd_seg = np.interp(s_arc, arc, ndist)
        r_seg = r_seg * (1 + 0.07 * np.exp(-(nd_seg / 0.03) ** 2))
        noise = None
        if near_lod:
            aa = np.linspace(0, 2 * np.pi, around, endpoint=False)
            noise = 1 + 0.06 * np.sin(aa[None, :] * 2 + s_arc[:, None] * 1.3 + rnd * 6) + 0.05 * state * np.sin(aa[None, :] * 3 - s_arc[:, None] * 2.9)
        p, nn, uv, tri, ring = F.tube(seg, r_seg, around=around, ribs=ribs if near_lod else 0, rib_depth=0.15,
                                      squash=squash, squash_dir=(0, 1, 0), radial_noise=noise, cap_end=False, v0=arc[a2])
        s0 = np.stack([np.full(len(p), age), np.full(len(p), 0.3), np.full(len(p), F.STEM), np.full(len(p), rnd)], 1)
        s1 = np.stack([nd_seg[ring], r_seg[ring], np.full(len(p), float(ribs)), np.zeros(len(p))], 1)
        m.add(p, nn, uv, s0, s1, tri)
        for j in range(0, len(seg), 2):
            tops.append((seg[j, 0], seg[j, 1] + r_seg[j] * squash, seg[j, 2], r_seg[j]))
        # frayed ends: fibres pulled out of the wall
        if near_lod:
            for end in (0, -1):
                d = seg[end] - seg[end + (1 if end == 0 else -1)]
                d = d / max(np.linalg.norm(d), 1e-9)
                for _ in range(int(rng.integers(4, 11))):
                    aa = rng.uniform(0, 6.28)
                    off = np.array([math.cos(aa) * 0.7, math.sin(aa) * squash * 0.7, 0.0]) * r_seg[end]
                    st = seg[end] + np.array([-d[2] * off[0], off[1], d[0] * off[0]])
                    c = F.droop_curve(st, d + np.array([0, 0.25, 0]), rng.uniform(0.08, 0.5), 6, 0.15, rng, lateral=0.6)
                    c[:, 1] = np.maximum(c[:, 1], seg[end, 1] - r_seg[end] * squash + 0.004)
                    pp, n2, uu, tt, fr = F.ribbon(c, 0.01 * (1 - 0.6 * np.linspace(0, 1, 6)), [0, 1, 0], fold=0.0, cols=2)
                    m.add(pp, n2, uu, np.array([1.0, 0.0, F.FIBRE, rng.random()], np.float32),
                          np.stack([np.zeros(len(pp)), np.full(len(pp), 0.01), fr, np.zeros(len(pp))], 1), tt)
    return m, np.array(tops).reshape(-1, 4)


# ----------------------------------------------------------------------------- build
def build_flora(protos, take):
    t00 = time.time()
    st = np.load(GEN / "stalks.npz")
    stalks = {"x": st["x"], "z": st["z"], "r": st["r"]}
    track = take.track
    rng = np.random.default_rng(7)
    pack = Pack(FILM / "geo" / "inst.bin", rel="geo/inst.bin")
    inst = Instances(pack)
    geometry = {k: v for k, v in protos["geometry"].items()}
    extra_nodes = []
    s_end = take.arc(take.spring_time) + 6.0

    # ---- standing stalks
    x, z = st["x"], st["z"]
    y, _, _ = ground(x, z, None, spacing=0.05, normals=False)
    y -= 0.05
    d_cam = camera_distance(take, x, y + 3.0, z)
    lod = np.where(d_cam < 12.0, 0, np.where(d_cam < 170.0, 1, 2))
    n = len(x)
    idx = np.arange(n)
    tilt_az = hash01(idx, 22) * 6.2832
    tilt = np.radians(1.5) * hash01(idx, 21)
    qy = quat_axis_angle(np.tile([0.0, 1.0, 0.0], (n, 1)), st["yaw"])
    quat = quat_mul(quat_axis_angle(np.stack([np.cos(tilt_az), np.zeros(n), np.sin(tilt_az)], 1), tilt), qy)
    it = np.stack([st["hue"], st["age"], hash01(idx, 23), hash01(idx, 24) * 6.2832], 1)
    pos = np.stack([x, y, z], 1)
    for pi, proto in enumerate(protos["stalks"]):
        for l in (0, 1, 2):
            msk = (st["proto"] == pi) & (lod == l)
            if msk.any():
                inst.add(proto["lods"][l]["geometry"], "stalk", pos[msk], quat[msk], st["scale"][msk], it[msk])
    print("stalks %d (lod0 %d, lod1 %d, lod2 %d)" % (n, (lod == 0).sum(), (lod == 1).sum(), (lod == 2).sum()), flush=True)

    # ---- the far forest: light stalks on the country around, thinning with distance and height
    nf = 150000
    ang = rng.uniform(0, 6.2832, nf); rr = np.sqrt(rng.uniform(FAR_RING[0] ** 2, FAR_RING[1] ** 2, nf))
    fx, fz = rr * np.cos(ang), rr * np.sin(ang) - 100.0
    inside = (fx > FOREST[0]) & (fx < FOREST[1]) & (fz > FOREST[2]) & (fz < FOREST[3])
    patch = smoothstep(-0.25, 0.25, fbm2(fx / 140.0, fz / 140.0, 4, seed=311))
    keep = ~inside & (rng.random(nf) < patch * (1 - 0.6 * smoothstep(500.0, 1250.0, rr)))
    fx, fz = fx[keep], fz[keep]
    fy = T.evaluate(fx, fz, 3.0)["h"] - 0.3
    live = [i for i, p in enumerate(protos["stalks"]) if p["kind"] in ("mature", "pole", "old")]
    fp = rng.choice(live, len(fx))
    fi = np.arange(len(fx))
    fq = quat_axis_angle(np.tile([0.0, 1.0, 0.0], (len(fx), 1)), hash01(fi, 31) * 6.2832)
    fit = it_rows(len(fx), 32)
    for pi in live:
        msk = fp == pi
        inst.add(protos["stalks"][pi]["lods"][2]["geometry"], "stalk", np.stack([fx, fy, fz], 1)[msk], fq[msk], (0.85 + 0.4 * hash01(fi, 33))[msk], fit[msk])
    print("far forest", len(fx), flush=True)

    # ---- fallen stalks (unique meshes; near ones fluted and frayed)
    fallen = list(np.load(GEN / "fallen.npy", allow_pickle=True))
    fpack = Pack(FILM / "geo" / "fallen.bin", rel="geo/fallen.bin")
    occ_cell = 0.2
    occ_origin = (-140.0, -70.0)
    occupied = np.full((int(230 / occ_cell), int(280 / occ_cell)), -1e9)
    fallen.sort(key=lambda f: -f["state"])                 # the oldest fell first and lie underneath
    near_mesh, far_mesh = F.Mesh(), F.Mesh()
    tops = []
    for log in fallen:
        near = log["near"] < 14.0
        mm, tp = mesh_fallen(log, stalks, occupied, occ_origin, occ_cell, near)
        (near_mesh if near else far_mesh).extend(mm)
        if near and len(tp):
            tops.append(np.concatenate([tp, np.full((len(tp), 1), log["state"])], 1))
    for name, mm in (("fallen_near", near_mesh), ("fallen_far", far_mesh)):
        a = mm.arrays()
        rec = fpack.mesh(a["p"], a["t"].reshape(-1), normal=a["n"], uv=a["uv"], _S0=("vec4", a["s0"]), _S1=("vec4", a["s1"]),
                         _IT=("vec4", np.tile(np.array([0.0, 0.0, 0.37, 0.0], np.float32), (len(a["p"]), 1))))
        geometry[name] = rec
        extra_nodes.append({"type": "mesh", "name": name, "geometry": name, "materials": ["stalk"]})
        print(name, mm.triangles, "triangles", flush=True)
    fpack.close()
    tops = np.concatenate(tops) if tops else np.zeros((0, 5))

    # ---- candidates in the corridor the camera travels
    def corridor(count, half_width, s0=0.0, s1=None, power=1.0):
        s = rng.uniform(s0, s1 or s_end, count)
        w = half_width * np.sign(rng.uniform(-1, 1, count)) * rng.random(count) ** power
        c, tan = track.at(s)
        return c[:, 0] - tan[:, 1] * w, c[:, 1] + tan[:, 0] * w, np.abs(w)

    small = protos["small"]

    def prefilter(x, z, w_abs, accept, clear=0.22):
        """Decide from the coarse masks, then pay for the fine ground only where something lands."""
        _, _, msk = ground(x, z, stalks, spacing=0.3, normals=False)
        a = accept(msk, w_abs) * (~msk["under"]) * (w_abs > clear)
        keep = rng.random(len(x)) < a
        return x[keep], z[keep]

    def place(kind, x, z, w_abs, accept, scale_range, lift=0.0, material="stalk", age=0.0, seed=0, flat=True, sink=0.0):
        x, z = prefilter(x, z, w_abs, accept)
        k = len(x)
        if k == 0:
            return 0
        h, nrm, msk = ground(x, z, stalks)
        yaw = rng.uniform(0, 6.2832, k)
        q = orient(nrm if flat else np.tile([0.0, 1.0, 0.0], (k, 1)), yaw)
        sc = rng.uniform(scale_range[0], scale_range[1], k)
        variants = small[kind]
        v = rng.integers(0, len(variants), k)
        itr = it_rows(k, 100 + seed, age=age)
        p = np.stack([x, h + lift - sink * sc, z], 1)
        for vi, var in enumerate(variants):
            mk = v == vi
            if mk.any():
                inst.add(var["geometry"], material, p[mk], q[mk], sc[mk], itr[mk])
        return k

    # moss tufts: the carpet's third dimension, densest under the lens
    x, z, w = corridor(900000, 7.0, power=1.6)
    k = place("tuft", x, z, w, lambda m, w: smoothstep(0.45, 0.8, m["moss"]) * (1 - smoothstep(2.0, 7.0, w) * 0.85) * (1 - m["puddle"]), (0.6, 1.5), seed=1)
    print("tufts", k, flush=True)
    # shed sheaths, branchlets and fibre under the stems
    for kind, count, sr in (("scrap", 70000, (0.5, 1.2)), ("strap", 70000, (0.5, 1.4)), ("fibre", 180000, (0.6, 1.6)), ("ring", 1500, (0.5, 1.0))):
        x, z, w = corridor(count, 10.0, power=1.3)
        k = place(kind, x, z, w, lambda m, w: (0.10 + 0.9 * m["litter"]) * (1 - smoothstep(4.0, 10.0, w) * 0.8) * (1 - 0.8 * smoothstep(0.3, 0.7, m["mineral"])), sr, seed=2, age=0.2)
        print(kind, k, flush=True)
    # spears: shoots coming up through the mat around living clumps
    near_st = np.nonzero((track.distance(st["x"], st["z"], stride=4)[0] < 28.0))[0]
    sx_, sz_ = [], []
    for i in near_st:
        kind = protos["stalks"][int(st["proto"][i])]["kind"]
        if kind in ("dead",):
            continue
        for _ in range(int(rng.integers(0, 6))):
            a = rng.uniform(0, 6.28); r = st["r"][i] * 2 + rng.uniform(0.3, 2.0)
            sx_.append(st["x"][i] + r * math.cos(a)); sz_.append(st["z"][i] + r * math.sin(a))
    sx_, sz_ = np.array(sx_), np.array(sz_)
    dts, _ = track.distance(sx_, sz_, stride=4)
    ok = dts > 0.55
    k = place("spear", sx_[ok], sz_[ok], dts[ok], lambda m, w: (m["mineral"] < 0.3) & (m["thermal"] < 0.3), (0.7, 1.5), seed=3, flat=False, sink=0.02)
    print("spears", k, flush=True)

    # cups and brackets on fallen stalks, cups on wet rock by the puddles
    if len(tops):
        rep = np.repeat(np.arange(len(tops)), rng.poisson(1.6 + 2.5 * tops[:, 4]))
        k = len(rep)
        a = rng.uniform(-0.9, 0.9, k)
        p = np.stack([tops[rep, 0] + rng.normal(0, 0.05, k), tops[rep, 1] - tops[rep, 3] * (1 - np.cos(a)) * 0.6 - 0.004, tops[rep, 2] + rng.normal(0, 0.05, k)], 1)
        v = rng.integers(0, len(small["cup"]), k)
        q = orient(np.tile([0.0, 1.0, 0.0], (k, 1)), rng.uniform(0, 6.28, k))
        sc = rng.uniform(0.8, 2.6, k)
        itr = it_rows(k, 140)
        for vi, var in enumerate(small["cup"]):
            mk = v == vi
            inst.add(var["geometry"], "stalk", p[mk], q[mk], sc[mk], itr[mk])
        print("cups on fallen", k, flush=True)
    px = np.concatenate([np.full(900, p[0]) + rng.normal(0, p[2] * 1.3, 900) for p in L.PUDDLES])
    pz = np.concatenate([np.full(900, p[1]) + rng.normal(0, p[2] * 1.3, 900) for p in L.PUDDLES])
    k = place("cup", px, pz, np.zeros(len(px)), lambda m, w: (m["puddle"] < 0.2) * (0.25 + 0.5 * m["moss"]), (0.8, 2.2), seed=4)
    print("cups on rock", k, flush=True)
    # brackets on the lower stems of old and dead stalks near the route
    sp, sq, ss = [], [], []
    for i in near_st:
        proto = protos["stalks"][int(st["proto"][i])]
        if proto["kind"] not in ("old", "dead", "mature") or rng.random() > (0.8 if proto["kind"] != "mature" else 0.25):
            continue
        for _ in range(int(rng.integers(1, 7))):
            a = rng.uniform(0, 6.28); hh = rng.uniform(0.25, 3.2)
            rad = st["r"][i] * (1.0 + 0.3 * math.exp(-hh / 0.6)) * 0.97
            sp.append((st["x"][i] + rad * math.cos(a), y[i] + hh, st["z"][i] + rad * math.sin(a)))
            # local +Z of the bracket points out of the stem
            sq.append(quat_axis_angle(np.array([0.0, 1.0, 0.0]), np.array(math.atan2(math.cos(a), math.sin(a)))))
            ss.append(rng.uniform(0.7, 2.2))
    if sp:
        sp, sq, ss = np.array(sp), np.array(sq), np.array(ss)
        v = rng.integers(0, len(small["shelf"]), len(sp)); itr = it_rows(len(sp), 150)
        for vi, var in enumerate(small["shelf"]):
            mk = v == vi
            inst.add(var["geometry"], "stalk", sp[mk], sq[mk], ss[mk], itr[mk])
        print("brackets", len(sp), flush=True)

    # ---- stones: pumice and scoria in the hollows, cobbles, a few boulders
    rocks = protos["rocks"]["prototypes"]

    def place_rocks(role, x, z, w_abs, accept, scale_range, sink):
        x, z = prefilter(x, z, w_abs, accept)
        k = len(x)
        h, nrm, msk = ground(x, z, stalks, normals=False)
        pool = [r for r in rocks if r["role"] == role]
        v = rng.integers(0, len(pool), k)
        sc = scale_range[0] * (scale_range[1] / scale_range[0]) ** rng.random(k)
        up = np.tile([0.0, 1.0, 0.0], (k, 1))
        tilt = quat_axis_angle(np.stack([np.cos(rng.uniform(0, 6.28, k)), np.zeros(k), np.sin(rng.uniform(0, 6.28, k))], 1), rng.uniform(-0.5, 0.5, k))
        q = quat_mul(tilt, quat_axis_angle(up, rng.uniform(0, 6.28, k)))
        itr = it_rows(k, 160)
        for vi, r in enumerate(pool):
            mk = v == vi
            if mk.any():
                p = np.stack([x[mk], h[mk] - sink * sc[mk] * r["height"], z[mk]], 1)
                inst.add(r["geometry"], r["material"], p, q[mk], sc[mk], itr[mk])
        return k
    x, z, w = corridor(420000, 6.0, power=1.4)
    print("pebbles", place_rocks("pebble", x, z, w, lambda m, w: (0.03 + m["gravel"] ** 1.5) * (1 - smoothstep(2.5, 6.0, w) * 0.8) * (1 - m["moss"] * 0.7), (0.015, 0.07), 0.25), flush=True)
    x, z, w = corridor(30000, 16.0)
    print("cobbles", place_rocks("cobble", x, z, w, lambda m, w: (0.1 + 0.5 * m["gravel"]) * (w > 0.45), (0.08, 0.32), 0.3), flush=True)
    x, z, w = corridor(900, 45.0)
    print("boulders", place_rocks("boulder", x, z, w, lambda m, w: (w > 2.2) * 0.5 * (m["mineral"] < 0.3), (0.5, 2.0), 0.25), flush=True)

    nodes, stats = inst.nodes()
    pack.close()
    tri = {g: (rec["triangles"] if isinstance(rec, dict) and "triangles" in rec else 0) for g, rec in {}.items()}
    flora = {
        "geometry": geometry,
        "programs": {"stalk": {"file": "shaders/stalk.slang"}},
        "materials": dict({"stalk": {"program": "stalk", "inputs": {"s0": {"attribute": "_S0"}, "s1": {"attribute": "_S1"}, "it": {"attribute": "_IT"}}}},
                          **protos["rocks"]["materials"]),
        "images": protos["rocks"]["images"],
        "nodes": nodes + extra_nodes,
        "stats": {"instances": stats, "total_instances": int(sum(stats.values())), "seconds": round(time.time() - t00, 1)},
    }
    write_json(GEN / "flora.json", flora)
    print("instances %d in %d nodes, inst.bin %.0f MB, %.0f s" % (sum(stats.values()), len(nodes), pack.offset / 1e6, time.time() - t00))


def main():
    protos = json.load(open(GEN / "flora_protos.json"))
    take = C.Take()
    t0 = time.time()
    if "--stalks" in sys.argv:
        place_stalks(protos, take)
    else:
        build_flora(protos, take)
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
