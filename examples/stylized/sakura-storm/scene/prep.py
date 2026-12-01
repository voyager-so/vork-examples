#!/usr/bin/env python3
"""Derive the shot's render assets from the pinned CC0 downloads.

  Poly Haven jacaranda_tree   -> cherry tree at three levels of detail (trunk and limbs
                                 decimated by vertex clustering; each leaf frond replaced
                                 by a blossom card)
  Poly Haven periwinkle_plant -> blossom-cluster atlas (the scanned five-petal flower)
                                 and one traced petal outline for the flying petals
  Poly Haven grass_bermuda_01 -> grass tuft meshes (as scanned)

Run with python scene/prep.py after fetching the assets.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

EXAMPLE = Path(__file__).resolve().parents[1]
SRC = EXAMPLE / "assets/polyhaven"
OUT = EXAMPLE / "generated/prepared"
os.makedirs(OUT, exist_ok=True)
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Gltf:
    """Just enough glTF (separate .bin, tightly packed views) to read mesh primitives."""

    def __init__(self, path):
        self.g = json.load(open(path))
        self.bufs = [np.memmap(os.path.join(os.path.dirname(path), b["uri"]), dtype=np.uint8, mode="r") for b in self.g["buffers"]]

    def accessor(self, i):
        a = self.g["accessors"][i]
        bv = self.g["bufferViews"][a["bufferView"]]
        dt, n = np.dtype(CT[a["componentType"]]), NC[a["type"]]
        if bv.get("byteStride", dt.itemsize * n) != dt.itemsize * n:
            raise SystemExit("interleaved glTF buffer views are not supported")
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(self.bufs[bv["buffer"]][off:off + a["count"] * n * dt.itemsize], dtype=dt).reshape(a["count"], n)

    def primitives(self):
        out = []
        for mi, m in enumerate(self.g["meshes"]):
            for p in m["primitives"]:
                d = {"mesh": mi, "material": self.g["materials"][p["material"]]["name"]}
                for k in ("POSITION", "NORMAL", "TEXCOORD_0"):
                    d[k] = self.accessor(p["attributes"][k])
                d["indices"] = self.accessor(p["indices"]).reshape(-1).astype(np.uint32)
                out.append(d)
        return out


rng = np.random.default_rng(20261112)
blob = open(os.path.join(OUT, "geo.bin"), "wb")
manifest = {"buffers": {}, "geometry": {}, "info": {}}


def put(name, arr, ty):
    arr = np.ascontiguousarray(arr)
    manifest["buffers"][name] = {"type": ty, "file": "prepared/geo.bin", "offset": blob.tell(), "count": len(arr)}
    blob.write(arr.tobytes())
    pad = (-blob.tell()) % 4
    blob.write(b"\0" * pad)
    return name


def put_geometry(name, P, N, UV, I, ranges=None):
    g = {"attributes": {"POSITION": put(name + "_p", P.astype(np.float32), "vec3"),
                        "NORMAL": put(name + "_n", N.astype(np.float32), "vec3")},
         "indices": put(name + "_i", I.astype(np.uint32).reshape(-1), "u32")}
    if UV is not None:
        g["attributes"]["TEXCOORD_0"] = put(name + "_uv", UV.astype(np.float32), "vec2")
    if ranges:
        g["material_ranges"] = ranges
    manifest["geometry"][name] = g
    manifest["info"][name] = {"tris": int(len(I.reshape(-1)) // 3), "verts": int(len(P)),
                              "min": P.min(0).round(3).tolist(), "max": P.max(0).round(3).tolist()}


def components(P, I):
    q = np.round(P * 2000).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    Iw = inv[I]
    A = coo_matrix((np.ones(len(Iw) * 2, np.int8), (np.r_[Iw[:, 0], Iw[:, 1]], np.r_[Iw[:, 1], Iw[:, 2]])), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    return nc, lab[Iw[:, 0]]  # per-triangle component label


def cluster_decimate(P, N, UV, I, cell):
    """Vertex clustering on a grid; returns welded mesh without degenerate triangles."""
    q = np.floor(P / cell).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    n = len(first)
    cnt = np.bincount(inv, minlength=n).astype(np.float32)[:, None]
    Pc = np.zeros((n, 3), np.float32); np.add.at(Pc, inv, P); Pc /= cnt
    Nc = np.zeros((n, 3), np.float32); np.add.at(Nc, inv, N)
    Nc /= np.maximum(np.linalg.norm(Nc, axis=1, keepdims=True), 1e-6)
    UVc = UV[first]
    T = inv[I]
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T = T[ok]
    T = T[np.unique(np.sort(T, axis=1), axis=0, return_index=True)[1]]
    used = np.unique(T)
    remap = np.full(n, -1, np.int64); remap[used] = np.arange(len(used))
    return Pc[used], Nc[used], UVc[used], remap[T]


def kmeans(X, k, iters=25):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return C, lab


# --------------------------------------------------------------------------- blossom atlas + petal
def flower_cutout():
    im = np.asarray(Image.open(os.path.join(SRC, "periwinkle_plant/textures/periwinkle_plant_diff_2k.jpg")).convert("RGB")).astype(np.float32) / 255
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    pink = (r > g * 1.5) & (b > g * 1.15) & (r > 0.35)
    pink = ndimage.binary_closing(pink, iterations=3)
    lab, n = ndimage.label(pink)
    sizes = ndimage.sum(pink, lab, range(1, n + 1))
    big = 1 + int(np.argmax(sizes))
    mask = ndimage.binary_fill_holes(lab == big)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min() - 4, ys.max() + 5, xs.min() - 4, xs.max() + 5
    rgba = np.dstack([im[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.float32)])
    return rgba


def build_flower_assets():
    rgba = flower_cutout()
    H, W = rgba.shape[:2]
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").save(os.path.join(OUT, "flower_cutout.png"))
    mask = rgba[..., 3] > 0.5
    cy, cx = ndimage.center_of_mass(mask)
    # ---- petal outline: radial profile, notches between petals are the minima
    ang = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    rad = np.zeros_like(ang)
    for i, a in enumerate(ang):
        t = np.arange(0, max(H, W))
        x = np.clip((cx + np.cos(a) * t).astype(int), 0, W - 1)
        y = np.clip((cy + np.sin(a) * t).astype(int), 0, H - 1)
        inside = mask[y, x]
        rad[i] = t[inside].max() if inside.any() else 0
    sm = ndimage.uniform_filter1d(rad, 25, mode="wrap")
    mins = [i for i in range(720) if sm[i] == sm[np.arange(i - 40, i + 41) % 720].min()]
    mins = [m for j, m in enumerate(mins) if j == 0 or m - mins[j - 1] > 40]
    best = None
    for j in range(len(mins)):
        a0, a1 = mins[j], mins[(j + 1) % len(mins)]
        span = (a1 - a0) % 720
        if 100 < span < 190 and (best is None or abs(span - 144) < abs(best[2] - 144)):
            best = (a0, a1, span)
    a0, a1, span = best
    idx = (a0 + np.linspace(0, span, 13).round().astype(int)) % 720
    R = rad.max()
    pts = [(0.0, 0.0)]
    mid = ang[(a0 + span // 2) % 720]
    for i in idx:
        rr = rad[i] / R
        da = ang[i] - mid
        da = (da + np.pi) % (2 * np.pi) - np.pi
        pts.append((np.sin(da) * rr, np.cos(da) * rr))  # x lateral, y along petal
    pts = np.float32(pts)
    pts[1:, 1] = np.maximum(pts[1:, 1], 0.12)
    L = 0.045  # petal length in metres (exaggerated; a real petal is ~0.02)
    x, y = pts[:, 0] * L, pts[:, 1] * L
    cup = 0.55 * (x ** 2) / L + 0.30 * (y ** 2) / L   # cupped across, curled along
    P = np.c_[x, cup, -y].astype(np.float32)
    P -= P.mean(0)
    I = np.int32([[0, i, i + 1] for i in range(1, len(pts) - 1)])
    fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    Nn = np.zeros_like(P); np.add.at(Nn, I.reshape(-1), np.repeat(fn, 3, 0))
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
    if Nn[:, 1].mean() < 0:
        I = I[:, ::-1]; Nn = -Nn
    UV = np.c_[pts[:, 0] * 0.5 + 0.5, 1 - pts[:, 1]]
    put_geometry("petal", P, Nn, UV, I)

    # ---- blossom-cluster atlas: 2x2 tiles of overlapping scanned flowers, with a
    # darker rim on each flower so petals stay readable inside a clump.
    fl = Image.fromarray((rgba * 255).astype(np.uint8), "RGBA")
    a = fl.split()[3]
    rim = Image.eval(a.filter(ImageFilter.MinFilter(9)), lambda v: 255 - v)
    rgb = np.asarray(fl.convert("RGB")).astype(np.float32)
    rimf = np.asarray(rim).astype(np.float32)[..., None] / 255
    rgb = rgb * (1 - 0.45 * rimf)
    fl = Image.merge("RGBA", [*Image.fromarray(rgb.astype(np.uint8)).split(), a])
    T = 512
    atlas = Image.new("RGBA", (2 * T, 2 * T), (0, 0, 0, 0))
    for tile in range(4):
        til = Image.new("RGBA", (T, T), (0, 0, 0, 0))
        n = [9, 12, 7, 10][tile]
        for k in range(n):
            s = rng.uniform(0.34, 0.5) * T
            f = fl.resize((int(s), int(s * fl.height / fl.width)), Image.LANCZOS).rotate(rng.uniform(0, 360), expand=True, resample=Image.BICUBIC)
            # elongated blob along the tile's x axis (blossoms sit along a twig)
            ax = rng.normal(0, 0.24) if tile != 2 else rng.normal(0, 0.16)
            ay = rng.normal(0, 0.12) if tile != 2 else rng.normal(0, 0.16)
            px = int(np.clip(T * (0.5 + ax), s * 0.55, T - s * 0.55) - f.width / 2)
            py = int(np.clip(T * (0.5 + ay), s * 0.55, T - s * 0.55) - f.height / 2)
            til.alpha_composite(f, (max(px, 0), max(py, 0)))
        atlas.paste(til, ((tile % 2) * T, (tile // 2) * T))
    arr = np.asarray(atlas).copy()
    arr[..., 3] = np.where(arr[..., 3] > 110, 255, 0)
    Image.fromarray(arr, "RGBA").save(os.path.join(OUT, "blossom_atlas.png"))


# --------------------------------------------------------------------------- cherry tree
def build_tree():
    g = Gltf(os.path.join(SRC, "jacaranda_tree/jacaranda_tree_2k.gltf"))
    prims = {p["material"].split("_")[-1]: p for p in g.primitives()}
    trunk, limbs, leaves = prims["trunk"], prims["branches"], prims["leaves"]

    # fronds -> blossom cards
    P = leaves["POSITION"]; I = leaves["indices"].reshape(-1, 3)
    nc, tl = components(P, I)
    order = np.argsort(tl, kind="stable")
    tl_s = tl[order]; I_s = I[order]
    starts = np.r_[0, np.flatnonzero(np.diff(tl_s)) + 1, len(tl_s)]
    cen = np.zeros((nc, 3), np.float32); ax_u = np.zeros((nc, 3), np.float32); ax_v = np.zeros((nc, 3), np.float32)
    ext = np.zeros((nc, 2), np.float32)
    for c in range(nc):
        vi = np.unique(I_s[starts[c]:starts[c + 1]])
        X = P[vi]
        m = X.mean(0); D = X - m
        _, _, vt = np.linalg.svd(D, full_matrices=False)
        cen[c] = m; ax_u[c] = vt[0]; ax_v[c] = vt[1]
        ext[c] = np.abs(D @ vt[:2].T).max(0)
    good = ext[:, 0] > 0.08
    cen, ax_u, ax_v, ext = cen[good], ax_u[good], ax_v[good], ext[good]
    nf = len(cen)
    # puffy sub-clumps: cards borrow a spherical normal from their clump centre
    sub = rng.choice(nf, 6000, replace=False)
    C, _ = kmeans(cen[sub], 16)
    d = ((cen[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    near = C[d.argmin(1)]
    canopy_c = cen.mean(0)
    sph = cen - (0.75 * near + 0.25 * canopy_c)
    sph /= np.maximum(np.linalg.norm(sph, axis=1, keepdims=True), 1e-6)
    sph[:, 1] += 0.25
    sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    perm = rng.permutation(nf)
    tile = rng.integers(0, 4, nf)

    def cards(count, grow):
        sel = perm[:count]
        a = np.maximum(ext[sel, 0], 0.18) * grow * 1.15
        b = np.maximum(ext[sel, 1], 0.5 * np.maximum(ext[sel, 0], 0.18)) * grow * 1.15
        u, v, c = ax_u[sel] * a[:, None], ax_v[sel] * b[:, None], cen[sel]
        Pq = np.stack([c - u - v, c + u - v, c + u + v, c - u + v], 1).reshape(-1, 3)
        cn = np.cross(ax_u[sel], ax_v[sel])
        nrm = 0.3 * cn * np.sign((cn * sph[sel]).sum(1, keepdims=True) + 1e-6) + sph[sel]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        Nq = np.repeat(nrm, 4, 0)
        t = tile[sel]
        u0, v0 = (t % 2) * 0.5, (t // 2) * 0.5
        e = 0.004
        UVq = np.stack([np.c_[u0 + e, v0 + 0.5 - e], np.c_[u0 + 0.5 - e, v0 + 0.5 - e], np.c_[u0 + 0.5 - e, v0 + e], np.c_[u0 + e, v0 + e]], 1).reshape(-1, 2)
        base = (np.arange(count) * 4)[:, None]
        Iq = (base + np.int64([[0, 1, 2, 0, 2, 3]])).reshape(-1, 3)
        return Pq, Nq, UVq, Iq

    # limbs: keep the large connected pieces only
    PB = limbs["POSITION"]; IB = limbs["indices"].reshape(-1, 3)
    ncb, tlb = components(PB, IB)
    cnt = np.bincount(tlb, minlength=ncb)

    def wood(limb_min_tris, cell_limb, cell_trunk):
        parts = []
        if limb_min_tris is not None:
            keep = cnt[tlb] >= limb_min_tris
            parts.append(cluster_decimate(PB, limbs["NORMAL"], limbs["TEXCOORD_0"], IB[keep], cell_limb))
        parts.append(cluster_decimate(trunk["POSITION"], trunk["NORMAL"], trunk["TEXCOORD_0"], trunk["indices"].reshape(-1, 3), cell_trunk))
        return parts

    def assemble(name, wood_parts, card_parts):
        Ps, Ns, UVs, Is, off = [], [], [], [], 0
        nw = 0
        for (p, n, uv, i) in wood_parts:
            Ps.append(p); Ns.append(n); UVs.append(uv); Is.append(i + off); off += len(p); nw += len(i)
        p, n, uv, i = card_parts
        Ps.append(p); Ns.append(n); UVs.append(uv); Is.append(i + off)
        Pa, Na, UVa, Ia = np.concatenate(Ps), np.concatenate(Ns), np.concatenate(UVs), np.concatenate(Is)
        ranges = [{"start": 0, "count": int(nw * 3), "material_index": 0},
                  {"start": int(nw * 3), "count": int(len(i) * 3), "material_index": 1}]
        put_geometry(name, Pa, Na, UVa, Ia, ranges)

    assemble("cherry_lod0", wood(300, 0.035, 0.05), cards(min(nf, 26000), 1.35))
    assemble("cherry_lod1", wood(3000, 0.10, 0.12), cards(7000, 2.1))
    assemble("cherry_lod2", wood(None, 0.3, 0.3), cards(1600, 3.6))
    # canopy sample points (for petal emission), tree-local
    pts = cen[rng.choice(nf, 4096, replace=False)]
    put("cherry_canopy_pts", pts.astype(np.float32), "vec3")
    manifest["info"]["cherry_canopy"] = {"centre": canopy_c.round(3).tolist(), "fronds": int(nf)}


# --------------------------------------------------------------------------- grass
def build_grass():
    g = Gltf(os.path.join(SRC, "grass_bermuda_01/grass_bermuda_01_2k.gltf"))
    prims = g.primitives()
    names = {n["mesh"]: n["name"] for n in g.g["nodes"]}
    want = ["grass_bermuda_01_seedling_a", "grass_bermuda_01_seedling_d", "grass_bermuda_01_medium_f", "grass_bermuda_01_medium_e"]
    for k, w in enumerate(want):
        p = next(p for p in prims if names[p["mesh"]] == w)
        P = p["POSITION"].copy()
        P[:, [0, 2]] -= P[:, [0, 2]].mean(0)
        P[:, 1] -= P[:, 1].min()
        put_geometry(f"grass{k}", P, p["NORMAL"], p["TEXCOORD_0"], p["indices"].reshape(-1, 3))
    Image.open(os.path.join(SRC, "grass_bermuda_01/textures/grass_bermuda_01_diff_2k.jpg")).resize((1024, 1024), Image.LANCZOS).save(os.path.join(OUT, "grass_diff.png"))


build_flower_assets()
build_tree()
build_grass()
Image.open(os.path.join(SRC, "jacaranda_tree/textures/jacaranda_tree_trunk_diff_2k.jpg")).resize((1024, 1024), Image.LANCZOS).save(os.path.join(OUT, "bark_diff.jpg"), quality=90)
blob.close()
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
for k, v in manifest["info"].items():
    print(k, v)
print("geo.bin", os.path.getsize(os.path.join(OUT, "geo.bin")) / 1e6, "MB")
