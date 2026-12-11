"""Step 1: mesh the ground and its standing water.

Tiles of the same world function at different spacings: a 2.5 cm strip under the camera's
track, the forest bench around it, the terrace head, the whole fan, the basin and the far
country. A coarser tile is pressed a few centimetres down wherever a finer one covers it,
so the finer one always wins without cutting holes.

Writes generated/film/geo/terrain.bin and generated/terrain.json (geometry records).
  python scene/01_terrain.py [--quick]
"""
import sys
import time

import numpy as np

from common import FILM, GEN, Pack, grid_indices, smoothstep, write_json
import layout as L
import terrain as T

QUICK = "--quick" in sys.argv

# name: (x0, x1, z0, z1, spacing)
RECT_TILES = {
    "head": (-46.0, 46.0, -104.0, -8.0, 0.06),
    "bench": (-130.0, 130.0, -34.0, 130.0, 0.15),
    "front": (-125.0, 95.0, -250.0, -8.0, 0.12),
    "fan": (-250.0, 220.0, -360.0, -8.0, 0.35),
    "mid": (-1300.0, 1300.0, -1900.0, 700.0, 3.0),
    "far": (-9000.0, 9000.0, -11000.0, 6000.0, 24.0),
}
CORRIDOR_HALF_WIDTH = 5.0
CORRIDOR_SPACING = 0.025
if QUICK:
    RECT_TILES = {k: (a, b, c, d, s * 2.5) for k, (a, b, c, d, s) in RECT_TILES.items()}
    CORRIDOR_SPACING = 0.06


def load_stalks():
    p = GEN / "stalks.npz"
    if p.exists():
        d = np.load(p)
        return {"x": d["x"], "z": d["z"], "r": d["r"]}
    return None


def rect_inside(x, z, rect, margin):
    """How far inside a rectangle (0 at the edge, >0 inside)."""
    x0, x1, z0, z1 = rect[:4]
    return np.minimum(np.minimum(x - x0, x1 - x), np.minimum(z - z0, z1 - z)) - margin


def corridor_extent(track):
    """Arc-length range of the strip: from the start to just past the spring line."""
    s_end = track.s[np.argmax(track.xz[:, 1] < L.SPRING_Z - 2.0)]
    return 0.0, float(s_end)


def structured_normals(P):
    """Normals of an (nz, nx, 3) vertex grid whose triangles face +Y."""
    du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
    n = np.cross(dv, du)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)
    flip = n[..., 1:2] < 0
    return np.where(flip, -n, n)


def pack_tile(pack, name, X, Z, e, sink):
    h = e["h"] - sink
    P = np.stack([X, h, Z], -1)
    N = structured_normals(P)
    wdepth = np.where(np.isnan(e["water"]), 0.0, np.maximum(e["water"] - e["h"], 0.0))
    m0 = np.stack([e["moss"], e["mineral"], e["thermal"], e["wet"]], -1)
    m1 = np.stack([e["litter"], e["gravel"], e["face"], e["pool_id"]], -1)
    m2 = np.stack([wdepth, e["active"], np.clip(e["lobe"] * 2 + 0.5, 0, 1), e["puddle"] + e["chan_water"]], -1)
    nz, nx = X.shape
    idx = grid_indices(nx, nz)
    # make sure triangles face up (x along columns, z along rows may run either way)
    a, b, c = P.reshape(-1, 3)[idx[:3]]
    if np.cross(b - a, c - a)[1] < 0:
        idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
    g = pack.mesh(P.reshape(-1, 3), idx, normal=N.reshape(-1, 3),
                  _M0=("vec4", m0.reshape(-1, 4)), _M1=("vec4", m1.reshape(-1, 4)), _M2=("vec4", m2.reshape(-1, 4)))
    return g, idx


def water_mesh(pack, X, Z, e, idx):
    """Pool surfaces: the tile's own triangles lifted to the pool level wherever all three
    corners share a level and the bed is below it somewhere."""
    lvl = e["water"].reshape(-1)
    h = e["h"].reshape(-1)
    t = idx.reshape(-1, 3)
    l3 = lvl[t]
    ok = ~np.isnan(l3).any(1) & (np.abs(l3 - l3[:, :1]).max(1) < 1e-4) & ((h[t] < l3).any(1))
    t = t[ok]
    if t.size == 0:
        return None
    used, inv = np.unique(t.reshape(-1), return_inverse=True)
    P = np.stack([X.reshape(-1)[used], lvl[used], Z.reshape(-1)[used]], -1)
    depth = np.maximum(lvl[used] - h[used], -0.05)
    N = np.tile(np.array([0, 1, 0], np.float32), (len(used), 1))
    return pack.mesh(P, inv.astype(np.uint32), normal=N, _WD=("f32", depth))


def disc(pack, cx, cz, y, radius, e_fn, n_ring=40, n_rad=14):
    """A pool or puddle surface: a disc with its bed depth at each vertex."""
    r = np.linspace(0, 1, n_rad)[:, None] ** 0.8 * radius
    a = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)[None, :]
    X = cx + r * np.cos(a); Z = cz + r * np.sin(a)
    bed = e_fn(X, Z)
    P = np.stack([X, np.full_like(X, y), Z], -1).reshape(-1, 3)
    tris = []
    for i in range(n_rad - 1):
        for j in range(n_ring):
            j2 = (j + 1) % n_ring
            a0 = i * n_ring + j; a1 = i * n_ring + j2; b0 = a0 + n_ring; b1 = a1 + n_ring
            tris += [a0, b1, b0, a0, a1, b1]
    idx = np.array(tris, np.uint32)
    p0, p1, p2 = P[idx[0]], P[idx[1]], P[idx[2]]
    if np.cross(p1 - p0, p2 - p0)[1] < 0:
        idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
    N = np.tile(np.array([0, 1, 0], np.float32), (len(P), 1))
    return pack.mesh(P, idx, normal=N, _WD=("f32", (y - bed).reshape(-1)))


def main():
    t00 = time.time()
    stalks = load_stalks()
    track = L.Track()
    pack = Pack(FILM / "geo" / "terrain.bin", rel="geo/terrain.bin")
    out = {"tiles": {}, "water": {}, "stats": {}}

    # ---- corridor strip (curvilinear)
    s0, s1 = corridor_extent(track)
    s = np.arange(s0, s1, CORRIDOR_SPACING)
    w = np.arange(-CORRIDOR_HALF_WIDTH, CORRIDOR_HALF_WIDTH + 1e-6, CORRIDOR_SPACING)
    c, tan = track.at(s)
    nrm = np.stack([tan[:, 1], -tan[:, 0]], 1)             # to the right of travel in (x, z)
    X = c[:, None, 0] + w[None, :] * nrm[:, None, 0]
    Z = c[:, None, 1] + w[None, :] * nrm[:, None, 1]
    t0 = time.time()
    e = T.evaluate(X, Z, CORRIDOR_SPACING, stalks=stalks)
    g, idx = pack_tile(pack, "corridor", X, Z, e, 0.0)
    out["tiles"]["corridor"] = g
    out["stats"]["corridor"] = {"vertices": int(X.size), "triangles": int(idx.size // 3), "seconds": round(time.time() - t0, 1)}
    print("corridor", X.shape, out["stats"]["corridor"], flush=True)
    del e

    # ---- rectangular tiles
    order = ["head", "bench", "front", "fan", "mid", "far"]
    finer = {"head": [], "bench": [], "front": ["head", "bench"], "fan": ["front", "bench"], "mid": ["fan", "bench"], "far": ["mid"]}
    for name in order:
        x0, x1, z0, z1, sp = RECT_TILES[name]
        xs = np.arange(x0, x1 + sp * 0.5, sp); zs = np.arange(z0, z1 + sp * 0.5, sp)
        X, Z = np.meshgrid(xs, zs)
        t0 = time.time()
        e = T.evaluate(X, Z, sp, stalks=stalks if sp <= 0.5 else None)
        sink = np.zeros_like(X)
        drop = max(0.05, sp * 0.6)
        for f in finer[name]:
            ins = rect_inside(X, Z, RECT_TILES[f], RECT_TILES[f][4] * 2 + sp)
            sink = np.maximum(sink, drop * smoothstep(0.0, sp * 2 + 0.3, ins))
        if name == "bench":
            # head overlaps the bench's southern edge; the corridor runs through it
            ins = rect_inside(X, Z, RECT_TILES["head"], 0.3)
            sink = np.maximum(sink, drop * smoothstep(0.0, 0.6, ins))
            near = (np.abs(X - 0) < 60) & (Z > -30) & (Z < 75)
            d = np.full(X.shape, 99.0); sa = np.zeros(X.shape)
            d[near], sa[near] = track.distance(X[near], Z[near])
            inside = (CORRIDOR_HALF_WIDTH - 0.25 - d) * (sa < s1 - 0.4) * (sa > 0.3)
            sink = np.maximum(sink, drop * smoothstep(0.0, 0.5, inside))
        if name == "head":
            d, sa = track.distance(X, Z)
            inside = (CORRIDOR_HALF_WIDTH - 0.2 - d) * (sa < s1 - 0.3)
            sink = np.maximum(sink, 0.04 * smoothstep(0.0, 0.3, inside))
        g, idx = pack_tile(pack, name, X, Z, e, sink)
        out["tiles"][name] = g
        if name == "bench":
            # the bench carries only the fan's fringe; its own pools and puddles are discs (below)
            ins = rect_inside(X, Z, RECT_TILES["head"], 0.0)
            e["water"] = np.where((ins > 0) | (e["trav"] < 0.9), np.nan, e["water"])
            wm = water_mesh(pack, X, Z, e, idx)
            if wm:
                out["water"][name] = wm
        if name in ("head", "front", "fan", "mid", "far"):
            # a tile's water is dropped where a finer tile supplies it
            for f in finer[name]:
                if f == "bench":
                    continue
                ins = rect_inside(X, Z, RECT_TILES[f], 0.0)
                e["water"] = np.where(ins > 0, np.nan, e["water"])
            wm = water_mesh(pack, X, Z, e, idx)
            if wm:
                out["water"][name] = wm
        out["stats"][name] = {"vertices": int(X.size), "triangles": int(idx.size // 3), "seconds": round(time.time() - t0, 1)}
        print(name, X.shape, out["stats"][name], flush=True)
        del e

    # ---- bench pools and puddles
    def bed(X, Z):
        return T.evaluate(X, Z, 0.05, stalks=None)["h"]
    for i, (px, pz, pr, pd) in enumerate(L.POOLS):
        out["water"][f"pool{i}"] = disc(pack, px, pz, T._pool_level(px, pz, pr), pr * 1.5, bed)
    for i, (px, pz, pr) in enumerate(L.PUDDLES):
        out["water"][f"puddle{i}"] = disc(pack, px, pz, T.puddle_level(px, pz), pr * 1.45, bed, n_ring=32, n_rad=10)
    pack.close()
    out["stats"]["bytes"] = pack.offset
    out["stats"]["seconds"] = round(time.time() - t00, 1)
    write_json(GEN / "terrain.json", out)
    print("terrain.bin %.1f MB, %.0f s" % (pack.offset / 1e6, time.time() - t00))


if __name__ == "__main__":
    main()
