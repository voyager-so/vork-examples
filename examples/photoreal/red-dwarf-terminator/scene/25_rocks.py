"""Step 25: put the scanned rocks on the ground.

Rules, from large to small:
  cliff slabs  outcrops along the lava ridge, two of them standing either side of the notch
  boulders     rubble on the ridge; a few stranded on the bars and at terrace risers
  stones       lag in the channel beds and on bar heads; dense on the ridge
  cobbles      the walk: beds and bars, thinning on silt
  pebbles      the first metres only, by the hundred per square metre
Every stone is sunk into the ground by a fraction of its height and none stands in the camera's way.

Writes generated/film/rocks/inst_<proto>_{T,R,S}.bin, generated/work/rocks/placed.npz (for shadows
and scatter) and generated/work/rocks/nodes.json (scene fragment).
Run:  python3 scene/25_rocks.py
"""
import json
import sys

import numpy as np

import campath
import world
from common import WORK, Buffers, hash01, quat_axis_angle, quat_mul, smoothstep, write_json, fbm2
from terrainlib import Terrain

rng = np.random.default_rng(2507)


def candidates(x0, x1, z0, z1, cell, seed):
    nx = int(np.ceil((x1 - x0) / cell)); nz = int(np.ceil((z1 - z0) / cell))
    i, j = np.meshgrid(np.arange(nx), np.arange(nz))
    i = i.ravel(); j = j.ravel()
    x = x0 + (i + hash01(i, j, seed)) * cell
    z = z0 + (j + hash01(i, j, seed + 1)) * cell
    u = hash01(i, j, seed + 2)
    return x, z, u


def power_sizes(n, lo, hi, alpha=2.2):
    """Sizes with a power-law tail: many small, few large."""
    u = rng.random(n)
    a = 1.0 - alpha
    return (lo ** a + u * (hi ** a - lo ** a)) ** (1.0 / a)


def main():
    T = Terrain()
    lib = json.load(open(WORK / 'rocks' / 'library.json'))
    protos = lib['prototypes']
    basalt = json.load(open(WORK / 'rocks' / 'basalt.json'))
    for b in basalt['prototypes']:
        b['asset'] = 'basalt'
    protos = protos + basalt['prototypes']
    by_class = {}
    for p in protos:
        by_class.setdefault(p['class'], []).append(p)
    pebble_protos = [p for p in protos if p['name'] in ('moon_rock_01_LOD2', 'rock_09_LOD0', 'moon_rock_03_LOD0', 'moon_rock_06_LOD0',
                                                        'moon_rock_07_LOD0', 'namaqualand_stones_01_d', 'namaqualand_stones_01_b',
                                                        'moon_rock_02_LOD0', 'moon_rock_04_LOD0')]
    placed = {p['name']: [] for p in protos}      # rows: x, z, size, yaw, tilt_axis_angle..., sink
    occl = []                                      # x, z, radius, top height above ground (for the shadow sweep)

    def place(x, z, size, pool, sink=(0.12, 0.38), tilt=0.22, clear=True, margin=0.3, occ_radius=0.42):
        n = len(x)
        if n == 0:
            return
        pick = rng.integers(0, len(pool), n)
        hfrac = np.array([pool[k]['height'] for k in pick])
        sk = rng.uniform(sink[0], sink[1], n)
        top = size * hfrac * (1 - sk)
        keep = np.ones(n, bool)
        if clear:
            d, ch = campath.clearance(x, z)
            keep = ~((d < size * 0.55 + margin) & (top > ch - 0.3))
            keep &= ~(d < size * 0.5 + 0.03)                       # nothing right under the lens
        for k in range(len(pool)):
            m = keep & (pick == k)
            if m.any():
                rows = np.stack([x[m], z[m], size[m], rng.uniform(0, 2 * np.pi, m.sum()), rng.uniform(0, 2 * np.pi, m.sum()),
                                 np.abs(rng.normal(0, tilt, m.sum())), sk[m]], -1)
                placed[pool[k]['name']].append(rows)
        big = keep & (size > 0.12)
        occl.append(np.stack([x[big], z[big], occ_radius * size[big], top[big]], -1))

    # ---- the ridge: a flow front of columnar basalt, its fallen drums, and rubble
    col = [p for p in protos if p['class'] == 'colonnade']
    drums = [p for p in protos if p['class'] == 'drum']
    shards = [p for p in protos if p['class'] == 'shard']
    gapz = float(world.hero_stream_z(np.array([world.RIDGE_X]))[0])
    def breach(xx, zz, r):
        return abs(zz - float(world.hero_stream_z(np.array([xx]))[0])) < 1.45 + r or abs(zz - 47.0 - 0.3 * (xx - world.RIDGE_X)) < 2.0 + r
    rows_col = {p['name']: [] for p in col}
    def add_col(k, xx, zz, sc):
        p = col[k]
        r = p['radius'] * sc * 0.82
        if breach(xx, zz, r):
            return False
        rows_col[p['name']].append([xx, zz, sc, rng.uniform(0, 2 * np.pi), 0.0, 0.0, 0.0])
        occl.append(np.array([[xx, zz, r * 0.8, p['height'] * sc * 0.8]]))
        return True
    zz = -112.0
    while zz < 104.0:
        taper = float(smoothstep(118.0, 70.0, abs(zz + 8.0)))
        xr = float(world.ridge_line(np.array([zz]))[0])
        k = int(rng.integers(0, len(col)))
        add_col(k, xr + rng.uniform(0.2, 2.2), zz, rng.uniform(0.8, 1.2) * (0.55 + 0.45 * taper))            # the front
        if rng.random() < 0.75:
            add_col(int(rng.integers(0, len(col))), xr + rng.uniform(-4.5, -1.2), zz + rng.uniform(-1.5, 1.5), rng.uniform(0.6, 0.95) * (0.5 + 0.5 * taper))
        if rng.random() < 0.3:
            add_col(int(rng.choice([3, 6])), xr + rng.uniform(3.0, 6.0), zz + rng.uniform(-1.5, 1.5), rng.uniform(0.7, 1.0))   # outliers below the front
        zz += rng.uniform(2.0, 3.6)
    # the gate: tall stands either side of the notch
    for side, k, sc in ((+1, 2, 1.0), (-1, 7, 1.05), (+1, 0, 0.9), (-1, 5, 0.85)):
        r = col[k]['radius'] * sc * 0.82
        off = (1.5 + r) if abs(sc - 1.0) < 0.06 else (4.2 + r)
        zz_ = gapz + side * off
        xx_ = float(world.ridge_line(np.array([zz_]))[0]) + (0.8 if abs(sc - 1.0) < 0.06 else -1.5)
        while breach(xx_, zz_, r):
            zz_ += side * 0.2
        rows_col[col[k]['name']].append([xx_, zz_, sc, rng.uniform(0, 2 * np.pi), 0.0, 0.0, 0.0])
        occl.append(np.array([[xx_, zz_, r * 0.8, col[k]['height'] * sc * 0.8]]))
    # a few stands out on the plain
    for _ in range(26):
        xx_, zz_ = rng.uniform(60, 640), rng.uniform(-240, 240)
        if T.sample('fw', np.array([xx_]), np.array([zz_]))[0] > 0.9 and campath.clearance(np.array([xx_]), np.array([zz_]))[0][0] > 9.0:
            add_col(int(rng.integers(0, len(col))), xx_, zz_, rng.uniform(0.6, 1.1))
    for name, rws in rows_col.items():
        if rws:
            placed[name].append(np.array(rws))

    # fallen drums and spalls: thick at the foot of the front, thinning away
    x, z, u = candidates(-8.0, 40.0, -125.0, 115.0, 0.45, 13)
    r = T.sample('ridge', x, z)
    foot = np.exp(-np.abs(x - world.ridge_line(z) - 3.0) / 4.0)
    dens = (0.9 * smoothstep(0.05, 0.6, r) + 0.7 * foot) * 0.2025 * 1.3
    m = u < dens
    place(x[m], z[m], rng.uniform(0.8, 1.25, m.sum()), drums, sink=(0.1, 0.5), tilt=0.5, margin=0.25, occ_radius=0.3)
    x, z, u = candidates(-10.0, 44.0, -125.0, 115.0, 0.22, 14)
    r = T.sample('ridge', x, z)
    foot = np.exp(-np.abs(x - world.ridge_line(z) - 2.0) / 5.5)
    dens = (2.0 * smoothstep(0.02, 0.5, r) + 3.0 * foot) * 0.0484 * 2.2
    m = u < dens
    place(x[m], z[m], power_sizes(m.sum(), 0.08, 0.6, 2.4), by_class['stone'] + by_class['cobble'], sink=(0.1, 0.4), tilt=0.5, margin=0.12)
    # scanned boulders among them, sparingly
    x, z, u = candidates(-2.0, 34.0, -130.0, 118.0, 1.4, 11)
    r = T.sample('ridge', x, z)
    m = u < 0.2 * smoothstep(0.3, 1.5, r) * 1.96 * 0.5
    place(x[m], z[m], power_sizes(m.sum(), 0.5, 2.2, 1.9), by_class['boulder'], sink=(0.2, 0.45), tilt=0.3)

    # ---- the braid plain (mid): stranded stones and boulders
    mx, mz = T.ax['mid']
    x, z, u = candidates(mx[0] + 2, mx[-1] - 2, mz[0] + 2, mz[-1] - 2, 3.0, 21)
    c = np.maximum(T.sample('c1', x, z), T.sample('c2', x, z)); act = T.sample('act', x, z); terr = T.sample('terr', x, z)
    fwt = T.sample('fw', x, z)
    patch = smoothstep(-0.1, 0.5, fbm2(x / 60.0, z / 25.0, 3, seed=22))
    dens = (0.05 * c + 0.016 * act * patch + 0.004 + 0.03 * smoothstep(0.2, 0.6, terr) * (1 - smoothstep(0.6, 1.1, terr))) * 9.0 * fwt
    m = u < dens
    place(x[m], z[m], power_sizes(m.sum(), 0.25, 1.1, 2.4), by_class['stone'], margin=0.5)
    x, z, u = candidates(mx[0] + 5, mx[-1] - 5, mz[0] + 5, mz[-1] - 5, 9.0, 23)
    patch = smoothstep(0.0, 0.6, fbm2(x / 140.0, z / 60.0, 3, seed=24))
    m = u < (0.0009 + 0.0035 * patch) * 81.0 * T.sample('fw', x, z)
    place(x[m], z[m], power_sizes(m.sum(), 1.0, 3.6, 2.0), by_class['boulder'], sink=(0.2, 0.42), margin=1.0)

    # ---- the walk (near): cobbles
    nx_, nz_ = T.ax['near']
    x, z, u = candidates(nx_[0] + 0.3, nx_[-1] - 0.3, nz_[0] + 0.3, nz_[-1] - 0.3, 0.28, 31)
    c = np.maximum(np.maximum(T.sample('c1', x, z), T.sample('c2', x, z)), np.minimum(T.sample('hero', x, z) / 0.3, 1.0))
    c3 = T.sample('c3', x, z)
    patch = smoothstep(-0.25, 0.45, fbm2(x / 6.0, z / 3.0, 3, seed=32))
    dens = (0.5 + 5.5 * c + 2.2 * c3 * patch + 1.8 * patch) * 0.0784 * 1.2
    m = u < dens
    place(x[m], z[m], power_sizes(m.sum(), 0.05, 0.30, 2.6), by_class['cobble'] + by_class['stone'][3:], margin=0.12)

    # ---- the first metres (macro): pebbles
    px, pz = T.ax['macro']
    x, z, u = candidates(px[0] + 0.05, px[-1] - 0.05, pz[0] + 0.05, pz[-1] - 0.05, 0.055, 41)
    c = np.minimum(T.sample('hero', x, z) / 0.3, 1.0); c3 = T.sample('c3', x, z)
    patch = smoothstep(-0.3, 0.4, fbm2(x / 1.1, z / 0.6, 3, seed=42))
    dens = (40.0 + 230.0 * c + 120.0 * patch + 90.0 * c3) * 0.055 ** 2
    m = u < dens
    place(x[m], z[m], power_sizes(m.sum(), 0.012, 0.07, 2.8), pebble_protos, sink=(0.1, 0.45), tilt=0.35, margin=0.04)

    # ---- grit along the whole walk: gravel and basalt chips within a few metres of the lens
    tr = campath.track()
    lowm = tr['h'] < 3.0
    x, z, u = candidates(-13.0, 112.0, -16.0, 16.0, 0.075, 51)
    dtrk = np.full(x.shape, 1e9)
    for i in np.nonzero(lowm)[0][::8]:
        dtrk = np.minimum(dtrk, np.hypot(x - tr['x'][i], z - tr['z'][i]))
    near = dtrk < 6.0
    x, z, u, dtrk = x[near], z[near], u[near], dtrk[near]
    inmacro = (x > px[0]) & (x < px[-1]) & (z > pz[0]) & (z < pz[-1])
    patch = smoothstep(-0.3, 0.4, fbm2(x / 1.3, z / 0.5, 3, seed=52))
    c = np.maximum(np.minimum(T.sample('hero', x, z) / 0.3, 1.0), T.sample('c2', x, z))
    dens = (25.0 + 110.0 * patch + 120.0 * c) * 0.075 ** 2 * np.exp(-dtrk / 3.0) * np.where(inmacro, 0.35, 1.0)
    m = u < dens
    place(x[m], z[m], power_sizes(m.sum(), 0.012, 0.075, 2.7), pebble_protos + shards[:4], sink=(0.1, 0.45), tilt=0.4, margin=0.04)

    # ---- write
    B = Buffers('rocks')
    nodes = []
    allrows = []
    total = 0
    for p in protos:
        if not placed[p['name']]:
            continue
        rows = np.concatenate(placed[p['name']], 0)
        x, z, size, yaw, tax, tang, sink = rows.T
        y = T.height(x, z) - world.curvature_drop(x, z) - sink * size * p['height']
        q = quat_mul(quat_axis_angle(np.stack([np.cos(tax), np.zeros_like(tax), np.sin(tax)], -1), tang),
                     quat_axis_angle(np.tile([0.0, 1.0, 0.0], (len(x), 1)), yaw))
        an = rng.uniform(0.88, 1.14, (len(x), 3))
        S = size[:, None] * an
        name = p['name']
        inst = {'TRANSLATION': B.add(f'inst_{name}_T', np.stack([x, y, z], -1), 'vec3'),
                'ROTATION': B.add(f'inst_{name}_R', q, 'vec4'), 'SCALE': B.add(f'inst_{name}_S', S, 'vec3')}
        nodes.append({'type': 'mesh', 'name': f'rock_{name}', 'geometry': f'rock_{name}', 'materials': [f"rock_{p['asset']}"],
                      'instances': {'attributes': inst}})
        allrows.append(np.concatenate([rows, np.full((len(x), 1), protos.index(p))], 1))
        total += len(x)
        print(f"{name:28s} {len(x):7d}  size {size.min():.3f}..{size.max():.2f}")
    np.savez(WORK / 'rocks' / 'placed.npz', rows=np.concatenate(allrows, 0), occluders=np.concatenate(occl, 0))
    write_json(WORK / 'rocks' / 'nodes.json', {'nodes': nodes, 'buffers': B.table})
    print('rocks placed', total, 'occluders', sum(len(o) for o in occl))


if __name__ == '__main__':
    sys.exit(main())
