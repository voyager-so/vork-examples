"""Step 45: plant the flora.

Where a thing grows here is decided by four fields from step 35: how much of the star it can
see (lit), how far above the water table it stands (hw), salt, and frost. Light arrives
sideways, so a plant's worst competitor is the one standing sunward of it: the taller forms
grow in ranks across the light, like tiger bush, and nothing grows in a permanent shadow.

  mat      the waterline itself, wherever light reaches it
  comb     moist ground: the dark ribbon along every channel
  shingle  drier gravel and salty margins
  fan      near water and in full light, in ranks about two metres apart
  tree     bar crests, in ranks tens of metres apart; a planted avenue along the camera's path
  litter   under and downwind (+X) of everything

Small forms are planted singly near the camera's low path and thin out with distance
(the ground material paints them beyond). Nothing stands in the camera's way.

Writes generated/film/flora/inst_*.bin and generated/work/flora_nodes.json
Run:  python3 scene/45_scatter.py
"""
import json
import sys

import numpy as np

import campath
import world
from common import WORK, Buffers, fbm2, hash01, quat_axis_angle, quat_mul, smoothstep, write_json
from terrainlib import Terrain

rng = np.random.default_rng(4501)


def candidates(x0, x1, z0, z1, cell, seed):
    nx = int(np.ceil((x1 - x0) / cell)); nz = int(np.ceil((z1 - z0) / cell))
    i, j = np.meshgrid(np.arange(nx), np.arange(nz))
    i = i.ravel(); j = j.ravel()
    return (x0 + (i + hash01(i, j, seed)) * cell, z0 + (j + hash01(i, j, seed + 1)) * cell, hash01(i, j, seed + 2))


def main():
    T = Terrain()
    lib = json.load(open(WORK / 'flora' / 'library.json'))['prototypes']
    protos = {}
    for p in lib:
        protos.setdefault(p['species'], []).append(p)
    rocks = np.load(WORK / 'rocks' / 'placed.npz')['occluders']
    placed = {p['name']: [] for p in lib}       # rows: x, z, scale, yaw, health, hue, rnd

    tr = campath.track()

    def fields(x, z):
        f = {k: T.sample(k, x, z) for k in ('veg0', 'lit', 'hw', 'salt', 'frost', 'mat', 'wet', 'fw', 'ridge')}
        f['veg'] = f.pop('veg0')                               # the unpainted field (the mesh's own copy fades with distance)
        return f

    def choose(species, n, size01, dead_frac):
        """Pick prototypes: larger plants are older; a share are dead variants."""
        pool = protos[species]
        live = [k for k, p in enumerate(pool) if not p['dead']]
        deadv = [k for k, p in enumerate(pool) if p['dead']]
        ages = np.array([pool[k]['age'] for k in live])
        target = np.clip(size01 + rng.normal(0, 0.22, n), 0, 1)
        pick = np.array(live)[np.abs(target[:, None] - ages[None, :]).argmin(1)]
        if deadv:
            isdead = rng.random(n) < dead_frac
            pick = np.where(isdead, np.array(deadv)[rng.integers(0, len(deadv), n)], pick)
        return pick

    def emit(species, x, z, scale, pick, health, yaw_sigma=0.16, clear_h=None, halfw=0.5):
        if len(x) == 0:
            return
        d, ch = campath.clearance(x, z)
        tall = scale * (clear_h if clear_h is not None else 1.0)
        keep = ~((d < halfw * scale + 0.55) & (tall > ch - 0.2)) & (d > 0.10 + 0.35 * halfw * scale)
        if species in ('fan', 'tree'):
            # the opening looks back over the frost flats: keep the first metres of that view to low forms
            keep &= np.hypot(x - tr['x'][0], z - tr['z'][0]) > 6.5
        pool = protos[species]
        yaw = rng.normal(0, yaw_sigma, len(x))
        rows = np.stack([x, z, scale, yaw, health, rng.random(len(x)), rng.random(len(x))], -1)
        for k in np.unique(pick[keep]):
            m = keep & (pick == k)
            placed[pool[k]['name']].append(rows[m])

    low = tr['h'] < 8.0
    lx, lz = tr['x'][low], tr['z'][low]
    def near_track(x, z):
        """Distance to the low part of the camera's path (where small plants can be told apart)."""
        best = np.full(x.shape, 1e9)
        for i in range(0, len(lx), 6):
            best = np.minimum(best, np.hypot(x - lx[i], z - lz[i]))
        return best

    mx, mz = T.ax['mid']
    X0, X1, Z0, Z1 = mx[0] + 1, mx[-1] - 1, mz[0] + 1, mz[-1] - 1

    # ---- combs: the ribbon
    x, z, u = candidates(-60.0, 210.0, -85.0, 85.0, 0.115, 101)
    dt = near_track(x, z)
    lodf = np.clip((dt - 40.0) / 45.0, 0, 1)                    # 0 near, 1 far
    keepc = (dt < 95.0)
    x, z, u, lodf = x[keepc], z[keepc], u[keepc], lodf[keepc]
    f = fields(x, z)
    clump = smoothstep(-0.35, 0.25, fbm2(x / 2.6, z / 1.1, 3, seed=102))
    dens = 75.0 * f['veg'] ** 0.8 * clump * np.exp(-np.maximum(f['hw'], 0) / 0.5) * (1 - 0.93 * lodf)
    m = u < dens * 0.115 ** 2
    n = int(m.sum())
    s01 = rng.random(n) ** 1.6
    scale = (0.07 + 0.25 * s01) * (0.6 + 0.6 * f['veg'][m]) * (1 + 1.3 * lodf[m])
    emit('comb', x[m], z[m], scale, choose('comb', n, s01, 0.12), np.clip(0.72 + 0.5 * f['veg'][m] + rng.normal(0, 0.15, n), 0, 1), halfw=0.8, clear_h=0.95)

    # ---- shingles: gravel and salty margins
    x, z, u = candidates(-60.0, 210.0, -85.0, 85.0, 0.2, 111)
    dt = near_track(x, z)
    lodf = np.clip((dt - 40.0) / 45.0, 0, 1)
    keepc = dt < 95.0
    x, z, u, lodf = x[keepc], z[keepc], u[keepc], lodf[keepc]
    f = fields(x, z)
    clump = smoothstep(-0.2, 0.4, fbm2(x / 1.9, z / 1.9, 3, seed=112))
    dry = smoothstep(0.08, 0.3, f['hw']) * np.exp(-np.maximum(f['hw'] - 0.3, 0) / 0.9)
    dens = 22.0 * smoothstep(0.03, 0.55, f['lit']) ** 1.2 * dry * clump * (1 - 0.5 * f['salt']) * (1 - f['frost']) * f['fw'] * (1 - 0.9 * lodf) * (1 - smoothstep(0.4, 1.2, f['ridge']))
    m = u < dens * 0.2 ** 2
    n = int(m.sum())
    s01 = rng.random(n) ** 2.0
    scale = (0.05 + 0.2 * s01) * (1 + 1.2 * lodf[m])
    emit('shingle', x[m], z[m], scale, choose('shingle', n, s01, 0.08 + 0.2 * f['salt'][m]), np.clip(0.9 - 0.6 * f['salt'][m] + rng.normal(0, 0.15, n), 0, 1), halfw=0.7, clear_h=0.55)

    # ---- cushions: old, slow domes on the gravel bars, largest where nothing taller shades them
    x, z, u = candidates(-60.0, 260.0, -110.0, 110.0, 0.55, 115)
    dt = near_track(x, z)
    keepc = dt < 120.0
    x, z, u, dt = x[keepc], z[keepc], u[keepc], dt[keepc]
    f = fields(x, z)
    clump = smoothstep(-0.15, 0.35, fbm2(x / 4.5, z / 3.0, 3, seed=116))
    dry = smoothstep(0.10, 0.3, f['hw']) * np.exp(-np.maximum(f['hw'] - 0.4, 0) / 1.2)
    dens = 1.5 * smoothstep(0.03, 0.5, f['lit']) * dry * clump * (1 - 0.4 * f['salt']) * (1 - f['frost']) * f['fw'] * (1 - smoothstep(0.4, 1.2, f['ridge']))
    m = u < dens * 0.55 ** 2
    n = int(m.sum())
    s01 = rng.random(n) ** 2.4
    emit('cushion', x[m], z[m], 0.16 + 0.95 * s01, choose('cushion', n, s01, 0.0), np.clip(0.95 - 0.5 * f['salt'][m] - 0.3 * s01 * rng.random(n) + rng.normal(0, 0.1, n), 0, 1),
         yaw_sigma=0.25, halfw=0.7, clear_h=0.3)

    # ---- the cold shade behind the ridge: what the frost killed still stands, and cushions hang on
    x, z, u = candidates(-70.0, 22.0, -60.0, 60.0, 0.45, 181)
    dt = near_track(x, z)
    keepc = dt < 45.0
    x, z, u, dt = x[keepc], z[keepc], u[keepc], dt[keepc]
    f = fields(x, z)
    shade = f['frost'] * f['fw'] * (f['hw'] > 0.02) * (1 - smoothstep(0.4, 1.2, f['ridge'])) * (1 - smoothstep(0.1, 0.3, f['lit']))
    clump = smoothstep(-0.1, 0.4, fbm2(x / 3.5, z / 2.0, 3, seed=182))
    near_w = np.exp(-np.maximum(f['hw'], 0) / 0.35)
    m = u < (1.6 * near_w + 0.25) * shade * clump * 0.45 ** 2 * (1 - 0.6 * np.clip((dt - 20.0) / 25.0, 0, 1))
    n = int(m.sum())
    kind = rng.choice(['comb', 'fan', 'shingle', 'cushion'], n, p=[0.42, 0.2, 0.2, 0.18])
    for sp, (lo, hi), ch in (('comb', (0.08, 0.26), 0.95), ('fan', (0.14, 0.45), 1.15), ('shingle', (0.05, 0.2), 0.55), ('cushion', (0.15, 0.7), 0.3)):
        k = kind == sp
        nk = int(k.sum())
        pool = protos[sp]
        deadv = [i for i, p in enumerate(pool) if p['dead']] or list(range(len(pool)))
        pick = np.array(deadv)[rng.integers(0, len(deadv), nk)] if sp != 'cushion' else rng.integers(0, len(pool), nk)
        emit(sp, x[m][k], z[m][k], rng.uniform(lo, hi, nk), pick, rng.uniform(0.0, 0.35, nk) if sp != 'cushion' else rng.uniform(0.3, 0.8, nk), halfw=0.7, clear_h=ch)

    # ---- mats: the waterline
    x, z, u = candidates(-40.0, 140.0, -45.0, 45.0, 0.13, 121)
    dt = near_track(x, z)
    keepc = dt < 42.0
    x, z, u = x[keepc], z[keepc], u[keepc]
    f = fields(x, z)
    dens = 55.0 * f['mat'] ** 0.6 * (1 - np.clip((near_track(x, z) - 22.0) / 20.0, 0, 1))
    m = u < dens * 0.13 ** 2
    n = int(m.sum())
    s01 = rng.random(n)
    emit('mat', x[m], z[m], 0.10 + 0.14 * s01, choose('mat', n, s01, 0.0), np.clip(0.8 + rng.normal(0, 0.15, n), 0, 1), yaw_sigma=3.0, halfw=1.0, clear_h=0.15)

    # ---- fans: ranks across the light, over the whole braid plain
    xa, za, ua = candidates(X0, X1, Z0, Z1, 0.45, 131)
    xb, zb, ub = candidates(-30.0, 150.0, -45.0, 45.0, 0.3, 135)          # the garden gets a second, denser sowing
    kb = near_track(xb, zb) < 38.0
    x = np.concatenate([xa, xb[kb]]); z = np.concatenate([za, zb[kb]])
    cellsq = np.concatenate([np.full(len(xa), 0.45 ** 2), np.full(int(kb.sum()), 0.3 ** 2 * 2.2)])
    u = np.concatenate([ua, ub[kb]])
    f = fields(x, z)
    rank = smoothstep(0.1, 0.75, np.sin(2 * np.pi * (x + 1.6 * fbm2(z / 5.0, x / 40.0, 2, seed=132)) / 2.3))
    stand = smoothstep(-0.25, 0.3, fbm2(x / 14.0, z / 7.0, 3, seed=133))
    dens = 4.2 * f['veg'] * np.exp(-np.maximum(f['hw'] - 0.1, 0) / 0.55) * (0.25 + 0.75 * rank) * stand * smoothstep(0.15, 0.5, f['lit'])
    m = u < dens * cellsq
    n = int(m.sum())
    s01 = rng.random(n) ** 2.2
    giant = rng.random(n) < 0.012
    scale = np.where(giant, rng.uniform(0.9, 1.5, n), 0.14 + 0.5 * s01) * (0.7 + 0.5 * f['veg'][m])
    emit('fan', x[m], z[m], scale, choose('fan', n, np.where(giant, 0.95, s01), 0.14), np.clip(0.75 + 0.5 * f['veg'][m] + rng.normal(0, 0.18, n), 0, 1), halfw=0.7, clear_h=1.15)

    # ---- trees: ranks tens of metres apart, plus the avenue the camera flies
    x, z, u = candidates(X0 + 6, X1 - 6, Z0 + 6, Z1 - 6, 7.0, 141)
    f = fields(x, z)
    rank = smoothstep(0.45, 0.9, np.sin(2 * np.pi * (x + 9.0 * fbm2(z / 40.0, x / 300.0, 2, seed=142)) / 61.0))
    dens = 0.11 * smoothstep(0.2, 0.6, f['veg']) * smoothstep(0.1, 0.3, f['hw']) * (1 - smoothstep(0.9, 1.6, f['hw'])) * (0.12 + 0.88 * rank)
    dens *= (1 - smoothstep(-30.0, 45.0, 60.0 - np.abs(x - 62.0)) * (np.abs(z) < 30))      # keep the opening act clear of them
    m = u < dens * 49.0
    n = int(m.sum())
    s01 = rng.random(n) ** 1.5
    tx, tz, tH = list(x[m]), list(z[m]), list(2.4 + 5.0 * s01)
    s01 = list(s01)
    # the avenue: pairs either side of the path, heights rising toward the lift-off
    for ax_, side, H_ in ((66.0, 1, 3.4), (69.5, -1, 4.2), (79.0, 1, 5.2), (83.0, -1, 4.4), (92.0, -1, 6.3), (95.5, 1, 5.6),
                          (106.0, 1, 6.8), (110.0, -1, 7.4), (74.0, -1, 2.6), (88.0, 1, 3.0), (101.0, -1, 3.6)):
        i = np.argmin(np.abs(tr['x'] - ax_))
        tx.append(ax_); tz.append(tr['z'][i] + side * (0.6 * H_ * 0.62 + rng.uniform(0.9, 2.2))); tH.append(H_); s01.append((H_ - 2.4) / 5.0)
    tx, tz, tH, s01 = np.array(tx), np.array(tz), np.array(tH), np.array(s01)
    hw_t = T.sample('hw', tx, tz)
    ok = hw_t > 0.03
    tx, tz, tH, s01 = tx[ok], tz[ok], tH[ok], s01[ok]
    emit('tree', tx, tz, tH, choose('tree', len(tx), np.clip(s01, 0, 1), 0.10), np.clip(0.85 + rng.normal(0, 0.1, len(tx)), 0, 1), yaw_sigma=0.07, halfw=0.62, clear_h=1.0)

    # ---- beyond the braid plain's fine grid: the same ranks of fans and trees carried on down the valley
    for (cell, seed_, kind) in ((1.3, 161, 'fan'), (7.0, 171, 'tree')):
        x, z, u = candidates(-700.0, 2600.0, -760.0, 760.0, cell, seed_)
        outside = ~((x > X0 - 1) & (x < X1 + 1) & (z > Z0 - 1) & (z < Z1 + 1))
        x, z, u = x[outside], z[outside], u[outside]
        f = fields(x, z)
        if kind == 'fan':
            rank = smoothstep(0.1, 0.75, np.sin(2 * np.pi * (x + 1.6 * fbm2(z / 5.0, x / 40.0, 2, seed=132)) / 2.3))
            stand = smoothstep(-0.25, 0.3, fbm2(x / 14.0, z / 7.0, 3, seed=133))
            dens = 2.2 * f['veg'] * np.exp(-np.maximum(f['hw'] - 0.1, 0) / 0.55) * (0.25 + 0.75 * rank) * stand * smoothstep(0.15, 0.5, f['lit']) * (f['fw'] > 0.9)
            m = u < dens * cell ** 2
            n = int(m.sum()); s01 = rng.random(n) ** 2.0
            emit('fan', x[m], z[m], (0.22 + 0.6 * s01) * (0.7 + 0.5 * f['veg'][m]), choose('fan', n, s01, 0.14),
                 np.clip(0.75 + 0.5 * f['veg'][m] + rng.normal(0, 0.18, n), 0, 1), halfw=0.7, clear_h=1.15)
        else:
            rank = smoothstep(0.45, 0.9, np.sin(2 * np.pi * (x + 9.0 * fbm2(z / 40.0, x / 300.0, 2, seed=142)) / 61.0))
            dens = 0.11 * smoothstep(0.2, 0.6, f['veg']) * smoothstep(0.1, 0.3, f['hw']) * (1 - smoothstep(0.9, 1.6, f['hw'])) * (0.12 + 0.88 * rank) * (f['fw'] > 0.9)
            m = u < dens * cell ** 2
            n = int(m.sum()); s01 = rng.random(n) ** 1.5
            emit('tree', x[m], z[m], 2.4 + 5.0 * s01, choose('tree', n, s01, 0.10), np.clip(0.85 + rng.normal(0, 0.1, n), 0, 1), yaw_sigma=0.07, halfw=0.62, clear_h=1.0)

    # ---- litter: under the plants and in the lee (+X) of stones
    x, z, u = candidates(-40.0, 150.0, -55.0, 55.0, 0.22, 151)
    dt = near_track(x, z)
    keepc = dt < 50.0
    x, z, u = x[keepc], z[keepc], u[keepc]
    f = fields(x, z)
    drift = smoothstep(0.1, 0.5, fbm2(x / 3.0, z / 0.8, 3, seed=152))
    wrack = np.exp(-((f['hw'] - 0.06) / 0.035) ** 2)            # the strand line: what the water carried and left
    dens = (16.0 * f['veg'] + 4.0 * drift * f['fw'] * (f['hw'] > 0.02) + 45.0 * wrack * smoothstep(0.3, 0.6, fbm2(x / 1.7, z / 1.7, 2, seed=153) + 0.5)) * (1 - np.clip((near_track(x, z) - 25.0) / 25.0, 0, 1)) * (f['hw'] > 0.0)
    m = u < dens * 0.22 ** 2
    n = int(m.sum())
    kind = rng.choice(['flakes', 'flakes', 'sticks', 'sail'], n)
    for sp in ('flakes', 'sticks', 'sail'):
        k = kind == sp
        emit(sp, x[m][k], z[m][k], rng.uniform(0.05, 0.16, k.sum()) * (1.6 if sp == 'sail' else 1.0),
             rng.integers(0, len(protos[sp]), k.sum()), np.zeros(k.sum()), yaw_sigma=3.0, halfw=0.8, clear_h=0.3)
    # lee drifts behind stones
    big = rocks[(rocks[:, 2] > 0.1) & (rocks[:, 2] < 1.5)]
    bd = near_track(big[:, 0], big[:, 1])
    big = big[bd < 45.0]
    per = rng.poisson(2.2, len(big))
    bx = np.repeat(big[:, 0], per) + np.repeat(big[:, 2], per) * rng.uniform(1.0, 3.2, per.sum())
    bz = np.repeat(big[:, 1], per) + np.repeat(big[:, 2], per) * rng.normal(0, 0.45, per.sum())
    ok = T.sample('hw', bx, bz) > 0.01
    kind = rng.choice(['flakes', 'sticks', 'sail'], int(ok.sum()), p=[0.6, 0.25, 0.15])
    for sp in ('flakes', 'sticks', 'sail'):
        k = kind == sp
        emit(sp, bx[ok][k], bz[ok][k], rng.uniform(0.06, 0.18, k.sum()), rng.integers(0, len(protos[sp]), k.sum()), np.zeros(k.sum()),
             yaw_sigma=3.0, halfw=0.8, clear_h=0.3)

    # ---- write
    B = Buffers('flora')
    nodes = []; geometry = {}
    total = 0; counts = {}
    for p in lib:
        if not placed[p['name']]:
            continue
        rows = np.concatenate(placed[p['name']], 0)
        x, z, scale, yaw, health, hue, rnd = rows.T
        sink = 0.012 * scale if p['species'] in ('fan', 'comb', 'tree') else 0.0
        y = T.sample('Hd', x, z) - world.curvature_drop(x, z) - sink
        tilt = np.abs(rng.normal(0, 0.05, len(x))); tax = rng.uniform(0, 2 * np.pi, len(x))
        q = quat_mul(quat_axis_angle(np.stack([np.cos(tax), np.zeros_like(tax), np.sin(tax)], -1), tilt),
                     quat_axis_angle(np.tile([0.0, 1.0, 0.0], (len(x), 1)), yaw))
        S = scale[:, None] * rng.uniform(0.9, 1.1, (len(x), 3))
        name = p['name']
        inst = {'TRANSLATION': B.add(f'inst_{name}_T', np.stack([x, y, z], -1), 'vec3'),
                'ROTATION': B.add(f'inst_{name}_R', q, 'vec4'), 'SCALE': B.add(f'inst_{name}_S', S, 'vec3'),
                '_I': B.add(f'inst_{name}_V', np.stack([health, hue, np.zeros_like(hue), rnd], -1), 'vec4')}
        geometry[name] = p['geometry']
        mat_name = 'leaf_tree' if p['species'] == 'tree' else 'leaf'
        nodes.append({'type': 'mesh', 'name': f'flora_{name}', 'geometry': name, 'materials': [mat_name], 'instances': {'attributes': inst}})
        counts[p['species']] = counts.get(p['species'], 0) + len(x)
        total += len(x)
    lib_buffers = json.load(open(WORK / 'flora' / 'library.json'))['buffers']
    buffers = dict(lib_buffers); buffers.update(B.table)
    leaf_inputs = {'a': {'attribute': '_A'}, 'inst': {'attribute': '_I'}}
    materials = {'leaf': {'program': 'leaf', 'inputs': dict(leaf_inputs)},
                 'leaf_tree': {'program': 'leaf', 'inputs': dict(leaf_inputs, vein=0.3, gloss=0.42, decay=0.0)}}
    write_json(WORK / 'flora_nodes.json', {'nodes': nodes, 'geometry': geometry, 'buffers': buffers, 'materials': materials,
                                           'programs': {'leaf': {'file': 'programs/leaf.slang'}}})
    np.savez(WORK / 'flora' / 'placed.npz', **{k: np.concatenate(v, 0) for k, v in placed.items() if v})
    print('flora instances', total, counts)


if __name__ == '__main__':
    sys.exit(main())
