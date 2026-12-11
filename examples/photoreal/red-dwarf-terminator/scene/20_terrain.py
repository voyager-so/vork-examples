"""Step 20: ground heights on four nested grids.

  FAR    the whole visible world: a tensor grid, 2.4 m cells at the film site growing 0.4 % per cell to 60+ km
  MID    the braid plain around the flight, 0.3 m
  NEAR   the walk, 3.75 cm
  MACRO  the first metres along the stream, 7.5 mm (texture relief is added in step 35)

Each finer grid is cut out of its parent along parent cell lines and blended to the parent's
own facets at its rim, so the four meshes meet without cracks.

Writes generated/work/terrain/levels.npz (axes, heights, water table, world fields per level).
Run:  python3 scene/20_terrain.py        (TERMINATOR_DRAFT=1 halves every resolution)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import world
from common import WORK, smoothstep

DRAFT = int(os.environ.get('TERMINATOR_DRAFT', '0'))
OUT = WORK / 'terrain'


def far_axis(lo, hi, cell, reach, growth):
    n = int(round((hi - lo) / cell))
    core = lo + cell * np.arange(n + 1)
    steps = []
    s = cell; d = 0.0
    while d < reach:
        s *= (1.0 + growth); d += s; steps.append(d)
    steps = np.array(steps)
    return np.concatenate([(lo - steps)[::-1], core, hi + steps])


def levels():
    k = 2 if DRAFT else 1
    return [
        dict(name='far', x=far_axis(-240.0, 720.0, 2.4, 62000.0, 0.004 * (2.5 if DRAFT else 1)),
             z=far_axis(-300.0, 300.0, 2.4, 62000.0, 0.004 * (2.5 if DRAFT else 1)), fine=False),
        dict(name='mid', x=np.linspace(-144.0, 648.0, int(792 / (0.3 * k)) + 1), z=np.linspace(-252.0, 252.0, int(504 / (0.3 * k)) + 1), fine=False),
        dict(name='near', x=np.linspace(-30.0, 132.0, int(162 / (0.0375 * k)) + 1), z=np.linspace(-21.0, 21.0, int(42 / (0.0375 * k)) + 1), fine=True),
        dict(name='macro', x=np.linspace(-12.0, 27.0, int(39 / (0.0075 * k)) + 1), z=np.linspace(-3.75, 3.75, int(7.5 / (0.0075 * k)) + 1), fine=True),
    ]


def _eval(args):
    xs, zs, fine = args
    X, Z = np.meshgrid(xs, zs)
    H, W, parts = world.height(X, Z, fine)
    return H.astype(np.float64), W.astype(np.float32), {k: v.astype(np.float32) for k, v in parts.items()}


def evaluate(xs, zs, fine, pool):
    rows = max(1, int(400000 / len(xs)))
    jobs = [(xs, zs[i:i + rows], fine) for i in range(0, len(zs), rows)]
    res = pool.map(_eval, jobs)
    H = np.concatenate([r[0] for r in res], 0)
    W = np.concatenate([r[1] for r in res], 0)
    parts = {k: np.concatenate([r[2][k] for r in res], 0) for k in res[0][2]}
    return H, W, parts


def bilinear(xs, zs, G, X, Z):
    """Sample grid G[z, x] (axes xs, zs; may be non-uniform) at points."""
    ix = np.clip(np.searchsorted(xs, X, side='right') - 1, 0, len(xs) - 2)
    iz = np.clip(np.searchsorted(zs, Z, side='right') - 1, 0, len(zs) - 2)
    fx = (X - xs[ix]) / (xs[ix + 1] - xs[ix]); fz = (Z - zs[iz]) / (zs[iz + 1] - zs[iz])
    return (G[iz, ix] * (1 - fx) * (1 - fz) + G[iz, ix + 1] * fx * (1 - fz)
            + G[iz + 1, ix] * (1 - fx) * fz + G[iz + 1, ix + 1] * fx * fz)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    parent = None
    with Pool(int(os.environ.get('TERMINATOR_JOBS', '20'))) as pool:
        for lv in levels():
            t = time.time()
            xs, zs = lv['x'], lv['z']
            H, W, parts = evaluate(xs, zs, lv['fine'], pool)
            if parent is not None:
                pxs, pzs, PH = parent
                # blend to the parent's facets over a margin of 6 parent cells at the rim
                pc = np.median(np.diff(pxs[(pxs >= xs[0]) & (pxs <= xs[-1])]))
                m = 6 * pc
                X, Z = np.meshgrid(xs, zs)
                edge = np.minimum(np.minimum(X - xs[0], xs[-1] - X), np.minimum(Z - zs[0], zs[-1] - Z))
                w = smoothstep(0.0, m, edge)
                H = bilinear(pxs, pzs, PH, X, Z) * (1 - w) + H * w
            name = lv['name']
            out[f'{name}_x'] = xs; out[f'{name}_z'] = zs
            out[f'{name}_H'] = H.astype(np.float32); out[f'{name}_W'] = W
            for kk, v in parts.items():
                out[f'{name}_{kk}'] = v
            parent = (xs, zs, H)
            print(name, H.shape, 'verts', H.size, 'h', float(H.min()), float(H.max()), round(time.time() - t, 1), 's', flush=True)
    np.savez(OUT / 'levels.npz', **out)


if __name__ == '__main__':
    sys.exit(main())
