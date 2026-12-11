"""Step 35: light, ecology masks, relief and meshes for the ground and the water.

1. Sun exposure. The star never moves, so each point of ground has one permanent answer to
   "how much of the disc can I see?". The star is due +X, so this is a sweep along grid rows:
   for a set of elevations across the disc, a running maximum from the sunward side says
   whether terrain or a rock stands in the way.
2. Masks, per vertex, from exposure and the water table:
     m0 = (wet, salt, grain, mat)     m1 = (frost, lit, rust, veg)
3. The macro grid takes the scanned displacement of the same materials its shader shows.
4. Meshes: four nested ground grids with holes for their children, and water sheets hung
   at the water table (the ground hides them wherever it stands higher).

Writes generated/film/ground/*.bin, generated/work/terrain/masks.npz, generated/work/ground_nodes.json
Run:  python3 scene/35_ground.py
"""
import json
import sys
import time

import numpy as np
from PIL import Image

import world
from common import ASSETS, FILM, WORK, Buffers, fbm2, grid_indices, smoothstep, write_json
from terrainlib import Terrain, ORDER

Image.MAX_IMAGE_PIXELS = None
SKY = json.load(open(FILM / 'sky' / 'sky.json'))
ELEV = SKY['star']['elevation_rad']
HALF = SKY['star']['angular_diameter_rad'] / 2
K = 10
_y = (np.arange(K) + 0.5) / K * 2 - 1
ELEVS = np.maximum(ELEV + _y * HALF, np.radians(0.04))
WEIGHTS = np.sqrt(1 - _y ** 2); WEIGHTS = WEIGHTS / WEIGHTS.sum()
TANS = np.tan(ELEVS)

# ground layers: (texture id, real tile size in metres, displacement depth in metres)
LAYERS = {'silt': ('dry_ground_01', 4.0, 0.010), 'sand': ('pebbles', 4.0, 0.012),
          'gravel': ('rocks_ground_01', 2.0, 0.035), 'cobble': ('ganges_river_pebbles', 2.16, 0.045)}


def layer_weights(g):
    """Weights of silt, sand, gravel, cobble for grain g in 0..1 (the shader uses the same hats)."""
    ws = 1.0 - smoothstep(0.08, 0.30, g)
    wa = smoothstep(0.08, 0.30, g) * (1.0 - smoothstep(0.42, 0.60, g))
    wg = smoothstep(0.42, 0.60, g) * (1.0 - smoothstep(0.74, 0.90, g))
    wc = smoothstep(0.74, 0.90, g)
    return ws, wa, wg, wc


def exposure(levels, occ):
    """Lit fraction of the disc per vertex, per level, coarse to fine."""
    lit = {}
    parentA = None
    for name in reversed(ORDER):
        xs, zs, H = levels[name]
        Heff = H - world.curvature_drop(xs[None, :], zs[:, None])
        Hocc = Heff.copy()
        if name != 'far' and len(occ):
            dx = xs[1] - xs[0]; dz = zs[1] - zs[0]
            inside = (occ[:, 0] > xs[0]) & (occ[:, 0] < xs[-1]) & (occ[:, 1] > zs[0]) & (occ[:, 1] < zs[-1]) & (occ[:, 2] > 1.2 * dx)
            for ox, oz, r, top in occ[inside]:
                i0 = max(int((ox - r - xs[0]) / dx), 0); i1 = min(int((ox + r - xs[0]) / dx) + 2, len(xs))
                j0 = max(int((oz - r - zs[0]) / dz), 0); j1 = min(int((oz + r - zs[0]) / dz) + 2, len(zs))
                d2 = ((xs[None, i0:i1] - ox) ** 2 + (zs[j0:j1, None] - oz) ** 2) / (r * r)
                dome = top * np.sqrt(np.maximum(1.0 - d2, 0.0))
                Hocc[j0:j1, i0:i1] = np.maximum(Hocc[j0:j1, i0:i1], Heff[j0:j1, i0:i1] + dome)
        frac = np.zeros(H.shape, dtype=np.float32)
        frac_up = np.zeros(H.shape, dtype=np.float32)
        recv = 0.35 if name == 'far' else 0.15            # a plant's collectors stand this far off the ground
        A = []
        for k in range(K):
            v = (Hocc - TANS[k] * xs[None, :]).astype(np.float64)
            if parentA is not None:
                pxs, pzs, PA = parentA
                col = min(np.searchsorted(pxs, xs[-1], side='right'), len(pxs) - 1)
                bound = np.interp(zs, pzs, PA[k][:, col])
                v[:, -1] = np.maximum(v[:, -1], bound)
            a = np.maximum.accumulate(v[:, ::-1], axis=1)[:, ::-1]
            A.append(a.astype(np.float32) if name == 'far' else a)
            ahead = np.concatenate([a[:, 1:], a[:, -1:]], axis=1)
            # lit if nothing sunward rises above the ray; a small bias forgives grid noise
            bias = 0.15 * TANS[k] * np.gradient(xs)[None, :] + 1e-4
            frac += WEIGHTS[k] * ((ahead + TANS[k] * xs[None, :]) <= Heff + bias)
            frac_up += WEIGHTS[k] * ((ahead + TANS[k] * xs[None, :]) <= Heff + recv)
        lit[name] = (frac, frac_up)
        parentA = (xs, zs, A)
        print('exposure', name, 'mean lit ground', float(frac.mean()), 'at plant height', float(frac_up.mean()), flush=True)
    return lit


def masks_for(name, xs, zs, H, W, P, lit0, lit):
    X, Z = np.meshgrid(xs, zs)
    fw = P['fw']
    hw = np.where(fw > 0, H - W, 5.0)                       # height above the water table
    n1 = fbm2(X / 9.0, Z / 2.2, 3, seed=201)               # wind-streaked (long in x)
    n2 = fbm2(X / 1.7, Z / 1.7, 3, seed=202)
    n3 = fbm2(X / 23.0, Z / 23.0, 3, seed=203)
    c = np.maximum(P['c1'], P['c2'])
    hero = np.minimum(P['hero'] / 0.3, 1.0)
    cold = smoothstep(70.0, 16.0, X)                        # the ridge's long shadow is the cold edge of the garden
    evap = smoothstep(-150.0, 500.0, X) * 0.6 + 0.4

    under = smoothstep(0.02, -0.02, hw)
    wet = 1.0 - smoothstep(0.0, 0.10 + 0.07 * (n2 + 0.5), hw)
    frost = (1.0 - smoothstep(0.12, 0.5, lit0)) * cold * smoothstep(-0.01, 0.05, hw) * smoothstep(-0.55, 0.05, n2 + 0.5 * n1 + 0.9 * (1 - lit0) - 0.4)
    frost = np.clip(frost * fw + (1 - fw) * (1.0 - smoothstep(0.1, 0.4, lit0)) * 0.5 * cold, 0, 1)
    ring = smoothstep(0.05, 0.14, hw) * (1.0 - smoothstep(0.22, 0.6 + 0.3 * n3, hw))
    crust = smoothstep(0.35, 0.9, P['terr']) * smoothstep(-0.15, 0.35, n3 + 0.6 * n1)
    salt = np.clip((0.75 * ring * (0.6 + 0.8 * (n1 + 0.4)) + 0.55 * crust) * evap, 0, 1) * (1.0 - 0.85 * frost) * fw
    grain = np.clip(0.36 + 0.42 * c + 0.5 * hero + 0.22 * n3 + 0.16 * n1 - 0.30 * smoothstep(0.3, 1.0, P['terr'])
                    + 0.35 * smoothstep(0.2, 1.2, P['ridge']), 0.0, 1.0)
    if 'c3' in P:
        grain = np.clip(grain + 0.25 * P['c3'], 0, 1)
    mat = smoothstep(-0.12, -0.02, hw) * (1.0 - smoothstep(0.03, 0.14, hw)) * np.sqrt(smoothstep(0.03, 0.55, lit)) * smoothstep(-0.3, 0.2, n2 + n3) * (1 - 0.7 * salt) * fw
    rust = smoothstep(0.25, 0.6, fbm2(X / 31.0, Z / 13.0, 3, seed=204)) * (1.0 - smoothstep(0.02, 0.2, np.abs(hw))) * fw
    moist = np.exp(-np.maximum(hw, 0.0) / 0.42) + 0.10
    lit_rel = smoothstep(0.03, 0.55, lit)                   # most ground sees only part of the disc; plants take what there is
    veg = np.clip(lit_rel ** 1.2 * np.minimum(moist, 1.0) * (1.0 - 0.8 * salt) * (1.0 - frost) * smoothstep(0.0, 0.05, hw), 0, 1) * fw
    veg = veg * (1.0 - smoothstep(0.5, 1.5, P['ridge']))
    m0 = np.stack([np.maximum(wet, under) * fw, salt, grain, mat], -1).astype(np.float32)
    m1 = np.stack([frost, lit, rust, veg], -1).astype(np.float32)
    return m0, m1, hw


_disp_cache = {}


def disp_map(tex):
    if tex not in _disp_cache:
        im = Image.open(ASSETS / 'polyhaven' / tex / f'{tex}_disp_4k.jpg').convert('L')
        a = np.asarray(im, dtype=np.float32) / 255.0
        _disp_cache[tex] = a - a.mean()
    return _disp_cache[tex]


def sample_wrap(a, u, v):
    h, w = a.shape
    x = (u % 1.0) * w - 0.5; y = (v % 1.0) * h - 0.5
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = x - x0; fy = y - y0
    x1 = (x0 + 1) % w; y1 = (y0 + 1) % h; x0 %= w; y0 %= h
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x1] * fx * (1 - fy) + a[y1, x0] * (1 - fx) * fy + a[y1, x1] * fx * fy)


def texture_relief(xs, zs, grain):
    X, Z = np.meshgrid(xs, zs)
    out = np.zeros(X.shape, dtype=np.float32)
    for w, key in zip(layer_weights(grain), ('silt', 'sand', 'gravel', 'cobble')):
        tex, size, depth = LAYERS[key]
        if (w > 0).any():
            out += (w * depth * 2.2 * sample_wrap(disp_map(tex), X / size, Z / size)).astype(np.float32)
    return out


def main():
    t0 = time.time()
    T = Terrain()
    levels = {n: (T.ax[n][0], T.ax[n][1], T.grid(n, 'H').astype(np.float64)) for n in ORDER}
    occ = np.load(WORK / 'rocks' / 'placed.npz')['occluders']
    lit = exposure(levels, occ)

    B = Buffers('ground')
    nodes = []; mask_out = {}; allgeo = {}
    child = None
    final_H = {}
    for name in ORDER:                                       # fine to coarse so each parent knows its hole
        xs, zs, H = levels[name]
        P = {k: T.grid(name, k).astype(np.float64) for k in ('fw', 'c1', 'c2', 'terr', 'hero', 'ridge', 'act', 'ice')}
        if T.has(name, 'c3') and name in ('near', 'macro'):
            P['c3'] = T.grid(name, 'c3').astype(np.float64)
        W = T.grid(name, 'W').astype(np.float64)
        m0, m1, hw = masks_for(name, xs, zs, H, W, P, lit[name][0].astype(np.float64), lit[name][1].astype(np.float64))
        mask_out[f'{name}_veg0'] = m1[..., 3].copy()
        X, Z = np.meshgrid(xs, zs)
        # the small forms are planted singly only near the camera's low path; elsewhere they are paint
        dlow = np.abs(Z) * (X < 130) + np.hypot(X - 120.0, Z) * (X >= 130) + np.maximum(-10.0 - X, 0)
        if name in ('far', 'mid'):
            m1[..., 3] *= 0.75 * smoothstep(55.0, 95.0, dlow)
            if name == 'far':
                m1[..., 0] = np.where(P['ice'] > 0.5, 1.0, m1[..., 0])      # the sheet itself
        else:
            m1[..., 3] = 0.0
        Hd = H
        if name == 'macro':
            rel = texture_relief(xs, zs, m0[..., 2])
            edge = np.minimum(np.minimum(X - xs[0], xs[-1] - X), np.minimum(Z - zs[0], zs[-1] - Z))
            Hd = H + rel * smoothstep(0.0, 0.25, edge) * (1.0 - 0.7 * smoothstep(0.03, -0.05, hw))
        final_H[name] = Hd
        for i, kk in enumerate(('wet', 'salt', 'grain', 'mat')):
            mask_out[f'{name}_{kk}'] = m0[..., i]
        for i, kk in enumerate(('frost', 'lit', 'rust', 'veg')):
            mask_out[f'{name}_{kk}'] = m1[..., i]
        mask_out[f'{name}_hw'] = hw.astype(np.float32)
        mask_out[f'{name}_Hd'] = Hd.astype(np.float32)

        # normals from the final surface (non-uniform axes on the far grid)
        gz = np.gradient(Hd, zs, axis=0); gx = np.gradient(Hd, xs, axis=1)
        N = np.stack([-gx, np.ones_like(Hd), -gz], -1)
        N /= np.linalg.norm(N, axis=-1, keepdims=True)
        Y = Hd - world.curvature_drop(X, Z)
        keep = None
        if child is not None:
            cx, cz = child
            xc = 0.5 * (xs[1:] + xs[:-1]); zc = 0.5 * (zs[1:] + zs[:-1])
            inside = (xc[None, :] > cx[0]) & (xc[None, :] < cx[-1]) & (zc[:, None] > cz[0]) & (zc[:, None] < cz[-1])
            keep = ~inside
        idx = grid_indices(len(zs), len(xs), keep)
        geo = B.mesh(f'ground_{name}', np.stack([X, Y, Z], -1).reshape(-1, 3), idx, N.reshape(-1, 3),
                     extra={'_M0': m0.reshape(-1, 4), '_M1': m1.reshape(-1, 4)})
        nodes.append({'type': 'mesh', 'name': f'ground_{name}', 'geometry': f'ground_{name}', 'materials': ['ground']})
        geos = {f'ground_{name}': geo}
        child = (xs, zs)
        print('ground', name, Hd.shape, 'tris', len(idx) // 3, round(time.time() - t0, 1), 's', flush=True)
        allgeo.update(geos)

    np.savez(WORK / 'terrain' / 'masks.npz', **mask_out)

    # ---- water sheets: near (0.15 m) inside mid (0.6 m) inside far (the far grid's own vertices on the floor)
    def sheet(name, xs, zs, hole=None, level=None):
        X, Z = np.meshgrid(xs, zs)
        Wt = T.sample('W', X.ravel(), Z.ravel()).reshape(X.shape)
        fwv = T.sample('fw', X.ravel(), Z.ravel()).reshape(X.shape)
        Hg = T.sample('H', X.ravel(), Z.ravel()).reshape(X.shape)
        depth = np.clip(Wt - Hg, -0.5, 3.0)
        Wt = np.where(Wt < -1e4, Hg - 1.0, Wt)
        Y = Wt - world.curvature_drop(X, Z)
        # keep cells on the valley floor that have water somewhere near
        wetv = (depth > -0.06) & (fwv > 0.5)
        from scipy.ndimage import binary_dilation
        wetv = binary_dilation(wetv, iterations=2)
        cell = wetv[:-1, :-1] | wetv[1:, :-1] | wetv[:-1, 1:] | wetv[1:, 1:]
        cell &= (fwv[:-1, :-1] > 0.5)
        if hole is not None:
            xc = 0.5 * (xs[1:] + xs[:-1]); zc = 0.5 * (zs[1:] + zs[:-1])
            cell &= ~((xc[None, :] > hole[0]) & (xc[None, :] < hole[1]) & (zc[:, None] > hole[2]) & (zc[:, None] < hole[3]))
        idx = grid_indices(len(zs), len(xs), cell)
        if len(idx) == 0:
            return
        # compact the vertex set
        used = np.unique(idx)
        remap = np.zeros(X.size, dtype=np.uint32); remap[used] = np.arange(len(used))
        Pw = np.stack([X, Y, Z], -1).reshape(-1, 3)[used]
        info = np.stack([depth.ravel()[used], np.ones(len(used)), np.zeros(len(used)), np.zeros(len(used))], -1)
        geo = B.mesh(f'water_{name}', Pw, remap[idx], np.tile([0.0, 1.0, 0.0], (len(used), 1)), extra={'_WATER': info})
        allgeo[f'water_{name}'] = geo
        nodes.append({'type': 'mesh', 'name': f'water_{name}', 'geometry': f'water_{name}', 'materials': ['water']})
        print('water', name, 'verts', len(used), 'tris', len(idx) // 3, flush=True)

    nx_, nz_ = T.ax['near']; mx_, mz_ = T.ax['mid']; fx_, fz_ = T.ax['far']
    sheet('near', np.arange(nx_[0], nx_[-1] + 1e-6, 0.15), np.arange(nz_[0], nz_[-1] + 1e-6, 0.15))
    sheet('mid', np.arange(mx_[0], mx_[-1] + 1e-6, 0.6), np.arange(mz_[0], mz_[-1] + 1e-6, 0.6), hole=(nx_[0], nx_[-1], nz_[0], nz_[-1]))
    fxs = fx_[(fx_ > -9500) & (fx_ < 30000)]; fzs = fz_[(fz_ > -2500) & (fz_ < 2500)]
    sheet('far', fxs, fzs, hole=(mx_[0], mx_[-1], mz_[0], mz_[-1]))

    write_json(WORK / 'ground_nodes.json', {'nodes': nodes, 'geometry': allgeo, 'buffers': B.table})
    print('done', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    sys.exit(main())
