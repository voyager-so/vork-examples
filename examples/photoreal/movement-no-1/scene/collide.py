"""Interpenetration audit for the whole shot.

Each part's closed primitives are voxelised (ray parity along X, h = 0.1 mm) in the part's own frame and eroded by
one voxel (contact tolerance 0.1 mm: touching faces, pivots in holes, gear backlash). Surface samples of every other
part are transformed into that frame at each test time; a sample inside the eroded solid is a penetration.
Tested both ways for every pair whose world boxes overlap.
    python scene/collide.py [STEP_S] [WORKERS]      (defaults: 1/96 s, up to 32 worker processes)"""
import os, sys, math, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage
import movement as mv
import animate as an
from mesh import T, Rx

H = 0.1


class Vox:
    def __init__(self, prims, h=H, pad=2):
        P = np.concatenate([m.p for m in prims]).astype(np.float64)
        lo = P.min(0) - pad * h; hi = P.max(0) + pad * h
        self.lo = lo; self.h = h
        self.n = np.ceil((hi - lo) / h).astype(int) + 1
        occ = np.zeros(self.n, bool)
        for m in prims:
            occ |= self._parity(m)
        self.solid = occ
        self.core = ndimage.binary_erosion(occ, iterations=1)

    def _parity(self, m):
        h = self.h; lo = self.lo; nx, ny, nz = self.n
        tri = m.p[m.idx.reshape(-1, 3)].astype(np.float64) - lo
        hits_c = []; hits_x = []
        Y = tri[:, :, 1] / h; Z = tri[:, :, 2] / h; X = tri[:, :, 0] / h
        j0 = np.ceil(Y.min(1) - 1e-9).astype(int); j1 = np.floor(Y.max(1) + 1e-9).astype(int)
        k0 = np.ceil(Z.min(1) - 1e-9).astype(int); k1 = np.floor(Z.max(1) + 1e-9).astype(int)
        ok = (j1 >= j0) & (k1 >= k0)
        for t in np.nonzero(ok)[0]:
            jj, kk = np.meshgrid(np.arange(j0[t], j1[t] + 1), np.arange(k0[t], k1[t] + 1), indexing='ij')
            jj = jj.ravel() + 1e-7; kk = kk.ravel() + 2.3e-7      # nudge off edges and vertices
            y0, y1, y2 = Y[t]; z0, z1, z2 = Z[t]
            d = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0)
            if abs(d) < 1e-14:
                continue
            a = ((y1 - jj) * (z2 - kk) - (y2 - jj) * (z1 - kk)) / d
            b = ((y2 - jj) * (z0 - kk) - (y0 - jj) * (z2 - kk)) / d
            c = 1 - a - b
            inside = (a >= 0) & (b >= 0) & (c >= 0)
            if not inside.any():
                continue
            x = a[inside] * X[t, 0] + b[inside] * X[t, 1] + c[inside] * X[t, 2]
            hits_c.append(np.round(jj[inside]).astype(np.int64) * nz + np.round(kk[inside]).astype(np.int64))
            hits_x.append(x)
        occ = np.zeros(self.n, bool)
        if not hits_c:
            return occ
        col = np.concatenate(hits_c); xs = np.concatenate(hits_x)
        o = np.lexsort((xs, col)); col = col[o]; xs = xs[o]
        starts = np.r_[0, np.nonzero(np.diff(col))[0] + 1]; ends = np.r_[starts[1:], len(col)]
        for s, e in zip(starts, ends):
            if (e - s) % 2:
                continue  # grazing column; skip rather than guess
            c = col[s]; j, k = divmod(int(c), nz)
            xx = xs[s:e]
            for q in range(0, e - s, 2):
                i0 = int(math.ceil(xx[q])); i1 = int(math.floor(xx[q + 1]))
                if i1 >= i0:
                    occ[max(i0, 0):min(i1, nx - 1) + 1, j, k] = True
        return occ

    def inside(self, pts):
        g = np.round((pts - self.lo) / self.h).astype(int)
        ok = np.all((g >= 0) & (g < self.n), 1)
        out = np.zeros(len(pts), bool)
        gg = g[ok]
        out[ok] = self.core[gg[:, 0], gg[:, 1], gg[:, 2]]
        return out


def surface_samples(prims, density=30.0, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for m in prims:
        tri = m.p[m.idx.reshape(-1, 3)].astype(np.float64)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = np.maximum(1, np.round(area * density)).astype(int)
        rep = np.repeat(np.arange(len(tri)), n)
        r1 = np.sqrt(rng.random(len(rep))); r2 = rng.random(len(rep))
        t = tri[rep]
        out.append(t[:, 0] * (1 - r1)[:, None] + t[:, 1] * (r1 * (1 - r2))[:, None] + t[:, 2] * (r1 * r2)[:, None])
        out.append(tri.reshape(-1, 3))
    return np.concatenate(out)


def world_mats(parts, G, t, tooth_ang):
    """4x4 world matrix per body (parts and teeth) at film time t."""
    names = list(parts.keys())
    off = an.offsets(t, names)
    ang = an.train_angles(t, G)
    W = {}
    for n, p in parts.items():
        M = T(*(p.pivot + off[n]))
        if n in ang:
            M = M @ Rx(ang[n])
        W[n] = M
        for c in p.children:
            W[c.name] = M @ T(*(c.pivot - p.pivot)) @ Rx(tooth_ang.get(c.name, 0.0))
    return W


def tooth_angles_at(t, pins):
    """Exactly the angles the scene keys (linear between 96 Hz keys, as vork interpolates)."""
    a = an.teeth_angles_at(t, pins)
    return {'tooth%02d' % i: float(a[i]) for i in range(mv.N_TEETH)}


def main():
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 1 / 96
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else min(os.cpu_count() or 1, 32)
    t0 = time.time()
    parts, G = mv.build()
    an.set_gears(G)
    pins = an.pin_angles()
    mv.add_pins(parts, pins)
    cy = parts['cylinder']
    cy.prims.append(cy.meshes['steel'][-1])       # pins collide too
    bodies = {}
    for n, p in parts.items():
        bodies[n] = p
        for c in p.children:
            c.pivot_world = c.pivot
            bodies[c.name] = c
    # local prims (relative to own pivot); comb teeth prims were added in world coords -> already pivot-relative
    vox = {}; samp = {}
    for n, b in bodies.items():
        vox[n] = Vox(b.prims)
        samp[n] = surface_samples(b.prims)
    print('voxelised %d bodies in %.1fs' % (len(bodies), time.time() - t0), flush=True)
    box = {n: (np.concatenate([m.p for m in b.prims]).min(0), np.concatenate([m.p for m in b.prims]).max(0)) for n, b in bodies.items()}
    same = lambda a, b: (a.startswith('tooth') and b == 'comb') or (b.startswith('tooth') and a == 'comb')
    times = np.arange(0, an.DURATION + 1e-9, step)
    global CTX
    an.teeth_track(pins)          # fill the cache before forking
    CTX = (parts, G, pins, bodies, vox, samp, box)
    import multiprocessing as mp
    chunks = [times[i::workers] for i in range(workers)]
    with mp.get_context('fork').Pool(workers) as pool:
        res = pool.map(_check_times, chunks)
    worst = {}
    for r in res:
        for k, v in r.items():
            if k not in worst or v[1] > worst[k][1]:
                worst[k] = v
    report(worst, times, step, t0)


def _check_times(times):
    parts, G, pins, bodies, vox, samp, box = CTX
    same = lambda a, b: (a.startswith('tooth') and b == 'comb') or (b.startswith('tooth') and a == 'comb')
    worst = {}
    for t in times:
        ta = tooth_angles_at(t, pins)
        W = world_mats(parts, G, t, ta)
        wb = {}
        for n in bodies:
            lo, hi = box[n]
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            cw = (np.c_[c, np.ones(8)] @ W[n].T)[:, :3]
            wb[n] = (cw.min(0) - 0.2, cw.max(0) + 0.2)
        names = list(bodies)
        # the desk top: nothing may go below the bedplate's resting underside (y = -4 mm)
        for n in names:
            Pw = (np.c_[samp[n], np.ones(len(samp[n]))] @ W[n].T)[:, :3]
            low = Pw[:, 1] < -4.0 - H
            if low.any():
                key = ('desk', n); cnt = int(low.sum())
                if key not in worst or cnt > worst[key][1]:
                    worst[key] = (float(t), cnt, Pw[low][0].round(2).tolist(), n, 'desk')
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if same(a, b):
                    continue
                if np.any(wb[a][1] < wb[b][0]) or np.any(wb[b][1] < wb[a][0]):
                    continue
                for x, y in ((a, b), (b, a)):
                    M = np.linalg.inv(W[y]) @ W[x]
                    P = (np.c_[samp[x], np.ones(len(samp[x]))] @ M.T)[:, :3]
                    hit = vox[y].inside(P)
                    if hit.any():
                        key = tuple(sorted((a, b)))
                        cnt = int(hit.sum())
                        if key not in worst or cnt > worst[key][1]:
                            worst[key] = (float(t), cnt, P[hit][0].round(2).tolist(), x, y)
    return worst


def report(worst, times, step, t0):
    print('checked %d times in %.1fs' % (len(times), time.time() - t0))
    for k, v in sorted(worst.items(), key=lambda kv: -kv[1][1]):
        print('PENETRATION %-30s worst t=%.3f samples=%d e.g. %s (%s in %s)' % ('/'.join(k), v[0], v[1], v[2], v[3], v[4]))
    if not worst:
        print('no penetration at %.4f s steps (tolerance %.2f mm)' % (step, H))
    json.dump({' / '.join(k): v for k, v in worst.items()}, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'generated', 'collide.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
