"""Step 23: columnar basalt, grown rather than scanned.

A lava flow that cools slowly cracks into columns: the contraction centres sit on a rough
hexagonal lattice and the cracks are the Voronoi walls between them. Each column then breaks
along cross joints into drums. Weather takes the outer columns first, so an outcrop steps down
from its core, and the drums it sheds lie at its foot.

  colonnade_NN  an outcrop: 40-120 columns with stepped tops, drums slightly out of true
  drum_NN       one fallen drum (a short polygonal prism with a dished or domed end)
  shard_NN      a spall: a wedge broken off a column

Prototype frame: +Y up, origin on the ground at the outcrop's centre, metres (real size).
Vertex attribute A = (column random, drum random, top 0/1, shelter 0..1).
Writes generated/film/rocks/<proto>_*.bin and generated/work/rocks/basalt.json
Run:  python3 scene/23_basalt.py
"""
import sys

import numpy as np
from scipy.spatial import Voronoi

from common import WORK, Buffers, fbm2, write_json


class Soup:
    def __init__(self):
        self.P = []; self.N = []; self.UV = []; self.A = []; self.I = []; self.n = 0

    def quad_strip(self, ring0, ring1, v0, v1, A):
        """Side walls between two closed rings (k,3); flat-shaded per face."""
        k = len(ring0)
        for i in range(k):
            j = (i + 1) % k
            a, b, c, d = ring0[i], ring0[j], ring1[j], ring1[i]
            n = np.cross(b - a, d - a); n /= max(np.linalg.norm(n), 1e-12)
            u0 = float(np.linalg.norm(ring0[:i + 1][1:] - ring0[:i + 1][:-1], axis=-1).sum()) if i > 0 else 0.0
            u1 = u0 + float(np.linalg.norm(b - a))
            self.P += [a, b, c, d]; self.N += [n] * 4
            self.UV += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            self.A += [A] * 4
            self.I += [self.n, self.n + 1, self.n + 2, self.n, self.n + 2, self.n + 3]
            self.n += 4

    def cap(self, ring, centre, A, flip=False):
        k = len(ring)
        for i in range(k):
            j = (i + 1) % k
            a, b, c = ring[i], ring[j], centre
            n = np.cross(b - a, c - a); n /= max(np.linalg.norm(n), 1e-12)
            if flip:
                a, b = b, a; n = -n
            self.P += [a, b, c]; self.N += [n] * 3
            self.UV += [(a[0], a[2]), (b[0], b[2]), (c[0], c[2])]
            self.A += [A] * 3
            self.I += [self.n, self.n + 1, self.n + 2]
            self.n += 3

    def done(self):
        return (np.array(self.P), np.array(self.N), np.array(self.UV), np.array(self.A), np.array(self.I, dtype=np.uint32))


def prism(S, poly, y0, y1, rng, col_rnd, shelter, top_open=True, chamfer=0.018, drum=(0.35, 1.1)):
    """One column from y0 to y1 as a stack of drums; poly is (k,2) counter-clockwise in (x,z)."""
    c = poly.mean(0)
    y = y0
    first = True
    while y < y1 - 1e-6:
        h = min(rng.uniform(*drum), y1 - y)
        if y1 - (y + h) < 0.12:
            h = y1 - y
        # each drum sits a little out of true on the one below
        off = rng.normal(0, 0.006, 2); rot = rng.normal(0, 0.02); sc = 1.0 - abs(rng.normal(0, 0.012))
        cs, sn = np.cos(rot), np.sin(rot)
        q = (poly - c) * sc
        q = np.stack([q[:, 0] * cs - q[:, 1] * sn, q[:, 0] * sn + q[:, 1] * cs], -1) + c + off
        drnd = rng.random()
        A = (col_rnd, drnd, 0.0, shelter)
        r0 = np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], -1)
        last = (y + h) >= y1 - 1e-6
        ch = chamfer * rng.uniform(0.5, 1.8)
        r1 = np.stack([q[:, 0], np.full(len(q), y + h - ch), q[:, 1]], -1)
        S.quad_strip(r0, r1, y, y + h - ch, A)
        qi = (q - (c + off)) * (1.0 - ch / max(np.linalg.norm(q - (c + off), axis=-1).mean(), 1e-6) * 1.3) + c + off
        r2 = np.stack([qi[:, 0], np.full(len(q), y + h), qi[:, 1]], -1)
        S.quad_strip(r1, r2, y + h - ch, y + h, (col_rnd, drnd, 0.5, shelter))
        if last or rng.random() < 0.9:
            dish = rng.normal(0, 0.012) if not last else rng.normal(0.0, 0.02)
            S.cap(r2, np.array([c[0] + off[0], y + h + dish, c[1] + off[1]]), (col_rnd, drnd, 1.0, shelter))
        y += h
        first = False


def colonnade(rng, radius=2.2, height=3.2, spacing=0.36, lean=0.08):
    S = Soup()
    # contraction centres: a jittered hexagonal lattice
    n = int(radius * 2.4 / spacing) + 4
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            pts.append(((i + 0.5 * (j % 2)) * spacing, j * spacing * 0.866))
    pts = np.array(pts) + rng.normal(0, spacing * 0.13, (len(pts), 2))
    vor = Voronoi(pts)
    ang0 = rng.uniform(0, 6.28)
    k1, k2 = rng.uniform(1.5, 3.5), rng.uniform(2.5, 5.0)
    seed = int(rng.integers(0, 10000))
    for pi, ri in enumerate(vor.point_region):
        reg = vor.regions[ri]
        if -1 in reg or len(reg) < 4:
            continue
        c = pts[pi]
        r = np.hypot(c[0] / 1.25, c[1])
        th = np.arctan2(c[1], c[0])
        foot = radius * (0.72 + 0.18 * np.sin(th * k1 + ang0) + 0.12 * np.sin(th * k2 - ang0) + 0.25 * fbm2(c[0] / 1.1, c[1] / 1.1, 2, seed=seed))
        if r > foot:
            continue
        d = 1.0 - r / foot                                             # 0 at the rim, 1 at the core
        # weather takes the outside first: tops step down toward the rim, in whole drums
        env = height * (0.18 + 0.82 * d ** 0.55) * (0.75 + 0.5 * fbm2(c[0] / 0.9 + 9.0, c[1] / 0.9, 3, seed=seed + 1))
        top = np.round(env / 0.22) * 0.22 + rng.normal(0, 0.03)
        if rng.random() < 0.06 * (1.0 - d):
            continue                                                   # a column gone, leaving a slot
        if top < 0.15:
            continue
        poly = vor.vertices[reg]
        a = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
        poly = poly[np.argsort(a)]
        poly = c + (poly - c) * (1.0 - 0.035 / spacing * rng.uniform(0.5, 1.6))     # the joint between columns
        prism(S, poly, -0.6, top, rng, rng.random(), float(np.clip(d * 1.4, 0, 1)))
    P, N, UV, A, I = S.done()
    # the flow cooled on a slope: the whole stand leans
    la = rng.uniform(0, 6.28); ax = np.array([np.cos(la), 0.0, np.sin(la)])
    def rot(v):
        c, s = np.cos(lean), np.sin(lean)
        return v * c + np.cross(ax, v) * s + ax * (v @ ax)[:, None] * (1 - c)
    return rot(P), rot(N), UV, A, I


def drum(rng, dia=0.36, length=0.6):
    S = Soup()
    k = int(rng.choice([5, 6, 6, 6, 7]))
    a = np.sort(rng.uniform(0, 2 * np.pi, k) * 0.25 + np.arange(k) * 2 * np.pi / k)
    rr = dia / 2 * rng.uniform(0.8, 1.15, k)
    poly = np.stack([rr * np.cos(a), rr * np.sin(a)], -1)
    prism(S, poly, 0.0, length, rng, rng.random(), 0.0, drum=(length, length + 1))
    P, N, UV, A, I = S.done()
    # close the underside and lay it on its side
    bot = np.stack([poly[:, 0], np.zeros(k), poly[:, 1]], -1)
    S2 = Soup(); S2.cap(bot, np.array([0.0, rng.normal(0, 0.02), 0.0]), (0.5, 0.5, 1.0, 0.0), flip=True)
    P2, N2, UV2, A2, I2 = S2.done()
    P = np.concatenate([P, P2]); N = np.concatenate([N, N2]); UV = np.concatenate([UV, UV2]); A = np.concatenate([A, A2]); I = np.concatenate([I, I2 + len(P) - len(P2)])
    # lie down: column axis along x, then drop so it rests on y=0
    P = np.stack([P[:, 1] - length / 2, -P[:, 0], P[:, 2]], -1); N = np.stack([N[:, 1], -N[:, 0], N[:, 2]], -1)
    P[:, 1] -= P[:, 1].min()
    return P, N, UV, A, I


def shard(rng, size=0.25):
    """A spall: a random convex wedge."""
    from scipy.spatial import ConvexHull
    pts = rng.normal(0, 1, (14, 3)) * np.array([1.0, rng.uniform(0.25, 0.6), rng.uniform(0.5, 0.9)]) * size / 2
    hull = ConvexHull(pts)
    P = []; N = []; UV = []; A = []; I = []
    for t in hull.simplices:
        a, b, c = pts[t]
        n = np.cross(b - a, c - a); n /= max(np.linalg.norm(n), 1e-12)
        if n @ (a - pts.mean(0)) < 0:
            b, c = c, b; n = -n
        k = len(P)
        P += [a, b, c]; N += [n] * 3; UV += [(a[0], a[2]), (b[0], b[2]), (c[0], c[2])]; A += [(0.5, rng.random(), 0.0, 0.0)] * 3; I += [k, k + 1, k + 2]
    P = np.array(P); P[:, 1] -= P[:, 1].min()
    return P, np.array(N), np.array(UV), np.array(A), np.array(I, dtype=np.uint32)


def main():
    B = Buffers('rocks')
    lib = []
    specs = [(2.4, 3.6), (1.8, 2.8), (3.0, 4.2), (1.3, 2.0), (2.2, 3.0), (2.8, 3.8), (1.0, 1.4), (1.6, 4.4)]
    for k, (rad, hgt) in enumerate(specs):
        rng = np.random.default_rng(2300 + k)
        P, N, UV, A, I = colonnade(rng, radius=rad, height=hgt, spacing=rng.uniform(0.3, 0.42), lean=rng.uniform(0.02, 0.16))
        name = f'colonnade_{k:02d}'
        lib.append({'name': name, 'class': 'colonnade', 'radius': rad, 'height': float(P[:, 1].max()), 'tris': int(len(I) // 3),
                    'geometry': B.mesh(name, P, I, N, UV, extra={'_A': A})})
        print(name, 'tris', len(I) // 3, 'height', round(float(P[:, 1].max()), 2), flush=True)
    for k in range(8):
        rng = np.random.default_rng(2400 + k)
        L = rng.uniform(0.25, 1.1)
        P, N, UV, A, I = drum(rng, dia=rng.uniform(0.3, 0.44), length=L)
        name = f'drum_{k:02d}'
        lib.append({'name': name, 'class': 'drum', 'radius': float(L / 2), 'height': float(P[:, 1].max()), 'tris': int(len(I) // 3),
                    'geometry': B.mesh(name, P, I, N, UV, extra={'_A': A})})
    for k in range(8):
        rng = np.random.default_rng(2500 + k)
        P, N, UV, A, I = shard(rng, size=1.0)
        name = f'shard_{k:02d}'
        lib.append({'name': name, 'class': 'shard', 'radius': 0.5, 'height': float(P[:, 1].max()), 'tris': int(len(I) // 3),
                    'geometry': B.mesh(name, P, I, N, UV, extra={'_A': A})})
    (WORK / 'rocks').mkdir(parents=True, exist_ok=True)
    write_json(WORK / 'rocks' / 'basalt.json', {'prototypes': lib, 'buffers': B.table})
    print(len(lib), 'basalt prototypes')


if __name__ == '__main__':
    sys.exit(main())
