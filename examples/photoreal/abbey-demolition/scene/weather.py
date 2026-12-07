"""Per-stone weathering data for the stone shader: where each stone sat in the wall (so stains and damp run
continuously across joints) and which of its six local faces were open to the air (the rest were bedded in mortar).
Usage: python weather.py DIR -> DIR/weather.npz (pos0+mask as vec4, rot0 as vec4, one row per body id)."""
import json, sys, collections, itertools
from pathlib import Path
import numpy as np


def qrot(q, v):
    u = np.asarray(q[:3], float); v = np.asarray(v, float)
    return v + 2 * np.cross(u, np.cross(u, v) + q[3] * v)


def build(d):
    d = Path(d)
    bodies = json.loads((d / 'request.json').read_text())['options']['body']
    n = len(bodies)
    pos = np.array([b['translation'] for b in bodies], float)
    rot = np.array([b.get('rotation', [0, 0, 0, 1]) for b in bodies], float)
    half = np.zeros((n, 3)); poly = [None] * n
    for i, b in enumerate(bodies):
        s = b['shape']
        if s['type'] == 'box': half[i] = np.array(s['size']) / 2
        else:
            v = np.array(s['vertices']); half[i] = np.abs(v).max(0); poly[i] = v[::2, :2]
    rad = np.linalg.norm(half, axis=1)
    cell = 1.5; grid = collections.defaultdict(list)
    for i in range(n):
        lo = np.floor((pos[i] - rad[i]) / cell).astype(int); hi = np.floor((pos[i] + rad[i]) / cell).astype(int)
        for c in itertools.product(*(range(lo[k], hi[k] + 1) for k in range(3))): grid[c].append(i)

    def inside(j, pw):
        q = rot[j]; pl = qrot([-q[0], -q[1], -q[2], q[3]], pw - pos[j])
        if poly[j] is None: return bool((np.abs(pl) < half[j] + 0.012).all())
        if abs(pl[2]) > half[j][2] + 0.012: return False
        pts = poly[j]; m = len(pts)
        for a in range(m):
            e = pts[(a + 1) % m] - pts[a]; r = pl[:2] - pts[a]
            if e[0] * r[1] - e[1] * r[0] < -0.012 * np.hypot(*e): return False
        return True

    mask = np.zeros(n)
    for i in range(n):
        cand = set(grid[tuple(np.floor(pos[i] / cell).astype(int))])
        lo = np.floor((pos[i] - rad[i] - .05) / cell).astype(int); hi = np.floor((pos[i] + rad[i] + .05) / cell).astype(int)
        for c in itertools.product(*(range(lo[k], hi[k] + 1) for k in range(3))): cand.update(grid[c])
        cand.discard(i)
        bits = 0
        for f in range(6):
            ax, sg = f // 2, 1 - 2 * (f % 2)
            covered = 0
            # probe the face centre and two off-centre points just outside the face
            for off in ((0, 0), (0.8, 0.7), (-0.8, -0.7), (0.8, -0.7), (-0.8, 0.7)):
                pl = np.zeros(3); pl[ax] = sg * (half[i][ax] + 0.03)
                o = [k for k in range(3) if k != ax]
                pl[o[0]] = off[0] * half[i][o[0]]; pl[o[1]] = off[1] * half[i][o[1]]
                pw = pos[i] + qrot(rot[i], pl)
                if pw[1] < 0.02 or any(inside(j, pw) for j in cand): covered += 1
            if covered < 5: bits |= 1 << f            # any corner in the air: the face weathered
        mask[i] = bits
    tags_p = d / 'body_tags.json'
    if tags_p.exists():
        for i, t_ in enumerate(json.loads(tags_p.read_text())):
            if t_ == 'rubble': mask[i] += 64
    np.savez_compressed(d / 'weather.npz', w_pos=np.concatenate([pos, mask[:, None]], 1).astype(np.float32),
                        w_rot=rot.astype(np.float32))
    print('weather', n, 'bodies; open faces per stone', round(float(np.mean([bin(int(m)).count('1') for m in mask])), 2))


if __name__ == '__main__':
    build(sys.argv[1])
