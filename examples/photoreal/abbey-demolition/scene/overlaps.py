"""SAT overlap check over the body list in a request (vork prints only the first five pairs)."""
import json, sys, itertools, collections
import numpy as np
def qrot(q, v):
    x, y, z, w = q; u = np.array([x, y, z]); v = np.asarray(v, float)
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)
def shape(b):
    q = b.get('rotation', [0, 0, 0, 1]); t = np.array(b['translation'])
    s = b['shape']
    if s['type'] == 'box':
        h = np.array(s['size']) / 2
        loc = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        axes = np.eye(3)
    else:
        loc = np.array(s['vertices'])
        pts = loc[::2, :2]; n = len(pts)
        ed = [pts[(i + 1) % n] - pts[i] for i in range(n)]
        axes = np.array([[e[1], -e[0], 0] / np.hypot(*e) for e in ed] + [[0, 0, 1]])
    V = np.array([qrot(q, p) for p in loc]) + t
    A = np.array([qrot(q, a) for a in axes])
    return V, A
def depth(a, b):
    Va, Aa = a; Vb, Ab = b
    axes = list(Aa) + list(Ab)
    for x in Aa:
        for y in Ab:
            c = np.cross(x, y); n = np.linalg.norm(c)
            if n > 1e-6: axes.append(c / n)
    best = 1e9
    for ax in axes:
        pa, pb = Va @ ax, Vb @ ax
        o = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
        if o <= 0: return 0.0
        best = min(best, o)
    return best
def check(bodies, tags=None, tol=2e-4):
    S = [shape(b) for b in bodies]
    lo = np.array([s[0].min(0) for s in S]); hi = np.array([s[0].max(0) for s in S])
    cell = 1.2; grid = collections.defaultdict(list)
    for i in range(len(S)):
        a = np.floor(lo[i] / cell).astype(int); b = np.floor(hi[i] / cell).astype(int)
        for c in itertools.product(*(range(a[k], b[k] + 1) for k in range(3))): grid[c].append(i)
    seen = set(); out = []
    for ids in grid.values():
        for i, j in itertools.combinations(ids, 2):
            if (i, j) in seen: continue
            seen.add((i, j))
            if (lo[i] < hi[j]).all() and (lo[j] < hi[i]).all():
                d = depth(S[i], S[j])
                if d > tol: out.append((d, i, j))
    out.sort(reverse=True)
    return out
if __name__ == '__main__':
    r = json.load(open(sys.argv[1])); bodies = r['options']['body']
    tags = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    out = check(bodies)
    print(len(out), 'overlapping pairs')
    cnt = collections.Counter()
    for d, i, j in out:
        k = tuple(sorted((tags[i], tags[j]))) if tags else ('?',); cnt[k] += 1
        if cnt[k] <= 3: print(f'{d*1000:.2f} mm', i, j, k, bodies[i]['translation'], bodies[j]['translation'], bodies[i]['shape'].get('size'), bodies[j]['shape'].get('size'))
    print(cnt)
