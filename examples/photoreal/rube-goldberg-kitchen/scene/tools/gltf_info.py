"""World-space bounding box of each Poly Haven glTF (from accessor min/max and node transforms)."""
import json, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent / 'assets/polyhaven'

def mat(n):
    if 'matrix' in n:
        return np.array(n['matrix'], float).reshape(4, 4).T
    t = np.eye(4); r = np.eye(4); s = np.eye(4)
    if 'translation' in n: t[:3, 3] = n['translation']
    if 'rotation' in n:
        x, y, z, w = n['rotation']
        r[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    if 'scale' in n: s[:3, :3] = np.diag(n['scale'])
    return t @ r @ s

def info(aid):
    d = ROOT / aid
    f = sorted(d.glob('*.gltf'))[0]
    g = json.loads(f.read_text())
    out = []
    def walk(i, m):
        n = g['nodes'][i]; m2 = m @ mat(n)
        if 'mesh' in n:
            lo = np.full(3, 1e9); hi = np.full(3, -1e9); tris = 0
            for p in g['meshes'][n['mesh']]['primitives']:
                a = g['accessors'][p['attributes']['POSITION']]
                tris += g['accessors'][p['indices']]['count'] // 3 if 'indices' in p else a['count'] // 3
                mn, mx = np.array(a['min']), np.array(a['max'])
                for cx in (mn[0], mx[0]):
                    for cy in (mn[1], mx[1]):
                        for cz in (mn[2], mx[2]):
                            v = (m2 @ [cx, cy, cz, 1])[:3]; lo = np.minimum(lo, v); hi = np.maximum(hi, v)
            out.append((n.get('name', f'#{i}'), lo, hi, tris))
        for c in n.get('children', []): walk(c, m2)
    for r in g['scenes'][g.get('scene', 0)]['nodes']: walk(r, np.eye(4))
    return f.name, out

if __name__ == '__main__':
    ids = sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if list(p.glob('*.gltf')))
    for aid in ids:
        name, out = info(aid)
        lo = np.min([o[1] for o in out], axis=0); hi = np.max([o[2] for o in out], axis=0)
        print(f"{aid:28s} {name:38s} size {np.round(hi-lo,3).tolist()} lo {np.round(lo,3).tolist()} hi {np.round(hi,3).tolist()} tris {sum(o[3] for o in out)} parts {len(out)}")
        if len(out) > 1 and len(out) <= 14:
            for o in out: print(f"      {o[0]:30s} size {np.round(o[2]-o[1],3).tolist()} lo {np.round(o[1],3).tolist()} tris {o[3]}")
