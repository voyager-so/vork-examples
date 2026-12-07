"""Build the dust producer scene (sim/smoke) from the rigid take's impact list.
Usage: python dust.py DIR  -> DIR/dust/producer.json (+pulses.json). Publish it on Modal as its own 24 Hz take."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1]); out = d / 'dust'; out.mkdir(exist_ok=True)
duration = float(sys.argv[2]) if len(sys.argv) > 2 else 11.0
ORIGIN = [-44.0, -0.05, -18.0]; SIZE = [78.0, 30.0, 36.0]; RES = [104, 40, 48]
m = np.load(d / 'motion.npz'); imp = m['impacts']
req = json.loads((d / 'request.json').read_text())
mass = np.array([b['mass'] for b in req['options']['body']])
ev = json.loads((d / 'events.json').read_text())
e = mass[imp[:, 1].astype(int)] * np.minimum(imp[:, 2], 12.0) ** 2 * 0.5         # joules shed per hit, roughly
TB, CB = 0.2, 2.4
key = np.stack([np.floor(imp[:, 0] / TB), np.floor(imp[:, 3] / CB), np.floor(imp[:, 4] / CB), np.floor(imp[:, 5] / CB)], 1).astype(int)
uniq, inv = np.unique(key, axis=0, return_inverse=True)
E = np.bincount(inv.ravel(), e); cnt = np.bincount(inv.ravel())
cen = np.stack([np.bincount(inv.ravel(), imp[:, k] * e) / np.maximum(E, 1e-9) for k in (0, 3, 4, 5)], 1)
# the loudest bins overall, plus the loudest few of every quarter second so the quiet early failures raise dust too
order = set(np.argsort(-E)[:520].tolist())
tb = np.floor(cen[:, 0] / 0.25).astype(int)
for b_ in np.unique(tb):
    idx = np.flatnonzero(tb == b_)
    order.update(idx[np.argsort(-E[idx])[:14]].tolist())
order = sorted(order, key=lambda i_: -E[i_])
ppos, ppar = [], []
for i in order:
    if E[i] < 250: continue
    t, x, y, z = cen[i]
    s = min(1.0, (E[i] / 60000.0) ** 0.5)
    ppos.append([round(float(x), 2), round(float(min(max(0.3, y * 0.45), 6.0)), 2), round(float(z), 2), round(float(t), 3)])
    ppar.append([round(1.8 + 3.0 * s, 2), round(2.0 + 6.0 * s, 2), round(0.4 + 0.5 * s, 2), round(4.0 + 9.0 * s, 2)])
# mortar dust shaken out of the joints the moment a wall or vault lets go
rel = np.array(req['scene']['buffers']['release']['data']); pos0 = np.array([b['translation'] for b in req['options']['body']])
rng = np.random.default_rng(3)
cand = np.flatnonzero((rel > 0.5) & (rel < 1e5) & (pos0[:, 1] > 2.0))
for i in rng.choice(cand, size=min(260, len(cand)), replace=False):
    ppos.append([round(float(pos0[i, 0]), 2), round(float(min(pos0[i, 1], 15.0)), 2), round(float(pos0[i, 2]), 2), round(float(rel[i] + rng.uniform(0, 0.5)), 3)])
    ppar.append([round(float(rng.uniform(1.2, 2.0)), 2), round(float(rng.uniform(0.3, 0.7)), 2), 0.7, 2.0])
for (t, pos, strength) in ev['events']:          # the charges: tight, fast, violent
    ppos.append([pos[0], pos[1], pos[2], t]); ppar.append([1.8, 10.0 * strength, 0.25, 45.0 * strength])
n = len(ppos)
print('pulses', n, 'from', len(imp), 'impacts')
scene = dict(version=2, nodes=[dict(type='camera', name='dust_cam', translation=[-10, 6, 60], target=[-10, 6, 0])],
             render=dict(duration=duration, fps=24), programs={'dust_law': dict(source=Path('dust.slang').read_text())},
             buffers={'ppos': dict(type='vec4', data=ppos), 'ppar': dict(type='vec4', data=ppar)})
inp = {'ppos': {'buffer': 'ppos'}, 'ppar': {'buffer': 'ppar'}, 'count': float(n)}
opts = dict(name='dust', dt='1/24', boundary='open', domain=dict(origin=ORIGIN, size=SIZE, resolution=RES),
            source=dict(program='dust_law'), modifier=dict(program='dust_law'),
            force=dict(program='dust_law'), extinction=1.0, emission=[0, 0, 0])
(out / 'pulses.json').write_text(json.dumps(dict(ppos=ppos, ppar=ppar)))
r = subprocess.run(['vork', 'sim', 'smoke', '-', '--output', str(out / 'reply.json')],
                   input=json.dumps(dict(scene=scene, options=opts)), text=True)
if r.returncode: raise SystemExit(r.returncode)
rep = json.loads((out / 'reply.json').read_text())
for name in ('dust_source_0', 'dust_modifier', 'dust_forces'):
    rep['scene']['materials'][name]['inputs'].update(inp)
(out / 'producer.json').write_text(json.dumps(rep['scene'], separators=(',', ':')))
print(json.dumps(rep['result']['added'])[:400])
