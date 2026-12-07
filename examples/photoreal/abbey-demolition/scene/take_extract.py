"""Run beside a published .vtake (on Modal): pull a compact motion summary out of the native archive.
Writes NAME.motion.npz: pos48 (48 Hz centre positions), spd48, impacts (t, id, dv, x, y, z), meta.
Bodies are indexed by solver body id."""
import json, mmap, struct, sys
import numpy as np
path, out = sys.argv[1], sys.argv[2]
f = open(path, 'rb'); raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
assert raw[-8:] == b'VTAKE001'
foot = struct.unpack('<Q', raw[-16:-8])[0]
footer = json.loads(raw[foot:len(raw) - 16])
outs = footer['outputs']
nt = len(next(iter(outs.values())))
nb = 0; ids = {}
def col(row, sem):
    return next(c for c in row['columns'] if c['array']['semantic'] == sem)
def arr(c, dt='<f4'):
    n = c['array']['components'] if 'components' in c['array'] else 1
    return np.frombuffer(raw, dt, c['array']['count'] * n, c['offset']).reshape(-1, n)
sems = sorted({c['array']['semantic'] for c in next(iter(outs.values()))[0]['columns']})
for name, rows in outs.items():
    try: i = arr(col(rows[0], 'id'), '<u4')[:, 0]
    except StopIteration: i = None
    ids[name] = i
    if i is not None: nb = max(nb, int(i.max()) + 1)
times = np.array([r['time'][0] / r['time'][1] for r in next(iter(outs.values()))])
dt = float(times[1] - times[0]); stride = max(1, round((1 / 48) / dt))
ns = (nt + stride - 1) // stride
pos = np.zeros((ns, nb, 3), np.float32); spd = np.zeros((ns, nb), np.float16)
prev = np.zeros((nb, 3), np.float32); vel = np.zeros((nb, 3), np.float32); P = np.zeros((nb, 3), np.float32)
ev = []
for t in range(nt):
    for name, rows in outs.items():
        i = ids[name]
        if i is None: continue
        vel[i] = arr(col(rows[t], 'velocity'))
        if t % stride == 0 or True: P[i] = arr(col(rows[t], 'POSITION'))
    if t % stride == 0:
        pos[t // stride] = P; spd[t // stride] = np.linalg.norm(vel, axis=1)
    if t:
        dv = vel - prev; dv[:, 1] += 9.81 * dt * 0   # free fall adds g*dt (0.04 m/s), below threshold
        m = np.linalg.norm(dv, axis=1)
        hit = np.flatnonzero(m > 0.35)
        for b in hit: ev.append((times[t], b, m[b], *P[b]))
    prev[:] = vel
ev = np.array(ev, np.float32).reshape(-1, 6)
if len(ev) > 400000:
    keep = np.argsort(-ev[:, 2])[:400000]; ev = ev[np.sort(keep)]
np.savez_compressed(out, pos48=pos.astype(np.float16) if False else pos, spd48=spd, impacts=ev, times=times[::stride],
                    dt=dt, semantics=np.array(sems))
print('take', path, 'ticks', nt, 'bodies', nb, 'dt', dt, 'footer MB', round((len(raw) - foot) / 1e6, 1), 'file MB', round(len(raw) / 1e6, 1),
      'impacts', len(ev), 'semantics', sems)
for k in ('rigid_intervals', 'simulation_notices'):
    v = footer.get(k); print(k, len(v) if v is not None else None)
