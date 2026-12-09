"""Run beside a published .vtake (on Modal): pull a compact motion summary out of the native archive.
Writes NAME.motion.npz: pos48 (48 Hz centre positions), spd48, impacts (t, id, dv, x, y, z), meta.
Bodies are indexed by solver body id."""
import mmap, sys
import numpy as np
import rigid_take
path, out = sys.argv[1], sys.argv[2]
f = open(path, 'rb'); raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
footer = rigid_take.footer(raw)
outs = footer['outputs']
nt = len(next(iter(outs.values())))
nb = 0; ids = {}
def col(row, sem):
    return next(c for c in row['columns'] if c['array']['semantic'] == sem)
def arr(c, dt='<f4'):
    return rigid_take.array(raw, c, dt)
sems = sorted({c['array']['semantic'] for c in next(iter(outs.values()))[0]['columns']})
for name, rows in outs.items():
    try: i = arr(col(rows[0], 'id'), '<u4')[:, 0]
    except StopIteration: i = None
    ids[name] = i
    if i is not None: nb = max(nb, int(i.max()) + 1)
times = np.array([r['time'][0] / r['time'][1] for r in next(iter(outs.values()))])
intervals = np.diff(times)
# A variable-rate recording has no single row interval.
dt = intervals[0] if len(intervals) and np.allclose(intervals, intervals[0], rtol=1e-10, atol=0) else np.nan
selected = rigid_take.cadence(times, 48)
sample = {row: index for index, row in enumerate(selected)}
ns = len(selected)
pos = np.zeros((ns, nb, 3), np.float32); spd = np.zeros((ns, nb), np.float16)
prev = np.zeros((nb, 3), np.float32); vel = np.zeros((nb, 3), np.float32); P = np.zeros((nb, 3), np.float32)
ev = []
for t in range(nt):
    for name, rows in outs.items():
        i = ids[name]
        if i is None: continue
        vel[i] = arr(col(rows[t], 'velocity'))
        P[i] = arr(col(rows[t], 'POSITION'))
    if t in sample:
        pos[sample[t]] = P; spd[sample[t]] = np.linalg.norm(vel, axis=1)
    if t:
        dv = vel - prev
        m = np.linalg.norm(dv, axis=1)
        hit = np.flatnonzero(m > 0.35)
        for b in hit: ev.append((times[t], b, m[b], *P[b]))
    prev[:] = vel
ev = np.array(ev, np.float32).reshape(-1, 6)
if len(ev) > 400000:
    keep = np.argsort(-ev[:, 2])[:400000]; ev = ev[np.sort(keep)]
np.savez_compressed(out, pos48=pos, spd48=spd, impacts=ev, times=times[selected],
                    dt=dt, semantics=np.array(sems))
print('take', path, 'ticks', nt, 'bodies', nb, 'dt', dt, 'file MB', round(len(raw) / 1e6, 1),
      'impacts', len(ev), 'semantics', sems)
for k in ('rigid_intervals', 'simulation_notices'):
    v = footer.get(k); print(k, len(v) if v is not None else None)
