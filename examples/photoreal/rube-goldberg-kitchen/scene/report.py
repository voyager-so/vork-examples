"""report.py STEM: when each chain body first moves, whether it ended toppled, and where the cereal ended."""
import sys, json
import numpy as np
from read_take import read_take
from phys import Machine

def quat_up(q):
    x, y, z, w = q
    return 1 - 2 * (x * x + z * z)   # world-y component of the body's local y axis

def report(stem, tests=()):
    data, footer = read_take(stem)
    rows = []
    for n, d in data.items():
        if n.startswith('puff'):
            continue
        sp = np.linalg.norm(d['vel'], axis=1)
        i = np.flatnonzero(sp > 0.15)
        t0 = float(d['times'][i[0]]) if len(i) else None
        mv = np.flatnonzero(sp > 0.03)
        rows.append((t0 if t0 is not None else 999, n, d, sp, float(d['times'][mv[-1]]) if len(mv) else 0))
    for t0, n, d, sp, tl in sorted(rows, key=lambda r: r[0]):
        up = quat_up(d['rot'][-1])
        e = d['pos'][-1]
        print(f"{n:11s} {'  --  ' if t0 == 999 else f'{t0:6.2f}'} ..{tl:6.2f}  up {up:+.2f}  end ({e[0]:+.2f},{e[1]:+.2f},{e[2]:+.2f})  vmax {sp.max():.2f}")
    m = Machine(tests)
    bc = m.marks['bowl']
    ends = np.array([data[n]['pos'][-1] for n in data if n.startswith('puff')])
    r = np.hypot(ends[:, 0] - bc[0], ends[:, 2] - bc[2])
    inb = (r < m.bowl['rim']) & (ends[:, 1] < 0.76 + m.bowl['h'] + 0.02)
    print(f"puffs: {inb.sum()} of {len(ends)} in the bowl; on table/floor {(ends[:,1] < 0.80).sum() - inb.sum()}; y range {ends[:,1].min():.3f}..{ends[:,1].max():.3f}")
    ri = footer.get('rigid_intervals', [])
    print('uncertified intervals', len(ri))

if __name__ == '__main__':
    report(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else ())
