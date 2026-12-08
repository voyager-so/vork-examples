"""Read per-body columns from a native vork take (footer JSON index + raw f32 columns)."""
import json, struct, sys
from pathlib import Path
import numpy as np


def read_take(stem):
    raw = Path(stem + '.vtake').read_bytes()
    assert raw[-8:] == b'VTAKE001'
    index = struct.unpack_from('<Q', raw, len(raw) - 16)[0]
    footer = json.loads(raw[index:-16])
    pieces = json.loads(Path(stem + '.pieces.json').read_text())
    labels = json.loads(Path(stem + '.labels.json').read_text())
    data = {}
    for p in pieces:
        rows = footer['outputs'][p['node']]
        times = np.array([k['time'][0] / k['time'][1] for k in rows])
        cols = {}
        for key in ('TRANSLATION', 'velocity', 'ROTATION'):
            blocks = []
            for row in rows:
                c = next(c for c in row['columns'] if c['array']['semantic'] == key)
                n = c['array']['components']
                blocks.append(np.frombuffer(raw, '<f4', c['array']['count'] * n, c['offset']).reshape(-1, n))
            cols[key] = np.stack(blocks)
        for slot, i in enumerate(p['id']):
            data[labels[i]] = dict(times=times, pos=cols['TRANSLATION'][:, slot, :], vel=cols['velocity'][:, slot, :],
                                   rot=cols['ROTATION'][:, slot, :])
    return data, footer


def first_move(d, thresh=0.05):
    sp = np.linalg.norm(d['vel'], axis=1)
    i = np.flatnonzero(sp > thresh)
    return float(d['times'][i[0]]) if len(i) else None


if __name__ == '__main__':
    stem = sys.argv[1]
    data, footer = read_take(stem)
    print('footer keys', list(footer.keys()))
    for name, d in data.items():
        if name.startswith('puff') and name not in ('puff000', 'puff150'):
            continue
        t0 = first_move(d)
        p0, p1 = d['pos'][0], d['pos'][-1]
        up = 2 * (d['rot'][-1][0] * d['rot'][-1][1] + 0) if False else None
        print(f"{name:12s} first move {t0 if t0 is None else round(t0, 2)}  start {np.round(p0, 2).tolist()} end {np.round(p1, 2).tolist()} vmax {np.linalg.norm(d['vel'], axis=1).max():.2f}")
