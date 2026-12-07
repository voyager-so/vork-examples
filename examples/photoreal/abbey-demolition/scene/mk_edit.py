"""shots.json + camera table -> edit.json for sound.py (film timeline, camera position and right vector per shot)."""
import json, sys
import numpy as np
from look import CAMS
shots = json.load(open(sys.argv[1]))['shots']
level = {'wide': 0.75, 'three': 0.85, 'low': 0.8, 'up': 0.9}
out, t = [], 0.0
for s in shots:
    p, tg = np.array(CAMS[s['cam']][0]), np.array(CAMS[s['cam']][1])
    f = tg - p; f /= np.linalg.norm(f); r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    out.append(dict(name=s['name'], cam=p.tolist(), right=r.tolist(), sim_start=s['sim_start'], film_start=round(t, 6),
                    duration=s['duration'], level=s.get('level', level[s['cam']])))
    t += s['duration']
json.dump(dict(shots=out, duration=round(t, 6)), open(sys.argv[2], 'w'), indent=1)
print('edit', len(out), 'shots', t, 's')
