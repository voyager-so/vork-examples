"""finalize.py STEM: bind the dressed scene to its take, add the Steadicam walk, write play.json + camera-metrics.json."""
import json, sys
from pathlib import Path
from camera import design, apply

stem = sys.argv[1]
read = lambda n: json.loads(Path(n).read_text())
s = read(stem + '.json')
s.pop('simulation')
programs = {n for n, v in s['programs'].items() if v.get('schedule') == 'simulation'}
s['programs'] = {n: v for n, v in s['programs'].items() if n not in programs}
s['materials'] = {n: v for n, v in s['materials'].items() if v.get('program') not in programs}
gen = read(stem + '.gen.json')['generation']
pieces = {p['node'] for p in read(stem + '.pieces.json')}
for n in s['nodes']:
    if n.get('name') in pieces:
        n['instances'].update(take=stem + '.vtake', generation=gen, output=n['name'])
cam = design(stem)
apply(s, cam, fstop=4.0)
Path('play.json').write_text(json.dumps(s))
m = dict(cam['metrics'], events={k: v for k, v in cam['ev'].items()}, take=stem, generation=gen)
Path('camera-metrics.json').write_text(json.dumps(m, indent=1))
print(json.dumps({k: v for k, v in m.items() if k != 'events'}, indent=1))
print('frames', round(s['render']['duration'] * 24))
