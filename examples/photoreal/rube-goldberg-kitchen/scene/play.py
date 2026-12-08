"""play.py STEM: turn STEM.json (live sim scene) into STEM.play.json bound to STEM.vtake."""
import json, sys
from pathlib import Path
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
Path(stem + '.play.json').write_text(json.dumps(s))
print('play', stem, gen)
