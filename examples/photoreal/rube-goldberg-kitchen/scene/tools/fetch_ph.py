"""Fetch Poly Haven (CC0) assets once into the shared assets folder. fetch_ph.py kind:id[:res] ..."""
import json, sys, urllib.request
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent / 'assets/polyhaven'
UA = {'User-Agent': 'asset-fetch/1.0'}

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()

def save(url, path):
    if path.exists() and path.stat().st_size > 0:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(get(url)); tmp.rename(path)
    return True

for spec in sys.argv[1:]:
    kind, aid, *rest = spec.split(':')
    res = rest[0] if rest else ('2k' if kind != 'h' else '4k')
    try:
        files = json.loads(get(f'https://api.polyhaven.com/files/{aid}'))
        d = ROOT / aid
        n = 0
        if kind == 'm':
            g = files['gltf'][res]['gltf']
            n += save(g['url'], d / g['url'].split('/')[-1])
            for rel, inc in g.get('include', {}).items():
                n += save(inc['url'], d / rel)
        elif kind == 't':
            for key in ('Diffuse', 'nor_gl', 'Rough'):
                if key in files:
                    u = files[key][res]['jpg']['url']
                    n += save(u, d / u.split('/')[-1])
        elif kind == 'h':
            u = files['hdri'][res]['hdr']['url']
            n += save(u, d / u.split('/')[-1])
        print(spec, 'ok', n, 'new')
    except Exception as e:
        print(spec, 'FAILED', repr(e))
