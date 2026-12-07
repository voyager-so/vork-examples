"""Turn the producer scene (live.json) into a playback-only scene bound to the pinned take."""
import json, sys
from pathlib import Path
def add_dust(scene, d, extinction=0.05, cap=3.0):
    src = json.loads((d / 'dust' / 'producer.json').read_text())
    gen = json.loads((d / 'dust' / 'publish.json').read_text())['generation']
    vol = 'dust_volume'
    node = next(n for n in src['nodes'] if n.get('name') == vol)
    density = src['materials'][node['materials'][0]]['inputs']['density']
    scene['programs']['dustfx'] = dict(source=(Path(__file__).parent / 'dustfx.slang').read_text())
    scene['materials']['dustfx'] = dict(program='dustfx', inputs=dict(density=density, extinction=extinction, cap=cap),
                                        extinction_majorant=round(extinction * cap, 5))
    node['materials'] = ['dustfx']
    for name, buf in src['buffers'].items():
        if 'file' in buf: buf['file'] = str(Path('dust') / buf['file'])
        scene.setdefault('buffers', {})[name] = buf
    geo = src['geometry'][vol]
    geo.pop('tile_grid', None)
    geo.update(take='dust/dust.vtake', generation=gen, output=vol)
    scene['geometry'][vol] = geo
    scene['nodes'].append(node)


def add_weather(scene, d):
    """Attach each stone's wall position / open-face mask and rest orientation as instance columns."""
    import numpy as np
    w = np.load(d / 'weather.npz')
    pieces = set(json.loads((d / 'pieces.json').read_text()))
    for node in scene['nodes']:
        if node.get('name') not in pieces: continue
        ids = node['instances']['ids']
        buf = scene['buffers'][ids] if isinstance(ids, str) else ids
        if 'data' in buf: rows = np.array(buf['data'], dtype=np.int64)
        else:
            raw = (d / buf['file']).read_bytes()
            cnt = buf.get('count') or (len(raw) - buf.get('offset', 0)) // 4
            rows = np.frombuffer(raw, '<u4', cnt, buf.get('offset', 0)).astype(np.int64)
        mat = scene['materials'][node['materials'][0]]
        for col, key in (('w_pos', 'wpos'), ('w_rot', 'wrot')):
            name = f"{node['name']}_{col}"
            scene['buffers'][name] = dict(type='vec4', data=np.round(w[col][rows], 5).tolist())
            mat['inputs'][key] = dict(buffer=name)


def make(d, take='take.vtake', look=None, dust=False):
    d = Path(d)
    scene = json.loads((d / 'live.json').read_text())
    gen = json.loads((d / 'publish.json').read_text())['generation']
    scene.pop('simulation')
    sched = {n for n, p in scene['programs'].items() if p.get('schedule') == 'simulation'}
    scene['programs'] = {k: v for k, v in scene['programs'].items() if k not in sched and k != 'hold'}
    scene['materials'] = {k: v for k, v in scene['materials'].items() if v.get('program') not in sched and v.get('program') != 'hold'}
    pieces = set(json.loads((d / 'pieces.json').read_text()))
    for node in scene['nodes']:
        if node.get('name') in pieces:
            node['instances'].update(take=take, generation=gen, output=node['name'])
    add_weather(scene, d)
    if dust: add_dust(scene, d)
    if look: look(scene)
    return scene
if __name__ == '__main__':
    import functools
    d = sys.argv[1]
    from look import look, EXPOSURE
    # one playback scene per camera setup: each tripod position gets its own exposure, as on a set
    for cam, ev in EXPOSURE.items():
        s = make(d, dust='--dust' in sys.argv, look=functools.partial(look, exposure=ev))
        (Path(d) / (f'play_{cam}.json')).write_text(json.dumps(s, separators=(',', ':')))
    (Path(d) / 'play.json').write_text((Path(d) / 'play_wide.json').read_text())
