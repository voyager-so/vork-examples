"""Physics-first scene: machine bodies and colliders with flat stand-in looks.
python3 build.py [--tests a,b] [--out scene.json]  -> runs `vork sim rigid`, writes scene/pieces/labels."""
import json, math, subprocess, sys
from pathlib import Path
from phys import Machine, COUNTER, TABLE, CX_FRONT, collider_shape

VORK = str(Path.home() / '.local/bin/vork')
PAL = {'wood': [.45, .3, .17], 'board': [.6, .42, .24], 'plank': [.5, .36, .2], 'sheet': [.5, .52, .55],
       'tin': [.7, .1, .08], 'apple': [.7, .1, .08], 'orange': [.9, .35, .03], 'melon': [.35, .5, .2], 'pin': [.75, .6, .4],
       'seat': [.4, .25, .12], 'stool': [.35, .4, .45], 'table': [.4, .26, .14], 'trough': [.62, .47, .3]}
for i, c in enumerate([[.5, .1, .1], [.1, .25, .45], [.75, .65, .4], [.15, .35, .2], [.6, .3, .1], [.3, .3, .32], [.7, .7, .65]]):
    PAL[f'book{i}'] = c
for i, c in enumerate([[.8, .55, .2], [.7, .45, .15], [.85, .65, .3]]):
    PAL[f'puff{i}'] = c


def hull_cyl(r, l, n=24):
    """The solver cooks hulls down to 48 vertices, so a prism gets 24 flats and will not roll on a
    gentle slope. Two 24-rings offset by half a step (an antiprism) roll like a 48-gon."""
    pts = []
    for e, y in enumerate((-l / 2, l / 2)):
        for k in range(n):
            a = 2 * math.pi * (k + 0.5 * e) / n
            pts.append([r * math.cos(a), y, r * math.sin(a)])
    return pts


def assemble(m, duration=18, dt='1/480', res=(640, 360), sleep=True):
    nodes, geometry, materials = [], {}, {}

    def mat(look):
        if look not in materials:
            materials[look] = {'inputs': dict(base_color=PAL.get(look, [.6, .55, .5]), specular_roughness=.5)}
        return look
    colliders = []
    for f in m.fixed:
        g = 'g_' + f['name'].replace(' ', '_')
        if f.get('kind') == 'hull':
            (x0, z0), (x1, _), (_, z1) = [(v[0], v[2]) for v in f['vertices'][:3]]
            geometry[g] = {'std': 'extrude', 'outline': [[x0, -z0], [x1, -z0], [x1, -z1]], 'depth': 0.002}
            f = dict(f, look='table', translation=[0, COUNTER - 0.001, 0], rotation=[-0.7071068, 0, 0, 0.7071068])
        else:
            geometry[g] = {'std': 'box', 'size': f['size']} if f.get('kind') != 'disc' else {'std': 'cylinder', 'radius': f['radius'], 'height': f['size'][1], 'segments': 24}
        nodes.append(dict(type='mesh', name=f['name'], geometry=g, materials=[mat(f['look'])],
                          translation=f['translation'], rotation=f['rotation']))
        colliders.append(dict(node=f['name'], shape=collider_shape(f), friction=f['friction'],
                              bounciness=f['bounce']))
    bw = m.bowl
    rim, h = bw['rim'], bw['h']
    geometry['g_bowl'] = {'std': 'revolve', 'segments': 48, 'profile': [[0, 0], [0.034, 0], [0.038, 0.004], [rim * 0.78, h * 0.55], [rim, h], [rim - 0.004, h + 0.001], [rim * 0.74, h * 0.56], [0.03, 0.009], [0, 0.008]]}
    nodes.append(dict(type='mesh', name='bowl', geometry='g_bowl', materials=[mat('sheet')], translation=m.TF.p(bw['s'], 0, TABLE)))
    colliders.append(dict(node='bowl', shape=dict(type='triangle_mesh'), friction=0.4))
    bodies, labels = [], []
    for b in m.bodies:
        k = b['kind']
        if k == 'box':
            key = 'b_box_' + '_'.join(str(round(v * 1000)) for v in b['size'])
            geometry[key] = {'std': 'rounded_box', 'size': b['size'], 'radius': min(.004, min(b['size']) * .3), 'segments': 2}
            shape = dict(type='box', size=b['size'])
        elif k == 'sphere':
            key = f"b_sph_{round(b['radius'] * 10000)}"
            geometry[key] = {'std': 'sphere', 'radius': b['radius'], 'segments': 24, 'rings': 14}
            shape = dict(type='sphere', radius=b['radius'])
        else:
            key = f"b_cyl_{round(b['radius'] * 10000)}_{round(b['length'] * 1000)}"
            geometry[key] = {'std': 'cylinder', 'radius': b['radius'], 'height': b['length'], 'segments': 32}
            shape = dict(type='convex_hull', vertices=hull_cyl(b['radius'], b['length']))
        d = dict(geometry=key, materials=[mat(b['look'])], shape=shape, mass=b['mass'], translation=b['translation'],
                 rotation=b['rotation'], friction=b['friction'], bounciness=b['bounce'])
        if 'velocity' in b:
            d['velocity'] = b['velocity']
        if b.get('spin'):
            d['angular_velocity'] = b['spin']
        bodies.append(d)
        labels.append(b['label'])
    cams = {
        'camN': ([-0.2, 1.9, -0.2], [-0.2, 1.0, -2.0], 16),
        'camNE': ([0.9, 1.8, -0.9], [2.0, 0.95, -1.7], 20),
        'camE': ([0.6, 1.7, -0.2], [1.9, 0.6, -0.8], 20),
        'camD': ([-0.9, 2.0, -0.6], [0.3, 0.3, 0.9], 18),
        'camT': ([-1.2, 1.5, 0.9], [-0.4, 0.85, 1.62], 24),
    }
    for name, (p, t, lens) in cams.items():
        nodes.append(dict(type='camera', name=name, translation=p, target=t,
                          material=dict(program='std/camera', inputs=dict(lens=lens))))
    nodes.append(dict(type='light', name='sky', shape='environment', energy=0.35, color=[1, 1, 1]))
    nodes.append(dict(type='light', name='sun', shape='sun', energy=4, translation=[2, 5, -3], target=[0, 0, 0]))
    scene = dict(version=2, nodes=nodes, geometry=geometry, materials=materials,
                 render=dict(resolution=list(res), fps=24, duration=duration, camera='camN'))
    return dict(scene=scene, options=dict(name='rube', dt=dt, sleep=sleep, body=bodies, collider=colliders)), labels


if __name__ == '__main__':
    tests = []
    out = 'scene.json'
    a = sys.argv[1:]
    if '--tests' in a:
        tests = [t for t in a[a.index('--tests') + 1].split(',') if t]
    if '--out' in a:
        out = a[a.index('--out') + 1]
    stem = out[:-5]
    m = Machine(tests)
    req, labels = assemble(m, sleep='--nosleep' not in a)
    r = subprocess.run([VORK, 'sim', 'rigid', '-', '--output', stem + '.reply.json'], input=json.dumps(req), text=True)
    if r.returncode:
        sys.exit(r.returncode)
    reply = json.loads(Path(stem + '.reply.json').read_text())
    Path(out).write_text(json.dumps(reply['scene']))
    Path(stem + '.pieces.json').write_text(json.dumps(reply['result']['added']['pieces']))
    Path(stem + '.labels.json').write_text(json.dumps(labels))
    print(out, len(labels), 'bodies', len(reply['result']['added']['pieces']), 'pieces nodes')
