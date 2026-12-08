"""Full scene: machine + room + dressing + light.
film.py --static OUT.json   bodies as plain meshes at their start poses (look development, no solver)
film.py OUT.json            runs `vork sim rigid` and writes OUT.json / OUT.pieces.json / OUT.labels.json"""
import json, subprocess, sys
from pathlib import Path
from phys import Machine, COUNTER, TABLE, CX_FRONT, collider_shape
from looks import Look, ROOM

VORK = str(Path.home() / '.local/bin/vork')
STILL_CAMS = {
    'cam_start': ([-0.75, 1.42, -0.85], [-1.35, 1.06, -2.0], 28),
    'cam_books': ([0.1, 1.40, -0.75], [0.1, 1.04, -2.0], 28),
    'cam_corner': ([0.85, 1.45, -0.95], [2.0, 1.0, -1.85], 28),
    'cam_things': ([0.75, 1.45, -1.25], [2.05, 1.02, -1.05], 28),
    'cam_stool': ([0.35, 1.25, -1.0], [1.45, 0.55, -0.25], 28),
    'cam_floor': ([-0.55, 1.15, -0.45], [0.35, 0.25, 0.85], 28),
    'cam_table': ([-1.15, 1.30, 0.75], [-0.45, 0.84, 1.62], 32),
    'cam_wide': ([-2.0, 1.9, 2.8], [0.6, 0.8, -0.6], 20),
    'cam_wide2': ([-2.1, 1.7, -1.4], [0.6, 0.7, 1.0], 18),
}


def assemble(m, static=False, duration=18, res=(1920, 1080), exposure=3.6, dt='1/480', fstop=4.0):
    L = Look(m)
    L.materials['pinwood'] = dict(L.materials['boardwood'])
    L.room()
    colliders = [L.machine_extras()]
    hidden = 0
    for f in m.fixed:
        doubles = L.fixed_look(f)
        if f['name'] in Look.DECOR_ONLY:
            continue
        node = f['name']
        if not doubles:
            node = f['name'] + ' col'
            key = 'col_' + f['name'].replace(' ', '_')
            L.geometry[key] = {'std': 'box', 'size': f['size']}
            L.nodes.append(dict(type='mesh', name=node, geometry=key, materials=['dark'], translation=f['translation'],
                                rotation=f['rotation'], visible=False))
        colliders.append(dict(node=node, shape=collider_shape(f), friction=f['friction'], bounciness=f['bounce']))
    bodies, labels = [], []
    for i, b in enumerate(m.bodies):
        key, mats = L.body_look(b)
        if b['kind'] == 'box':
            shape = dict(type='box', size=b['size'])
        elif b['kind'] == 'sphere':
            shape = dict(type='sphere', radius=b['radius'])
        else:
            from build import hull_cyl
            shape = dict(type='convex_hull', vertices=hull_cyl(b['radius'], b['length']))
        if static:
            L.nodes.append(dict(type='mesh', name='body ' + b['label'], geometry=key, materials=mats,
                                translation=b['translation'], rotation=b['rotation']))
            continue
        d = dict(geometry=key, materials=mats, shape=shape, mass=b['mass'], translation=b['translation'],
                 rotation=b['rotation'], friction=b['friction'], bounciness=b['bounce'])
        if 'velocity' in b:
            d['velocity'] = b['velocity']
        if b.get('spin'):
            d['angular_velocity'] = b['spin']
        bodies.append(d)
        labels.append(b['label'])
    L.decor()
    L.lights()
    for name, (p, t, lens) in STILL_CAMS.items():
        import math
        dist = math.dist(p, t)
        L.nodes.append(dict(type='camera', name=name, translation=p, target=t, material=dict(
            program='std/camera', inputs=dict(lens=lens, use_dof=True, aperture_fstop=fstop, focus_distance=dist))))
    scene = dict(version=2, nodes=L.nodes, geometry=L.geometry, materials=L.materials, images=L.images,
                 composition=dict(view=dict(program='std/agx', inputs=dict(exposure=exposure))),
                 render=dict(resolution=list(res), fps=24, duration=duration, camera='cam_books',
                             motion_blur=dict(shutter=0.25)))
    options = dict(name='rube', dt=dt, body=bodies, collider=colliders)
    if not static:
        scene['programs'] = {'roll_drag': {'source': Path('roll_drag.slang').read_text()}}
        options['force'] = {'program': 'roll_drag', 'inputs': dict(
            first_puff=labels.index('puff000'), puff_drag=2.5, melon_id=labels.index('melon'), melon_after=10.4,
            melon_drag=1.2, apple_after=2.6, apple_drag=2.0)}
    return dict(scene=scene, options=options), labels


if __name__ == '__main__':
    a = sys.argv[1:]
    static = '--static' in a
    tests = []
    if '--tests' in a:
        tests = [t for t in a[a.index('--tests') + 1].split(',') if t]
    out = [x for x in a if x.endswith('.json')][0]
    stem = out[:-5]
    m = Machine(tests)
    req, labels = assemble(m, static=static)
    if static:
        Path(out).write_text(json.dumps(req['scene']))
        print(out, 'static', len(req['scene']['nodes']), 'nodes')
        sys.exit(0)
    r = subprocess.run([VORK, 'sim', 'rigid', '-', '--output', stem + '.reply.json'], input=json.dumps(req), text=True)
    if r.returncode:
        sys.exit(r.returncode)
    reply = json.loads(Path(stem + '.reply.json').read_text())
    Path(out).write_text(json.dumps(reply['scene']))
    Path(stem + '.pieces.json').write_text(json.dumps(reply['result']['added']['pieces']))
    Path(stem + '.labels.json').write_text(json.dumps(labels))
    print(out, len(labels), 'bodies', len(reply['result']['added']['pieces']), 'pieces nodes')
