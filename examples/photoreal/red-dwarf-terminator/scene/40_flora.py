"""Step 40: grow the flora prototypes.

Runs the growth rules in flora_gen.py with many seeds and ages, writes each variant as buffers
and a library that the scatter step reads.

  generated/film/flora/<proto>_{P,N,UV,A,I}.bin
  generated/work/flora/library.json
  generated/film/specimen.json     a specimen bench under the film's light, for look development

Run:  python3 scene/40_flora.py
"""
import json
import sys

import numpy as np

import flora_gen as fg
from common import FILM, WORK, Buffers, write_json

SPECIES = [
    # name, count, generator
    ('shingle', 10), ('cushion', 8), ('fan', 14), ('comb', 9), ('mat', 6), ('tree', 7), ('flakes', 3), ('sticks', 2), ('sail', 3),
]


def grow(species, k, rng):
    if species == 'shingle':
        age = (k + 0.5) / 10
        return fg.shingle(rng, size=1.0, age=age, dead_all=(k == 9)), {'age': age, 'dead': k == 9}
    if species == 'cushion':
        age = (k + 0.5) / 8
        return fg.cushion(rng, size=1.0, age=age), {'age': age, 'dead': False}
    if species == 'fan':
        age = (k % 12 + 0.5) / 12
        return fg.fan(rng, height=1.0, age=age, dead_all=(k >= 12)), {'age': age, 'dead': k >= 12}
    if species == 'comb':
        age = (k + 0.5) / 9
        return fg.comb(rng, height=1.0, n=int(rng.integers(40, 110)), age=age, dead_all=(k == 8)), {'age': age, 'dead': k == 8}
    if species == 'mat':
        age = (k + 0.5) / 6
        return fg.mat(rng, size=1.0, n=int(rng.integers(6, 12)), age=age), {'age': age, 'dead': False}
    if species == 'tree':
        age = (k + 0.5) / 7
        return fg.tree(rng, H=1.0, age=age, dead_all=(k == 6)), {'age': age, 'dead': k == 6}
    return fg.litter(rng, species, size=1.0), {'age': 1.0, 'dead': True}


def main():
    B = Buffers('flora')
    lib = []
    for species, count in SPECIES:
        for k in range(count):
            rng = np.random.default_rng(sum(map(ord, species)) * 1000 + k)      # one fixed seed per prototype
            (P, N, UV, A, I), meta = grow(species, k, rng)
            name = f'{species}_{k:02d}'
            geo = B.mesh(name, P, I, N, UV, extra={'_A': A})
            lo, hi = P.min(0), P.max(0)
            lib.append({'name': name, 'species': species, 'tris': int(len(I) // 3), 'lo': lo.tolist(), 'hi': hi.tolist(),
                        'geometry': geo, **meta})
            print(f'{name:12s} tris {len(I) // 3:7d}  bbox {np.round(lo, 2)} {np.round(hi, 2)}', flush=True)
    (WORK / 'flora').mkdir(parents=True, exist_ok=True)
    write_json(WORK / 'flora' / 'library.json', {'prototypes': lib, 'buffers': B.table})

    # ---- specimen bench
    sky = json.load(open(FILM / 'sky' / 'sky.json'))
    E = np.array(sky['sun_light_rgb']); el = sky['star']['elevation_rad']
    sun_dir = [float(np.cos(el)), float(np.sin(el)), 0.0]
    scale = {'shingle': 0.14, 'cushion': 0.5, 'fan': 0.38, 'comb': 0.2, 'mat': 0.18, 'tree': 4.0, 'flakes': 0.12, 'sticks': 0.12, 'sail': 0.14}
    nodes = []; buffers = dict(B.table); geometry = {}
    z = 0.0
    SB = Buffers('flora/specimen')
    for p in lib:
        s = scale[p['species']]
        if p['species'] == 'tree':
            continue
        width = (p['hi'][2] - p['lo'][2]) * s
        z += width / 2 + 0.05
        geometry[p['name']] = p['geometry']
        inst = {'TRANSLATION': SB.add(f"{p['name']}_T", np.array([[0.0, 0.0, z]]), 'vec3'),
                'SCALE': SB.add(f"{p['name']}_S", np.array([[s, s, s]]), 'vec3'),
                '_I': SB.add(f"{p['name']}_inst", np.array([[1.0, 0.5, 0.0, 0.3]]), 'vec4')}
        nodes.append({'type': 'mesh', 'name': p['name'], 'geometry': p['name'], 'materials': ['leaf'], 'instances': {'attributes': inst}})
        z += width / 2 + 0.05
    zc = z / 2
    tz = -2.0
    for p in [q for q in lib if q['species'] == 'tree']:
        geometry[p['name']] = p['geometry']
        inst = {'TRANSLATION': SB.add(f"{p['name']}_T", np.array([[6.0, 0.0, zc + tz * 3.2]]), 'vec3'),
                'SCALE': SB.add(f"{p['name']}_S", np.array([[4.0, 4.0, 4.0]]), 'vec3'),
                '_I': SB.add(f"{p['name']}_inst", np.array([[1.0, 0.5, 0.0, 0.3]]), 'vec4')}
        nodes.append({'type': 'mesh', 'name': p['name'], 'geometry': p['name'], 'materials': ['leaf'], 'instances': {'attributes': inst}})
        tz += 1.0
    buffers.update(SB.table)
    lens = lambda mm: {'program': 'std/camera', 'inputs': {'lens': mm, 'sensor_width': 36.0, 'sensor_height': 20.25, 'clip_start': 0.02, 'clip_end': 100000.0}}
    nodes += [
        {'type': 'mesh', 'name': 'bench', 'geometry': {'std': 'grid', 'size': [4000, 4000]}, 'materials': ['bench']},
        {'type': 'light', 'name': 'star', 'shape': 'sun', 'energy': float(E.max()), 'color': [float(x) for x in E / E.max()],
         'angle': sky['star']['angular_diameter_rad'], 'translation': [s * 1000 for s in sun_dir], 'target': [0, 0, 0]},
        {'type': 'light', 'name': 'sky', 'shape': 'environment', 'energy': 1,
         'material': {'program': 'sky', 'inputs': {'sky': {'image': 'sky'}, 'disc': {'image': 'disc'}, 'sun': sun_dir,
                                                  'half_angle': sky['star']['angular_diameter_rad'] / 2}}},
    ]
    # cameras: behind (looking at the star), in front (looking back), and walking the bench
    nseg = 6
    for k in range(nseg):
        zz = (k + 0.5) / nseg * z
        nodes.append({'type': 'camera', 'name': f'back{k}', 'translation': [-1.1, 0.32, zz], 'target': [0.0, 0.15, zz], 'material': lens(35)})
        nodes.append({'type': 'camera', 'name': f'front{k}', 'translation': [1.1, 0.45, zz + 0.1], 'target': [0.0, 0.12, zz], 'material': lens(35)})
    nodes.append({'type': 'camera', 'name': 'trees_back', 'translation': [-9.0, 1.6, zc], 'target': [6.0, 2.2, zc], 'material': lens(28)})
    nodes.append({'type': 'camera', 'name': 'trees_front', 'translation': [20.0, 1.8, zc + 3], 'target': [6.0, 2.0, zc], 'material': lens(28)})
    scene = {'version': 2, 'render': {'resolution': [1920, 1080], 'fps': 24, 'duration': 1, 'camera': 'back0'},
             'composition': {'view': {'program': 'std/agx', 'inputs': {'exposure': 3.0}}},
             'images': {'sky': {'file': 'sky/sky.exr'}, 'disc': {'file': 'sky/disc.exr', 'wrap_s': 'clamp_to_edge', 'wrap_t': 'clamp_to_edge'}},
             'programs': {'sky': {'file': 'programs/sky.slang'}, 'leaf': {'file': 'programs/leaf.slang'}},
             'buffers': buffers, 'geometry': geometry,
             'materials': {'leaf': {'program': 'leaf', 'inputs': {'a': {'attribute': '_A'}, 'inst': {'attribute': '_I'}, 'cold_from': -100.0, 'cold_to': -200.0}},
                           'bench': {'inputs': {'base_color': [0.10, 0.10, 0.105], 'specular_roughness': 0.8}}},
             'nodes': nodes}
    write_json(FILM / 'specimen.json', scene)
    print('prototypes', len(lib), 'bench length', round(z, 2), 'tris', sum(p['tris'] for p in lib))


if __name__ == '__main__':
    sys.exit(main())
