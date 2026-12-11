"""Step 60: assemble the scene file.

Gathers what the earlier steps wrote (sky, ground, water, rocks, flora, camera) into
generated/film/scene.json with its programs, textures and render profiles beside it.

Run:  python3 scene/60_scene.py
Then: vork render generated/film/scene.json --profile generated/film/profiles/final.json --out renders/frames/
"""
import json
import shutil
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

import campath
import world
from common import ASSETS, FILM, ROOT, WORK, quat_from_matrix, write_json
from terrainlib import Terrain

GROUND_TEX = {'silt': 'dry_ground_01', 'sand': 'pebbles', 'gravel': 'rocks_ground_01', 'cobble': 'ganges_river_pebbles',
              'salt': 'mud_cracked_dry_03', 'frost': 'snow_02'}
ROCK_TINT = {'default': [0.42, 0.42, 0.44]}
# The boundary layer: ice haze off the night side, about two optical depths along the line to the star.
# Small particles scatter the short end harder, so the disc reddens as it dims.
HAZE_DENSITY = 1.1e-4      # per metre at the valley floor
HAZE_HEIGHT = 110.0        # scale height, metres
HAZE_COLOR = [0.9, 1.0, 1.1]


def copy_tex(tex_id, kinds):
    out = {}
    for kind, suffix in kinds.items():
        src = ASSETS / 'polyhaven' / tex_id / f'{tex_id}_{suffix}_4k.jpg'
        dst = FILM / 'tex' / f'{tex_id}_{suffix}.jpg'
        if not dst.exists():
            shutil.copy(src, dst)
        out[kind] = f'tex/{tex_id}_{suffix}.jpg'
    return out


def camera_keys(T):
    tr = campath.track(pad=1.0)
    t = tr['t']
    ground = T.height(tr['x'], tr['z']) - world.curvature_drop(tr['x'], tr['z'])
    # the gimbal rides the smoothed ground, not every pebble
    ground = gaussian_filter1d(ground, 1.3 * campath.FPS, mode='nearest')
    y = ground + tr['h']
    yaw = np.radians(tr['yaw']); pitch = np.radians(tr['pitch'])
    f = np.stack([np.cos(pitch) * np.cos(yaw), np.sin(pitch), np.cos(pitch) * np.sin(yaw)], -1)
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up); r /= np.linalg.norm(r, axis=-1, keepdims=True)
    u = np.cross(r, f)
    M = np.stack([r, u, -f], -1)
    q = quat_from_matrix(M)
    # keep the quaternion sign continuous
    for k in range(1, len(q)):
        if np.dot(q[k], q[k - 1]) < 0:
            q[k] = -q[k]
    keep = (t >= -1e-9) & (t <= campath.DURATION + 0.5)
    t = np.maximum(np.round(t * campath.FPS) / campath.FPS, 0.0)
    pos = np.stack([tr['x'], y, tr['z']], -1)
    return t[keep], pos[keep], q[keep], tr


def main():
    T = Terrain()
    sky = json.load(open(FILM / 'sky' / 'sky.json'))
    ground = json.load(open(WORK / 'ground_nodes.json'))
    rocklib = json.load(open(WORK / 'rocks' / 'library.json'))
    basalt = json.load(open(WORK / 'rocks' / 'basalt.json'))
    rocks = json.load(open(WORK / 'rocks' / 'nodes.json'))
    (FILM / 'programs').mkdir(parents=True, exist_ok=True)
    (FILM / 'tex').mkdir(parents=True, exist_ok=True)
    (FILM / 'profiles').mkdir(parents=True, exist_ok=True)
    for f in (ROOT / 'scene' / 'programs').glob('*.slang'):
        shutil.copy(f, FILM / 'programs' / f.name)

    images = {'sky': {'file': 'sky/sky.exr'}, 'disc': {'file': 'sky/disc.exr', 'wrap_s': 'clamp_to_edge', 'wrap_t': 'clamp_to_edge'}}
    programs = {n: {'file': f'programs/{n}.slang'} for n in ('sky', 'ground', 'rock', 'basalt', 'water')}
    buffers = {}; geometry = {}; materials = {}; nodes = []

    # ---- ground and water
    gi = {'m0': {'attribute': '_M0'}, 'm1': {'attribute': '_M1'}}
    for key, tex in GROUND_TEX.items():
        kinds = {'d': 'diff', 'n': 'nor_gl'} if key in ('salt', 'frost') else {'d': 'diff', 'n': 'nor_gl', 'r': 'rough'}
        files = copy_tex(tex, kinds)
        for k, path in files.items():
            name = f'{key}_{k}'
            images[name] = {'file': path} if k == 'd' else {'file': path, 'color_space': 'Non-Color'}
            gi[name] = {'image': name}
    materials['ground'] = {'program': 'ground', 'inputs': gi}
    materials['water'] = {'program': 'water', 'inputs': {'info': {'attribute': '_WATER'}}}
    buffers.update(ground['buffers']); geometry.update(ground['geometry']); nodes += ground['nodes']

    # ---- rocks
    buffers.update(rocklib['buffers']); buffers.update(rocks['buffers'])
    used_assets = set()
    for p in rocklib['prototypes'] + basalt['prototypes']:
        geometry[f"rock_{p['name']}"] = p['geometry']
    buffers.update(basalt['buffers'])
    materials['rock_basalt'] = {'program': 'basalt', 'inputs': {'a': {'attribute': '_A'}}}
    for n in rocks['nodes']:
        nodes.append(n)
        used_assets.add(n['materials'][0][5:])
    used_assets.discard('basalt')
    for p in rocklib['prototypes']:
        a = p['asset']
        if a in used_assets and f'rock_{a}' not in materials:
            for k in ('diff', 'nor', 'arm'):
                images[f'{a}_{k}'] = {'file': p['tex'][k]} if k == 'diff' else {'file': p['tex'][k], 'color_space': 'Non-Color'}
            materials[f'rock_{a}'] = {'program': 'rock', 'inputs': {
                'diff': {'image': f'{a}_diff'}, 'nor': {'image': f'{a}_nor'}, 'arm': {'image': f'{a}_arm'},
                'tint': ROCK_TINT.get(a, ROCK_TINT['default'])}}

    # ---- flora (step 45), if present
    flora = WORK / 'flora_nodes.json'
    if flora.exists():
        fl = json.load(open(flora))
        buffers.update(fl['buffers']); geometry.update(fl['geometry']); materials.update(fl['materials'])
        images.update(fl.get('images', {})); programs.update(fl.get('programs', {})); nodes += fl['nodes']

    # ---- light
    E = np.array(sky['sun_light_rgb']); el = sky['star']['elevation_rad']
    sun_dir = [float(np.cos(el)), float(np.sin(el)), 0.0]
    nodes.append({'type': 'light', 'name': 'star', 'shape': 'sun', 'energy': float(E.max()), 'color': [float(x) for x in E / E.max()],
                  'angle': sky['star']['angular_diameter_rad'], 'translation': [s * 1000 for s in sun_dir], 'target': [0, 0, 0]})
    nodes.append({'type': 'light', 'name': 'sky', 'shape': 'environment', 'energy': 1,
                  'material': {'program': 'sky', 'inputs': {'sky': {'image': 'sky'}, 'disc': {'image': 'disc'}, 'sun': sun_dir,
                                                           'half_angle': sky['star']['angular_diameter_rad'] / 2, 'star_gain': 0.03}},
                  'medium': {'program': 'std/height_fog', 'inputs': {
                      'density': HAZE_DENSITY, 'falloff': 1 / HAZE_HEIGHT, 'base_height': 0.0, 'color': HAZE_COLOR, 'anisotropy': 0.78}}})

    # ---- camera
    t, pos, q, tr = camera_keys(T)
    fk = np.array(campath.FOCUS_KEYS); ak = np.array(campath.FSTOP_KEYS)
    focus = np.exp(np.interp(t, fk[:, 0], np.log(fk[:, 1]))); fstop = np.interp(t, ak[:, 0], ak[:, 1])
    materials['lens'] = {'program': 'std/camera', 'inputs': {'lens': 28.0, 'sensor_width': 36.0, 'sensor_height': 20.25,
                                                           'use_dof': True, 'aperture_fstop': 2.8, 'focus_distance': 1.0,
                                                           'clip_start': 0.02, 'clip_end': 300000.0}}
    materials['view'] = {'program': 'std/agx', 'inputs': {'exposure': 2.5}}
    nodes.append({'type': 'camera', 'name': 'cam', 'translation': [float(v) for v in pos[0]], 'rotation': [float(v) for v in q[0]],
                  'material': 'lens'})
    tracks = [
        {'path': ['nodes', 'cam', 'translation'], 'keys': [[float(a), [float(v) for v in p]] for a, p in zip(t, pos)]},
        {'path': ['nodes', 'cam', 'rotation'], 'keys': [[float(a), [float(v) for v in qq]] for a, qq in zip(t, q)]},
        {'path': ['materials', 'lens', 'inputs', 'focus_distance'], 'keys': [[float(a), float(v)] for a, v in zip(t[::6], focus[::6])]},
        {'path': ['materials', 'lens', 'inputs', 'aperture_fstop'], 'keys': [[float(a), float(v)] for a, v in zip(t[::6], fstop[::6])]},
    ]

    scene = {
        'version': 2,
        'render': {'resolution': [1920, 1080], 'fps': campath.FPS, 'duration': campath.DURATION, 'camera': 'cam',
                   'motion_blur': {'shutter': campath.SHUTTER}},
        'composition': {'view': 'view'},
        'images': images, 'programs': programs, 'buffers': buffers, 'geometry': geometry, 'materials': materials,
        'nodes': nodes, 'animation': [{'tracks': tracks}],
    }
    write_json(FILM / 'scene.json', scene)
    write_json(FILM / 'profiles' / 'final.json', {'version': 1, 'base': 'std/path', 'sampling': {'samples': 128, 'noise_target': None}})
    write_json(FILM / 'profiles' / 'look.json', {'version': 1, 'base': 'std/path', 'sampling': {'samples': 48, 'noise_target': None}})
    write_json(FILM / 'profiles' / 'draft.json', {'version': 1, 'base': 'std/path', 'sampling': {'samples': 12, 'noise_target': None}})
    print('scene: nodes', len(nodes), 'materials', len(materials), 'images', len(images), 'buffers', len(buffers))


if __name__ == '__main__':
    sys.exit(main())
