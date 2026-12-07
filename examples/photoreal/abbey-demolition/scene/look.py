"""Final look applied to the playback scene: grade, lens finish, nave haze, cameras and cuts."""
import json, math
from pathlib import Path
X0 = -27.0

CAMS = {
    # name: (position, target, lens mm, f-stop)
    'wide':  ([-9.5, 1.7, 150.0], [-9.5, 11.6, 0.0], 105, 8),
    'low':   ([-25.2, 1.3, 0.8], [-10.0, 10.5, 0.0], 20, 8),
    'up':    ([-13.5, 0.45, 0.5], [-12.2, 14.0, 0.0], 18, 5.6),
    'three': ([-58.0, 1.6, 30.0], [-9.0, 9.5, 0.0], 35, 8),
}

# exposure compensation per setup, in stops (the interiors are opened up)
EXPOSURE = {'wide': -0.35, 'three': -0.35, 'low': 1.5, 'up': 0.15}


def look(scene, edit=None, haze=0.018, exposure=-0.35, sky='tex/lilienstein_16k.hdr'):
    here = Path(__file__).parent
    scene['programs']['finish'] = dict(source=(here / 'finish.slang').read_text())
    scene['programs']['haze'] = dict(source=(here / 'haze.slang').read_text())
    scene['programs']['stone'] = dict(source=(here / 'stone.slang').read_text())
    scene['programs']['field'] = dict(source=(here / 'field.slang').read_text())
    scene['images'].setdefault('stone_n', dict(file='tex/rough_concrete_nor_gl_2k.jpg', color_space='Non-Color'))
    for m in scene['materials'].values():
        if m.get('program') == 'stone': m['inputs'].setdefault('normal', dict(image='stone_n'))
    scene['materials']['finish'] = dict(program='finish', inputs=dict(vignette=0.22, grain=0.010))
    scene['composition'] = dict(space='3d', view=dict(program='std/agx', inputs=dict(exposure=exposure)),
                                compositor=['finish'])
    nodes = scene['nodes']
    # the 16k sky lives only on the Modal volume (421 MB); fall back to the 4k copy anywhere else
    if sky and Path('../../generated/lilienstein_16k.hdr').exists(): scene['images']['sky']['file'] = sky
    if haze:
        scene['materials']['haze'] = dict(program='haze', inputs=dict(density=haze))
        nodes.append(dict(type='mesh', name='nave_air', geometry=dict(std='box', size=[26.8, 14.4, 7.7]),
                          translation=[-13.5, 7.25, 0.0], materials=['haze'], visible_shadow=False))
    if not any(n.get('name') == 'sun' for n in nodes):
        az, el = math.radians(145), math.radians(21)
        sd = [math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)]
        nodes.append(dict(type='light', name='sun', shape='sun', translation=[200 * c for c in sd], target=[0, 0, 0],
                          energy=2.5, color=[1.0, 0.86, 0.68], angle=0.0093))
    for n in nodes:
        if n.get('type') == 'light' and n.get('shape') == 'environment':
            n['rotation'] = dict(euler=[0, math.radians(36 - 145), 0])
    for n in nodes:
        if n.get('type') == 'camera' and n['name'] in CAMS:
            p, t, lens, stop = CAMS[n['name']]
            n['translation'], n['target'] = p, t
            n['material']['inputs'].update(lens=lens, aperture_fstop=stop, focus_distance=round(math.dist(p, t), 3))
    if edit:
        scene['render']['duration'] = edit['duration']
        # each pieces node (and the dust volume) plays the take on a retimed clock per shot
        raise NotImplementedError
    return scene
