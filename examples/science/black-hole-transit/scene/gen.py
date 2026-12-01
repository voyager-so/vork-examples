"""Build the animated black-hole transit scene from the prepared inputs."""

import argparse
import json
import math
import random

from prep import GENERATED, ROCKS, rock_file

DURATION = 10
FPS = 24
RESOLUTION = [1920, 1080]
LENS = 32.0

PLANET = [0.0, 0.0, -450.0]
PLANET_RADIUS = 38.0
RING_INNER, RING_OUTER = 1.19*PLANET_RADIUS, 2.33*PLANET_RADIUS
TILT_X, ROLL_Z = math.radians(24), math.radians(-13)
SUN = [-0.5, 0.3, 0.82]           # direction towards the sun
FILL = [0.75, -0.35, 0.55]        # cool fill for the rocks only
BOX = 160.0                       # propagation box half-size; the field is flat beyond 150 M
SKY_TINT = [.8, .95, 1.25]
SKY_BAND = -16.0                  # degrees; tilt of the Milky Way band on screen

# The disk lies in the same plane as the planet's rings (tilt 24, roll -13): a small fiery ring
# in front of a large icy one. grade=1 selects the authored two-tone look in disk.slang.
DISK = {'outer': 13, 'thickness': .35, 'tilt': 24, 'roll': -13, 'temperature': 11000., 'energy': 1.3, 'grade': 1,
        'beaming': 1.2, 'colour_shift': 2.0, 'falloff': 1.5, 'opacity': .22, 'filament': 2.3}

# Name, texture, radius, orbit radius, start angle and angle travelled (degrees).
MOONS = [('moon_a', 'ceres', 4.6, 205, 118, 5),
         ('moon_b', 'eris', 3.0, 150, 52, 8),
         ('moon_c', 'haumea', 2.0, 108, 200, 13),
         ('moon_d', 'makemake', 2.5, 128, 318, 10)]


def bloom(resolution):
    """Build the half-resolution bloom pyramid and add it to the original."""
    width, height = [(value + 1) // 2 for value in resolution]
    levels = max(1, int(math.log2(max(1, min(width, height) * .28))))
    graph = [{
        'name': 'original',
        'material': {'program': {'file': 'shaders/copy.slang'}},
    }]

    def step(name, stage, size, **bindings):
        graph.append({
            'name': name,
            'resolution': size,
            'material': {
                'program': {'file': 'shaders/bloom.slang'},
                'inputs': {
                    'stage': stage,
                    'threshold': 1.,
                    'strength': .09,
                    'source': {'step': graph[-1]['name']},
                    **bindings,
                },
            },
        })

    def size_at(level):
        return [max(1, width >> level), max(1, height >> level)]

    step('bloom-0', 'prepare', size_at(0), divisor=2, original={'step': 'original'})
    for level in range(1, levels):
        step(f'bloom-{level}', 'downsample', size_at(level), karis=level == 1)
    for level in reversed(range(levels - 1)):
        step(f'bloom-up-{level}', 'upsample', size_at(level), fine={'step': f'bloom-{level}'})
    step('bloom-combined', 'combine', 1, original={'step': 'original'}, levels=levels)
    return graph


def unit(v):
    n = math.sqrt(sum(x*x for x in v))
    return [x/n for x in v]


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def axis_angle(axis, angle):
    s = math.sin(angle/2)
    return [axis[0]*s, axis[1]*s, axis[2]*s, math.cos(angle/2)]


def quat_mul(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


SYSTEM_ROTATION = quat_mul(axis_angle([0, 0, 1], ROLL_Z), axis_angle([1, 0, 0], TILT_X))


def sky_rows(centre_world, band_angle):
    """Rotate the map's centre into the shot and tilt its galactic equator."""
    g_map = [1, 0, 0]  # u=0.5, v=0.5 in the equirectangular map
    n_map = [0, 1, 0]
    g = unit(centre_world)
    right = unit(cross(g, [0, 1, 0]))
    up = cross(right, g)
    along = [math.cos(band_angle)*r+math.sin(band_angle)*u for r, u in zip(right, up)]
    n = unit(cross(g, along))
    world = [g, n, cross(g, n)]
    sky = [g_map, n_map, cross(g_map, n_map)]
    return [[sum(sky[k][row]*world[k][col] for k in range(3)) for col in range(3)] for row in range(3)]


def ease(u):
    """Linger around the alignment at u=0.5."""
    s = 2*u-1
    return .45*s+.55*s**3


def camera(t):
    u = t/DURATION
    s = ease(u)
    position = [50*s, -12*s, 120-30*u]
    roll = math.radians(4)*math.sin(2*math.pi*(u-.15))
    return position, axis_angle([0, 0, 1], roll)


def aim(t):
    u = t/DURATION
    # Mostly follow the planet, so the hole glides across it; late in the shot
    # drift after the hole as it leaves over the galactic core.
    late = max(0.0, u-.6)/.4
    late = late*late*(3-2*late)
    return [PLANET[0]*.7+6*ease(u)-70*late, PLANET[1]*.7+2*math.sin(math.pi*u)+12*late, PLANET[2]*.7]


def moon_position(moon, t):
    _, _, _, orbit, start, travel = moon
    a = math.radians(start+travel*t/DURATION)
    return [orbit*math.cos(a), 0, orbit*math.sin(a)]


def annulus_disk_mesh(outer_areal, thickness):
    """A small version of the black-hole example's accretion annulus (areal radius 6..outer_areal)."""
    def areal_to_isotropic(r):
        return (r-1+math.sqrt(r*(r-2)))/2
    inner, outer = areal_to_isotropic(6), areal_to_isotropic(outer_areal)
    rings, sectors = 10, 192
    positions, normals, indices = [], [], []

    def tri(a, b, c):
        x = [b[k]-a[k] for k in range(3)]
        y = [c[k]-a[k] for k in range(3)]
        n = unit(cross(x, y))
        start = len(positions)
        positions.extend([a, b, c])
        normals.extend([n]*3)
        indices.extend([start, start+1, start+2])
    for j in range(rings):
        r0 = inner*(outer/inner)**(j/rings)
        r1 = inner*(outer/inner)**((j+1)/rings)
        for k in range(sectors):
            t0, t1 = 2*math.pi*k/sectors, 2*math.pi*(k+1)/sectors
            quad = [[r0*math.cos(t0), 0, r0*math.sin(t0)], [r1*math.cos(t0), 0, r1*math.sin(t0)],
                    [r1*math.cos(t1), 0, r1*math.sin(t1)], [r0*math.cos(t1), 0, r0*math.sin(t1)]]
            for p in quad:
                radius = math.hypot(p[0], p[2])
                p[1] = thickness*math.sin(math.pi*(radius-inner)/(outer-inner))
            a, b, c, d = quad
            tri(a, c, b)
            tri(a, d, c)
            a, b, c, d = [[p[0], -p[1], p[2]] for p in quad]
            tri(a, b, c)
            tri(a, c, d)
    return {'attributes': {'POSITION': {'type': 'vec3', 'data': positions}, 'NORMAL': {'type': 'vec3', 'data': normals}},
            'indices': {'type': 'u32', 'data': indices}}


def rock_bounds(asset):
    """Position bounds from the prepared glTF's first mesh."""
    gltf = json.loads((GENERATED / rock_file(asset)).read_text())
    node = gltf['nodes'][gltf['scenes'][0]['nodes'][0]]
    accessor = gltf['accessors'][gltf['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']]
    return accessor['min'], accessor['max']


def generate(resolution):
    times = [j/FPS for j in range(DURATION*FPS+1)]
    scene = {
        'version': 2,
        'composition': {
            'space': '3d',
            'view': {'program': 'std/agx'},
            'compositor': bloom(resolution),
        },
        'render': {'resolution': resolution, 'duration': DURATION, 'fps': FPS,
                   'background': 'environment', 'motion_blur': {'shutter': .5}},
        'propagation': {'program': 'propagation', 'bounds': [[-BOX]*3, [BOX]*3]},
        'programs': {'propagation': {'file': 'shaders/propagation.slang'}, 'sky': {'file': 'shaders/sky.slang'},
                     'ring': {'file': 'shaders/ring.slang'}, 'planet': {'file': 'shaders/planet.slang'}},
        'images': {'saturn': {'file': 'assets/8k_saturn.jpg', 'wrap_t': 'clamp_to_edge'},
                   'ring_strip': {'file': 'assets/8k_saturn_ring_alpha.png', 'wrap_s': 'clamp_to_edge', 'wrap_t': 'clamp_to_edge'},
                   'starmap': {'file': 'assets/8k_stars_milky_way.jpg', 'wrap_t': 'clamp_to_edge'}},
        'materials': {
            'camera-optics': {'program': 'std/camera', 'inputs': {'lens': LENS, 'clip_start': .05, 'clip_end': 6000}},
            # The galactic centre sits where the hole will be late in the shot, and the
            # band runs along the hole's path, so the Milky Way is lensed throughout.
            'world': {'program': 'sky', 'inputs': dict(
                zip(['row0', 'row1', 'row2'], sky_rows([-x for x in camera(.9*DURATION)[0]], math.radians(SKY_BAND))),
                sky={'image': 'starmap'}, gain=8., tint=SKY_TINT)},
            'planet': {'program': 'planet', 'inputs': {'albedo': {'image': 'saturn'}, 'saturation': 1.35}},
            'rings': {'program': 'ring', 'inputs': {'strip': {'image': 'ring_strip'}, 'inner': RING_INNER, 'outer': RING_OUTER,
                                                    'brightness': 2.4, 'translucency': .25, 'tint': [1.1, 1.0, .84]}},
        },
        'geometry': {'planet': {'std': 'sphere', 'radius': PLANET_RADIUS, 'segments': 256, 'rings': 128},
                     'rings': {'std': 'revolve', 'profile': [[RING_INNER, 0], [RING_OUTER, 0]], 'segments': 256},
                     'moon': {'std': 'sphere', 'radius': 1, 'segments': 96, 'rings': 48}},
        'nodes': [
            {'type': 'light', 'name': 'stars', 'shape': 'environment', 'material': 'world', 'energy': 1},
            {'type': 'light', 'name': 'sun', 'shape': 'sun', 'energy': 4.0, 'angle': .05,
             'translation': [2000*x for x in unit(SUN)], 'target': [0, 0, 0]},
            {'type': 'node', 'name': 'system', 'translation': PLANET, 'rotation': SYSTEM_ROTATION, 'children': [
                {'type': 'mesh', 'name': 'planet', 'geometry': 'planet', 'materials': ['planet'], 'scale': [1, .902, 1]},
                {'type': 'mesh', 'name': 'rings', 'geometry': 'rings', 'materials': ['rings']},
            ]},
            {'type': 'node', 'name': 'aim', 'translation': aim(0)},
            {'type': 'camera', 'name': 'camera', 'translation': camera(0)[0], 'rotation': camera(0)[1], 'target': 'aim',
             'material': 'camera-optics'},
        ],
        'animation': [{'tracks': [
            {'path': ['nodes', 'camera', 'translation'], 'keys': [[t, camera(t)[0]] for t in times]},
            {'path': ['nodes', 'camera', 'rotation'], 'keys': [[t, camera(t)[1]] for t in times]},
            {'path': ['nodes', 'aim', 'translation'], 'keys': [[t, aim(t)] for t in times]},
            {'path': ['nodes', 'planet', 'rotation'], 'keys': [[0, axis_angle([0, 1, 0], 0)], [DURATION, axis_angle([0, 1, 0], .12)]]},
        ]}],
    }
    system = next(n for n in scene['nodes'] if n.get('name') == 'system')
    tracks = scene['animation'][0]['tracks']

    for moon in MOONS:
        name, texture, radius = moon[:3]
        scene['images'][name] = {'file': f'assets/4k_{texture}_fictional.jpg'}
        scene['materials'][name] = {'program': 'std/openpbr', 'inputs': {'base_color': {'image': name}, 'specular_weight': .2,
                                                                         'specular_roughness': .7}}
        system['children'].append({'type': 'mesh', 'name': name, 'geometry': 'moon', 'materials': [name],
                                   'scale': [radius]*3, 'translation': moon_position(moon, 0)})
        tracks.append({'path': ['nodes', name, 'translation'], 'keys': [[t, moon_position(moon, t)] for t in times[::6]]})
        tracks.append({'path': ['nodes', name, 'rotation'], 'keys': [[0, axis_angle([0, 1, 0], 0)], [DURATION, axis_angle([0, 1, 0], .5)]]})

    # An inclined inner moon crosses the sunward face at the ring moment, so the
    # Einstein ring carries a moon and its shadow.
    sun = unit(SUN)
    across = unit(cross(sun, [0, 1, 0]))

    def transit(t):
        w = 46*(2*t/DURATION-1)
        return [PLANET[k]+58*sun[k]+w*across[k]+.12*w*[0, 1, 0][k] for k in range(3)]
    scene['nodes'].append({'type': 'mesh', 'name': 'moon_transit', 'geometry': 'moon', 'materials': ['moon_c'],
                           'scale': [3.2]*3, 'translation': transit(0)})
    tracks.append({'path': ['nodes', 'moon_transit', 'translation'], 'keys': [[t, transit(t)] for t in times[::6]]})

    # Unlit rock faces are pure black against the planet; a linked fill keeps them readable.
    scene['nodes'].append({'type': 'light', 'name': 'fill', 'shape': 'sun', 'energy': 4.0*.3, 'angle': .2,
                           'color': [.55, .7, 1.0], 'translation': [2000*x for x in unit(FILL)], 'target': [0, 0, 0],
                           'illuminates': ['debris']})
    bounds = {asset: rock_bounds(asset) for asset in ROCKS}
    rng = random.Random(11)

    def rock(index, centre, size, drift, spin):
        asset = ROCKS[index % len(ROCKS)]
        lo, hi = bounds[asset]
        scale = size/max(h-l for l, h in zip(lo, hi))
        mid = [(l+h)/2 for l, h in zip(lo, hi)]
        axis = unit([rng.gauss(0, 1) for _ in range(3)])
        q0 = axis_angle(unit([rng.gauss(0, 1) for _ in range(3)]), rng.uniform(0, math.pi))
        name = f'rock_{index:02d}'
        scene['nodes'].append({'type': 'node', 'name': name, 'translation': centre, 'rotation': q0,
                               'light_link_tags': ['debris'], 'children': [
            {'type': 'asset', 'name': name+'_asset', 'file': rock_file(asset).as_posix(),
             'translation': [-m*scale for m in mid], 'scale': [scale]*3}]})
        tracks.append({'path': ['nodes', name, 'translation'],
                       'keys': [[0, centre], [DURATION, [c+d for c, d in zip(centre, drift)]]]})
        tracks.append({'path': ['nodes', name, 'rotation'],
                       'keys': [[t, quat_mul(axis_angle(axis, spin*t/DURATION), q0)] for t in times[::12]]})
    index = 0
    # A stream of rocks left of the planet: clear of the transit, and behind
    # the hole as it leaves, so the rocks smear into arcs in the last beat.
    a, b = [-185, -30, -310], [-62, 14, -105]
    for _ in range(60):
        w = rng.random()
        centre = [a[k]+(b[k]-a[k])*w+rng.gauss(0, s) for k, s in enumerate([13, 9, 16])]
        big = rng.random() < .15
        rock(index, centre, rng.uniform(1.2, 3.0)*(2.6 if big else 1),
             [rng.uniform(2, 7), rng.uniform(-1, 2), rng.uniform(3, 9)], rng.uniform(.6, 2.4))
        index += 1
    # A few close passes for parallax against the camera's sideways travel.
    for centre, size in [([-58, 3, 92], 2.2), ([-70, -10, 70], 4.0), ([66, 10, 78], 2.6), ([84, -4, 62], 4.5)]:
        rock(index, centre, size, [rng.uniform(-1, 1), rng.uniform(-.5, .5), rng.uniform(-1, 1)], rng.uniform(.4, 1.1))
        index += 1
    # Rocks a few metres from the lens, placed against the camera path so they
    # sweep the frame edges during the approach and the exit, never the ring.
    for when, lateral, vertical, depth, size in [(.9, 3, -4.6, 14, 1.6), (1.8, -2, 4.4, 18, 1.3), (2.7, 5, -5.8, 22, 2.2),
                                                 (7.3, -4, -5.4, 20, 1.8), (8.3, 3, 4.3, 15, 1.4), (9.1, -2, -3.6, 12, 1.2)]:
        eye = camera(when)[0]
        rock(index, [eye[0]+lateral, eye[1]+vertical, eye[2]-depth], size,
             [rng.uniform(-.6, .6), rng.uniform(-.3, .3), rng.uniform(-.6, .6)], rng.uniform(.5, 1.4))
        index += 1

    scene['programs']['disk'] = {'file': 'shaders/disk.slang'}
    scene['materials']['disk'] = {'program': 'disk', 'inputs': {
        'outer_radius': DISK['outer'], 'energy': DISK['energy'], 'temperature_scale': DISK['temperature'],
        **{k: DISK[k] for k in ('grade', 'falloff', 'beaming', 'colour_shift', 'filament', 'opacity')}}}
    scene['geometry']['annulus'] = annulus_disk_mesh(DISK['outer'], DISK['thickness'])
    # tilt: 0 = edge-on to the camera axis, 90 = face-on; roll turns the long axis on screen.
    scene['nodes'].append({'type': 'mesh', 'name': 'annulus', 'geometry': 'annulus', 'materials': ['disk'],
                           'rotation': quat_mul(axis_angle([0, 0, 1], math.radians(DISK['roll'])),
                                                axis_angle([1, 0, 0], math.radians(DISK['tilt'])))})
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolution', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'),
                        default=RESOLUTION, help='output size for the render and bloom graph')
    args = parser.parse_args()
    if min(args.resolution) < 1:
        parser.error('width and height must be positive')
    scene = generate(args.resolution)
    path = GENERATED / 'scene.json'
    path.write_text(json.dumps(scene, separators=(',', ':')) + '\n')
    print(path)


if __name__ == '__main__':
    main()
