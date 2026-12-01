#!/usr/bin/env python3
"""Build the workshop, camera move, dust and lighting for the sunbeam shot."""
import json
import math
from pathlib import Path
import shutil

import numpy as np

SOURCE = Path(__file__).resolve().parent
HERE = SOURCE.parent / 'generated'
GEO = HERE / 'geo'
GEO.mkdir(parents=True, exist_ok=True)
shutil.copytree(SOURCE / 'shaders', HERE / 'shaders', dirs_exist_ok=True)
rng = np.random.default_rng(7)
RES, FPS, DUR = (1920, 1080), 24, 14.0

scene = {'version': 2,
         'composition': {'space': '3d', 'view': {'program': 'std/agx', 'inputs': {'exposure': 0.0, 'look': 'medium_high_contrast'}}},
         'render': {'resolution': list(RES), 'fps': FPS, 'duration': DUR, 'camera': 'cam', 'background': 'environment',
                    'motion_blur': {'shutter': 0.5}},
         'programs': {'fog': {'file': 'shaders/fog.slang'}, 'beamdust': {'file': 'shaders/beamdust.slang'}},
         'buffers': {}, 'geometry': {}, 'images': {}, 'materials': {}, 'nodes': [], 'animation': []}
B, G, I, M, N, A = (scene[k] for k in ('buffers', 'geometry', 'images', 'materials', 'nodes', 'animation'))
STATS = {'instances': 0, 'tris': 0}


def f3(v): return [float(x) for x in v]


def img(name, file, cs='sRGB'):
    if name not in I:
        I[name] = {'file': file, 'wrap_s': 'repeat', 'wrap_t': 'repeat'}
        if cs != 'sRGB': I[name]['color_space'] = cs
    return {'image': name}


def write_geo(name, P, Nn, UV, idx):
    for key, arr, typ in (('POSITION', P, 'vec3'), ('NORMAL', Nn, 'vec3'), ('TEXCOORD_0', UV, 'vec2')):
        f = f'geo/{name}_{key.lower()}.bin'; np.asarray(arr, np.float32).tofile(HERE / f)
        B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
    f = f'geo/{name}_idx.bin'; np.asarray(idx, np.uint32).reshape(-1).tofile(HERE / f)
    B[f'{name}_idx'] = {'file': f, 'type': 'u32', 'count': int(np.asarray(idx).size)}
    G[name] = {'attributes': {'POSITION': f'{name}_POSITION', 'NORMAL': f'{name}_NORMAL', 'TEXCOORD_0': f'{name}_TEXCOORD_0'}, 'indices': f'{name}_idx'}
    STATS['tris'] += int(np.asarray(idx).size // 3)
    return name


def qaxis(ax, a):
    ax = np.asarray(ax, float); ax = ax / np.linalg.norm(ax); s = math.sin(a / 2)
    return np.array([*(ax * s), math.cos(a / 2)])


def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qrot(q, v):
    x, y, z, w = q; u = np.array([x, y, z]); v = np.asarray(v, float)
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


def qmat(q):
    return np.stack([qrot(q, e) for e in np.eye(3)], 1)


def q_look(fwd, up=(0, 1, 0)):
    """rotation whose local -Z points along fwd, local +Y towards up"""
    f = np.asarray(fwd, float); f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    R = np.stack([r, u, -f], 1)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return np.array([s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if i == 1:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return np.array([(R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4, (R[1, 0] - R[0, 1]) / s])


# ------------------------------------------------------------------ materials
def pbr(name, set_, rough_scale=None, spec=0.5, extra=None):
    inp = {'base_color': img(f'{set_}_c', f'tex/{set_}_col.jpg'), 'geometry_normal': img(f'{set_}_n', f'tex/{set_}_nrm.jpg', 'Non-Color'),
           'specular_roughness': img(f'{set_}_r', f'tex/{set_}_rough.jpg', 'Non-Color'), 'specular_weight': spec}
    if extra: inp.update(extra)
    M[name] = {'inputs': inp}
    return name


for nm in ('floor', 'plaster', 'plaster2', 'beam', 'roof', 'bench', 'raw'):
    pbr(nm, nm, spec=0.4)


# ------------------------------------------------------------------ box meshes with metre-scaled UVs
BOXES = {}
def box_geo(size, tile):
    key = (tuple(round(s, 4) for s in size), tile)
    if key in BOXES: return BOXES[key]
    sx, sy, sz = [s / 2 for s in size]
    P, Nn, UV, T = [], [], [], []
    faces = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
             ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    h = np.array([sx, sy, sz])
    for n, u, v in faces:
        n, u, v = map(np.array, (n, u, v))
        c = n * h; du = u * h; dv = v * h
        lu, lv = 2 * np.abs(du).sum(), 2 * np.abs(dv).sum()
        b = len(P)
        for a, bb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            P.append(c + a * du + bb * dv); Nn.append(n); UV.append([(a + 1) / 2 * lu / tile, (1 - (bb + 1) / 2) * lv / tile])
        T += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    name = f'box{len(BOXES)}'
    write_geo(name, np.array(P), np.array(Nn), np.array(UV), np.array(T))
    BOXES[key] = name
    return name


def box(name, mat, center, size, tile=1.0, rot=None, **kw):
    n = {'type': 'mesh', 'name': name, 'geometry': box_geo(size, tile), 'materials': [mat], 'translation': f3(center)}
    if rot is not None: n['rotation'] = f3(rot)
    n.update(kw)
    N.append(n)
    return n


# ------------------------------------------------------------------ the attic: 5 m wide (x), 8 m long (z), knee walls 1.6 m, ridge 4.0 m
HW, Z0, Z1, KNEE, RIDGE = 2.5, -4.0, 4.0, 1.6, 4.0
WT = 0.22  # wall thickness
# floor (grid with metre UVs)
fx = np.array([-HW - 0.3, HW + 0.3]); fz = np.array([Z0 - 0.3, Z1 + 0.3])
X, Z = np.meshgrid(fx, fz)
P = np.c_[X.ravel(), np.zeros(4), Z.ravel()]
write_geo('floor', P, np.tile([0, 1, 0], (4, 1)), np.c_[P[:, 0] / 2.4, P[:, 2] / 2.4], np.array([[0, 2, 1], [1, 2, 3]]))
N.append({'type': 'mesh', 'name': 'floor', 'geometry': 'floor', 'materials': ['floor']})
box('floor_under', 'raw', [0, -0.11, 0], [2 * HW + 1.2, 0.2, Z1 - Z0 + 1.2])
# knee walls
for sgn in (-1, 1):
    box(f'knee{sgn}', 'plaster', [sgn * (HW + WT / 2), KNEE / 2, 0], [WT, KNEE + 0.1, Z1 - Z0 + 0.8], tile=2.0)
# roof slopes: boards on the inside, rafters every 0.6 m
slope = math.atan2(RIDGE - KNEE, HW)
L = math.hypot(HW, RIDGE - KNEE) + 0.25
for sgn in (-1, 1):
    q = qaxis([0, 0, 1], -sgn * slope)
    cx, cy = sgn * HW / 2, (KNEE + RIDGE) / 2
    nrm = np.array([-sgn * math.sin(slope), math.cos(slope), 0])   # outward (up) normal of the slope
    c = np.array([cx, cy, 0]) + nrm * 0.03
    box(f'roof{sgn}', 'roof', c, [L, 0.05, Z1 - Z0 + 0.8], tile=1.6, rot=q)
    for k, z in enumerate(np.arange(Z0 + 0.3, Z1 - 0.1, 0.6)):
        cr = np.array([cx, cy, z]) - nrm * 0.075
        box(f'rafter{sgn}_{k}', 'beam', cr, [L - 0.1, 0.15, 0.07], tile=1.2, rot=q)
box('ridge', 'beam', [0, RIDGE - 0.12, 0], [0.09, 0.2, Z1 - Z0], tile=1.2)
# collar ties: two tie beams across the room at 2.7 m (one crosses the beam)
for k, z in enumerate((-1.9, 1.7)):
    box(f'tie{k}', 'beam', [0, 2.75, z], [2 * (HW - (2.75 - KNEE) / math.tan(slope)) + 0.1, 0.16, 0.09], tile=1.2)
# purlin posts at the knee
# gable walls: the far one (z = Z1) is plain, the near one (z = Z0) has the window
WIN_C = np.array([-0.15, 2.65, Z0]); WIN_W, WIN_H = 0.62, 0.74
for zz, nm in ((Z1 + WT / 2, 'gable_back'),):
    box(nm, 'plaster', [0, RIDGE / 2 + 0.1, zz], [2 * HW + 0.8, RIDGE + 0.4, WT], tile=2.0)
zw = Z0 - WT / 2
x0, x1 = WIN_C[0] - WIN_W / 2, WIN_C[0] + WIN_W / 2
y0, y1 = WIN_C[1] - WIN_H / 2, WIN_C[1] + WIN_H / 2
TOP = RIDGE + 0.3
box('gw_left', 'plaster2', [(-HW - 0.4 + x0) / 2, TOP / 2, zw], [x0 + HW + 0.4, TOP, WT], tile=2.0)
box('gw_right', 'plaster2', [(x1 + HW + 0.4) / 2, TOP / 2, zw], [HW + 0.4 - x1, TOP, WT], tile=2.0)
box('gw_below', 'plaster2', [WIN_C[0], y0 / 2, zw], [WIN_W, y0, WT], tile=2.0)
box('gw_above', 'plaster2', [WIN_C[0], (y1 + TOP) / 2, zw], [WIN_W, TOP - y1, WT], tile=2.0)
# window frame and mullions (wood, sitting in the outer half of the reveal)
FR = 0.045
zf = Z0 - WT * 0.7
for nm, c, s in (('wf_l', [x0 + FR / 2, WIN_C[1], zf], [FR, WIN_H, 0.06]), ('wf_r', [x1 - FR / 2, WIN_C[1], zf], [FR, WIN_H, 0.06]),
                 ('wf_b', [WIN_C[0], y0 + FR / 2, zf], [WIN_W, FR, 0.06]), ('wf_t', [WIN_C[0], y1 - FR / 2, zf], [WIN_W, FR, 0.06]),
                 ('wf_mv', [WIN_C[0], WIN_C[1], zf], [0.028, WIN_H, 0.04]), ('wf_mh', [WIN_C[0], WIN_C[1] + 0.03, zf], [WIN_W, 0.028, 0.04])):
    box(nm, 'raw', c, s, tile=0.8)
box('sill', 'raw', [WIN_C[0], y0 - 0.02, Z0 - WT / 2 + 0.05], [WIN_W + 0.12, 0.04, WT + 0.08], tile=0.8)

# ------------------------------------------------------------------ the workbench (procedural, worn wood)
BENCH_C = np.array([0.35, 0.0, 0.25]); BL, BD, BH = 1.9, 0.72, 0.92
bx, bz = BENCH_C[0], BENCH_C[2]
for k, dz in enumerate((-0.18, 0.18)):
    box(f'bench_top{k}', 'bench', [bx, BH - 0.04, bz + dz], [BL, 0.08, BD / 2 - 0.004], tile=1.0)
for k, (dx, dz) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
    box(f'bench_leg{k}', 'beam', [bx + dx * (BL / 2 - 0.12), (BH - 0.08) / 2, bz + dz * (BD / 2 - 0.07)], [0.09, BH - 0.08, 0.09], tile=0.7)
for k, dz in enumerate((-1, 1)):
    box(f'bench_rail{k}', 'beam', [bx, BH - 0.15, bz + dz * (BD / 2 - 0.07)], [BL - 0.2, 0.1, 0.05], tile=0.7)
    box(f'bench_str{k}', 'beam', [bx, 0.16, bz + dz * (BD / 2 - 0.07)], [BL - 0.2, 0.07, 0.05], tile=0.7)
box('bench_shelf', 'bench', [bx, 0.22, bz], [BL - 0.25, 0.03, BD - 0.16], tile=1.0)
TOPY = BH

# ------------------------------------------------------------------ props (library glTF assets, real scale)
BB = json.loads((HERE / 'assets/bbox.json').read_text())
PROP_COUNT = {}
def prop(slug, pos, yaw=0.0, pre=None, name=None, scale=1.0, **kw):
    """pos = where the bottom-centre of the (rotated) bounds lands; yaw degrees about +Y; pre = (axis, deg) list first."""
    b = BB[slug]; lo, hi = np.array(b['lo']), np.array(b['hi'])
    q = np.array([0, 0, 0, 1.0])
    for ax, deg in pre or []:
        q = qmul(qaxis({'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]}[ax], math.radians(deg)), q)
    q = qmul(qaxis([0, 1, 0], math.radians(yaw)), q)
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    Rm = qmat(q) * scale
    Cr = C @ Rm.T
    rlo, rhi = Cr.min(0), Cr.max(0)
    off = np.array([(rlo[0] + rhi[0]) / 2, rlo[1], (rlo[2] + rhi[2]) / 2])
    t = np.asarray(pos, float) - off
    k = PROP_COUNT.get(slug, 0); PROP_COUNT[slug] = k + 1
    n = {'type': 'asset', 'name': name or (slug if k == 0 else f'{slug}_{k}'), 'file': b['file'], 'translation': f3(t), 'rotation': f3(q)}
    if scale != 1.0: n['scale'] = [scale] * 3
    n.update(kw)
    N.append(n)
    return n


WATCH = np.array([0.42, TOPY, 0.36])
# hero: the open pocket watch lying in the sun patch
prop('pocket_watch', WATCH, yaw=-25, pre=[('x', -90)],
     # the shipped crystal is BLEND alpha 0.3 with a rough-glass map, which frosts the dial white: replace it with clear,
     # smooth thin glass (roughness 0, so shadow rays pass it and the dial gets direct sun)
     materials={'pocket_watch_glass': {'inputs': {'base_color': [1.0, 1.0, 1.0], 'transmission_weight': 1.0, 'geometry_thin_walled': True,
                                                  'transmission_color': [0.99, 0.97, 0.93], 'specular_roughness': 0.0, 'specular_ior': 1.52}}})
prop('round_spectacles', [0.20, TOPY, 0.47], yaw=30)
prop('carving', [0.68, TOPY, 0.20], yaw=-140, scale=0.068)
prop('hand_plane_no4', [-0.22, TOPY, 0.14], yaw=18)
prop('wooden_hammer_01', [0.06, TOPY, 0.52], yaw=80, pre=[('z', 90)])
prop('screwdrivers_02', [0.95, TOPY, 0.44], yaw=-15)
prop('bench_vice_01', [1.22, TOPY - 0.12, 0.56], yaw=0)
prop('vintage_oil_lamp', [-0.48, TOPY, 0.02], yaw=10)
prop('measuring_tape_01', [0.78, TOPY, 0.46], yaw=60)
prop('magnifying_glass_01', [0.02, TOPY, 0.02], yaw=40, pre=[('x', 90)])
prop('standing_picture_frame_01', [0.66, TOPY, 0.0], yaw=160)
prop('wooden_candlestick', [-0.70, TOPY, 0.10], yaw=0)
prop('small_oil_can_01', [-0.05, TOPY, 0.0], yaw=-40)
prop('book_encyclopedia_set_01', [-0.40, TOPY, 0.40], yaw=75)
prop('flathead_screwdriver', [0.52, TOPY, 0.56], yaw=65, pre=[('z', 90)])
# under the bench and on the floor
prop('wooden_bucket_01', [-0.2, 0.235, 0.25], yaw=30)
prop('wicker_basket_01', [0.75, 0.235, 0.20], yaw=-10)
prop('wooden_stool_01', [1.05, 0.0, 1.05], yaw=20)
prop('wooden_crate_01', [-1.85, 0.0, -1.4], yaw=88)
prop('wooden_crate_02', [-1.95, 0.0, 0.4], yaw=2)
prop('wooden_crate_01', [-1.85, 0.35, -1.35], yaw=95)
prop('Barrel_01', [1.95, 0.0, -2.7], yaw=0)
prop('spinning_wheel_01', [-1.55, 0.0, -2.9], yaw=35)
prop('wooden_bookshelf_worn', [1.25, 0.0, Z0 + 0.32], yaw=0)
prop('vintage_wooden_drawer_01', [1.95, 0.0, 1.6], yaw=-90)
prop('treasure_chest', [-1.85, 0.0, 2.3], yaw=95)
prop('vintage_suitcase', [-1.9, 0.62, 2.3], yaw=92)
prop('wooden_ladder', [2.0, 0.0, -0.9], yaw=-90)
prop('mantel_clock_01', [1.95, 1.09, 1.55], yaw=-90)
prop('Lantern_01', [2.0, 1.09, 1.95], yaw=-70)
prop('jug_01', [1.9, 1.09, 1.2], yaw=-120)
# shelf contents
prop('oil_tin', [1.0, 0.71, Z0 + 0.36], yaw=10)
prop('can_rusted', [1.25, 0.71, Z0 + 0.36], yaw=0)
prop('cleaner_tin_01', [1.45, 0.71, Z0 + 0.36], yaw=0)
prop('wooden_bowl_01', [1.25, 1.12, Z0 + 0.36], yaw=0)
# hanging bulb on a cord from the ridge
BULB = np.array([0.55, 2.55, 0.9])
prop('pull_chain_light_socket', [BULB[0], BULB[1], BULB[2]])
cord_len = RIDGE - 0.22 - (BULB[1] + BB['pull_chain_light_socket']['hi'][1] - BB['pull_chain_light_socket']['lo'][1])
N.append({'type': 'mesh', 'name': 'cord', 'geometry': {'std': 'cylinder', 'radius': 0.004, 'height': float(cord_len), 'segments': 8},
          'materials': [{'inputs': {'base_color': [0.02, 0.02, 0.02], 'specular_roughness': 0.5}}],
          'translation': [float(BULB[0]), float(RIDGE - 0.22 - cord_len / 2), float(BULB[2])]})

# ------------------------------------------------------------------ wood shavings: curled ribbons on the bench and floor
def shaving_geo(k, r, width, turns, n=28):
    th = np.linspace(0, turns * 2 * math.pi, n)
    rr = r * (1 + 0.25 * th / th[-1])
    cx, cy = rr * np.cos(th), rr * np.sin(th) + r
    zs = np.linspace(0, width * 0.4, n)  # helical drift
    P, Nn, UV = [], [], []
    for i in range(n):
        for s in (-0.5, 0.5):
            P.append([cx[i], cy[i], zs[i] + s * width]); Nn.append([math.cos(th[i]), math.sin(th[i]), 0]); UV.append([i / (n - 1), s + 0.5])
    T = []
    for i in range(n - 1):
        a = 2 * i; T += [[a, a + 2, a + 1], [a + 1, a + 2, a + 3]]
    return write_geo(f'shaving{k}', np.array(P), np.array(Nn), np.array(UV), np.array(T))

M['shaving'] = {'inputs': {'base_color': [0.62, 0.42, 0.24], 'specular_roughness': 0.55, 'specular_weight': 0.4,
                           'geometry_thin_walled': True, 'subsurface_weight': 0.5, 'subsurface_color': [0.8, 0.55, 0.3]}}
SHAV = [shaving_geo(k, r, w, t) for k, (r, w, t) in enumerate(((0.008, 0.025, 1.6), (0.012, 0.03, 1.1), (0.006, 0.02, 2.2), (0.015, 0.035, 0.8)))]


def instances(node_name, geom, mat, T, R, S, extra=None):
    T = np.asarray(T, np.float32); R = np.asarray(R, np.float32); S = np.asarray(S, np.float32)
    if len(T) == 0: return
    attrs = {}
    for key, arr, typ in (('TRANSLATION', T, 'vec3'), ('ROTATION', R, 'vec4'), ('SCALE', S, 'vec3')):
        f = f'geo/i_{node_name}_{key.lower()}.bin'; arr.tofile(HERE / f)
        B[f'i_{node_name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
        attrs[key] = f'i_{node_name}_{key}'
    n = {'type': 'mesh', 'name': node_name, 'geometry': geom, 'materials': [mat], 'instances': {'attributes': attrs}}
    if extra: n.update(extra)
    N.append(n)
    STATS['instances'] += len(T)
    return n


def scatter_shavings(tag, cx, cz, rx, rz, y, count):
    per = {g: ([], [], []) for g in SHAV}
    for _ in range(count):
        g = SHAV[rng.integers(len(SHAV))]
        x = cx + rng.normal(0, rx); z = cz + rng.normal(0, rz)
        q = qmul(qaxis([0, 1, 0], rng.uniform(0, 2 * math.pi)), qaxis([1, 0, 0], rng.uniform(-0.3, 0.3)))
        s = rng.uniform(0.7, 1.4)
        per[g][0].append([x, y - 0.002, z]); per[g][1].append(q); per[g][2].append([s, s, s])
    for g, (T, R, S) in per.items():
        instances(f'sh_{tag}_{g}', g, 'shaving', T, R, S)

scatter_shavings('plane', -0.10, 0.12, 0.12, 0.06, TOPY, 140)
scatter_shavings('carve', 0.70, 0.17, 0.05, 0.035, TOPY, 40)
scatter_shavings('floor', 0.0, 0.5, 0.45, 0.35, 0.0, 500)

# ------------------------------------------------------------------ sun, sky
TARGET = WATCH + np.array([-0.09, 0.0, 0.10])   # mullion cross lands beside the watch, the watch sits in a lit pane
SUN_DIR = WIN_C + np.array([0, 0, -WT / 2]) - TARGET
SUN_DIR /= np.linalg.norm(SUN_DIR)
SUN_EL = math.asin(SUN_DIR[1]); SUN_ROT = math.atan2(SUN_DIR[0], -SUN_DIR[2])
print('sun elevation deg', round(math.degrees(SUN_EL), 1), 'rotation deg', round(math.degrees(SUN_ROT), 1))
M['sky'] = {'program': 'std/sky', 'inputs': {'sun_elevation': SUN_EL, 'sun_rotation': SUN_ROT, 'altitude': 100.0,
                                             'air_density': 1.0, 'aerosol_density': 2.0, 'ozone_density': 1.0}}
N.append({'type': 'light', 'name': 'sky', 'shape': 'environment', 'material': 'sky', 'energy': 1.0})
N.append({'type': 'light', 'name': 'sun', 'shape': 'sun', 'angle': 0.0095, 'energy': 126.0, 'color': [1.0, 0.86, 0.62],
          'rotation': f3(q_look(-SUN_DIR))})

# ------------------------------------------------------------------ a leafy branch outside the window: dapples the beam (alpha-cutout leaves)
def grid_tris(nx, nz):
    i = np.arange(nx - 1)[None, :] + nx * np.arange(nz - 1)[:, None]
    i = i.reshape(-1)
    return np.stack([np.stack([i, i + nx, i + 1], 1), np.stack([i + 1, i + nx, i + nx + 1], 1)], 1).reshape(-1, 3)


def smooth_normals(P, T):
    Nn = np.zeros_like(P)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3): np.add.at(Nn, T[:, k], fn)
    return Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)


def leaf_card(rect, v):
    u0, v0, u1, v1, _ = rect
    wpx, hpx = u1 - u0, v1 - v0
    along_u = wpx >= hpx
    Wd = (hpx / wpx) if along_u else (wpx / hpx)
    na, nb = 9, 5
    a = np.linspace(-0.5, 0.5, na); bq = np.linspace(-0.5, 0.5, nb)
    A_, B_ = np.meshgrid(a, bq)
    cup, curl, twist = v
    X = A_ + 0.5; Zc = B_ * Wd
    Y = cup * (2 * B_) ** 2 * Wd * 0.5 + curl * (2 * A_) ** 2 * 0.25 + twist * A_ * B_ * 2 * Wd
    U, V = ((u0 + (A_ + 0.5) * wpx, v0 + (B_ + 0.5) * hpx) if along_u else (u0 + (B_ + 0.5) * wpx, v0 + (A_ + 0.5) * hpx))
    P = np.c_[X.ravel(), Y.ravel(), Zc.ravel()]
    T = grid_tris(na, nb)
    Nn = smooth_normals(P, T)
    if Nn[:, 1].mean() < 0: T = T[:, [0, 2, 1]]; Nn = -Nn
    return P, Nn, np.c_[U.ravel(), V.ravel()], T


leafsets = json.loads((SOURCE / 'leaves.json').read_text())
LEAF_GEOS = []
for ls in leafsets:
    st = ls['set']
    M[f'leaf_{st}'] = {'inputs': {'base_color': img(f'{st}_c', f'tex/{st}_col.jpg'), 'geometry_opacity': img(f'{st}_o', f'tex/{st}_op.png', 'Non-Color'),
                                  'alpha_cutoff': 0.5, 'geometry_normal': img(f'{st}_n', f'tex/{st}_nrm.jpg', 'Non-Color'),
                                  'specular_roughness': img(f'{st}_r', f'tex/{st}_rough.jpg', 'Non-Color'), 'specular_weight': 0.7,
                                  'geometry_thin_walled': True, 'subsurface_weight': 0.5, 'subsurface_color': {'image': f'{st}_c'}}}
    for ri, rect in enumerate(ls['rects']):
        for vi, v in enumerate(((0.08, 0.04, 0.0), (0.3, 0.1, 0.06))):
            nm = f'leaf_{st}_{ri}_{vi}'
            write_geo(nm, *leaf_card(rect, v))
            LEAF_GEOS.append((nm, st))
pbr('bark', 'bark2', spec=0.3)
BR_BASE = np.array([-2.6, 4.2, Z0 - 2.2])           # branch enters from the upper left, outside the gable
axis_out = SUN_DIR                                   # towards the sun from the bench
def beam_pt(d): return WIN_C + axis_out * d          # a point on the beam axis, d metres outside the window
tip = beam_pt(2.6) + np.array([0.75, 0.35, 0.0])
ctrl = [BR_BASE, BR_BASE + (tip - BR_BASE) * 0.35 + np.array([0, 0.35, 0]), BR_BASE + (tip - BR_BASE) * 0.7 + np.array([0, 0.15, 0]), tip]
path = []
for u_ in np.linspace(0, 1, 24):
    b0 = (1 - u_) ** 3; b1 = 3 * u_ * (1 - u_) ** 2; b2 = 3 * u_ ** 2 * (1 - u_); b3 = u_ ** 3
    path.append(b0 * ctrl[0] + b1 * ctrl[1] + b2 * ctrl[2] + b3 * ctrl[3])
path = np.array(path) - BR_BASE
circle = [[math.cos(a) * 0.045, math.sin(a) * 0.045] for a in np.linspace(0, 2 * math.pi, 13)]
br_children = [{'type': 'mesh', 'name': 'branch_main', 'materials': ['bark'],
                'geometry': {'std': 'sweep', 'profile': circle, 'path': [f3(p) for p in path], 'scale': [float(x) for x in np.linspace(1.0, 0.25, len(path))]}}]
# twigs and leaf clusters along the outer half of the branch, crowding the sun's path through the window
leaf_bins = {}
lr = np.random.default_rng(23)
e1 = np.cross(axis_out, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(e1, axis_out)
for k in range(16):
    d_ = lr.uniform(1.6, 3.4)
    ang = lr.uniform(0, 2 * math.pi); rad = math.sqrt(lr.uniform(0, 1)) * 0.55
    cc = beam_pt(d_) + (e1 * math.cos(ang) + e2 * math.sin(ang)) * rad - BR_BASE   # cluster centre, branch-local
    j = int(np.argmin(np.linalg.norm(path - cc, axis=1)))
    base_pt = path[j]
    tw = [base_pt + (cc - base_pt) * f + np.array([0, 0.06 * math.sin(math.pi * f), 0]) for f in np.linspace(0, 1, 6)]
    br_children.append({'type': 'mesh', 'name': f'twig{k}', 'materials': ['bark'],
                        'geometry': {'std': 'sweep', 'profile': [[math.cos(a) * 0.011, math.sin(a) * 0.011] for a in np.linspace(0, 2 * math.pi, 7)],
                                     'path': [f3(p) for p in tw], 'scale': [float(x) for x in np.linspace(1.0, 0.3, 6)]}})
    for _ in range(int(lr.integers(22, 36))):
        at = cc + lr.normal(0, 0.09, 3)
        nm, st = LEAF_GEOS[lr.integers(len(LEAF_GEOS))]
        q = qmul(qaxis([0, 1, 0], lr.uniform(0, 2 * math.pi)), qaxis([1, 0, 0], lr.uniform(-0.6, 0.6)))
        q = qmul(q, qaxis([0, 0, 1], lr.uniform(-0.7, 0.2)))
        sc = lr.uniform(0.07, 0.11)
        b_ = leaf_bins.setdefault((nm, st), ([], [], []))
        b_[0].append(at); b_[1].append(q); b_[2].append([sc, sc, sc])
# Clear the sun's axis on the outside of the gable. Leave the outer cards
# and the branch in place so they still dapple the edge of the beam.
window_outer = WIN_C - np.array([0, 0, WT / 2])
for (nm, st), (translations, rotations, scales) in leaf_bins.items():
    translations = np.asarray(translations, np.float32)
    rel = translations + BR_BASE - window_outer
    distance = np.linalg.norm(rel - np.outer(rel @ axis_out, axis_out), axis=1)
    keep = distance > 0.25
    if not keep.any():
        keep[np.argmax(distance)] = True
    count = int(keep.sum())
    attrs = {}
    for key, values, kind in (
        ('TRANSLATION', translations, 'vec3'),
        ('ROTATION', rotations, 'vec4'),
        ('SCALE', scales, 'vec3'),
    ):
        name = f'i_br_{nm}_{key}'
        file = f'geo/i_br_{nm}_{key.lower()}.bin'
        np.asarray(values, np.float32)[keep].tofile(HERE / file)
        B[name] = {'file': file, 'type': kind, 'count': count}
        attrs[key] = name
    br_children.append({'type': 'mesh', 'name': f'br_{nm}', 'geometry': nm, 'materials': [f'leaf_{st}'], 'instances': {'attributes': attrs}})
    STATS['instances'] += count
N.append({'type': 'node', 'name': 'branch', 'translation': f3(BR_BASE), 'children': br_children})
# wind: a slow sway of the whole branch about its base, a few tenths of a degree at the leaves' distance
sw = []
for t in np.arange(0, DUR + 0.1, 1.0 / 24):
    a = math.radians(0.9 * math.sin(0.55 * t + 0.4) + 0.35 * math.sin(1.37 * t + 2.0) + 0.15 * math.sin(3.1 * t))
    b = math.radians(0.5 * math.sin(0.43 * t + 1.1) + 0.2 * math.sin(1.9 * t))
    sw.append([float(t), f3(qmul(qaxis([1, 0, 0], a), qaxis([0, 0, 1], b)))])
A.append({'tracks': [{'path': ['nodes', 'branch', 'rotation'], 'keys': sw}]})

# soft warm bounce fill from behind the camera (stands in for the sunlit floor patch's bounce; hidden from the camera)
N.append({'type': 'light', 'name': 'fill', 'shape': 'rectangle', 'size': 2.4, 'size_y': 1.4, 'energy': 170.0, 'color': [1.0, 0.8, 0.6], 'illuminates': ['room'],
          'translation': [0.6, 1.6, Z1 - 0.3], 'rotation': f3(q_look(np.array([0.0, 1.2, 0.0]) - np.array([0.6, 1.6, Z1 - 0.3]))),
          'visible_camera': False})
# ------------------------------------------------------------------ dusty air: box carrier filling the room
ROOM_C = np.array([-0.3, (RIDGE + 0.6) / 2 - 0.3, 0.0]); ROOM_S = np.array([2 * HW + 1.6, RIDGE + 0.6, Z1 - Z0 - 0.04])
M['dust_air'] = {'program': 'fog', 'inputs': {'scattering': [0.022, 0.022, 0.021], 'absorption': [0.003, 0.003, 0.003],
                                              'anisotropy': 0.62, 'swirl': 0.5, 'phase': 0.0}}
# the swirl drifts by moving the (oversized in x and y) carrier itself: an animated `phase` input defeats the
# medium certifier, so the carrier translates with its density field
A.append({'tracks': [{'path': ['nodes', 'air', 'translation'], 'keys': [[float(t), f3(ROOM_C + np.array([0.035 * t, 0.012 * t, 0.0]))] for t in np.arange(0, DUR + 0.5, 0.5)]}]})
N.append({'type': 'mesh', 'name': 'air', 'geometry': {'std': 'box', 'size': f3(ROOM_S)}, 'materials': ['dust_air'],
          'translation': f3(ROOM_C)})

# denser dust in the sunlit column: a beam-aligned box carrier from the window to past the bench
b_a = WIN_C + np.array([0, 0, 0.02]); b_b = TARGET - SUN_DIR * 0.6
b_len = float(np.linalg.norm(b_b - b_a)); b_c = (b_a + b_b) / 2
M['beam_dust'] = {'program': 'beamdust', 'inputs': {'scattering': [0.05, 0.05, 0.048], 'absorption': [0.004, 0.004, 0.004],
                                                    'anisotropy': 0.65, 'radius': 0.75, 'half_len': b_len / 2}}
N.append({'type': 'mesh', 'name': 'beam_air', 'geometry': {'std': 'box', 'size': [1.6, 1.6, b_len]}, 'materials': ['beam_dust'],
          'translation': f3(b_c), 'rotation': f3(q_look(b_a - b_b))})

# ------------------------------------------------------------------ dust motes: instanced tiny spheres drifting in groups
ico_t = (1 + 5 ** 0.5) / 2
V = np.array([[-1, ico_t, 0], [1, ico_t, 0], [-1, -ico_t, 0], [1, -ico_t, 0], [0, -1, ico_t], [0, 1, ico_t], [0, -1, -ico_t], [0, 1, -ico_t],
              [ico_t, 0, -1], [ico_t, 0, 1], [-ico_t, 0, -1], [-ico_t, 0, 1]], float)
F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
              [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
V /= np.linalg.norm(V, axis=1, keepdims=True)
write_geo('mote', V, V, np.zeros((len(V), 2)), F)
M['mote'] = {'inputs': {'base_color': [0.85, 0.8, 0.72], 'specular_roughness': 0.35, 'specular_weight': 0.6,
                        'geometry_thin_walled': True, 'subsurface_weight': 0.7, 'subsurface_color': [0.9, 0.85, 0.75],
                        'subsurface_scatter_anisotropy': 0.6}}
NGROUP = 10
n_beam = 36000
n_room = 12000
# beam axis from window to the bench
w0 = WIN_C + np.array([0, 0, 0.05]); w1 = TARGET + np.array([0, 0.05, 0])
u = rng.uniform(0, 1, n_beam)
axis_pts = w0[None] + (w1 - w0)[None] * u[:, None]
spread = 0.32 + 0.25 * u
Pb = axis_pts + rng.normal(0, 1, (n_beam, 3)) * spread[:, None]
Pr = np.c_[rng.uniform(-HW + 0.3, HW - 0.3, n_room), rng.uniform(0.3, 3.2, n_room), rng.uniform(Z0 + 0.3, 3.0, n_room)]
Pm = np.r_[Pb, Pr]
Pm = Pm[(Pm[:, 1] > TOPY + 0.03) | (np.abs(Pm[:, 0] - bx) > BL / 2 + 0.05) | (np.abs(Pm[:, 2] - bz) > BD / 2 + 0.05)]
Pm = Pm[(Pm[:, 1] > 0.05) & (Pm[:, 1] < RIDGE - 0.3)]
grp = rng.integers(0, NGROUP, len(Pm))
ts = np.arange(0, DUR + 0.26, 0.25)
for g in range(NGROUP):
    sel = Pm[grp == g]
    c = sel.mean(0)
    sz = rng.lognormal(math.log(0.00065), 0.45, len(sel)).clip(0.0003, 0.0022)
    R = [qaxis(rng.normal(0, 1, 3), rng.uniform(0, 6.28)) for _ in range(len(sel))]
    nd = instances(f'motes{g}', 'mote', 'mote', sel - c, R, np.c_[sz, sz, sz], {'translation': f3(c)})
    # slow drift: a gentle updraft in the warm beam, a lazy sideways wander and a slow swirl about a tilted axis
    v = np.array([rng.normal(0.004, 0.006), rng.uniform(0.002, 0.009), rng.normal(0, 0.006)])
    ph = rng.uniform(0, 6.28, 3); amp = rng.uniform(0.01, 0.03, 3); fr = rng.uniform(0.15, 0.35, 3)
    ax = rng.normal(0, 1, 3); ax[1] = abs(ax[1]) + 1.5; spin = rng.uniform(-0.012, 0.012)
    tr = [[float(t), f3(c + v * t + amp * np.sin(fr * t + ph))] for t in ts]
    ro = [[float(t), f3(qaxis(ax, spin * t))] for t in ts]
    A.append({'tracks': [{'path': ['nodes', f'motes{g}', 'translation'], 'keys': tr},
                         {'path': ['nodes', f'motes{g}', 'rotation'], 'keys': ro}]})

# ------------------------------------------------------------------ camera: slow push-in along the beam, landing on the watch
def smoother(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (x * 6 - 15) + 10)
CAM0 = np.array([1.75, 2.05, 3.55]); LOOK0 = np.array([-0.2, 1.75, -2.6])
CAM1 = np.array([0.49, 1.07, 0.60]); LOOK1 = WATCH + np.array([-0.02, 0.0, -0.02])
def cam_at(t):
    s = smoother(t / DUR) * 0.82 + (t / DUR) * 0.18
    # the path bows up and towards the beam on the way in
    pos = CAM0 + (CAM1 - CAM0) * s + np.array([-0.25, 0.15, 0.0]) * math.sin(math.pi * s)
    look = LOOK0 + (LOOK1 - LOOK0) * smoother(min(1.0, (t / DUR) * 1.08))
    # gentle handheld-free drift: a slow dolly float
    pos = pos + np.array([0.006 * math.sin(0.7 * t), 0.004 * math.sin(0.53 * t + 1), 0.0])
    return pos, look
keys_t, keys_r, keys_f = [], [], []
for t in np.arange(0, DUR + 1e-9, 1.0 / 48):
    p, l = cam_at(t)
    keys_t.append([float(t), f3(p)]); keys_r.append([float(t), f3(q_look(l - p))])
    keys_f.append([float(t), float(np.linalg.norm(WATCH - p) if t > DUR * 0.55 else np.linalg.norm(TARGET + np.array([0, 0.25, -0.9]) - p))])
for k in range(1, len(keys_r)):
    if np.dot(keys_r[k][1], keys_r[k - 1][1]) < 0: keys_r[k][1] = [-x for x in keys_r[k][1]]
# focus pull: blend between the far focus and the watch over the middle of the move
fz = np.array([k[1] for k in keys_f]); tt = np.array([k[0] for k in keys_f])
far = np.array([np.linalg.norm(TARGET + np.array([0, 0.25, -0.9]) - cam_at(t)[0]) for t in tt])
near = np.array([np.linalg.norm(WATCH - cam_at(t)[0]) for t in tt])
w = np.array([smoother((t - DUR * 0.35) / (DUR * 0.4)) for t in tt])
fz = far * (1 - w) + near * w
M['lens'] = {'program': 'std/camera', 'inputs': {'lens': 35.0, 'sensor_width': 36.0, 'use_dof': True, 'aperture_fstop': 4.0,
                                                 'focus_distance': float(fz[0]), 'clip_start': 0.02, 'clip_end': 100.0}}
p0, l0 = cam_at(0)
N.append({'type': 'camera', 'name': 'cam', 'translation': f3(p0), 'rotation': f3(q_look(l0 - p0)), 'material': 'lens'})
lens_k = [[float(t), 35.0 + 7.0 * smoother(t / DUR)] for t in tt[::6]]
A.append({'tracks': [{'path': ['nodes', 'cam', 'translation'], 'keys': keys_t},
                     {'path': ['nodes', 'cam', 'rotation'], 'keys': keys_r},
                     {'path': ['materials', 'lens', 'inputs', 'focus_distance'], 'keys': [[float(t), float(f)] for t, f in zip(tt[::2], fz[::2])]},
                     {'path': ['materials', 'lens', 'inputs', 'lens'], 'keys': lens_k}]})

# ------------------------------------------------------------------ compositor: exposure ride (down 1.7 stops from 5 s to 13 s, and a
# further 1.2 from 11 s to 13.5 s so the sunlit dial keeps its numerals, as the
# push fills the frame with sunlit bench; the view's exposure is not animatable), bloom, vignette, grain
def bloom_chain(levels=6, threshold=1.0, strength=0.08):
    st = [{'name': 'orig', 'material': {'program': {'source': 'import vork; struct Inputs { Image source; }; float4 composite(CompositeContext c, Inputs i) { float4 v = compositor_load(i.source, int2(c.uv * c.size)); float x = clamp((c.time - 5.0) / 8.0, 0.0, 1.0); float y = clamp((c.time - 11.0) / 2.5, 0.0, 1.0); return float4(v.rgb * exp2(-1.7 * x * x * (3.0 - 2.0 * x) - 1.2 * y * y * (3.0 - 2.0 * y)), v.a); }'},
                                       'inputs': {'source': {'channel': 'color'}}}},
          {'name': 'b0', 'resolution': 0.5, 'material': {'program': 'std/bloom', 'inputs': {'stage': 'prepare', 'divisor': 2, 'threshold': threshold, 'smoothness': 0.5, 'original': {'step': 'orig'}, 'source': {'step': 'orig'}}}}]
    for k in range(1, levels):
        st.append({'name': f'b{k}', 'resolution': 0.5 ** (k + 1), 'material': {'program': 'std/bloom', 'inputs': {'stage': 'downsample', 'karis': k == 1, 'source': {'step': f'b{k-1}'}}}})
    prev = f'b{levels-1}'
    for k in range(levels - 2, -1, -1):
        st.append({'name': f'u{k}', 'resolution': 0.5 ** (k + 1), 'material': {'program': 'std/bloom', 'inputs': {'stage': 'upsample', 'fine': {'step': f'b{k}'}, 'source': {'step': prev}}}})
        prev = f'u{k}'
    st.append({'name': 'bloomed', 'material': {'program': 'std/bloom', 'inputs': {'stage': 'combine', 'levels': levels, 'strength': strength, 'original': {'step': 'orig'}, 'source': {'step': prev}}}})
    return st

GRADE = """import vork;
struct Inputs { Image source; float vignette = 0.38; float grain = 0.005; };
float hash(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float4 composite(CompositeContext c, Inputs i) {
    float2 d = c.uv - 0.5;
    float r = length(d * float2(1.0, 0.5625)) / 0.5737;
    int2 px = int2(c.uv * c.size);
    float4 g = compositor_load(i.source, px);
    float3 rgb = g.rgb * (1.0 - i.vignette * smoothstep(0.3, 1.05, r));
    float l = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float n = hash(float2(px) + c.time * 37.0) + hash(float2(px) + 17.0 + c.time * 11.0) - 1.0;
    rgb *= 1.0 + n * i.grain * 4.0 / (0.25 + sqrt(max(l, 1e-4)));
    return float4(max(rgb, 0.0), g.a);
}"""
scene['composition']['compositor'] = bloom_chain() + [{'name': 'grade', 'material': {'program': {'source': GRADE}, 'inputs': {'source': {'step': 'bloomed'}}}}]

# light linking: the bounce fill lights the room but not the dust (motes and air glint only in the sun)
for n in N:
    if n.get('type') in ('mesh', 'asset', 'node') and not n['name'].startswith('motes') and n['name'] not in ('air', 'beam_air'):
        n['light_link_tags'] = ['room']

out = HERE / 'scene.json'
out.write_text(json.dumps(scene))
print('wrote', out.name, 'nodes', len(N), 'instances', STATS['instances'], 'tris (generated)', STATS['tris'])
