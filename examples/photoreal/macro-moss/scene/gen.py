#!/usr/bin/env python3
"""Build the Macro moss scene and its procedural geometry in generated/.

Layout is authored in metres and written at ten scene units per metre.
"""
import json
import math
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

SOURCE = Path(__file__).resolve().parent
HERE = SOURCE.parent / 'generated'
GEO = HERE / 'geo'
S = 10.0                      # scene units per real metre
FPS, DUR = 24, 14.0
RES = (1920, 1080)
rng = np.random.default_rng(7)

scene = {'version': 2,
         'composition': {'space': '3d', 'view': {'program': 'std/agx', 'inputs': {'exposure': 0.0, 'look': 'medium_high_contrast'}}},
         'render': {'resolution': list(RES), 'fps': FPS, 'duration': DUR, 'camera': 'cam', 'background': 'environment',
                    'motion_blur': {'shutter': 0.25}},
         'programs': {'fog': {'file': 'shaders/fog.slang'}},
         'buffers': {}, 'geometry': {}, 'images': {}, 'materials': {}, 'nodes': [], 'animation': []}
B, G, I, M, N, A = (scene[k] for k in ('buffers', 'geometry', 'images', 'materials', 'nodes', 'animation'))
STATS = {'instances': 0, 'tris': 0}


def f3(v): return [float(x) for x in v]


def img(name, file, cs='sRGB'):
    if name not in I:
        I[name] = {'file': file} if cs == 'sRGB' else {'file': file, 'color_space': cs}
    return {'image': name}


def write_geo(name, P, Nn, UV, idx, scale=S):
    """P in real metres (scaled by `scale` on write)."""
    for key, arr, typ in (('POSITION', np.asarray(P) * scale, 'vec3'), ('NORMAL', Nn, 'vec3'), ('TEXCOORD_0', UV, 'vec2')):
        f = f'geo/{name}_{key.lower()}.bin'; np.asarray(arr, np.float32).tofile(HERE / f)
        B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
    f = f'geo/{name}_idx.bin'; np.asarray(idx, np.uint32).reshape(-1).tofile(HERE / f)
    B[f'{name}_idx'] = {'file': f, 'type': 'u32', 'count': int(np.asarray(idx).size)}
    G[name] = {'attributes': {'POSITION': f'{name}_POSITION', 'NORMAL': f'{name}_NORMAL', 'TEXCOORD_0': f'{name}_TEXCOORD_0'}, 'indices': f'{name}_idx'}
    STATS['tris'] += int(np.asarray(idx).size // 3)
    return name


def smooth_normals(P, T):
    P = np.asarray(P, float); Nn = np.zeros_like(P)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3): np.add.at(Nn, T[:, k], fn)
    return Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-20)


def grid_tris(nx, nz):
    i = (np.arange(nx - 1)[None, :] + nx * np.arange(nz - 1)[:, None]).reshape(-1)
    return np.stack([np.stack([i, i + nx, i + 1], 1), np.stack([i + 1, i + nx, i + nx + 1], 1)], 1).reshape(-1, 3)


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


def q_to_up(n):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    ax = np.cross([0, 1, 0], n); s = np.linalg.norm(ax)
    if s < 1e-9: return np.array([0, 0, 0, 1.0]) if n[1] > 0 else qaxis([1, 0, 0], math.pi)
    return qaxis(ax, math.atan2(s, n[1]))


def q_from_ypr(yaw, pitch, roll):
    q = qmul(qaxis([0, 1, 0], yaw), qaxis([1, 0, 0], pitch))
    q = qmul(q, qaxis([0, 0, 1], -roll))
    return q / np.linalg.norm(q)


def instances(node_name, geom, mat, T, R, Sc, extra=None):
    """T in real metres, Sc in real units (both scaled by S here)."""
    T = np.asarray(T, np.float32) * S; R = np.asarray(R, np.float32); Sc = np.asarray(Sc, np.float32) * S
    if len(T) == 0: return
    attrs = {}
    for key, arr, typ in (('TRANSLATION', T, 'vec3'), ('ROTATION', R, 'vec4'), ('SCALE', Sc, 'vec3')):
        f = f'geo/i_{node_name}_{key.lower()}.bin'; arr.tofile(HERE / f)
        B[f'i_{node_name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
        attrs[key] = f'i_{node_name}_{key}'
    n = {'type': 'mesh', 'name': node_name, 'geometry': geom, 'materials': [mat], 'instances': {'attributes': attrs}}
    if extra: n.update(extra)
    N.append(n)
    STATS['instances'] += len(T)


# ================================================================== terrain (real metres)
def ground(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    return (0.0035 * np.sin(9.0 * x + 1.0) * np.cos(7.0 * z + 0.3) + 0.0018 * np.sin(23 * x - 17 * z + 2.0)
            + 0.0008 * np.sin(51 * x + 43 * z + 0.5) + 0.0025 * np.sin(4.1 * x + 2.0) * np.sin(3.3 * z + 1.1))


def carpet_h(x, z):
    """moss shoot height field (m): 3.5-7 mm, patchy"""
    x = np.asarray(x, float); z = np.asarray(z, float)
    n = 0.5 + 0.25 * np.sin(31 * x + 2.0) * np.cos(27 * z) + 0.15 * np.sin(73 * x - 61 * z + 1.0) + 0.1 * np.sin(150 * x + 130 * z)
    return 0.0035 + 0.0035 * np.clip(n, 0, 1)


# ================================================================== the fallen maple leaf (the cliff)
LEAF_C = np.array([-0.004, -0.185])    # centre x, z
LEAF_SET, LEAF_RECT = 'ls011', 2        # ambientCG LeafSet011: a long serrated brown leaf, midrib across the run
LEAF_L = 0.140                         # length along its midrib (m)
LEAF_W2 = LEAF_L * 0.444 * 0.5         # half width (atlas rect aspect)
LEAF_YAW = math.radians(4)             # midrib roughly across the run
LEAF_BASE = 0.0035                     # rests on the moss tips


def leaf_surface(lx, lz):
    """leaf-local (lx along midrib, lz across, metres) -> height above LEAF_BASE + ground. The edge nearest the
    camera (local lz > 0 after yaw, i.e. world +z) curls up into a wall ~9 mm tall."""
    lx = np.asarray(lx, float); lz = np.asarray(lz, float)
    w = LEAF_W2
    t = np.clip(lz / w, -1, 1)
    curl = 0.0115 * np.clip((t - 0.15) / 0.85, 0, 1) ** 1.5
    cup = 0.0012 * t * t + 0.0016 * (lx / (LEAF_L * 0.5)) ** 2 + 0.0035 * t    # slopes down toward the sun: the face catches it
    wave = 0.0007 * np.sin(lx * 140 + 0.4) * np.cos(lz * 90)
    return cup + curl + wave


def leaf_local(x, z):
    dx, dz = np.asarray(x) - LEAF_C[0], np.asarray(z) - LEAF_C[1]
    c, s = math.cos(LEAF_YAW), math.sin(LEAF_YAW)
    return dx * c - dz * s, dx * s + dz * c      # local x (midrib), local z


def leaf_world_y(x, z):
    lx, lz = leaf_local(x, z)
    return ground(LEAF_C[0], LEAF_C[1]) + LEAF_BASE + leaf_surface(lx, lz)


def in_leaf(x, z, pad=0.0):
    lx, lz = leaf_local(x, z)
    return (lx / (LEAF_L * 0.5 + pad)) ** 2 + (lz / (LEAF_W2 * 0.9 + pad)) ** 2 < 1.0


# ================================================================== camera path
# keys: t, x, z, height (m above ground, or absolute if flag), yaw, pitch, roll (deg), focus (m), fstop
LEAF_EDGE_Z = LEAF_C[1] + LEAF_W2 * 0.85
_lz = np.linspace(0, LEAF_W2, 60)
WALLTOP = float(max(leaf_world_y(LEAF_C[0] - 0.002 + l * math.sin(LEAF_YAW), LEAF_C[1] + l * math.cos(LEAF_YAW)) for l in _lz))
K = [
    (0.0, 0.000, 0.012, 0.0066, 0, 1.5, 0, 0.026, 3.2, False),
    (2.6, 0.000, 0.004, 0.0066, -2, 2.5, 0, 0.022, 3.2, False),
    (3.1, 0.000, 0.003, 0.0066, -2, 2.5, 0, 0.022, 3.2, False),
    (4.6, 0.000, 0.001, 0.0068, -3, 4.0, 0, 0.088, 3.2, False),      # rack focus to the capsules
    (8.2, -0.008, -0.105, 0.0060, 7, 5.0, 1.5, 0.050, 3.6, False),   # glide through the sporophyte forest
    (10.0, -0.007, LEAF_EDGE_Z + 0.034, 0.0058, 2, 16.0, 0, 0.034, 3.6, False),   # under the leaf wall, look up
    (11.0, -0.006, LEAF_EDGE_Z + 0.019, WALLTOP + 0.003, 0, 7.0, 0, 0.030, 3.8, True),  # rise up the face (outside it)
    (11.8, -0.006, LEAF_EDGE_Z - 0.004, WALLTOP + 0.005, 0, -6.0, 0, 0.030, 4.0, True),  # crest, looking down the leaf
    (12.9, -0.006, LEAF_EDGE_Z - 0.016, None, -2, -10.0, 0, 0.024, 4.0, True),      # drift over the wet leaf face
    (14.0, -0.005, LEAF_EDGE_Z - 0.026, None, -5, -3.0, 0, 0.11, 4.0, True),        # lift the eyes: focus pulls to the valley
]


def smoother(t): return t * t * t * (t * (6 * t - 15) + 10)


def cam_state(t):
    for a, b in zip(K[:-1], K[1:]):
        if a[0] <= t <= b[0]: break
    else:
        a = b = K[-1]
    u = 0.0 if b[0] == a[0] else smoother((t - a[0]) / (b[0] - a[0]))
    x = a[1] + (b[1] - a[1]) * u; z = a[2] + (b[2] - a[2]) * u
    def yabs(k):
        if k[3] is None: return float(leaf_world_y(x, z)) + 0.0050
        return k[3] if k[9] else float(ground(x, z)) + k[3]
    y = yabs(a) + (yabs(b) - yabs(a)) * u
    vals = [a[i] + (b[i] - a[i]) * u for i in (4, 5, 6, 7, 8)]
    return np.array([x, y, z]), vals


dt = 1.0 / (FPS * 4)
ts = np.arange(0, DUR + 1e-9, dt)
st = [cam_state(t) for t in ts]
pos = np.array([s[0] for s in st]); vals = np.array([s[1] for s in st])
# a gentle handheld float (a beetle rig, not a dolly)
w1 = np.random.default_rng(3)
def drift(n, a, k=0.985):
    v = np.zeros(n)
    for i in range(1, n): v[i] = v[i - 1] * k + w1.normal(0, a)
    return v
vals[:, 0] += drift(len(ts), 0.05); vals[:, 1] += drift(len(ts), 0.04); vals[:, 2] += drift(len(ts), 0.03)
pos[:, 1] += drift(len(ts), 0.000012)
quats = [q_from_ypr(*np.radians(v[:3])) for v in vals]
for k in range(1, len(quats)):
    if np.dot(quats[k], quats[k - 1]) < 0: quats[k] = -quats[k]
LENS_MM = 24.0
M['lens'] = {'program': 'std/camera', 'inputs': {'lens': LENS_MM, 'sensor_width': 36.0, 'use_dof': True,
                                                 'focus_distance': float(vals[0, 3] * S), 'aperture_fstop': float(vals[0, 4]),
                                                 'aperture_blades': 7, 'aperture_rotation': 0.3,
                                                 'clip_start': 0.0015, 'clip_end': 200.0}}
N.append({'type': 'camera', 'name': 'cam', 'translation': f3(pos[0] * S), 'rotation': f3(quats[0]), 'material': 'lens'})
A.append({'tracks': [
    {'path': ['nodes', 'cam', 'translation'], 'keys': [[float(t), f3(p * S)] for t, p in zip(ts, pos)]},
    {'path': ['nodes', 'cam', 'rotation'], 'keys': [[float(t), f3(q)] for t, q in zip(ts, quats)]},
    {'path': ['materials', 'lens', 'inputs', 'focus_distance'], 'keys': [[float(t), float(v[3] * S)] for t, v in zip(ts[::2], vals[::2])]},
    {'path': ['materials', 'lens', 'inputs', 'aperture_fstop'], 'keys': [[float(t), float(v[4])] for t, v in zip(ts[::8], vals[::8])]},
]})
CAM = pos


def path_dist(x, z, ymax=None):
    """horizontal distance from (x,z) to the camera path; with ymax, only path samples whose lens is lower than
    ymax + clearance count (so tall things the lens passes under are still cleared)."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    d = np.full(x.shape, 1e9)
    for p in CAM[::3]:
        dd = np.hypot(x - p[0], z - p[2])
        if ymax is not None: dd = np.where(np.asarray(ymax) > p[1] - 0.0025, dd, 1e9)
        d = np.minimum(d, dd)
    return d


def nearest_path(x, z):
    """horizontal distance to the camera path and the lens height at the nearest path sample"""
    x = np.asarray(x, float); z = np.asarray(z, float)
    d = np.full(x.shape, 1e9); ly = np.zeros(x.shape)
    for p in CAM[::2]:
        dd = np.hypot(x - p[0], z - p[2]); m = dd < d
        d = np.where(m, dd, d); ly = np.where(m, p[1], ly)
    return d, ly


def lateral(x, z):
    """distance from the path (cheap, by z interpolation)"""
    xs = np.interp(-np.asarray(z), -CAM[:, 2], CAM[:, 0])
    return np.abs(np.asarray(x) - xs)


# ================================================================== environment: misty dome + a low warm sun
I['environment_image'] = {'file': 'env/sky.hdr', 'color_space': 'Linear Rec.709', 'wrap_t': 'clamp_to_edge'}
M['environment_radiance'] = {'program': 'std/environment_image', 'inputs': {'image': {'image': 'environment_image'}}}
N.append({'type': 'light', 'shape': 'environment', 'name': 'sky', 'material': 'environment_radiance', 'energy': 0.18,
          'rotation': f3(qaxis([0, 1, 0], math.radians(200)))})
SUN_AZ, SUN_EL = math.radians(-25), math.radians(8.5)      # ahead, a little left; low dawn sun
SUN_DIR = np.array([math.sin(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_EL), -math.cos(SUN_AZ) * math.cos(SUN_EL)])
fwd = -SUN_DIR
qy = qaxis([0, 1, 0], math.atan2(-fwd[0], -fwd[2])); qp = qaxis([1, 0, 0], math.asin(fwd[1]))
N.append({'type': 'light', 'shape': 'sun', 'name': 'sun', 'angle': 0.0112, 'color': [1.0, 0.70, 0.36], 'energy': 10.0,
          'rotation': f3(qmul(qy, qp)), 'visible_camera': True})

# ================================================================== mist: closed box carrier, density falls with height
fog_size = np.array([1.6, 0.30, 1.6]) * S      # real 1.6 x 0.3 x 1.6 m
fog_y0 = -0.002 * S
M['fog'] = {'program': 'fog', 'inputs': {'scattering': [0.18, 0.186, 0.198], 'absorption': [0.006, 0.006, 0.006],
                                         'anisotropy': 0.80, 'local_offset': float(fog_size[1] / 2), 'falloff': 6.0}}
N.append({'type': 'mesh', 'name': 'fog_box', 'geometry': {'std': 'box', 'size': f3(fog_size)}, 'materials': ['fog'],
          'translation': [0.0, float(fog_y0 + fog_size[1] / 2), -0.35 * S]})

# ================================================================== ground underlay (dark moss + soil between the shoots)
M['under'] = {'inputs': {'base_color': img('moss_c', 'tex/moss_col.jpg'), 'geometry_normal': img('moss_n', 'tex/moss_nrm.jpg', 'Non-Color'),
                         'specular_roughness': 0.8, 'specular_weight': 0.3, 'base_weight': 0.55}}
step = 0.0015
xs = np.arange(-0.22, 0.22 + 1e-9, step); zs = np.arange(-0.93, 0.06 + 1e-9, step)
X, Z = np.meshgrid(xs, zs)
P = np.c_[X.ravel(), ground(X, Z).ravel(), Z.ravel()]
T = grid_tris(len(xs), len(zs))
write_geo('under', P, smooth_normals(P, T), np.c_[X.ravel() / 0.04, Z.ravel() / 0.04], T)
N.append({'type': 'mesh', 'name': 'under', 'geometry': 'under', 'materials': ['under']})
# far: coarse, out to 2.5 m (real), the carpet top rendered as moss texture
xs = np.arange(-2.5, 2.5 + 1e-9, 0.02); zs = np.arange(-3.0, 1.5 + 1e-9, 0.02)
X, Z = np.meshgrid(xs, zs)
inner = (np.abs(X) < 0.21) & (Z > -0.61) & (Z < 0.05)
ed = np.maximum.reduce([np.abs(X) - 0.20, Z - 0.04, -0.90 - Z])     # >0 outside the shoot patch
Y = ground(X, Z) - 0.001 + 0.0055 * np.clip(ed / 0.04, 0, 1)
P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
T = grid_tris(len(xs), len(zs))
M['farmoss'] = {'inputs': {'base_color': img('moss_c', 'tex/moss_col.jpg'), 'geometry_normal': img('moss_n', 'tex/moss_nrm.jpg', 'Non-Color'),
                           'specular_roughness': 0.85, 'specular_weight': 0.3, 'base_weight': 0.8}}
write_geo('farground', P, smooth_normals(P, T), np.c_[X.ravel() / 0.12, Z.ravel() / 0.12], T)
N.append({'type': 'mesh', 'name': 'farground', 'geometry': 'farground', 'materials': ['farmoss']})


# ================================================================== procedural moss shoots
def tube(path, radius, seg, v_of):
    """sweep a circle along path (n,3) with radius array (n,), returns P, UV-v, T"""
    n = len(path)
    tang = np.gradient(path, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([1.0, 0, 0]) if abs(tang[0, 0]) < 0.9 else np.array([0, 0, 1.0])
    Pp, V = [], []
    nrm = np.cross(tang[0], ref); nrm /= np.linalg.norm(nrm)
    for i in range(n):
        nrm = nrm - tang[i] * np.dot(nrm, tang[i]); nrm /= np.linalg.norm(nrm)
        bi = np.cross(tang[i], nrm)
        for k in range(seg + 1):
            a = 2 * math.pi * k / seg
            Pp.append(path[i] + (nrm * math.cos(a) + bi * math.sin(a)) * radius[i]); V.append(v_of[i])
    T = grid_tris(seg + 1, n)
    return np.array(Pp), np.array(V), T


def make_shoot(r, col):
    h = r.uniform(0.0042, 0.0062)            # unit-ish: scaled per instance by the carpet height
    bend = r.normal(0, 0.0006, 2)
    ns = 9
    tt = np.linspace(0, 1, ns)
    path = np.c_[bend[0] * tt ** 2, h * tt, bend[1] * tt ** 2]
    Ps, Vs, Ts = [], [], []
    p, v, t_ = tube(path, np.full(ns, 0.00011) * (1 - 0.4 * tt), 5, 1 - tt)
    Ps.append(p); Vs.append(v); Ts.append(t_)
    nl = int(r.uniform(48, 70))
    tips = []
    for i in range(nl):
        f = (i + 0.5) / nl
        t = 0.06 + 0.94 * f ** 0.85
        az = i * math.radians(137.5) + r.normal(0, 0.15)
        base = np.array([bend[0] * t * t, h * t, bend[1] * t * t])
        up = np.array([2 * bend[0] * t, h, 2 * bend[1] * t]); up /= np.linalg.norm(up)
        rad = np.array([math.cos(az), 0, math.sin(az)]); rad -= up * np.dot(rad, up); rad /= np.linalg.norm(rad)
        side = np.cross(up, rad)
        L = (0.0006 + 0.0008 * math.sin(math.pi * min(t, 0.95) * 0.85)) * r.uniform(0.85, 1.15)
        if t > 0.9: L *= 0.75
        ang = math.radians(18 + 52 * min(1, t / 0.7) - (30 if t > 0.9 else 0)) + r.normal(0, 0.12)
        curl = math.radians(r.uniform(10, 35))
        Wd = L * r.uniform(0.11, 0.16)
        ns_, nc = 5, 3
        P_, V_ = [], []
        for j in range(ns_):
            s = j / (ns_ - 1)
            a = ang + curl * s * s
            d = up * math.cos(a) + rad * math.sin(a)
            nrmv = -up * math.sin(a) + rad * math.cos(a)        # blade normal (outward-up)
            c = base + (up * math.cos(ang) + rad * math.sin(ang)) * 0 + d * L * s * 0.98
            # integrate the curve roughly: offset by the curled direction
            c = base + (up * math.cos(ang) + rad * math.sin(ang)) * L * s * (1 - 0.3 * s) + d * L * 0.3 * s * s
            wv = Wd * (1.6 * s ** 0.4 * (1 - s) ** 0.9 + (0.25 if j == 0 else 0))
            for kk in range(nc):
                q = kk - 1
                P_.append(c + side * q * wv - nrmv * abs(q) * wv * 0.35 * -1)
                V_.append(1 - t + 0.04 * s)
        P_ = np.array(P_)
        Ps.append(P_); Vs.append(np.array(V_)); Ts.append(grid_tris(nc, ns_))
        if t > 0.55: tips.append((P_[-2], d))
    off = 0; TT = []
    for p, t_ in zip(Ps, Ts):
        TT.append(t_ + off); off += len(p)
    P = np.concatenate(Ps); T = np.concatenate(TT); V = np.concatenate(Vs)
    U = np.full(len(P), (col + 0.5) / 64.0)
    return P, T, np.c_[U, np.clip(V, 0.002, 0.998)], h, tips


M['shoot'] = {'inputs': {'base_color': img('ramp', 'tex/shoot_ramp.png'), 'specular_roughness': 0.42, 'specular_weight': 0.55,
                         'geometry_thin_walled': True, 'subsurface_weight': 0.55, 'subsurface_color': {'image': 'ramp'}}}
SHOOTS = []
sr = np.random.default_rng(17)
for k in range(18):
    P, T, UV, h, tips = make_shoot(sr, sr.integers(64))
    name = f'shoot{k}'
    write_geo(name, P, smooth_normals(P, T), UV, T, scale=1.0)
    SHOOTS.append((name, h, tips))


def scatter_shoots(n, x0, x1, z0, z1, keep, scale_mul=1.0, clear=True):
    xs = rng.uniform(x0, x1, n); zs = rng.uniform(z0, z1, n)
    ok = keep(xs, zs) & ~in_leaf(xs, zs, -0.004)
    xs, zs = xs[ok], zs[ok]
    hh = carpet_h(xs, zs) * rng.uniform(0.8, 1.15, len(xs)) * scale_mul
    gy = ground(xs, zs)
    if clear:
        # near the lens, shoots are kept below it: their tops (plus leaf reach) stay ~2 mm under the lens, so the
        # camera skims the tips; anything that would still be in the way is dropped
        d, ly = nearest_path(xs, zs)
        cap = np.where(d < 0.0045, ly - gy - 0.0010 - np.clip(0.0045 - d, 0, None) * 0.25, 1.0)
        hh = np.minimum(hh, cap)
        ok = (hh > 0.0012) & (d > 0.0010)
        xs, zs, hh, gy = xs[ok], zs[ok], hh[ok], gy[ok]
    out = []
    for x, z, h, y in zip(xs, zs, hh, gy):
        k = rng.integers(len(SHOOTS))
        name, h0, tips = SHOOTS[k]
        sc = h / h0
        tilt = qmul(qaxis([1, 0, 0], rng.normal(0, 0.16)), qaxis([0, 0, 1], rng.normal(0, 0.16)))
        q = qmul(tilt, qaxis([0, 1, 0], rng.uniform(0, 2 * math.pi)))
        out.append((k, np.array([x, y - 0.0004, z]), q, sc))
    return out


near = scatter_shoots(110000, -0.075, 0.075, -0.90, 0.055, lambda x, z: lateral(x, z) < 0.07)   # ~44 / cm2
mid = scatter_shoots(55000, -0.22, 0.22, -0.92, 0.06, lambda x, z: lateral(x, z) >= 0.07, 1.25, clear=False)
allshoots = near + mid
bk = {}
for k, p, q, sc in allshoots:
    bk.setdefault(k, ([], [], [])); b = bk[k]; b[0].append(p); b[1].append(q); b[2].append([sc] * 3)
for k, (T_, R_, S_) in bk.items(): instances(f'is_{k}', SHOOTS[k][0], 'shoot', T_, R_, S_)
print('shoots', len(near), len(mid))

dew = []        # (pos, quat, radius, stretch-y)
for k, p, q, sc in near:
    if lateral(p[0], p[2]) > 0.05 or rng.random() > 0.30: continue
    tips = SHOOTS[k][2]
    for _ in range(rng.integers(1, 3)):
        tp, d = tips[rng.integers(len(tips))]
        r = rng.uniform(0.00010, 0.00030) * (1.7 if rng.random() < 0.08 else 1)
        dw = qrot(q, d)
        dew.append((p + qrot(q, tp * sc) + dw * r * 0.6, q_to_up(qrot(q, d) * 0.3 + np.array([0, 1, 0])), r, 0.9))


# ================================================================== sporophytes (setae with capsules): the trees of this forest
def make_spore(r, col):
    H = r.uniform(0.012, 0.026)
    lean = r.normal(0, 0.06, 2)
    ns = 22
    tt = np.linspace(0, 1, ns)
    nod = math.radians(r.uniform(35, 95))       # how far the capsule tips over
    az = r.uniform(0, 2 * math.pi)
    dirn = np.array([math.cos(az), 0, math.sin(az)])
    seta = np.c_[lean[0] * H * tt ** 1.5, H * tt, lean[1] * H * tt ** 1.5]
    top = seta[-1]
    up = (seta[-1] - seta[-2]); up /= np.linalg.norm(up)
    Lc = r.uniform(0.0021, 0.0029); rc = r.uniform(0.00075, 0.00100)
    # capsule axis bends from up toward dirn by nod along a short neck
    nc = 22
    cp = [top]; ax = up
    for i in range(1, nc):
        s = i / (nc - 1)
        a = nod * min(1, s * 2.2)
        ax = up * math.cos(a) + dirn * math.sin(a)
        cp.append(cp[-1] + ax * (Lc * 1.15 / (nc - 1)))
    cp = np.array(cp)
    path = np.r_[seta[:-1], cp]
    s_c = np.linspace(0, 1, nc)
    # neck swelling into a cylindrical urn, rounded shoulder, small conical lid (operculum)
    body = np.interp(s_c, [0.0, 0.12, 0.3, 0.55, 0.78, 0.86, 0.9, 0.97, 1.0],
                     [0.12, 0.35, 0.92, 1.0, 0.95, 0.75, 0.5, 0.22, 0.02])
    prof = rc * body
    radius = np.r_[np.full(ns - 1, 0.000085) * (1 - 0.3 * tt[:-1]), prof]
    prof[-1] = 0.00002
    radius[-1] = 0.00002
    vv = np.r_[1 - 0.75 * tt[:-1], 0.24 * (1 - s_c)]
    P, V, T = tube(path, radius, 7, vv)
    U = np.full(len(P), (col + 0.5) / 64.0)
    tipdown = cp[np.argmin(cp[:, 1])]        # lowest point of the capsule: where a drop hangs
    return P, T, np.c_[U, np.clip(V, 0.002, 0.998)], H, tipdown, seta


M['spore'] = {'inputs': {'base_color': img('sramp', 'tex/spore_ramp.png'), 'specular_roughness': 0.28, 'specular_weight': 0.8,
                         'geometry_thin_walled': False, 'subsurface_weight': 0.35, 'subsurface_color': {'image': 'sramp'},
                         'subsurface_radius': 0.002}}
SPORES = []
for k in range(14):
    P, T, UV, H, td, seta = make_spore(sr, sr.integers(64))
    write_geo(f'spore{k}', P, smooth_normals(P, T), UV, T, scale=1.0)
    SPORES.append((f'spore{k}', H, td, seta))


def spore_cluster(cx, cz, n, rad, out, scale=1.0):
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi); rr = rad * math.sqrt(rng.uniform())
        out.append((cx + rr * math.cos(a), cz + rr * math.sin(a), rng.uniform(0.75, 1.15) * scale))


spores = []
spore_cluster(0.011, -0.088, 26, 0.012, spores)          # the rack-focus target
spore_cluster(-0.022, -0.050, 14, 0.010, spores)
spore_cluster(0.020, -0.130, 22, 0.014, spores)
spore_cluster(-0.026, -0.120, 16, 0.010, spores)
spore_cluster(0.004, -0.060, 6, 0.006, spores)
spore_cluster(-0.004, -0.010, 3, 0.004, spores, 0.8)
for z0 in np.arange(-0.24, -0.86, -0.035):                # beyond the leaf: a forest of them in the mist
    for _ in range(3):
        spore_cluster(rng.uniform(-0.09, 0.09), z0 + rng.uniform(-0.015, 0.015), int(rng.integers(10, 26)), rng.uniform(0.008, 0.02), spores, 1.1)
for _ in range(int(900)):                            # scattered singles everywhere
    spores.append((rng.uniform(-0.2, 0.2), rng.uniform(-0.9, 0.05), rng.uniform(0.8, 1.2)))
sb = {}
for x, z, sc in spores:
    if in_leaf(x, z, 0.002): continue
    gy = ground(x, z)
    if path_dist(np.array([x]), np.array([z]), np.array([gy + 0.03]))[0] < 0.0035: continue
    k = rng.integers(len(SPORES)); name, H, td, seta = SPORES[k]
    q = qmul(qmul(qaxis([1, 0, 0], rng.normal(0, 0.05)), qaxis([0, 0, 1], rng.normal(0, 0.05))), qaxis([0, 1, 0], rng.uniform(0, 6.3)))
    p = np.array([x, gy, z])
    sb.setdefault(k, ([], [], [])); b = sb[k]; b[0].append(p); b[1].append(q); b[2].append([sc] * 3)
    if lateral(x, z) < 0.09:
        if rng.random() < 0.65:
            r = rng.uniform(0.00035, 0.00075)
            dew.append((p + qrot(q, td * sc) - np.array([0, r * 0.8, 0]), np.array([0, 0, 0, 1.0]), r, 1.12))
        for _ in range(rng.integers(0, 4)):
            j = rng.integers(4, len(seta) - 2)
            r = rng.uniform(0.00010, 0.00024)
            dew.append((p + qrot(q, seta[j] * sc), np.array([0, 0, 0, 1.0]), r, 1.05))
for k, (T_, R_, S_) in sb.items(): instances(f'isp_{k}', SPORES[k][0], 'spore', T_, R_, S_)
print('sporophytes', sum(len(v[0]) for v in sb.values()))

# ================================================================== the maple leaf cliff (alpha-cut, from the ambientCG LeafSet027 atlas)
leafsets = {ls['set']: ls for ls in json.loads((GEO / 'leaves.json').read_text())}
def leafmat(s, wet=False):
    name = f'leaf_{s}' + ('_wet' if wet else '')
    inp = {'base_color': img(f'{s}_c', f'tex/{s}_col.jpg'), 'geometry_opacity': img(f'{s}_o', f'tex/{s}_op.png', 'Non-Color'), 'alpha_cutoff': 0.5,
           'geometry_normal': img(f'{s}_n', f'tex/{s}_nrm.jpg', 'Non-Color'), 'specular_roughness': img(f'{s}_r', f'tex/{s}_rough.jpg', 'Non-Color'),
           'geometry_thin_walled': True, 'subsurface_weight': 0.55, 'subsurface_color': {'image': f'{s}_c'}, 'specular_weight': 0.7}
    if wet: inp.update({'coat_weight': 0.4, 'coat_roughness': 0.08, 'coat_ior': 1.33})
    M[name] = {'inputs': inp}
    return name


u0, v0, u1, v1, _ = leafsets[LEAF_SET]['rects'][LEAF_RECT]
nx_, nz_ = 90, 90
la = np.linspace(-0.5, 0.5, nx_); lb = np.linspace(-0.5, 0.5, nz_)
LA, LB = np.meshgrid(la, lb)
# atlas leaves are vertical (stem down): v runs along the midrib, u across
lx = LA * LEAF_L; lz = LB * LEAF_L * (u1 - u0) / (v1 - v0) * (1080 / 1080)
H_ = leaf_surface(lx, lz)
c, s_ = math.cos(LEAF_YAW), math.sin(LEAF_YAW)
gx = LEAF_C[0] + lx * c + lz * s_; gz = LEAF_C[1] - lx * s_ + lz * c
P = np.c_[gx.ravel(), (ground(LEAF_C[0], LEAF_C[1]) + LEAF_BASE + H_).ravel(), gz.ravel()]
UV = np.c_[(u0 + (LB + 0.5) * (u1 - u0)).ravel(), (v1 - (LA + 0.5) * (v1 - v0)).ravel()]
T = grid_tris(nx_, nz_)
Nn = smooth_normals(P, T)
if Nn[:, 1].mean() < 0: T = T[:, [0, 2, 1]]; Nn = -Nn
write_geo('cliffleaf', P, Nn, UV, T)
N.append({'type': 'mesh', 'name': 'cliffleaf', 'geometry': 'cliffleaf', 'materials': [leafmat(LEAF_SET, True)]})
M[f'leaf_{LEAF_SET}_wet']['inputs']['subsurface_weight'] = 0.85
# dew beads along the curled rim and on the leaf face
opm = np.asarray(Image.open(HERE / f'tex/{LEAF_SET}_op.png').convert('L'), np.float32) / 255
def leaf_alpha(u, v):
    hh, ww = opm.shape
    return opm[np.clip(((v) * hh).astype(int), 0, hh - 1), np.clip((u * ww).astype(int), 0, ww - 1)]
for _ in range(900):
    i = rng.integers(len(P))
    if leaf_alpha(np.array([UV[i, 0]]), np.array([UV[i, 1]]))[0] < 0.8: continue
    t_ = LB.ravel()[i]
    if t_ > 0.05: continue            # none on the curled wall (seen from behind they read as dark spots)
    r = rng.uniform(0.00012, 0.00045) * (1.6 if rng.random() < 0.1 else 1)
    dew.append((P[i] + Nn[i] * r * 0.55, q_to_up(Nn[i]), r, 0.72))

# ================================================================== props: scans at macro scale
MAN = {}
def scan(name):
    if name in MAN: return MAN[name]
    man = json.loads((GEO / f'{name}.json').read_text())
    parts = []
    for p in man['parts']:
        q = p['part']; nv, nt = p['verts'], p['tris']
        for a, key, t, cnt in (('pos', 'POSITION', 'vec3', nv), ('nrm', 'NORMAL', 'vec3', nv), ('uv', 'TEXCOORD_0', 'vec2', nv)):
            B[f'{q}_{key}'] = {'file': f'geo/{q}_{a}.bin', 'type': t, 'count': cnt}
        B[f'{q}_idx'] = {'file': f'geo/{q}_idx.bin', 'type': 'u32', 'count': nt * 3}
        G[q] = {'attributes': {'POSITION': f'{q}_POSITION', 'NORMAL': f'{q}_NORMAL', 'TEXCOORD_0': f'{q}_TEXCOORD_0'}, 'indices': f'{q}_idx'}
        inp = {'specular_roughness': 0.7, 'specular_weight': 0.5}
        tex = p['tex']
        if 'col' in tex: inp['base_color'] = img(q + '_c', tex['col'])
        if 'rough' in tex: inp['specular_roughness'] = img(q + '_r', tex['rough'], 'Non-Color')
        if 'nrm' in tex: inp['geometry_normal'] = img(q + '_n', tex['nrm'], 'Non-Color')
        M[q] = {'inputs': inp}
        parts.append(q); STATS['tris'] += nt
    MAN[name] = (parts, man)
    return MAN[name]


def place(name, items, mat_extra=None):
    """items: (x, z, yaw, real size of the largest horizontal extent, sink fraction)"""
    parts, man = scan(name)
    if mat_extra:
        for q in parts: M[q]['inputs'].update(mat_extra)
    T, R, Sc = [], [], []
    for x, z, yaw, size, sink in items:
        s = size / max(man['size'][0], man['size'][2])
        y = float(ground(x, z)) - sink * man['size'][1] * s
        T.append([x, y, z]); R.append(qaxis([0, 1, 0], yaw)); Sc.append([s, s, s])
    for k, q in enumerate(parts): instances(f'{name}_{k}', q, q, T, R, Sc)


place('stone2', [(0.024, -0.058, 0.6, 0.016, 0.35), (-0.05, -0.16, 2.0, 0.022, 0.4), (0.07, -0.33, 1.0, 0.03, 0.35)], {'coat_weight': 0.4, 'coat_roughness': 0.15})
place('stone1', [(-0.035, -0.085, 1.3, 0.011, 0.3), (0.045, -0.235, 2.4, 0.02, 0.35)])
place('acorn', [(-0.030, -0.110, 0.9, 0.022, 0.15), (0.06, -0.28, 2.0, 0.024, 0.2)])
place('applemoss', [(0.060, -0.100, 0.4, 0.075, 0.12), (-0.08, -0.36, 2.2, 0.09, 0.12)])
place('rosemoss', [(-0.062, -0.040, 1.1, 0.055, 0.2), (0.075, -0.20, 0.3, 0.06, 0.2)])
place('mossclump', [(0.09, -0.02, 0.5, 0.07, 0.3), (-0.10, -0.24, 1.7, 0.08, 0.3)])
place('mush', [(0.028, -0.285, 0.7, 0.045, 0.1)])
place('gymno', [(-0.045, -0.315, 2.6, 0.04, 0.25)])
place('cone', [(0.095, -0.42, 0.2, 0.07, 0.2)])
place('twigs', [(-0.075, 0.035, 1.2, 0.07, 0.4), (0.05, -0.17, 2.6, 0.08, 0.45), (-0.06, -0.45, 0.4, 0.1, 0.4)])

# small fallen leaves on the moss
small = []
for _ in range(60):
    x, z = rng.uniform(-0.2, 0.2), rng.uniform(-0.6, 0.05)
    if lateral(x, z) < 0.03 or in_leaf(x, z, 0.01): continue
    small.append((x, z))
VARIANTS = [(0.1, 0.06, 0.0), (0.25, 0.1, 0.06)]
def leaf_card(rect, v, n=12):
    u0, v0, u1, v1, _ = rect
    wpx, hpx = u1 - u0, v1 - v0
    Wd = wpx / hpx
    a = np.linspace(-0.5, 0.5, n); b = np.linspace(-0.5, 0.5, max(4, n // 2))
    A_, B_ = np.meshgrid(a, b)
    cup, curl, twist = v
    X = A_; Zc = B_ * Wd
    Y = cup * (2 * B_) ** 2 * Wd * 0.5 + curl * (2 * A_) ** 2 * 0.25 + twist * A_ * B_ * 2 * Wd
    U = u0 + (B_ + 0.5) * wpx; V = v1 - (A_ + 0.5) * hpx
    P = np.c_[X.ravel(), Y.ravel(), Zc.ravel()]
    T = grid_tris(len(a), len(b)); Nn = smooth_normals(P, T)
    if Nn[:, 1].mean() < 0: T = T[:, [0, 2, 1]]; Nn = -Nn
    return P, Nn, np.c_[U.ravel(), V.ravel()], T
lgeos = []
for s in ('ls007', 'ls008', 'ls011', 'ls028', 'ls030'):
    for ri, rect in enumerate(leafsets[s]['rects'][:4]):
        for vi, v in enumerate(VARIANTS):
            P, Nn, UV, T = leaf_card(rect, v)
            nmn = f'sl_{s}_{ri}_{vi}'; write_geo(nmn, P, Nn, UV, T, scale=1.0); lgeos.append((nmn, s))
sl = {}
for x, z in small:
    g, s = lgeos[rng.integers(len(lgeos))]
    L = rng.uniform(0.018, 0.04)
    q = qmul(qaxis([1, 0, 0], rng.normal(0, 0.15)), qaxis([0, 1, 0], rng.uniform(0, 6.3)))
    sl.setdefault((g, s), ([], [], [])); b = sl[(g, s)]
    b[0].append([x, ground(x, z) + carpet_h(x, z) * 0.8, z]); b[1].append(q); b[2].append([L, L, L])
for (g, s), (T_, R_, S_) in sl.items(): instances(f'isl_{g}', g, leafmat(s), T_, R_, S_)

# grass blades beyond the moss patch, catching the sun (alpha-cut stalks from ambientCG Foliage002/003)
fol = json.loads((GEO / 'foliage.json').read_text())
tufts = []
gr = np.random.default_rng(13)
for fs_ in fol:
    f_ = fs_['set']
    M[f'grass_{f_}'] = {'inputs': {'base_color': img(f'{f_}_c', f'tex/{f_}_col.jpg'), 'geometry_opacity': img(f'{f_}_o', f'tex/{f_}_op.png', 'Non-Color'),
                                   'alpha_cutoff': 0.5, 'geometry_normal': img(f'{f_}_n', f'tex/{f_}_nrm.jpg', 'Non-Color'),
                                   'specular_roughness': 0.5, 'geometry_thin_walled': True, 'subsurface_weight': 0.55,
                                   'subsurface_color': {'image': f'{f_}_c'}, 'specular_weight': 0.5}}
    for v in range(3):
        Pp, UVp, Tt = [], [], []
        for card in range(6):
            uu0, vv0, uu1, vv1, _ = fs_['rects'][gr.integers(len(fs_['rects']))]
            hgt = (vv1 - vv0) * 1.6; wid = (uu1 - uu0) * 1.6
            a = gr.uniform(0, math.pi); lean = gr.normal(0, 0.25); off = gr.normal(0, 0.03, 2)
            d = np.array([math.cos(a), 0, math.sin(a)]); l_ = np.array([-math.sin(a), 0, math.cos(a)]) * lean
            k0 = len(Pp)
            for j in range(5):
                t_ = j / 4
                c_ = np.array([off[0], 0, off[1]]) + np.array([0, hgt * t_, 0]) + l_ * hgt * t_ * t_
                Pp += [c_ - d * wid / 2, c_ + d * wid / 2]
                UVp += [[uu0, vv1 - (vv1 - vv0) * t_], [uu1, vv1 - (vv1 - vv0) * t_]]
            for j in range(4):
                b0 = k0 + 2 * j; Tt += [[b0, b0 + 1, b0 + 2], [b0 + 1, b0 + 3, b0 + 2]]
        Pp = np.array(Pp); Tt = np.array(Tt)
        nmn = f'tuft_{f_}_{v}'; write_geo(nmn, Pp, smooth_normals(Pp, Tt), np.array(UVp), Tt, scale=1.0)
        tufts.append((nmn, f'grass_{f_}'))
gbk = {}
for _ in range(220):
    x, z = gr.uniform(-0.6, 0.6), gr.uniform(-1.8, -0.8)
    if z > -0.92 and abs(x) < 0.22: continue
    t_ = tufts[gr.integers(len(tufts))]; sc = gr.uniform(0.06, 0.16)
    gbk.setdefault(t_, ([], [], []))
    gbk[t_][0].append([x, ground(x, z), z]); gbk[t_][1].append(qaxis([0, 1, 0], gr.uniform(0, 6.3))); gbk[t_][2].append([sc] * 3)
# shaft makers: tall grass between the run and the low sun (ahead-left), so the mist carries shafts and shadows
for _ in range(70):
    z = gr.uniform(-0.75, -0.28); x = gr.uniform(-0.30, 0.06)
    if lateral(x, z) < 0.05 or in_leaf(x, z, 0.01): continue
    t_ = tufts[gr.integers(len(tufts))]; sc = gr.uniform(0.04, 0.10)
    gbk.setdefault(t_, ([], [], []))
    gbk[t_][0].append([x, ground(x, z), z]); gbk[t_][1].append(qaxis([0, 1, 0], gr.uniform(0, 6.3))); gbk[t_][2].append([sc] * 3)
for (nmn, mat), (T_, R_, S_) in gbk.items(): instances(f'ig_{nmn}', nmn, mat, T_, R_, S_)

# hero dew: a big bead on a shoot tip right in front of the lens at the start
hero_tip = np.array([0.0030, float(ground(0.0030, -0.0135)) + 0.0057, -0.0135])
k = 3; name, h0, tips = SHOOTS[k]
sc = (hero_tip[1] - ground(hero_tip[0], hero_tip[2])) / h0
instances('hero_shoot', name, 'shoot', [[hero_tip[0], float(ground(hero_tip[0], hero_tip[2])), hero_tip[2]]], [[0, 0, 0, 1]], [[sc] * 3])
dew.append((hero_tip + np.array([0, 0.0011, 0]), np.array([0, 0, 0, 1.0]), 0.0013, 0.88))
dew.append((np.array([-0.0045, float(ground(-0.0045, -0.008)) + 0.0057, -0.008]), np.array([0, 0, 0, 1.0]), 0.0006, 0.9))

# dew: water beads
seg = 16
lat = np.linspace(0, math.pi, seg // 2 + 1); lon = np.linspace(0, 2 * math.pi, seg + 1)
LA, LO = np.meshgrid(lat, lon, indexing='ij')
P = np.c_[(np.sin(LA) * np.cos(LO)).ravel(), np.cos(LA).ravel(), (np.sin(LA) * np.sin(LO)).ravel()]
T = grid_tris(seg + 1, seg // 2 + 1)
if np.dot(np.cross(P[T[5, 1]] - P[T[5, 0]], P[T[5, 2]] - P[T[5, 0]]), P[T[5, 0]]) < 0: T = T[:, [0, 2, 1]]
write_geo('dewdrop', P, P.copy(), np.zeros((len(P), 2)), T, scale=1.0)
M['water'] = {'inputs': {'base_weight': 0.0, 'transmission_weight': 1.0, 'specular_ior': 1.333, 'specular_roughness': 0.0}}
instances('dew', 'dewdrop', 'water', [d[0] for d in dew], [d[1] for d in dew], [[d[2], d[2] * d[3], d[2]] for d in dew])
print('dew', len(dew))

# ================================================================== compositor: bloom, vignette, slight lateral colour, grain
def bloom_chain(levels=6, threshold=1.0, strength=0.12):
    st = [{'name': 'orig', 'material': {'program': {'source': 'import vork; struct Inputs { Image source; }; float4 composite(CompositeContext c, Inputs i) { return compositor_load(i.source, int2(c.uv * c.size)); }'},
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
struct Inputs { Image source; float vignette = 0.30; float fringe = 0.8; float grain = 0.005; };
float hash(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float4 composite(CompositeContext c, Inputs i) {
    float2 d = c.uv - 0.5;
    float r = length(d * float2(1.0, 0.5625)) / 0.5737;
    float2 dir = normalize(d + 1e-6);
    float k = i.fringe * r * r;
    int2 px = int2(c.uv * c.size);
    float4 g = compositor_load(i.source, px);
    float rr = compositor_load(i.source, int2(c.uv * c.size + dir * k)).r;
    float bb = compositor_load(i.source, int2(c.uv * c.size - dir * k)).b;
    float3 rgb = float3(rr, g.g, bb);
    rgb *= 1.0 - i.vignette * smoothstep(0.35, 1.05, r);
    float l = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float n = hash(float2(px) + c.time * 37.0) + hash(float2(px) + 17.0 + c.time * 11.0) - 1.0;
    rgb *= 1.0 + n * i.grain * 4.0 / (0.25 + sqrt(max(l, 1e-4)));
    return float4(max(rgb, 0.0), g.a);
}"""
scene['composition']['compositor'] = bloom_chain() + [{'name': 'grade', 'material': {'program': {'source': GRADE}, 'inputs': {'source': {'step': 'bloomed'}}}}]

(HERE / 'shaders').mkdir(exist_ok=True)
copyfile(SOURCE / 'shaders/fog.slang', HERE / 'shaders/fog.slang')
out = HERE / 'scene.json'
out.write_text(json.dumps(scene))
print('wrote', out.name, 'nodes', len(N), 'instances', STATS['instances'], 'tris (unique)', STATS['tris'])
