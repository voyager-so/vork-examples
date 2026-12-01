#!/usr/bin/env python3
"""Builds scene.json (+ geo/*.bin generated meshes) for the crittercam shot from world.py and the prepped assets.
python3 gen.py [--lite]   (--lite: fewer leaves, for quick looks)"""
import json, math, shutil, sys
from pathlib import Path
import numpy as np
import world as W

HERE = Path(__file__).resolve().parents[1] / 'generated'
GEO = HERE / 'geo'
LITE = '--lite' in sys.argv
rng = np.random.default_rng(11)

scene = {'version': 2,
         'composition': {'space': '3d', 'view': {'program': 'std/agx', 'inputs': {'exposure': 0.0, 'look': 'medium_high_contrast'}}},
         'render': {'resolution': list(W.RES), 'fps': W.FPS, 'duration': W.DUR, 'camera': 'cam', 'background': 'environment',
                    'motion_blur': {'shutter': 0.15}},
         'programs': {'fisheye': {'file': 'shaders/fisheye.slang'}, 'fog': {'file': 'shaders/fog.slang'}},
         'buffers': {}, 'geometry': {}, 'images': {}, 'materials': {}, 'nodes': [], 'animation': []}
B, G, I, M, N, A = (scene[k] for k in ('buffers', 'geometry', 'images', 'materials', 'nodes', 'animation'))
STATS = {'instances': 0, 'tris': 0}


def f3(v): return [float(x) for x in v]


def img(name, file, cs='sRGB'):
    if name not in I:
        I[name] = {'file': file} if cs == 'sRGB' else {'file': file, 'color_space': cs}
    return {'image': name}


def write_geo(name, P, Nn, UV, idx):
    for key, arr, typ, dt in (('POSITION', P, 'vec3', np.float32), ('NORMAL', Nn, 'vec3', np.float32), ('TEXCOORD_0', UV, 'vec2', np.float32)):
        f = f'geo/{name}_{key.lower()}.bin'; np.asarray(arr, dt).tofile(HERE / f)
        B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
    f = f'geo/{name}_idx.bin'; np.asarray(idx, np.uint32).reshape(-1).tofile(HERE / f)
    B[f'{name}_idx'] = {'file': f, 'type': 'u32', 'count': int(np.asarray(idx).size)}
    G[name] = {'attributes': {'POSITION': f'{name}_POSITION', 'NORMAL': f'{name}_NORMAL', 'TEXCOORD_0': f'{name}_TEXCOORD_0'}, 'indices': f'{name}_idx'}
    STATS['tris'] += int(np.asarray(idx).size // 3)
    return name


def smooth_normals(P, T):
    Nn = np.zeros_like(P)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3): np.add.at(Nn, T[:, k], fn)
    return Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)


def grid_tris(nx, nz):
    i = np.arange(nx - 1)[None, :] + nx * np.arange(nz - 1)[:, None]
    i = i.reshape(-1)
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
    """rotation taking +Y to unit vector n"""
    n = np.asarray(n, float); n /= np.linalg.norm(n)
    ax = np.cross([0, 1, 0], n); s = np.linalg.norm(ax)
    if s < 1e-9: return np.array([0, 0, 0, 1.0])
    return qaxis(ax, math.atan2(s, n[1]))


def ground_normal(x, z, e=0.01):
    hx = (W.height(x + e, z) - W.height(x - e, z)) / (2 * e)
    hz = (W.height(x, z + e) - W.height(x, z - e)) / (2 * e)
    n = np.array([-hx, 1.0, -hz]); return n / np.linalg.norm(n)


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


# ------------------------------------------------------------------ scan assets
MAN = {}
def scan(name):
    if name in MAN: return MAN[name]
    man = json.loads((GEO / f'{name}.json').read_text())
    parts = []
    for p in man['parts']:
        q = p['part']
        nv, nt = p['verts'], p['tris']
        for a, key, t, c in (('pos', 'POSITION', 'vec3', nv), ('nrm', 'NORMAL', 'vec3', nv), ('uv', 'TEXCOORD_0', 'vec2', nv)):
            B[f'{q}_{key}'] = {'file': f'geo/{q}_{a}.bin', 'type': t, 'count': c}
        B[f'{q}_idx'] = {'file': f'geo/{q}_idx.bin', 'type': 'u32', 'count': nt * 3}
        G[q] = {'attributes': {'POSITION': f'{q}_POSITION', 'NORMAL': f'{q}_NORMAL', 'TEXCOORD_0': f'{q}_TEXCOORD_0'}, 'indices': f'{q}_idx'}
        inp = {'specular_roughness': 0.85, 'specular_weight': 0.6}
        tex = p['tex']
        if 'col' in tex: inp['base_color'] = img(q + '_c', tex['col'])
        if 'rough' in tex: inp['specular_roughness'] = img(q + '_r', tex['rough'], 'Non-Color')
        if 'nrm' in tex: inp['geometry_normal'] = img(q + '_n', tex['nrm'], 'Non-Color')
        if 'alpha' in tex:
            inp['geometry_opacity'] = img(q + '_a', tex['alpha'], 'Non-Color'); inp['alpha_cutoff'] = 0.5
            inp['geometry_thin_walled'] = True; inp['subsurface_weight'] = 0.3
            inp['subsurface_color'] = inp['base_color']
        M[q] = {'inputs': inp}
        parts.append(q)
        STATS['tris'] += nt
    MAN[name] = (parts, man)
    return MAN[name]


def place(name, items, tag=None, clear=0.0):
    """items: list of (x, z, yaw, scale, sink, tilt_to_ground). One instanced node per part.
    clear > 0 drops items whose footprint comes within `clear` metres of the camera path."""
    parts, man = scan(name)
    if clear > 0:
        items = [it for it in items if dist_to_path(it[0], it[1]) > clear + 0.5 * it[3] * max(man['size'][0], man['size'][2])]
    T, R, S = [], [], []
    for it in items:
        x, z, yaw, s = it[:4]
        sink = it[4] if len(it) > 4 else 0.1
        conform = it[5] if len(it) > 5 else 0.5
        y = W.height(x, z) - sink * man['size'][1] * s
        n = ground_normal(x, z, 0.05 * max(s * max(man['size']), 0.05))
        n = np.array([0, 1, 0]) * (1 - conform) + n * conform
        q = qmul(q_to_up(n), qaxis([0, 1, 0], yaw))
        T.append([x, y, z]); R.append(q); S.append([s, s, s])
    for k, q in enumerate(parts):
        instances(f'{name}_{tag or "p"}_{k}', q, q, T, R, S)


# ------------------------------------------------------------------ fisheye camera + animation
log_parts, log_man = scan('log')
LOG_SINK = 0.07
lx, lz = W.LOG_POS
log_y = float(W.h_low(lx, lz)) - LOG_SINK
P_log = np.fromfile(GEO / 'log_m0_pos.bin', np.float32).reshape(-1, 3).astype(float)
c, s_ = math.cos(W.LOG_YAW), math.sin(W.LOG_YAW)
Pw = np.c_[P_log[:, 0] * c + P_log[:, 2] * s_ + lx, P_log[:, 1] + log_y, -P_log[:, 0] * s_ + P_log[:, 2] * c + lz]
CAMX = 0.05
sl = Pw[np.abs(Pw[:, 0] - CAMX) < 0.05]
zb = np.linspace(sl[:, 2].min(), sl[:, 2].max(), 120)
prof = np.array([sl[np.abs(sl[:, 2] - z) < 0.012][:, 1].max() if np.any(np.abs(sl[:, 2] - z) < 0.012) else -1 for z in zb])
def log_top(z): return float(np.interp(z, zb, prof))
zc = float(zb[np.argmax(prof)]); ytop = float(prof.max())
front = [z for z, y in zip(zb, prof) if y > log_y + 0.08]
zfront = float(max(front))  # most +Z point where the log is clearly above ground
print('log crest z', round(zc, 3), 'top', round(ytop, 3), 'front z', round(zfront, 3))
M[log_parts[0]]['inputs']['base_color'] = img('log_cb', 'tex/log_m0_colb.jpg')
M[log_parts[0]]['inputs']['specular_roughness'] = 0.75
M[log_parts[0]]['inputs']['specular_weight'] = 0.35
N.append({'type': 'node', 'name': 'log', 'translation': [lx, log_y, lz], 'rotation': f3(qaxis([0, 1, 0], W.LOG_YAW)),
          'children': [{'type': 'mesh', 'name': 'log_mesh', 'geometry': log_parts[0], 'materials': [log_parts[0]]}]})

# ---- camera, v2: floor run (0-6.95 s), up the hero trunk (6.95-11.95), onto its low limb (12.55-18)
import trees as TR
HX, HZ = TR.HERO_C
HY = float(W.h_low(HX, HZ))
HERO_BASE = np.array([HX, HY, HZ])
K = [k for k in W.camera_keys(log_top) if k[0] <= 5.70]
K += [
    (6.00, 0.05, -3.50, 0.11, -70, 4, 0, False),     # head snaps right to the big trunk
    (6.55, 0.72, -3.53, 0.08, -90, 0, 0, False),     # dash to its foot
    (6.85, 0.74, -3.54, 0.10, -90, 45, 0, False),    # look up it
    (7.30, 0.74, -3.54, 0.10, -90, 45, 0, False),
]


def cam_state(t):
    for a, b in zip(K[:-1], K[1:]):
        if a[0] <= t <= b[0]: break
    else:
        a = b = K[-1]
    u = 0.0 if b[0] == a[0] else W.smoother((t - a[0]) / (b[0] - a[0]))
    x = a[1] + (b[1] - a[1]) * u; z = a[2] + (b[2] - a[2]) * u
    def yabs(k, xx, zz): return k[3] if k[7] else float(W.height(xx, zz)) + k[3]
    ya, yb = yabs(a, x, z), yabs(b, x, z)
    y = ya + (yb - ya) * u
    ang = [a[i] + (b[i] - a[i]) * u for i in (4, 5, 6)]
    return np.array([x, y, z]), ang


def interp_keys(KK, t):
    for a, b in zip(KK[:-1], KK[1:]):
        if a[0] <= t <= b[0]: break
    else:
        a = b = (KK[0] if t < KK[0][0] else KK[-1])
    u = 0.0 if b[0] == a[0] else W.smoother((t - a[0]) / (b[0] - a[0]))
    return [a[i] + (b[i] - a[i]) * u for i in range(1, len(a))]


def rotv(v, k, ang):
    k = k / np.linalg.norm(k); c_, s2 = math.cos(ang), math.sin(ang)
    return v * c_ + np.cross(k, v) * s2 + k * np.dot(k, v) * (1 - c_)


def quat_from_fu(f, u):
    f = f / np.linalg.norm(f); r = np.cross(f, u); r /= np.linalg.norm(r); u = np.cross(r, f)
    m = np.array([r, u, -f]).T
    tr_ = m.trace()
    if tr_ > 0:
        S = math.sqrt(tr_ + 1) * 2; w = 0.25 * S; x = (m[2, 1] - m[1, 2]) / S; y = (m[0, 2] - m[2, 0]) / S; z = (m[1, 0] - m[0, 1]) / S
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        S = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2; w = (m[2, 1] - m[1, 2]) / S; x = 0.25 * S; y = (m[0, 1] + m[1, 0]) / S; z = (m[0, 2] + m[2, 0]) / S
    elif m[1, 1] > m[2, 2]:
        S = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2; w = (m[0, 2] - m[2, 0]) / S; x = (m[0, 1] + m[1, 0]) / S; y = 0.25 * S; z = (m[1, 2] + m[2, 1]) / S
    else:
        S = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2; w = (m[1, 0] - m[0, 1]) / S; x = (m[0, 2] + m[2, 0]) / S; y = (m[1, 2] + m[2, 1]) / S; z = 0.25 * S
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def head(f, u, yaw, pitch, roll):
    """turn a (forward, up) frame by local yaw (about up, + = left), pitch (about right, + = towards up), roll."""
    r = np.cross(f, u)
    f = rotv(f, u, math.radians(yaw)); r = rotv(r, u, math.radians(yaw))
    f2 = rotv(f, r, math.radians(pitch)); u2 = rotv(u, r, math.radians(pitch))
    u2 = rotv(u2, f2, -math.radians(roll))
    return f2, u2


PHI0 = math.pi
CK = [  # t, y, dphi, dist from bark, yaw, pitch, roll  (frame: forward = up the trunk, up = out from the bark)
    # spirals from the shaded side (facing the camera's approach) round into the sun, passing under the limb
    (6.95, 0.10, 0.00, 0.11, 0, -40, 0),
    (7.25, 0.32, 0.02, 0.075, 0, -4, 0),      # onto the bark, nose up
    (8.05, 2.20, 0.70, 0.062, -6, 5, 0),      # first scramble: bark rushing past
    (8.30, 2.30, 0.76, 0.068, 8, 12, 0),
    (9.10, 3.95, 1.85, 0.062, 0, 5, 0),       # second scramble, round into the sunlight
    (9.45, 4.05, 1.95, 0.075, 84, 9, 0),      # turns sideways and clings
    (10.25, 4.05, 1.97, 0.08, 98, 20, 0),
    (10.80, 4.07, 1.98, 0.075, 155, 32, 0),   # peeks back down the trunk at the floor
    (11.10, 4.12, 2.00, 0.068, 0, 4, 0),
    (11.95, 6.72, 2.45, 0.062, 20, 8, 0),     # last scramble, arrives beside the limb
]
BK = [  # t, s along the limb, sideways, height above bark, yaw, pitch, roll (frame: forward = along limb, up = world up)
    (13.00, 0.58, 0.0, 0.075, 0, -8, 0),
    (13.70, 1.45, 0.0, 0.07, 0, -4, 0),       # out along the limb
    (14.00, 1.50, 0.0, 0.11, 18, 2, 0),       # sits up
    (15.00, 1.50, 0.0, 0.115, 52, 4, 3),      # looks out over the misty forest
    (16.00, 1.50, 0.0, 0.115, -40, 2, -3),
    (16.80, 1.52, 0.0, 0.10, 72, -52, 0),     # looks down off the side of the limb at the floor it came from
    (18.00, 1.52, 0.0, 0.10, 92, -48, 2),
]


def pose_climb(t):
    y, dphi, d, yaw, pitch, roll = interp_keys(CK, t)
    phi = PHI0 + dphi
    n = np.array([math.cos(phi), 0, math.sin(phi)])
    p = HERO_BASE + n * (float(TR.HERO_R(y, phi)) + d) + np.array([0, y, 0])
    f, u = head(np.array([0, 1.0, 0]), n, yaw, pitch, roll)
    return p, quat_from_fu(f, u)


def pose_branch(t):
    s1, lat, d, yaw, pitch, roll = interp_keys(BK, t)
    c0, r, dirv = TR.branch_frame(s1)
    up = np.array([0, 1.0, 0]); up = up - np.dot(up, dirv) * dirv; up /= np.linalg.norm(up)
    right = np.cross(dirv, up)
    p = HERO_BASE + c0 + up * (r + d) + right * lat
    f, u = head(dirv, up, yaw, pitch, roll)
    return p, quat_from_fu(f, u)


def pose_floor_fn():
    dt_ = 1.0 / (W.FPS * 4)
    ts_ = np.arange(0, 7.4 + 1e-9, dt_)
    pos_ = np.array([cam_state(t)[0] for t in ts_]); ang_ = np.array([cam_state(t)[1] for t in ts_])
    speed = np.r_[0, np.linalg.norm(np.diff(pos_[:, [0, 2]], axis=0), axis=1) / dt_]
    sp_ = np.clip(speed / 1.4, 0, 1)
    ph = np.cumsum(sp_ * 2 * math.pi * 6.0 * dt_)
    pos_[:, 1] += 0.011 * sp_ * np.abs(np.sin(ph)) - 0.004 * sp_
    ang_[:, 2] += 2.5 * sp_ * np.sin(ph * 0.5); ang_[:, 0] += 1.5 * sp_ * np.sin(ph * 0.5 + 1.0); ang_[:, 1] += 1.8 * sp_ * np.cos(ph)
    for k, t in enumerate(ts_):
        pos_[k, 1] = max(pos_[k, 1], float(W.height(pos_[k, 0], pos_[k, 2])) + 0.05)
    qs = [W.q_from_ypr(*np.radians(a)) for a in ang_]
    def f(t):
        k = min(int(round(t / dt_)), len(ts_) - 1)
        return pos_[k], qs[k]
    return f
pose_floor = pose_floor_fn()


def slerp(a, b, u):
    a = np.asarray(a); b = np.asarray(b)
    if np.dot(a, b) < 0: b = -b
    d = min(1.0, float(np.dot(a, b)))
    if d > 0.9995: q = a + (b - a) * u; return q / np.linalg.norm(q)
    th = math.acos(d); return (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)


def pose(t):
    if t <= 6.85: return pose_floor(t)
    if t < 7.05:   # floor -> trunk
        u = W.smoother((t - 6.85) / 0.2); pa, qa = pose_floor(t); pb, qb = pose_climb(t)
        return pa + (pb - pa) * u, slerp(qa, qb, u)
    if t <= 11.95: return pose_climb(t)
    if t < 13.0:   # over the edge onto the limb, slowly enough to read
        u = W.smoother((t - 11.95) / 1.05); pa, qa = pose_climb(11.95); pb, qb = pose_branch(13.0)
        out = np.array([math.cos(PHI0 + CK[-1][2]), 0, math.sin(PHI0 + CK[-1][2])])
        p = pa + (pb - pa) * u + (out * 0.10 + np.array([0, 0.08, 0])) * math.sin(math.pi * u)
        return p, slerp(qa, qb, u)
    return pose_branch(t)


dt = 1.0 / (W.FPS * 4)
ts = np.arange(0, W.DUR + 1e-9, dt)
PQ = [pose(t) for t in ts]
pos = np.array([p for p, q in PQ]); quats = [q for p, q in PQ]
for k in range(1, len(quats)):
    if np.dot(quats[k], quats[k - 1]) < 0: quats[k] = -quats[k]


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# climbing gait: hops push the lens off the bark and back; micro twitches everywhere off the floor
spd = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt]
spc = np.clip(spd / 1.8, 0, 1) * (ts > 7.0)
ph = np.cumsum(spc * 2 * math.pi * 5.0 * dt)
tw = np.zeros((len(ts), 3)); r2 = np.random.default_rng(3)
for k in range(1, len(ts)): tw[k] = tw[k - 1] * 0.93 + r2.normal(0, 0.10, 3)
for k, t in enumerate(ts):
    if t <= 7.0: continue
    m = qmat(quats[k]); up_ = m[:, 1]
    pos[k] += up_ * 0.009 * spc[k] * abs(math.sin(ph[k]))
    j = np.radians(tw[k] * (1 - spc[k]) + np.array([1.8, 1.2, 2.0]) * spc[k] * np.array([math.sin(ph[k]), math.cos(ph[k] * 0.5), math.sin(ph[k] * 0.5)]))
    qj = qmul(qmul(qaxis([0, 1, 0], j[0]), qaxis([1, 0, 0], j[1])), qaxis([0, 0, 1], j[2]))
    quats[k] = qmul(quats[k], qj)
for k in range(1, len(quats)):
    if np.dot(quats[k], quats[k - 1]) < 0: quats[k] = -quats[k]

# rolling-shutter rates: rotation per frame in the camera's own axes (x = pitch, y = yaw, z = roll about -forward)
rates = np.zeros((len(ts), 3))
for k in range(len(ts) - 1):
    dq = qmul(np.array([-quats[k][0], -quats[k][1], -quats[k][2], quats[k][3]]), quats[k + 1])
    if dq[3] < 0: dq = -dq
    ang_ = 2 * math.acos(min(1.0, dq[3])); ax_ = dq[:3] / (np.linalg.norm(dq[:3]) + 1e-12)
    rates[k] = ax_ * ang_ / dt / W.FPS
M['lens'] = {'program': 'fisheye', 'inputs': {'hfov': math.radians(150), 'readout': 0.6}}
N.append({'type': 'camera', 'name': 'cam', 'translation': f3(pos[0]), 'rotation': f3(quats[0]), 'material': 'lens'})
A.append({'tracks': [
    {'path': ['nodes', 'cam', 'translation'], 'keys': [[float(t), f3(p)] for t, p in zip(ts, pos)]},
    {'path': ['nodes', 'cam', 'rotation'], 'keys': [[float(t), f3(q)] for t, q in zip(ts, quats)]},
    {'path': ['materials', 'lens', 'inputs', 'rs_yaw'], 'keys': [[float(t), float(v)] for t, v in zip(ts[::4], rates[::4, 1])]},
    {'path': ['materials', 'lens', 'inputs', 'rs_pitch'], 'keys': [[float(t), float(v)] for t, v in zip(ts[::4], rates[::4, 0])]},
    {'path': ['materials', 'lens', 'inputs', 'rs_roll'], 'keys': [[float(t), float(-v)] for t, v in zip(ts[::4], rates[::4, 2])]},
]})
CAM_PATH = pos[ts < 6.9]


def dist_to_path(x, z):
    d = np.full(np.shape(x), 1e9)
    for p in CAM_PATH[::6]:
        d = np.minimum(d, np.hypot(np.asarray(x) - p[0], np.asarray(z) - p[2]))
    return d


# ------------------------------------------------------------------ environment: HDRI + extracted sun
# Use the measured sun colour, irradiance and angular diameter from Autumn Forest 04.
I['environment_image'] = {'file': 'env/af4_sky.hdr', 'color_space': 'Linear Rec.709', 'wrap_t': 'clamp_to_edge'}
M['environment_radiance'] = {'program': 'std/environment_image', 'inputs': {'image': {'image': 'environment_image'}}}
env_light = {'material': 'environment_radiance',
 'name': 'environment',
 'shape': 'environment',
 'type': 'light'}
sun_light = {'angle': 0.0111622885,
 'color': [1.0, 0.6710651, 0.2597922],
 'energy': 7.852905,
 'name': 'environment_sun',
 'rotation': [-0.07878217, 0.4502207, 0.0, 0.88943505],
 'shape': 'sun',
 'type': 'light',
 'visible_camera': False}
# Place the measured sun ahead of the run, above the canopy.
SUN_AZ, SUN_EL = math.radians(14), math.radians(19)
sd = qrot(sun_light.get('rotation', [0, 0, 0, 1]), [0, 0, 1])   # direction towards the HDRI sun
yaw = math.atan2(-math.sin(SUN_AZ), math.cos(SUN_AZ)) - math.atan2(sd[0], sd[2])   # put it opposite our sun
QY = qaxis([0, 1, 0], yaw)
env_light['rotation'] = f3(qmul(QY, env_light.get('rotation', [0, 0, 0, 1])))
SUN_DIR = np.array([math.sin(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_EL), -math.cos(SUN_AZ) * math.cos(SUN_EL)])
# light emits along its local -Z: aim -Z at -SUN_DIR
fwd = -SUN_DIR
qy = qaxis([0, 1, 0], math.atan2(-fwd[0], -fwd[2])); qp = qaxis([1, 0, 0], math.asin(fwd[1]))
sun_light['rotation'] = f3(qmul(qy, qp))
sun_light['visible_camera'] = True
chk = qrot(sun_light['rotation'], [0, 0, -1])
print('sun direction (towards sun)', np.round(SUN_DIR, 3), 'emit check', np.round(chk, 3))
env_light['energy'] = 0.75
env_light['name'] = 'sky'; sun_light['name'] = 'sun'
N.append(env_light); N.append(sun_light)

# ------------------------------------------------------------------ fog: a closed box carrier with height falloff
fog_size = (150.0, 32.0, 150.0)
M['fog'] = {'program': 'fog', 'inputs': {'scattering': [0.034, 0.036, 0.039], 'absorption': [0.002, 0.002, 0.002],
                                         'anisotropy': 0.72, 'local_offset': fog_size[1] / 2 - 1.0, 'falloff': 0.25}}
N.append({'type': 'mesh', 'name': 'fog_box', 'geometry': {'std': 'box', 'size': list(fog_size)}, 'materials': ['fog'],
          'translation': [0.0, fog_size[1] / 2 - 1.0, -8.0]})

# ------------------------------------------------------------------ ground
def ground_mat(name, set_):
    M[name] = {'inputs': {'base_color': img(f'{set_}_c', f'tex/{set_}_col.jpg'), 'geometry_normal': img(f'{set_}_n', f'tex/{set_}_nrm.jpg', 'Non-Color'),
                          'specular_roughness': img(f'{set_}_r', f'tex/{set_}_rough.jpg', 'Non-Color'), 'specular_weight': 0.5}}
    return name
ground_mat('gnd', 'gnd')
ground_mat('gndfar', 'gnd'); M['gndfar']['inputs']['base_color'] = img('gndfar_c', 'tex/gndfar_col.jpg')

x0, x1, z0, z1 = W.NEAR
step = 0.012 if not LITE else 0.03
xs = np.arange(x0, x1 + 1e-9, step); zs = np.arange(z0, z1 + 1e-9, step)
X, Z = np.meshgrid(xs, zs)
Y = W.height(X, Z)
P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
T = grid_tris(len(xs), len(zs))
UV = np.c_[X.ravel() / W.GND_TILE, Z.ravel() / W.GND_TILE]
write_geo('ground_near', P, smooth_normals(P, T), UV, T)
N.append({'type': 'mesh', 'name': 'ground_near', 'geometry': 'ground_near', 'materials': ['gnd']})

# far ground: coarse, sunk a little under the dense patch
fs = 0.4
xs = np.arange(-76, 76 + 1e-9, fs); zs = np.arange(-84, 68 + 1e-9, fs)
X, Z = np.meshgrid(xs, zs)
wn = np.clip((np.minimum.reduce([X - x0, x1 - X, Z - z0, z1 - Z]) + 0.3) / 0.3, 0, 1)
Y = W.h_low(X, Z) - 0.02 * wn
P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
T = grid_tris(len(xs), len(zs))
UV = np.c_[X.ravel() / (W.GND_TILE * 1.25), Z.ravel() / (W.GND_TILE * 1.25)]
write_geo('ground_far', P, smooth_normals(P, T), UV, T)
N.append({'type': 'mesh', 'name': 'ground_far', 'geometry': 'ground_far', 'materials': ['gndfar']})

# ------------------------------------------------------------------ trees: tapered trunks with root flare
def bark_mat(name, set_):
    M[name] = {'inputs': {'base_color': img(f'{set_}_c', f'tex/{set_}_col.jpg'), 'geometry_normal': img(f'{set_}_n', f'tex/{set_}_nrm.jpg', 'Non-Color'),
                          'specular_roughness': img(f'{set_}_r', f'tex/{set_}_rough.jpg', 'Non-Color'), 'specular_weight': 0.4}}
for b in ('bark1', 'bark5', 'hero'): bark_mat(b, b)
M['hero']['inputs']['specular_weight'] = 0.3
bark_mat('barkd', 'barkd'); M['barkd']['inputs']['specular_weight'] = 0.25
tr = np.random.default_rng(5)
cx, cz, cr = W.CLEARING
NVAR = 14
trees = []   # (x, z, thickness, yaw, variant, height scale, lean axis angle, lean) placements; the hero tree is built separately
# irregular stand: clumps of 2-5 trees plus scattered singles, minimum gap 1.3 m
centres = [(tr.uniform(-34, 34), tr.uniform(-42, 22)) for _ in range(40)]
cands = []
for (ux, uz) in centres:
    for _ in range(tr.integers(1, 5)): cands.append((ux + tr.normal(0, 2.2), uz + tr.normal(0, 2.2)))
cands += [(tr.uniform(-34, 34), tr.uniform(-42, 22)) for _ in range(60)]
for x, z in cands:
    if np.hypot(x - cx, z - cz) < cr + 1.0: continue
    if -1.4 < x < 1.0 and -7.5 < z < 2.5: continue
    if np.hypot(x - TR.HERO_C[0], z - TR.HERO_C[1]) < 3.2: continue
    if any(np.hypot(x - a_, z - b_) < 1.3 for a_, b_, *_ in trees): continue
    trees.append((x, z, tr.uniform(0.7, 1.45), tr.uniform(0, 2 * math.pi), int(tr.integers(NVAR)), tr.uniform(0.85, 1.12),
                  tr.uniform(0, 2 * math.pi), abs(tr.normal(0, 0.035))))
# ------------------------------------------------------------------ leaf litter: alpha-cutout cards from the LeafSet atlases
leafsets = json.loads((GEO / 'leaves.json').read_text())
for ls in leafsets:
    s = ls['set']
    base = {'base_color': img(f'{s}_c', f'tex/{s}_col.jpg'), 'geometry_opacity': img(f'{s}_o', f'tex/{s}_op.png', 'Non-Color'), 'alpha_cutoff': 0.5,
            'geometry_normal': img(f'{s}_n', f'tex/{s}_nrm.jpg', 'Non-Color'), 'specular_roughness': img(f'{s}_r', f'tex/{s}_rough.jpg', 'Non-Color'),
            'geometry_thin_walled': True, 'subsurface_weight': 0.45, 'subsurface_color': {'image': f'{s}_c'}, 'specular_weight': 0.7}
    M[f'leaf_{s}'] = {'inputs': dict(base)}
    M[f'leafwet_{s}'] = {'inputs': {**base, 'coat_weight': 0.8, 'coat_roughness': 0.06, 'coat_ior': 1.33}}

VARIANTS = [(0.06, 0.03, 0.0), (0.30, 0.10, 0.05), (0.55, -0.06, 0.12)]   # cup across, curl along, twist


def leaf_card(rect, v):
    u0, v0, u1, v1, _ = rect
    wpx, hpx = u1 - u0, v1 - v0
    along_u = wpx >= hpx
    L = 1.0; Wd = (hpx / wpx) if along_u else (wpx / hpx)
    na, nb = 11, 6
    a = np.linspace(-0.5, 0.5, na); bq = np.linspace(-0.5, 0.5, nb)
    A_, B_ = np.meshgrid(a, bq)
    cup, curl, twist = v
    X = A_ * L; Zc = B_ * Wd
    Y = cup * (2 * B_) ** 2 * Wd * 0.5 + curl * (2 * A_) ** 2 * L * 0.25 + twist * A_ * B_ * 2 * Wd
    if along_u:
        U = u0 + (A_ + 0.5) * wpx; V = v0 + (B_ + 0.5) * hpx
    else:
        U = u0 + (B_ + 0.5) * wpx; V = v0 + (A_ + 0.5) * hpx
    P = np.c_[X.ravel(), Y.ravel(), Zc.ravel()]
    T = grid_tris(na, nb)
    Nn = smooth_normals(P, T)
    if Nn[:, 1].mean() < 0: T = T[:, [0, 2, 1]]; Nn = -Nn
    return P, Nn, np.c_[U.ravel(), V.ravel()], T, Wd


LEAF_GEOS = []   # (geo name, set, green, width ratio, P, Nn)
for ls in leafsets:
    for ri, rect in enumerate(ls['rects']):
        for vi, v in enumerate(VARIANTS):
            name = f'leaf_{ls["set"]}_{ri}_{vi}'
            P, Nn, UV, T, Wd = leaf_card(rect, v)
            write_geo(name, P, Nn, UV, T)
            LEAF_GEOS.append((name, ls['set'], ls['green'], Wd, P, Nn))

SET_W = {'ls006': 0.5, 'ls007': 0.35, 'ls008': 1.3, 'ls011': 1.6, 'ls012': 1.5, 'ls015': 0.4, 'ls027': 0.45, 'ls028': 0.6, 'ls030': 1.3}
dry = [g for g in LEAF_GEOS if not g[2]]
green = [g for g in LEAF_GEOS if g[2]]
cnt = {}
for g in dry: cnt[g[1]] = cnt.get(g[1], 0) + 1
dry_p = np.array([SET_W[g[1]] / cnt[g[1]] for g in dry]); dry_p /= dry_p.sum()
buckets = {}
dew = []
LOGLEAVES = []


def scatter_leaves(n, region, size_rng, wet_frac, layer_lift, green_frac=0.01):
    x0, x1, z0, z1 = region
    xs = rng.uniform(x0, x1, n); zs = rng.uniform(z0, z1, n)
    d = dist_to_path(xs, zs)
    for x, z, dd in zip(xs, zs, d):
        if dd > 40: continue
        if (x - lx) ** 2 / 2.1 ** 2 + (z - lz) ** 2 / 0.45 ** 2 < 1: continue    # under the log
        g = green[rng.integers(len(green))] if rng.random() < green_frac else dry[rng.choice(len(dry), p=dry_p)]
        wet = rng.random() < wet_frac
        key = (g[0], 'leafwet_' + g[1] if wet else 'leaf_' + g[1])
        Ls = rng.uniform(*size_rng)
        nrm = ground_normal(x, z, 0.03)
        tilt = qmul(qaxis([1, 0, 0], rng.normal(0, 0.18)), qaxis([0, 0, 1], rng.normal(0, 0.18)))
        flip = qaxis([1, 0, 0], math.pi) if rng.random() < 0.18 else np.array([0, 0, 0, 1.0])
        q = qmul(qmul(q_to_up(nrm), qaxis([0, 1, 0], rng.uniform(0, 2 * math.pi))), qmul(tilt, flip))
        y = W.height(x, z) + rng.uniform(0.0, layer_lift) + 0.002
        buckets.setdefault(key, ([], [], [])); b = buckets[key]
        b[0].append([x, y, z]); b[1].append(q); b[2].append([Ls, Ls, Ls])
        # dew drops on leaves near the lens, on the upper side
        if dd < 2.0 and not flip[0] and rng.random() < 0.8:
            P, Nn = g[4], g[5]
            for _ in range(rng.integers(2, 7)):
                k = rng.integers(len(P))
                if abs(P[k, 0]) > 0.42 or abs(P[k, 2]) > g[3] * 0.4: continue
                r = rng.uniform(0.0012, 0.0032) * (1.8 if rng.random() < 0.1 else 1)
                pw = np.array([x, y, z]) + qrot(q, P[k] * Ls) + qrot(q, Nn[k]) * r * 0.45
                dew.append((pw, qmul(q, q_to_up(Nn[k])), r))


nscale = 0.3 if LITE else 1.0
# dense: within ~1.6 m of the run; medium further out
scatter_leaves(int(26000 * nscale), (-2.0, 2.2, -6.2, 1.2), (0.045, 0.095), 0.12, 0.012, 0.003)
scatter_leaves(int(40000 * nscale), (-7.0, 10.0, -12.0, 4.0), (0.05, 0.10), 0.05, 0.008, 0.008)   # also what the climb looks down on
scatter_leaves(int(110000 * nscale), (-12.0, 9.0, -16.0, 5.0), (0.08, 0.15), 0.03, 0.008, 0.003)   # same litter density as the run, under the high views
scatter_leaves(int(130000 * nscale), (-4.5, 7.5, -9.5, 2.5), (0.06, 0.11), 0.05, 0.010, 0.003)   # around the hero tree: what the climb peeks down at
scatter_leaves(int(60000 * nscale), (-9.5, -1.0, -10.0, -1.0), (0.08, 0.15), 0.03, 0.010, 0.003)   # where the limb looks down
scatter_leaves(int(150000 * nscale), (-22.0, 16.0, -28.0, 10.0), (0.09, 0.16), 0.02, 0.008, 0.003)   # thinner litter out to the edge of the high views
scatter_leaves(int(7000 * nscale), (-14, 14, -24, 6), (0.06, 0.11), 0.02, 0.005, 0.005)
scatter_leaves(int(14000 * nscale), (-5.5, 7.5, -21, -6.0), (0.06, 0.11), 0.02, 0.006, 0.003)   # the clearing in front of the perch
for (gname, mat), (T, R, S) in buckets.items():
    instances(f'i_{gname}_{mat}', gname, mat, T, R, S)
print('leaf nodes', len(buckets), 'leaves', sum(len(b[0]) for b in buckets.values()))


# ------------------------------------------------------------------ trees: six seeded branching variants, instanced; the hero tree
CAN_SETS = ('ls006', 'ls007', 'ls027', 'ls028', 'ls011', 'ls016', 'ls012')
can_rects = [(ls['set'], r) for ls in leafsets if ls['set'] in CAN_SETS for r in ls['rects']]
vr = np.random.default_rng(31)
VAR = [(101 + i, float(vr.uniform(17, 26)), float(vr.uniform(0.25, 0.46)), ['barkd', 'barkd', 'bark1', 'bark5'][i % 4]) for i in range(NVAR)]
ntree_tris = 0
for vi, (seed, H, r0, bark) in enumerate(VAR):
    (bp, buv, bt), leaves_ = TR.make_tree(seed, H, r0, can_rects)
    write_geo(f'tree{vi}_bark', bp, smooth_normals(bp, bt), buv, bt)
    pl = [t_ for t_ in trees if t_[4] == vi]
    if not pl: continue
    Tt = [[x, float(W.h_low(x, z)) - 0.05, z] for x, z, *_ in pl]
    Rt = [qmul(qaxis([math.cos(la), 0, math.sin(la)], ln), qaxis([0, 1, 0], yw)) for _, _, _, yw, _, _, la, ln in pl]
    St = [[th, hs, th] for _, _, th, _, _, hs, _, _ in pl]
    instances(f'tree{vi}', f'tree{vi}_bark', bark, Tt, Rt, St)
    for set_, (lp, luv, lt) in leaves_.items():
        write_geo(f'tree{vi}_{set_}', lp, smooth_normals(lp, lt), luv, lt)
        instances(f'tree{vi}_{set_}', f'tree{vi}_{set_}', f'leaf_{set_}', Tt, Rt, St)
print('trees', len(trees))
HT = TR.hero_tree(can_rects, lite=LITE)
P, UV, T = HT['trunk']; write_geo('hero_trunk', P, smooth_normals(P, T), UV, T)
P, UV, T = HT['branch']; write_geo('hero_branch', P, smooth_normals(P, T), UV, T)
P, UV, T = HT['upper']; write_geo('hero_upper', P, smooth_normals(P, T), UV, T)
kids = [{'type': 'mesh', 'name': 'hero_trunk', 'geometry': 'hero_trunk', 'materials': ['hero']},
        {'type': 'mesh', 'name': 'hero_branch', 'geometry': 'hero_branch', 'materials': ['hero']},
        {'type': 'mesh', 'name': 'hero_upper', 'geometry': 'hero_upper', 'materials': ['hero']}]
for set_, (lp, luv, lt) in HT['leaves'].items():
    write_geo(f'hero_{set_}', lp, smooth_normals(lp, lt), luv, lt)
    kids.append({'type': 'mesh', 'name': f'hero_{set_}', 'geometry': f'hero_{set_}', 'materials': [f'leaf_{set_}']})
N.append({'type': 'node', 'name': 'hero_tree', 'translation': f3(HERO_BASE), 'children': kids})

# ------------------------------------------------------------------ grass tufts (alpha-cut stalks) in and around the sunlit clearing
fol = json.loads((GEO / 'foliage.json').read_text())
for fs_ in fol:
    f_ = fs_['set']
    M[f'grass_{f_}'] = {'inputs': {'base_color': img(f'{f_}_c', f'tex/{f_}_col.jpg'), 'geometry_opacity': img(f'{f_}_o', f'tex/{f_}_op.png', 'Non-Color'),
                                   'alpha_cutoff': 0.5, 'geometry_normal': img(f'{f_}_n', f'tex/{f_}_nrm.jpg', 'Non-Color'),
                                   'specular_roughness': 0.6, 'geometry_thin_walled': True, 'subsurface_weight': 0.5,
                                   'subsurface_color': {'image': f'{f_}_c'}, 'specular_weight': 0.5}}
gr = np.random.default_rng(13)
tufts = []
for f_i, fs_ in enumerate(fol):
    for v in range(4):
        Pp, UVp, Tt = [], [], []
        for card in range(7):
            u0, v0, u1, v1, _ = fs_['rects'][gr.integers(len(fs_['rects']))]
            hgt = (v1 - v0) * 1.6; wid = (u1 - u0) * 1.6
            a = gr.uniform(0, math.pi); lean = gr.normal(0, 0.25); off = gr.normal(0, 0.03, 2)
            d = np.array([math.cos(a), 0, math.sin(a)]); l_ = np.array([-math.sin(a), 0, math.cos(a)]) * lean
            k0 = len(Pp)
            for j in range(5):
                t_ = j / 4
                c_ = np.array([off[0], 0, off[1]]) + np.array([0, hgt * t_, 0]) + l_ * hgt * t_ * t_
                Pp += [c_ - d * wid / 2, c_ + d * wid / 2]
                UVp += [[u0, v1 - (v1 - v0) * t_], [u1, v1 - (v1 - v0) * t_]]
            for j in range(4):
                b0 = k0 + 2 * j
                Tt += [[b0, b0 + 1, b0 + 2], [b0 + 1, b0 + 3, b0 + 2]]
        Pp = np.array(Pp); Tt = np.array(Tt)
        nm = f'tuft_{fs_["set"]}_{v}'
        write_geo(nm, Pp, smooth_normals(Pp, Tt), np.array(UVp), Tt)
        tufts.append((nm, f'grass_{fs_["set"]}'))
gbk = {}
cx, cz, cr = W.CLEARING
for _ in range(int(2600 * (1 if not LITE else 0.3))):
    rr = cr * 1.3 * math.sqrt(gr.uniform()); a = gr.uniform(0, 2 * math.pi)
    x, z = cx + rr * math.cos(a), cz + rr * math.sin(a)
    if z > -6.0 or gr.uniform() > np.clip((-6.0 - z) / 3.0, 0, 1) * (1.0 if rr < cr else 0.5): continue
    t_ = tufts[gr.integers(len(tufts))]
    sc = gr.uniform(0.15, 0.42) * (1.0 if rr < cr else 0.7)
    gbk.setdefault(t_, ([], [], []))
    gbk[t_][0].append([x, W.height(x, z) - 0.01, z]); gbk[t_][1].append(qaxis([0, 1, 0], gr.uniform(0, 6.3))); gbk[t_][2].append([sc] * 3)
for (nm, mat), (T_, R_, S_) in gbk.items(): instances(f'ig_{nm}', nm, mat, T_, R_, S_)

# dew: glassy water beads (flattened spheres)
seg = 12
lat = np.linspace(0, math.pi, seg // 2 + 1); lon = np.linspace(0, 2 * math.pi, seg + 1)
LA, LO = np.meshgrid(lat, lon, indexing='ij')
P = np.c_[(np.sin(LA) * np.cos(LO)).ravel(), np.cos(LA).ravel(), (np.sin(LA) * np.sin(LO)).ravel()]
T = grid_tris(seg + 1, seg // 2 + 1)
Nn = P.copy()
if np.dot(np.cross(P[T[5, 1]] - P[T[5, 0]], P[T[5, 2]] - P[T[5, 0]]), P[T[5, 0]]) < 0: T = T[:, [0, 2, 1]]
write_geo('dewdrop', P, Nn, np.zeros((len(P), 2)), T)
M['water'] = {'inputs': {'base_weight': 0.0, 'transmission_weight': 1.0, 'specular_ior': 1.33, 'specular_roughness': 0.02}}
instances('dew', 'dewdrop', 'water', [d[0] for d in dew], [d[1] for d in dew], [[d[2], d[2] * 0.62, d[2]] for d in dew])
print('dew', len(dew))

# moss cushions and a few leaves on the log, where the camera climbs and sits
Nl = np.fromfile(GEO / 'log_m0_nrm.bin', np.float32).reshape(-1, 3).astype(float)
Nw = np.c_[Nl[:, 0] * c + Nl[:, 2] * s_, Nl[:, 1], -Nl[:, 0] * s_ + Nl[:, 2] * c]
lr = np.random.default_rng(21)
cand = np.nonzero((Nw[:, 1] > 0.55) & (np.abs(Pw[:, 0] - CAMX) < 0.9) & (Pw[:, 1] > log_y + 0.12))[0]
def on_log(name, n, srange, sink=0.25):
    parts, man = scan(name)
    T, R, S = [], [], []
    for k in lr.choice(cand, n, replace=False):
        sc = lr.uniform(*srange)
        q = qmul(q_to_up(Nw[k] * 0.7 + np.array([0, 0.3, 0])), qaxis([0, 1, 0], lr.uniform(0, 6.3)))
        T.append(Pw[k] - Nw[k] * sink * man['size'][1] * sc); R.append(q); S.append([sc] * 3)
    for j, q in enumerate(parts): instances(f'{name}_log_{j}', q, q, T, R, S)
on_log('applemoss', 26, (1.2, 2.2)); on_log('rosemoss', 10, (0.8, 1.2)); on_log('mossclump', 12, (0.5, 0.9), 0.35)
for k in lr.choice(cand, 50, replace=False):
    g = dry[lr.choice(len(dry), p=dry_p)]
    q = qmul(q_to_up(Nw[k]), qaxis([0, 1, 0], lr.uniform(0, 6.3)))
    key = (g[0], 'leaf_' + g[1]); buckets.setdefault(key, ([], [], []))
    # (appended before the instancing loop below runs? no: buckets were already emitted; collect separately)
    LOGLEAVES.append((g[0], 'leaf_' + g[1], Pw[k] + Nw[k] * 0.003, q, lr.uniform(0.05, 0.09)))
lb = {}
for gname, mat, p, q, sc in LOGLEAVES:
    lb.setdefault((gname, mat), ([], [], [])); b = lb[(gname, mat)]; b[0].append(p); b[1].append(q); b[2].append([sc] * 3)
for (gname, mat), (T, R, S) in lb.items(): instances(f'il_{gname}_{mat}', gname, mat, T, R, S)

# ------------------------------------------------------------------ floor dressing for the high views
br_ = np.random.default_rng(41)
base_moss, base_roots = [], []
for (x, z, th, *_rest) in trees:
    for _ in range(br_.integers(3, 7)):
        a_ = br_.uniform(0, 2 * math.pi); rr = 0.28 * th + br_.uniform(0.0, 0.25)
        base_moss.append((x + rr * math.cos(a_), z + rr * math.sin(a_), br_.uniform(0, 6.3), br_.uniform(1.0, 2.4), 0.35, 0.8))
    if br_.random() < 0.6:
        base_roots.append((x, z, br_.uniform(0, 6.3), 0.45 * th + 0.15, 0.55, 0.4))
place('mossclump', base_moss, tag='base')
place('pineroots', base_roots, tag='base')
DR = (-12.0, 9.0, -16.0, 5.0)   # area the climb and the limb look down on
def rnd(n, s0, s1, sink, conf, clear=0.0):
    out = []
    while len(out) < n:
        x, z = br_.uniform(DR[0], DR[1]), br_.uniform(DR[2], DR[3])
        if np.hypot(x - TR.HERO_C[0], z - TR.HERO_C[1]) < 0.9: continue
        if (x - lx) ** 2 / 2.2 ** 2 + (z - lz) ** 2 / 0.6 ** 2 < 1: continue
        out.append((x, z, br_.uniform(0, 6.3), br_.uniform(s0, s1), sink, conf))
    return out
place('fern', rnd(55, 0.35, 0.8, 0.05, 0.3), tag='dr', clear=0.35)
place('sapling', rnd(10, 0.6, 1.1, 0.0, 0.2), tag='dr', clear=0.5)
place('deadtrunk', rnd(8, 0.6, 1.3, 0.15, 0.6), tag='dr', clear=0.6)
place('twigs', rnd(70, 0.5, 1.2, 0.3, 1), tag='dr', clear=0.25)
place('mossclump', rnd(25, 1.5, 3.0, 0.4, 1), tag='dr', clear=0.3)
place('rockmoss1', rnd(4, 0.2, 0.35, 0.25, 0.4), tag='dr', clear=0.6)

# ------------------------------------------------------------------ hero props along the run (positions chosen against the camera path)
place('gymno', [(-0.07, -1.47, 0.6, 1.6, 0.42, 0.8)])                      # left look at 1.5-2.0 s
place('stone2', [(-0.95, -1.85, 1.1, 1.0, 0.3), (2.6, -6.6, 0.3, 1.4, 0.3)])
place('acorn', [(0.22, -0.55, 0.3, 1.0, 0.25, 1), (0.31, -0.62, 2.1, 0.95, 0.3, 1), (-0.12, -1.75, 1.0, 1.05, 0.25, 1),
                (0.05, -2.95, 2.6, 1.0, 0.3, 1), (-0.22, -0.3, 0.2, 0.9, 0.25, 1), (0.42, -3.9, 1.7, 1.0, 0.3, 1),
                *[(rng.uniform(-1.5, 1.5), rng.uniform(-5, 1), rng.uniform(0, 6.3), rng.uniform(0.85, 1.1), 0.3, 1) for _ in range(30)]])
place('acorns', [(-0.28, -0.85, 0.8, 1.0, 0.2, 1), (0.18, -2.15, 2.2, 1.0, 0.2, 1),
                 *[(rng.uniform(-2, 2), rng.uniform(-5.5, 1), rng.uniform(0, 6.3), 1.0, 0.2, 1) for _ in range(12)]])
place('cone', [(0.35, -1.0, 0.4, 1.0, 0.2, 1), *[(rng.uniform(-3, 3), rng.uniform(-6.5, 1.5), rng.uniform(0, 6.3), rng.uniform(0.8, 1.2), 0.2, 1) for _ in range(14)]])
place('mcone', [(-0.33, -0.95, 1.0, 1.0, 0.2, 1), (0.6, -4.3, 0.2, 1.1, 0.2, 1)])
place('mush', [(0.40, -2.80, 0.4, 1.7, 0.3, 0.8)])                         # right look at 3.4-4.2 s, beside the big trunk
place('applemoss', [(-0.13, -3.66, 0.5, 1.9, 0.25, 1), (0.21, -3.95, 2.0, 1.5, 0.25, 1)])  # peek down at 5.1-5.7 s
place('rosemoss', [(-0.32, -3.95, 1.2, 1.2, 0.25, 1)])
place('mossclump', [(0.33, -3.4, 2.0, 1.0, 0.3, 1), (-0.6, -4.6, 0.7, 1.4, 0.3, 1), (1.0, -4.75, 2.9, 1.2, 0.3, 1)])
place('bolete', [(0.38, -4.35, 2.4, 1.0, 0.3, 0.8)])
place('twigs', [(-0.45, -0.4, 0.3, 0.32, 0.3, 1), (0.6, -1.9, 1.9, 0.25, 0.3, 1), (-0.5, -3.1, 2.7, 0.3, 0.3, 1),
                *[(rng.uniform(-4, 4), rng.uniform(-8, 2), rng.uniform(0, 6.3), rng.uniform(0.25, 0.5), 0.3, 1) for _ in range(25)]], clear=0.15)
place('pineroots', [(-1.6, -2.9, 0.5, 0.6, 0.6, 0.5)])
# undergrowth and the clearing beyond the log
place('fern', [(-1.6, -2.6, 0.3, 0.55, 0.05, 0.3), (2.0, -1.0, 1.4, 0.5, 0.05, 0.3), (-1.9, -6.8, 2.2, 0.7, 0.05, 0.3),
               (2.4, -8.5, 0.1, 0.7, 0.05, 0.3), (-2.8, -10.5, 1.9, 0.75, 0.05, 0.3), (3.6, -12.5, 0.8, 0.8, 0.05, 0.3),
               *[(rng.uniform(-14, 14), rng.uniform(-26, 6), rng.uniform(0, 6.3), rng.uniform(0.5, 0.9), 0.05, 0.3) for _ in range(70)]], clear=0.35)
place('sapling', [(-1.8, -13.0, 0.6, 1.0, 0.0, 0.2), (3.2, -16.5, 2.0, 1.2, 0.0, 0.2), (-4.5, -9.0, 1.1, 1.1, 0.0, 0.2)])
place('pstump1', [(3.1, -10.4, 0.7, 0.55, 0.15, 0.3), (-6.0, -4.0, 2.0, 0.6, 0.15, 0.3)])
place('pstump2', [(-2.6, -15.8, 2.6, 0.6, 0.15, 0.3)])
place('stump_n', [(-2.4, -1.2, 0.9, 1.0, 0.1, 0.3)])
place('stone1', [(1.2, -0.3, 2.0, 1.0, 0.3), (-3.2, -8.0, 0.5, 1.6, 0.3)])
place('deadtrunk2', [(-3.4, -4.2, 0.9, 1.0, 0.2, 0.3), (5.5, -12.0, 2.5, 1.2, 0.2, 0.3)])
place('deadtrunk', [(2.5, -2.4, 1.2, 0.9, 0.15, 0.6), (-1.5, -18.0, 0.4, 1.4, 0.15, 0.5)])
place('rockmoss1', [(4.2, -6.0, 0.4, 0.35, 0.25, 0.4)])

# ------------------------------------------------------------------ compositor: bloom, lens vignette and edge fringing, grain
def bloom_chain(levels=6, threshold=1.0, strength=0.10):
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
struct Inputs { Image source; float vignette = 0.32; float fringe = 1.6; float grain = 0.006; };
float hash(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float4 composite(CompositeContext c, Inputs i) {
    float2 d = c.uv - 0.5;
    float r = length(d * float2(1.0, 0.5625)) / 0.5737;        // 1 at the frame corner
    float2 dir = normalize(d + 1e-6);
    float k = i.fringe * r * r;                                 // lateral colour, pixels, grows to the edge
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

shutil.copytree(Path(__file__).resolve().parent / 'shaders', HERE / 'shaders', dirs_exist_ok=True)
out = HERE / ('scene_lite.json' if LITE else 'scene.json')
out.write_text(json.dumps(scene))
print('wrote', out.name, 'nodes', len(N), 'instances', STATS['instances'], 'tris (unique)', STATS['tris'])
