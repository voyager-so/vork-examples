#!/usr/bin/env python3
"""Generate one of the three macro scenes and its mesh buffers.

Use python scene/gen.py SHOT [key=value ...] after scene/prep.py.
Distances are authored in metres and written at ten scene units per metre.
"""
import json
import math
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image

SOURCE = Path(__file__).resolve().parent
HERE = SOURCE.parent / 'generated'
GEO = HERE / 'geo'
S = 10.0
# Vork 0.6.3 requires focus beyond the focal length. Scale the emitted lens,
# sensor width and f-number together to preserve framing and aperture radius.
CAMERA_CALIBRATION_SCALE = 0.25
if len(sys.argv) < 2 or sys.argv[1] not in ('spider', 'bee', 'beetle'):
    sys.exit('Usage: python scene/gen.py {spider|bee|beetle} [key=value ...]')
SHOT = sys.argv[1]
OPT = dict(a.split('=', 1) for a in sys.argv[2:])
def opt(k, d): return type(d)(OPT.get(k, d))
RES = (1920, 1080)
FPS = 24
DUR = opt('frames', 1) / FPS     # clip shots: frames=104
OUT = OPT.get('out', SHOT)
if Path(OUT).name != OUT or OUT in ('', '.', '..'):
    sys.exit('out must be a scene name without a directory')
GD = f'geo/{OUT}'          # generated buffers per scene file
(HERE / GD).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(opt('seed', 5))

scene = {'version': 2,
         'composition': {'space': '3d', 'view': {'program': 'std/agx', 'inputs': {'exposure': opt('exposure', 0.0), 'look': 'medium_high_contrast'}}},
         'render': {'resolution': list(RES), 'fps': FPS, 'duration': DUR, 'camera': 'cam', 'background': 'environment'},
         'buffers': {}, 'geometry': {}, 'images': {}, 'materials': {}, 'nodes': [], 'animation': []}
B, G, I, M, N = (scene[k] for k in ('buffers', 'geometry', 'images', 'materials', 'nodes'))
STATS = {'instances': 0, 'tris': 0}
RECTS = json.loads((GEO / 'rects.json').read_text())


def f3(v): return [float(x) for x in v]


def img(name, file, cs='sRGB'):
    if name not in I:
        I[name] = {'file': file} if cs == 'sRGB' else {'file': file, 'color_space': cs}
    return {'image': name}


def write_geo(name, P, Nn, UV, idx, scale=S):
    for key, arr, typ in (('POSITION', np.asarray(P) * scale, 'vec3'), ('NORMAL', Nn, 'vec3'), ('TEXCOORD_0', UV, 'vec2')):
        f = f'{GD}/{name}_{key.lower()}.bin'; np.asarray(arr, np.float32).tofile(HERE / f)
        B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
    f = f'{GD}/{name}_idx.bin'; np.asarray(idx, np.uint32).reshape(-1).tofile(HERE / f)
    B[f'{name}_idx'] = {'file': f, 'type': 'u32', 'count': int(np.asarray(idx).size)}
    G[name] = {'attributes': {'POSITION': f'{name}_POSITION', 'NORMAL': f'{name}_NORMAL', 'TEXCOORD_0': f'{name}_TEXCOORD_0'}, 'indices': f'{name}_idx'}
    STATS['tris'] += int(np.asarray(idx).size // 3)
    return name


def write_curves(name, pts, widths, counts):
    """pts real metres (n,3), widths real metres (n,), counts per curve"""
    for key, arr, typ in (('pos', np.asarray(pts) * S, 'vec3'), ('w', np.asarray(widths) * S, 'f32'), ('n', counts, 'u32')):
        f = f'{GD}/{name}_{key}.bin'; np.asarray(arr, np.uint32 if typ == 'u32' else np.float32).tofile(HERE / f)
        B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
    G[name] = {'topology': 'curves', 'attributes': {'POSITION': f'{name}_pos'}, 'widths': f'{name}_w', 'curve_vertex_counts': f'{name}_n'}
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


def look_quat(eye, target, roll=0.0):
    """rotation taking local -Z to (target - eye), local +Y as close to world up as possible"""
    f = np.asarray(target, float) - np.asarray(eye, float); f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    Rm = np.stack([r, u, -f], 1)       # columns: local x, y, z in world
    t = np.trace(Rm)
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [(Rm[2, 1] - Rm[1, 2]) / s, (Rm[0, 2] - Rm[2, 0]) / s, (Rm[1, 0] - Rm[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(Rm))); j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + Rm[i, i] - Rm[j, j] - Rm[k, k]) * 2
        q = [0, 0, 0, (Rm[k, j] - Rm[j, k]) / s]; q[i] = s / 4; q[j] = (Rm[j, i] + Rm[i, j]) / s; q[k] = (Rm[k, i] + Rm[i, k]) / s
    q = np.array(q)
    if roll: q = qmul(q, qaxis([0, 0, 1], roll))
    return q / np.linalg.norm(q)


def instances(node_name, geom, mat, T, R, Sc):
    """T in real metres, Sc in real units (both scaled by S here)."""
    T = np.asarray(T, np.float32) * S; R = np.asarray(R, np.float32); Sc = np.asarray(Sc, np.float32) * S
    if len(T) == 0: return
    attrs = {}
    for key, arr, typ in (('TRANSLATION', T, 'vec3'), ('ROTATION', R, 'vec4'), ('SCALE', Sc, 'vec3')):
        f = f'{GD}/i_{node_name}_{key.lower()}.bin'; arr.tofile(HERE / f)
        B[f'i_{node_name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
        attrs[key] = f'i_{node_name}_{key}'
    N.append({'type': 'mesh', 'name': node_name, 'geometry': geom, 'materials': [mat], 'instances': {'attributes': attrs}})
    STATS['instances'] += len(T)


# ================================================================== shared pieces
def cam_state(target, az_deg, el_deg, frame_w, fstop, focus_target=None, lens=100.0):
    """A 100 mm macro with a 36 mm sensor.
    frame_w = real width (m) of the field at the target; std/camera frames like a pinhole, so the subject distance is
    frame_w * lens / sensor. fstop is the real-world f-number: a real macro's DOF ~ 2Nc(1+m)/m^2, a pinhole lens's
    2Nc/m^2, so the camera gets N(1+m)."""
    m = 0.036 / frame_w
    d = frame_w * lens / 36.0
    az, el = math.radians(az_deg), math.radians(el_deg)
    dirn = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    eye = np.asarray(target, float) + dirn * d
    ft = np.asarray(focus_target if focus_target is not None else target, float)
    fwd = (np.asarray(target) - eye); fwd /= np.linalg.norm(fwd)
    fd = float(np.dot(ft - eye, fwd))
    return eye, look_quat(eye, target), fd, fstop * (1 + m), m


def camera(target, az_deg, el_deg, frame_w, fstop, focus_target=None, lens=100.0, roll=0.0, shift=(0, 0)):
    eye, q, fd, n, m = cam_state(target, az_deg, el_deg, frame_w, fstop, focus_target, lens)
    optics_scale = S * CAMERA_CALIBRATION_SCALE
    M['lens'] = {'program': 'std/camera', 'inputs': {'lens': lens * optics_scale, 'sensor_width': 36.0 * optics_scale, 'use_dof': True,
                                                     'focus_distance': fd * S, 'aperture_fstop': float(n * CAMERA_CALIBRATION_SCALE),
                                                     'aperture_blades': 9, 'aperture_rotation': 0.2,
                                                     'clip_start': 0.004 * S, 'clip_end': 100.0, 'shift': list(shift)}}
    N.append({'type': 'camera', 'name': 'cam', 'translation': f3(eye * S), 'rotation': f3(q), 'material': 'lens'})
    return eye, fd, m


def smoother(u): u = min(max(u, 0.0), 1.0); return u * u * u * (u * (6 * u - 15) + 10)


def interp_keys(keys, t):
    """keys: [(t, {name: value})]; eased (smootherstep) interpolation per segment; values are floats or arrays"""
    if t <= keys[0][0]: return dict(keys[0][1])
    for (ta, a), (tb, b) in zip(keys[:-1], keys[1:]):
        if ta <= t <= tb:
            u = smoother((t - ta) / (tb - ta)) if tb > ta else 1.0
            return {k: np.asarray(a[k], float) + (np.asarray(b[k], float) - np.asarray(a[k], float)) * u for k in a}
    return dict(keys[-1][1])


def camera_anim(keys, focus_keys=None, lens=100.0, shake=0.0):
    """keys: [(t, {target, az, el, fw, f})]; focus_keys: [(t, {focus: point})] eased separately (rack focus).
    Writes the camera, its per-frame translation/rotation tracks and lens focus/f-stop tracks. shake: a slow handheld
    float in degrees (a slider rig: tiny)."""
    nfr = int(round(DUR * FPS))
    ts = [k / FPS for k in range(nfr + 1)]
    rs = np.random.default_rng(11)
    def drift(n, a, k=0.97):
        v = np.zeros(n)
        for i in range(1, n): v[i] = v[i - 1] * k + rs.normal(0, a)
        return v
    dy, dp = drift(len(ts), shake * 0.15), drift(len(ts), shake * 0.15)
    tr, rot, fdk, fsk = [], [], [], []
    for i, t in enumerate(ts):
        c = interp_keys(keys, t)
        foc = interp_keys(focus_keys, t)['focus'] if focus_keys else None
        eye, q, fd, n, m = cam_state(c['target'], float(c['az']) + dy[i], float(c['el']) + dp[i], float(c['fw']), float(c['f']), foc, lens)
        if rot and np.dot(q, rot[-1]) < 0: q = -q
        tr.append([t, f3(eye * S)]); rot.append(q); fdk.append([t, fd * S])
        fsk.append([t, float(n * CAMERA_CALIBRATION_SCALE)])
    optics_scale = S * CAMERA_CALIBRATION_SCALE
    M['lens'] = {'program': 'std/camera', 'inputs': {'lens': lens * optics_scale, 'sensor_width': 36.0 * optics_scale, 'use_dof': True,
                                                     'focus_distance': fdk[0][1], 'aperture_fstop': fsk[0][1],
                                                     'aperture_blades': 9, 'aperture_rotation': 0.2,
                                                     'clip_start': 0.004 * S, 'clip_end': 100.0}}
    N.append({'type': 'camera', 'name': 'cam', 'translation': tr[0][1], 'rotation': f3(rot[0]), 'material': 'lens'})
    trk = []
    if opt('poseanim', 1): trk += [{'path': ['nodes', 'cam', 'translation'], 'keys': tr},
                                   {'path': ['nodes', 'cam', 'rotation'], 'keys': [[t, f3(q)] for (t, _), q in zip(tr, rot)]}]
    if opt('lensanim', 1) and opt('focusanim', 1): trk += [{'path': ['materials', 'lens', 'inputs', 'focus_distance'], 'keys': fdk}]
    if opt('lensanim', 1) and opt('fstopanim', 1): trk += [{'path': ['materials', 'lens', 'inputs', 'aperture_fstop'], 'keys': fsk}]
    if trk: scene['animation'].append({'tracks': trk})


def sway(nodes, amp_deg, period, pivot=(0, 0, 0), axis=(0.3, 0, 1.0)):
    """a breeze: rotate the named nodes together about pivot (real m) by a slow, slightly irregular angle.
    nodes: [(name, base_translation_real, base_quat)]"""
    nfr = int(round(DUR * FPS))
    ts = [k / FPS for k in range(0, nfr + 1, 2)]
    tracks = []
    pv = np.asarray(pivot, float)
    for name, t0, q0 in nodes:
        tk, rk = [], []
        for t in ts:
            a = math.radians(amp_deg) * (math.sin(2 * math.pi * t / period) + 0.35 * math.sin(2 * math.pi * t / (period * 0.43) + 1.3))
            qs = qaxis(axis, a)
            tk.append([t, f3((pv + qrot(qs, np.asarray(t0, float) - pv)) * S)]); rk.append([t, f3(qmul(qs, q0))])
        tracks += [{'path': ['nodes', name, 'translation'], 'keys': tk}, {'path': ['nodes', name, 'rotation'], 'keys': rk}]
    scene['animation'].append({'tracks': tracks})


def environment(file, energy, yaw_deg=0.0):
    I['environment_image'] = {'file': file, 'color_space': 'Linear Rec.709', 'wrap_t': 'clamp_to_edge'}
    M['environment_radiance'] = {'program': 'std/environment_image', 'inputs': {'image': {'image': 'environment_image'}}}
    N.append({'type': 'light', 'shape': 'environment', 'name': 'sky', 'material': 'environment_radiance', 'energy': energy,
              'rotation': f3(qaxis([0, 1, 0], math.radians(yaw_deg)))})


def sun(az_deg, el_deg, energy, color=(1.0, 0.9, 0.78), angle_deg=1.0, name='sun'):
    """az: direction the light comes FROM, measured from +z toward +x"""
    az, el = math.radians(az_deg), math.radians(el_deg)
    frm = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    N.append({'type': 'light', 'shape': 'sun', 'name': name, 'angle': math.radians(angle_deg), 'color': list(color), 'energy': energy,
              'rotation': f3(look_quat(frm, [0, 0, 0]))})


def softbox(name, pos, target, size, energy, color=(1, 1, 1), size_y=None, visible=False):
    n = {'type': 'light', 'shape': 'rectangle', 'name': name, 'size': size * S, 'energy': energy, 'color': list(color),
         'translation': f3(np.asarray(pos) * S), 'rotation': f3(look_quat(pos, target)), 'visible_camera': visible}
    if size_y: n['size_y'] = size_y * S
    N.append(n)


def leafmat(name, k, wet=False, sss=0.6, tint=None):
    inp = {'base_color': img(f'{k}_c', f'tex/{k}_col.jpg'), 'geometry_opacity': img(f'{k}_o', f'tex/{k}_op.png', 'Non-Color'), 'alpha_cutoff': 0.5,
           'geometry_normal': img(f'{k}_n', f'tex/{k}_nrm.jpg', 'Non-Color'), 'specular_roughness': 0.38,
           'geometry_thin_walled': True, 'subsurface_weight': sss, 'subsurface_color': {'image': f'{k}_c'}, 'specular_weight': 0.6,
           'subsurface_scatter_anisotropy': 0.3}
    if (HERE / f'tex/{k}_rough.jpg').exists(): inp['specular_roughness'] = img(f'{k}_r', f'tex/{k}_rough.jpg', 'Non-Color')
    if wet: inp.update({'coat_weight': 0.5, 'coat_roughness': 0.12, 'coat_ior': 1.4})
    M[name] = {'inputs': inp}
    return name


def leaf_mesh(name, k, rect_i, L, height_fn, nu=80, nv=140, flip=False):
    """a leaf card from atlas k, rect rect_i: length L along local +z (tip at +z), width from the atlas aspect.
    height_fn(x, z) -> y (real m). Returns P, Nn, UV, T, (x,z grid) and the opacity sampler."""
    u0, v0, u1, v1 = RECTS[k][rect_i]
    op = np.asarray(Image.open(HERE / f'tex/{k}_op.png').convert('L'), np.float32) / 255
    oh, ow = op.shape
    W = L * (u1 - u0) / (v1 - v0) * (ow / oh)
    a = np.linspace(-0.5, 0.5, nu); b = np.linspace(-0.5, 0.5, nv)
    A_, B_ = np.meshgrid(a, b)
    X = A_ * W; Z = B_ * L
    Y = height_fn(X, Z)
    U = u0 + (A_ + 0.5) * (u1 - u0)
    V = v0 + (0.5 - B_) * (v1 - v0)       # tip (z = +L/2) is at v0 (top of atlas)
    if flip: U = u1 - (A_ + 0.5) * (u1 - u0)
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    UV = np.c_[U.ravel(), V.ravel()]
    T = grid_tris(nu, nv)
    Nn = smooth_normals(P, T)
    if Nn[:, 1].mean() < 0: T = T[:, [0, 2, 1]]; Nn = -Nn
    def alpha(u, v): return op[np.clip((v * oh).astype(int), 0, oh - 1), np.clip((u * ow).astype(int), 0, ow - 1)]
    return P, Nn, UV, T, W, alpha


DEW_GEO = None
def dew_geo():
    global DEW_GEO
    if DEW_GEO: return DEW_GEO
    seg = 24
    lat = np.linspace(0, math.pi, seg // 2 + 1); lon = np.linspace(0, 2 * math.pi, seg + 1)
    LA, LO = np.meshgrid(lat, lon, indexing='ij')
    P = np.c_[(np.sin(LA) * np.cos(LO)).ravel(), np.cos(LA).ravel(), (np.sin(LA) * np.sin(LO)).ravel()]
    T = grid_tris(seg + 1, seg // 2 + 1)
    if np.dot(np.cross(P[T[5, 1]] - P[T[5, 0]], P[T[5, 2]] - P[T[5, 0]]), P[T[5, 0]]) < 0: T = T[:, [0, 2, 1]]
    write_geo('dewdrop', P, P.copy(), np.zeros((len(P), 2)), T, scale=1.0)
    M['water'] = {'inputs': {'base_weight': 0.0, 'transmission_weight': 1.0, 'specular_ior': 1.333, 'specular_roughness': 0.0}}
    DEW_GEO = 'dewdrop'
    return DEW_GEO


def dew_on_surface(P, Nn, UV, alpha, n, rmin, rmax, big_frac=0.08, keep=None, squash=0.78):
    out = []
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        i = rng.integers(len(P))
        if alpha(np.array([UV[i, 0]]), np.array([UV[i, 1]]))[0] < 0.9: continue
        if keep is not None and not keep(P[i]): continue
        r = math.exp(rng.uniform(math.log(rmin), math.log(rmax)))
        if rng.random() < big_frac: r *= 2.5
        out.append((P[i] + Nn[i] * r * squash * 0.55, q_to_up(Nn[i]), r, squash))
    return out


def place_dew(name, drops):
    g = dew_geo()
    instances(name, g, 'water', [d[0] for d in drops], [d[1] for d in drops], [[d[2], d[2] * d[3], d[2]] for d in drops])


def scan_parts(name):
    man = json.loads((GEO / f'{name}.json').read_text())
    out = []
    for p in man['parts']:
        q = p['part']; nv, nt = p['verts'], p['tris']
        for a, key, t, cnt in (('pos', 'POSITION', 'vec3', nv), ('nrm', 'NORMAL', 'vec3', nv), ('uv', 'TEXCOORD_0', 'vec2', nv)):
            B[f'{q}_{key}'] = {'file': f'geo/{q}_{a}.bin', 'type': t, 'count': cnt}
        B[f'{q}_idx'] = {'file': f'geo/{q}_idx.bin', 'type': 'u32', 'count': nt * 3}
        G[q] = {'attributes': {'POSITION': f'{q}_POSITION', 'NORMAL': f'{q}_NORMAL', 'TEXCOORD_0': f'{q}_TEXCOORD_0'}, 'indices': f'{q}_idx'}
        STATS['tris'] += nt
        out.append((q, p))
    return out, man


def bg_leaves(n, box, keys, wet_frac=0.4, scale=(0.03, 0.07), dew_n=12, avoid=None):
    """scatter leaf cards in box ((x0,x1),(y0,y1),(z0,z1)) as out-of-focus bokeh, some with dew"""
    geos = []
    for k in keys:
        for ri in range(len(RECTS[k])):
            for vi in range(2):
                cup = 0.08 + 0.1 * vi
                def hf(X, Z, cup=cup): return cup * X * X / 0.05 + 0.04 * Z * Z / 0.05
                P, Nn, UV, T, W, alpha = leaf_mesh(f'bg_{k}_{ri}_{vi}', k, ri, 1.0, hf, nu=10, nv=16)
                write_geo(f'bg_{k}_{ri}_{vi}', P, Nn, UV, T, scale=1.0)
                geos.append((f'bg_{k}_{ri}_{vi}', k, P, Nn, UV, alpha))
    bk = {}; drops = []
    for _ in range(n):
        x, y, z = (rng.uniform(*box[0]), rng.uniform(*box[1]), rng.uniform(*box[2]))
        if avoid and avoid(x, y, z): continue
        g = geos[rng.integers(len(geos))]
        L = rng.uniform(*scale)
        q = qmul(qaxis([0, 1, 0], rng.uniform(0, 6.3)), qaxis([1, 0, 0], rng.normal(-0.3, 0.5)))
        bk.setdefault(g[0], (g[1], [], [], [])); b = bk[g[0]]
        b[1].append([x, y, z]); b[2].append(q); b[3].append([L, L, L])
        if rng.random() < wet_frac:
            for _ in range(dew_n):
                i = rng.integers(len(g[2]))
                if g[5](np.array([g[4][i, 0]]), np.array([g[4][i, 1]]))[0] < 0.9: continue
                r = rng.uniform(0.0004, 0.0016)
                p = np.array([x, y, z]) + qrot(q, g[2][i] * L) + qrot(q, g[3][i]) * r * 0.4
                drops.append((p, q_to_up(qrot(q, g[3][i])), r, 0.8))
    for gname, (k, T_, R_, S_) in bk.items():
        mat = leafmat(f'bgleaf_{k}', k, wet=True)
        instances(f'i_{gname}', gname, mat, T_, R_, S_)
    if drops: place_dew('bgdew', drops)


def stem(name, path, radius, mat, seg=12):
    path = np.asarray(path, float); n = len(path)
    tang = np.gradient(path, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([1.0, 0, 0]) if abs(tang[0, 0]) < 0.9 else np.array([0, 0, 1.0])
    nrm = np.cross(tang[0], ref); nrm /= np.linalg.norm(nrm)
    Pp, Np, UV = [], [], []
    rad = np.broadcast_to(radius, (n,))
    for i in range(n):
        nrm = nrm - tang[i] * np.dot(nrm, tang[i]); nrm /= np.linalg.norm(nrm)
        bi = np.cross(tang[i], nrm)
        for k in range(seg + 1):
            a = 2 * math.pi * k / seg; d = nrm * math.cos(a) + bi * math.sin(a)
            Pp.append(path[i] + d * rad[i]); Np.append(d); UV.append([k / seg, i / (n - 1)])
    T = grid_tris(seg + 1, n)
    P = np.array(Pp); Nn = np.array(Np)
    if np.dot(np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]]), Nn[T[0, 0]]) < 0: T = T[:, [0, 2, 1]]
    write_geo(name, P, Nn, np.array(UV), T)
    N.append({'type': 'mesh', 'name': name, 'geometry': name, 'materials': [mat]})


def compositor(bloom=0.10):
    def bloom_chain(levels=6, threshold=1.0, strength=bloom):
        st = [{'name': 'orig', 'material': {'program': 'copy_color',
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
    scene['programs'] = {
        'copy_color': {'file': 'shaders/copy.slang'},
        'macro_grade': {'file': 'shaders/grade.slang'},
    }
    scene['composition']['compositor'] = bloom_chain() + [{'name': 'grade', 'material': {'program': 'macro_grade', 'inputs': {'source': {'step': 'bloomed'}}}}]


# ================================================================== shot: jewel beetle on a dewy leaf
def shot_beetle():
    # hero leaf: ambientCG Leaf001, 9 cm, midrib along z, tip toward the camera drooping out of focus
    L = 0.095
    def hf(X, Z):
        fold = 0.07 * np.sqrt(X * X + 0.002 ** 2)                    # V along the midrib
        arch = -0.9 * (Z / L) ** 2 * 0.012
        droop = -np.clip((Z - 0.022) / 0.02, 0, None) ** 2 * 0.006     # tip falls away
        ripple = 0.0004 * np.sin(X * 300 + Z * 120) * np.clip(np.abs(X) / 0.02, 0, 1)
        edge = 0.004 * np.clip((np.abs(X) - 0.012) / 0.014, 0, None) ** 2   # edges curl up a little
        return fold + arch + droop + ripple + edge
    P, Nn, UV, T, W, alpha = leaf_mesh('hero_leaf', 'leaf1', 0, L, hf, nu=160, nv=280)
    P[:, 2] -= 0.012                                                     # beetle sits on the upper middle
    write_geo('hero_leaf', P, Nn, UV, T)
    N.append({'type': 'mesh', 'name': 'hero_leaf', 'geometry': 'hero_leaf', 'materials': [leafmat('leaf_hero', 'leaf1', wet=True, sss=0.7)]})
    def leaf_y(x, z): return float(hf(np.array(x), np.array(z + 0.012)))

    yaw = math.radians(opt('yaw', -14.0))
    by = leaf_y(0.0, 0.0) + 0.0002
    # Carabus auronitens scan (DiNArDa, CC BY): untextured geometry; shell metallic green-gold with a thin film,
    # legs and antennae reddish brown
    parts, man = scan_parts('carabus')
    q, p = parts[0]
    Pb = np.fromfile(HERE / 'geo/carabus_m0_pos.bin', np.float32).reshape(-1, 3).astype(float) * 1000
    zb = np.arange(-14, 15, 1.0)
    ymax = np.array([Pb[np.abs(Pb[:, 2] - z) < 0.6, 1].max() if (np.abs(Pb[:, 2] - z) < 0.6).any() else 0 for z in zb])
    hw = []
    for z, ym in zip(zb, ymax):
        sl = Pb[(np.abs(Pb[:, 2] - z) < 0.6) & (Pb[:, 1] > 0.55 * ym)]
        hw.append(np.percentile(np.abs(sl[:, 0]), 95) if len(sl) else 0)
    hw = np.array(hw)
    ymv = np.interp(Pb[:, 2], zb, ymax); hwv = np.interp(Pb[:, 2], zb, hw)
    shell = ((Pb[:, 1] > 0.42 * ymv) & (np.abs(Pb[:, 0]) < hwv * 1.04) & (ymv > 2.6) & ~((Pb[:, 2] > 12.0) & (Pb[:, 1] < 2.4))).astype(float)
    rr = np.random.default_rng(2)
    t = np.clip((Pb[:, 2] + 8) / 20, 0, 1)
    green = np.c_[0.10 + 0.10 * t, 0.30 - 0.04 * t, np.full(len(t), 0.06)] * (1 + rr.normal(0, 0.04, (len(Pb), 1)))
    legs = np.array([0.16, 0.05, 0.02])
    tint = np.where(shell[:, None] > 0.5, green, legs)
    for nm, arr, typ in (('shell', shell, 'f32'), ('tint', tint, 'vec3')):
        f = f'{GD}/carabus_{nm}.bin'; np.asarray(arr, np.float32).tofile(HERE / f)
        B[f'carabus_{nm}'] = {'file': f, 'type': typ, 'count': int(len(arr))}
        G[q]['attributes'][nm] = f'carabus_{nm}'
    M['beetle'] = {'inputs': {'base_color': {'attribute': 'tint'}, 'base_metalness': {'attribute': 'shell'},
                              'specular_roughness': opt('rough', 0.30), 'thin_film_weight': opt('tf', 0.7), 'thin_film_thickness': opt('tft', 0.50),
                              'thin_film_ior': 1.56, 'coat_weight': opt('coat', 0.7), 'coat_roughness': 0.05, 'coat_ior': 1.52}}
    N.append({'type': 'mesh', 'name': 'beetle', 'geometry': q, 'materials': ['beetle'], 'translation': f3(np.array([0.0, by, 0.0]) * S),
              'rotation': f3(qaxis([0, 1, 0], yaw)), 'scale': [S, S, S]})

    # dew on the leaf, kept off the beetle's footprint
    def keep(pt):
        return not (abs(pt[0]) < 0.010 and -0.016 < pt[2] < 0.018)
    drops = dew_on_surface(P, Nn, UV, alpha, opt('dew', 260), 0.00012, 0.0006, big_frac=0.10, keep=keep)
    drops += [(np.array([0.0105, leaf_y(0.0105, 0.010) + 0.0011 * 0.78 * 0.55, 0.010]), q_to_up([0, 1, 0]), 0.0011, 0.78),
              (np.array([-0.0125, leaf_y(-0.0125, -0.004) + 0.0008 * 0.78 * 0.55, -0.004]), q_to_up([0, 1, 0]), 0.0008, 0.78)]
    place_dew('leafdew', drops)

    # background: leaves and stems far behind, all bokeh
    bg_leaves(opt('nbg', 140), ((-0.35, 0.35), (-0.25, 0.08), (-0.75, -0.10)), ['leaf1', 'leaf3', 'ls014', 'ls022', 'ls026'],
              scale=(0.05, 0.12), dew_n=18)
    M['stem'] = {'inputs': {'base_color': [0.05, 0.11, 0.02], 'specular_roughness': 0.6, 'specular_weight': 0.4, 'subsurface_weight': 0.4, 'subsurface_color': [0.1, 0.25, 0.03], 'subsurface_radius': 0.01}}
    stem('stem_main', [[0.0, -0.08, -0.062], [0.0, -0.03, -0.060], [0.0, hf(np.array(0.), np.array(-0.0475 + 0.012)) - 0.0005, -0.0585]], 0.0013, 'stem')
    for k in range(5):
        x0 = rng.uniform(-0.12, 0.12); z0 = rng.uniform(-0.45, -0.15)
        stem(f'stem_bg{k}', [[x0, -0.3, z0], [x0 + rng.normal(0, 0.02), -0.1, z0], [x0 + rng.normal(0, 0.04), 0.1, z0 + 0.02]], 0.0025, 'stem')

    # light: low sun behind-right (backlights the leaf and rims the shell), forest dome, a soft overcast key
    environment('env/forest_soft.hdr', opt('env', 0.9), opt('envyaw', 40.0))
    sun(opt('sunaz', 160.0), opt('sunel', 22.0), opt('sun', 5.0), color=(1.0, 0.86, 0.68), angle_deg=1.5)
    softbox('key', [-0.25, 0.30, 0.25], [0, 0.005, 0], 0.35, opt('key', 260.0), color=(0.95, 0.97, 1.0))
    softbox('fill', [0.30, 0.05, 0.20], [0, 0.005, 0], 0.30, opt('fill', 60.0), color=(1.0, 0.95, 0.9))

    head = np.array([0.0, by + 0.0040, 0.0105])
    head = np.array([head[0] * math.cos(yaw) + head[2] * math.sin(yaw), head[1], -head[0] * math.sin(yaw) + head[2] * math.cos(yaw)])
    tgt = np.array([0.0, by + 0.0035, 0.0005])
    if opt('clip', 0):
        # rack focus from a dew drop in the foreground to the beetle's head during a slow push along the leaf;
        # the leaf (with its dew and the beetle) sways a little in a breeze, pivoting at the stalk
        az0 = 24.0
        dirn = np.array([math.sin(math.radians(az0)), 0, math.cos(math.radians(az0))])
        dp = tgt + dirn * 0.017 + np.array([0.0035, 0, 0])
        rd = 0.0011
        dp[1] = leaf_y(dp[0], dp[2]) + rd * 0.78 * 0.55
        place_dew('herodrop', [(dp, q_to_up([0, 1, 0]), rd, 0.78)])
        camera_anim([(0.0, {'target': tgt, 'az': az0, 'el': 11.0, 'fw': 0.040, 'f': 8.0}),
                     (DUR, {'target': tgt, 'az': 16.0, 'el': 12.5, 'fw': 0.031, 'f': 8.0})],
                    [(0.0, {'focus': dp}), (1.1, {'focus': dp}), (2.6, {'focus': head}), (DUR, {'focus': head})])
        sway([('hero_leaf', np.zeros(3), np.array([0, 0, 0, 1.0])), ('leafdew', np.zeros(3), np.array([0, 0, 0, 1.0])),
              ('herodrop', np.zeros(3), np.array([0, 0, 0, 1.0])), ('beetle', np.array([0.0, by, 0.0]), qaxis([0, 1, 0], yaw))],
             0.45, 3.9, pivot=(0.0, leaf_y(0.0, -0.0475), -0.0475), axis=(1.0, 0, 0.2))
    else:
        camera(target=tgt, az_deg=opt('az', 18.0), el_deg=opt('el', 13.0), frame_w=opt('fw', 0.034), fstop=opt('f', 8.0), focus_target=head)
    compositor()



# ================================================================== shot: honey bee on a coneflower, backlit
def ramp_png(name, stops):
    """vertical ramp (v=0 top .. 1 bottom) from [(v, (r,g,b) linear)], written sRGB"""
    v = np.linspace(0, 1, 256)
    cols = np.stack([np.interp(v, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], -1)
    im = np.repeat(cols[:, None, :], 8, 1)
    Image.fromarray((np.clip(im, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(HERE / f'tex/{name}.png')
    return f'tex/{name}.png'


def wing_texture(name, hind=False):
    """bee wing: outline alpha, veins (colour and no transmission), u along the wing (root u=0), v across."""
    from PIL import ImageDraw
    Wt, Ht = 2048, 768
    u = np.linspace(0, 1, 400)
    if not hind:
        top = 0.62 + 0.20 * np.sin(np.pi * np.clip(u, 0, 1) ** 0.8) ** 0.7 - 0.05 * u          # leading edge
        bot = 0.50 - 0.40 * np.sin(np.pi * np.clip(u, 0, 1) ** 0.62) ** 0.9                     # trailing edge
    else:
        top = 0.58 + 0.12 * np.sin(np.pi * u ** 0.9) ** 0.8
        bot = 0.52 - 0.36 * np.sin(np.pi * u ** 0.7) ** 0.9
    poly = [(x * Wt, (1 - y) * Ht) for x, y in zip(u, top)] + [(x * Wt, (1 - y) * Ht) for x, y in zip(u[::-1], bot[::-1])]
    al = Image.new('L', (Wt, Ht), 0); ImageDraw.Draw(al).polygon(poly, fill=255)
    vein = Image.new('L', (Wt, Ht), 0); d = ImageDraw.Draw(vein)
    def P(x, y): return (x * Wt, (1 - y) * Ht)
    def ytop(x): return float(np.interp(x, u, top))
    def ybot(x): return float(np.interp(x, u, bot))
    d.line([P(x, ytop(x) - 0.012) for x in np.linspace(0.0, 0.70, 40)], fill=255, width=9)        # costa
    if not hind:
        d.line([P(0.0, 0.60), P(0.25, 0.70), P(0.55, 0.76), P(0.70, 0.78)], fill=255, width=7)     # subcosta/radius
        d.line([P(0.70, 0.78), P(0.88, 0.70), P(0.93, 0.62)], fill=255, width=5)                  # marginal cell
        d.line([P(0.55, 0.76), P(0.62, 0.62), P(0.93, 0.62)], fill=255, width=5)
        d.line([P(0.0, 0.52), P(0.3, 0.55), P(0.48, 0.50), P(0.62, 0.62)], fill=255, width=6)     # media
        d.line([P(0.48, 0.50), P(0.60, 0.42), P(0.78, 0.44), P(0.88, 0.52), P(0.93, 0.62)], fill=255, width=4)
        d.line([P(0.60, 0.42), P(0.62, 0.30)], fill=255, width=4)
        d.line([P(0.68, 0.43), P(0.72, 0.56), P(0.62, 0.62)], fill=255, width=4)
        d.line([P(0.78, 0.44), P(0.80, 0.56)], fill=255, width=4)
        d.line([P(0.0, 0.46), P(0.28, 0.40), P(0.45, 0.30), P(0.50, 0.18)], fill=255, width=5)    # cubitus
        d.line([P(0.45, 0.30), P(0.60, 0.42)], fill=255, width=4)
        d.line([P(0.10, 0.44), P(0.22, 0.20)], fill=255, width=4)
    else:
        d.line([P(0.0, 0.55), P(0.35, 0.58), P(0.6, 0.55)], fill=255, width=6)
        d.line([P(0.35, 0.58), P(0.45, 0.40), P(0.60, 0.30)], fill=255, width=4)
        d.line([P(0.0, 0.50), P(0.30, 0.40), P(0.40, 0.25)], fill=255, width=4)
        d.line([P(0.45, 0.40), P(0.6, 0.55)], fill=255, width=4)
    v = np.asarray(vein, np.float32) / 255
    # margin vein
    from PIL import ImageFilter
    edge = np.asarray(al.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3)), np.float32) / 255
    v = np.maximum(v, edge * 0.6)
    v = np.asarray(Image.fromarray((v * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
    mem = np.array([0.55, 0.52, 0.48]); vc = np.array([0.10, 0.06, 0.03])
    col = mem[None, None] * (1 - v[..., None]) + vc[None, None] * v[..., None]
    Image.fromarray((col ** (1 / 2.2) * 255).astype(np.uint8)).save(HERE / f'tex/{name}_col.png')
    Image.fromarray(((1 - np.clip(v * 1.4, 0, 1)) * 0.96 * 255).astype(np.uint8)).save(HERE / f'tex/{name}_tr.png')
    al.save(HERE / f'tex/{name}_op.png')
    return f'tex/{name}'


def petal_texture(name):
    rng2 = np.random.default_rng(3)
    Wt, Ht = 512, 2048
    uu = np.linspace(0, 1, Wt)[None, :]; vv = np.linspace(0, 1, Ht)[:, None]    # v=0 tip, 1 base
    base = np.array([0.62, 0.13, 0.38]); tip = np.array([0.78, 0.30, 0.52]); root = np.array([0.42, 0.06, 0.22])
    t = vv
    col = tip * (1 - t[..., None]) + base * t[..., None]
    col = np.where((t > 0.85)[..., None], col * (1 - (t[..., None] - 0.85) / 0.15) + root * ((t[..., None] - 0.85) / 0.15), col)
    veins = np.zeros((Ht, Wt))
    for k in range(13):
        c = (k + 0.5) / 13 + rng2.normal(0, 0.01)
        x = c + 0.006 * np.sin(vv * 30 + k)
        veins += np.exp(-((uu - x) / 0.006) ** 2)
    col = col * (1 - 0.22 * np.clip(veins, 0, 1)[..., None])
    col *= (1 + rng2.normal(0, 0.03, (Ht, 1)))[..., None] if False else 1
    Image.fromarray((np.clip(col, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(HERE / f'tex/{name}_col.png')
    return f'tex/{name}_col.png'


def flat_card(name, L, W, nu, nv, shape_fn, uv_rect=(0, 0, 1, 1)):
    """grid in local (x across, z along 0..L); shape_fn(x, z) -> (dx, y, dz) offsets; tip at z=L; u across, v along (v=0 at tip)"""
    a = np.linspace(-0.5, 0.5, nu); b = np.linspace(0, 1, nv)
    A_, B_ = np.meshgrid(a, b)
    X = A_ * W; Z = B_ * L
    dx, Y, dz = shape_fn(X, Z)
    P = np.c_[(X + dx).ravel(), Y.ravel(), (Z + dz).ravel()]
    u0, v0, u1, v1 = uv_rect
    UV = np.c_[(u0 + (A_ + 0.5) * (u1 - u0)).ravel(), (v1 - B_ * (v1 - v0)).ravel()]
    T = grid_tris(nu, nv)
    Nn = smooth_normals(P, T)
    if Nn[:, 1].mean() < 0: T = T[:, [0, 2, 1]]; Nn = -Nn
    write_geo(name, P, Nn, UV, T, scale=1.0)
    return name


def surface_samples(P, T, n, weight=None):
    a = P[T[:, 1]] - P[T[:, 0]]; b = P[T[:, 2]] - P[T[:, 0]]
    area = np.linalg.norm(np.cross(a, b), axis=1) / 2
    w = area * (weight if weight is not None else 1)
    ti = rng.choice(len(T), n, p=w / w.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1); bu, bv, bw = 1 - s, s * (1 - r2), s * r2
    return ti, bu, bv, bw


def coneflower(prefix, origin, scale, rot, buckets, cone_detail=True):
    """an Echinacea head at origin (real m) with uniform scale; adds instance rows to buckets[(geom, mat)]"""
    q0 = rot
    def put(geom, mat, p, q, s):
        b = buckets.setdefault((geom, mat), ([], [], []))
        b[0].append(np.asarray(origin) + qrot(q0, np.asarray(p) * scale)); b[1].append(qmul(q0, q)); b[2].append(np.asarray(s) * scale)
    R, H = 0.0135, 0.0095
    nfl = 520 if cone_detail else 260
    ga = math.radians(137.508)
    for i in range(nfl):
        f = (i + 0.5) / nfl
        r = R * math.sqrt(f)
        a = i * ga
        y = H * (1 - f) ** 0.75
        # dome normal
        dydr = -H * 0.75 * (1 - f) ** -0.25 * (2 * r / R ** 2) if f < 0.999 else -H * 5
        nrm = np.array([-dydr * math.cos(a), 1.0, -dydr * math.sin(a)]); nrm /= np.linalg.norm(nrm)
        p = np.array([r * math.cos(a), y, r * math.sin(a)])
        q = qmul(q_to_up(nrm), qaxis([0, 1, 0], rng.uniform(0, 6.3)))
        put('bract', 'bract', p, q, [1, rng.uniform(0.85, 1.15), 1])
        if 0.45 < f < 0.85 and rng.random() < 0.7:          # open florets in a ring, with anthers
            put('floret', 'floret', p + nrm * 0.0004, qmul(q, qaxis([1, 0, 0], rng.normal(0, 0.2))), [1, rng.uniform(0.8, 1.1), 1])
            put('anther', 'anther', p + nrm * 0.0031, q, [0.00026, 0.00034, 0.00026])
    npet = 16
    for k in range(npet):
        a = 2 * math.pi * k / npet + rng.normal(0, 0.05)
        q = qmul(qaxis([0, 1, 0], -a + math.pi / 2), qaxis([1, 0, 0], rng.normal(0, 0.08)))
        p = np.array([R * 0.95 * math.cos(a), 0.0006, R * 0.95 * math.sin(a)])
        put(f'petal{k % 4}', 'petal', p, q, [1, 1, 1])


def bee_wing_mask(P, T, UV):
    """alpha mask that cuts the generated mesh's own wings away (their triangles painted black in UV space)"""
    from PIL import ImageDraw
    c = P[T].mean(1)
    wing = (np.abs(c[:, 0]) > 2.5e-3) & (c[:, 1] > 5.6e-3) & (c[:, 2] < 4.0e-3) & (c[:, 2] > -7.5e-3)
    Wt = 2048
    m = Image.new('L', (Wt, Wt), 255); d = ImageDraw.Draw(m)
    for t in T[wing]:
        d.polygon([(UV[k, 0] * Wt, UV[k, 1] * Wt) for k in t], fill=0)
    m.save(HERE / 'tex/bee_op.png')
    return wing


def shot_bee():
    # ---- bee mesh and its fur
    parts, man = scan_parts('bee')
    q, p = parts[0]
    P = np.fromfile(HERE / 'geo/bee_m0_pos.bin', np.float32).reshape(-1, 3).astype(float)
    Nn = np.fromfile(HERE / 'geo/bee_m0_nrm.bin', np.float32).reshape(-1, 3).astype(float)
    UV = np.fromfile(HERE / 'geo/bee_m0_uv.bin', np.float32).reshape(-1, 2).astype(float)
    T = np.fromfile(HERE / 'geo/bee_m0_idx.bin', np.uint32).reshape(-1, 3).astype(int)
    wing = bee_wing_mask(P, T, UV)
    M['bee'] = {'inputs': {'base_color': img('bee_c', p['tex']['col']), 'specular_roughness': 0.42, 'specular_weight': 0.7,
                           'geometry_normal': img('bee_n', p['tex']['nrm'], 'Non-Color'),
                           'geometry_opacity': img('bee_o', 'tex/bee_op.png', 'Non-Color'), 'alpha_cutoff': 0.5,
                           'coat_weight': 0.25, 'coat_roughness': 0.25}}
    # pose: the bee stands on the cone top, turned to the camera
    yaw = math.radians(opt('yaw', 32.0)); pitch = math.radians(opt('pitch', -6.0))
    qb = qmul(qaxis([0, 1, 0], yaw), qaxis([1, 0, 0], pitch))
    cone_top = np.array([0.0, 0.0095, 0.0])
    bpos = cone_top + np.array([0.0, -0.0012, 0.0])
    N.append({'type': 'mesh', 'name': 'bee', 'geometry': q, 'materials': ['bee'], 'translation': f3(bpos * S), 'rotation': f3(qb), 'scale': [S, S, S]})
    def to_world(x): return bpos + np.array([qrot(qb, v) for v in x]) if np.ndim(x) == 2 else bpos + qrot(qb, x)

    col = np.asarray(Image.open(HERE / p['tex']['col']).convert('RGB'), np.float32) / 255
    th, tw = col.shape[:2]
    # fur density: furry (warm, mid-bright) texels; no fur on the cut wings, the eyes (dark) or far antennae
    keepT = ~wing
    c = P[T].mean(1)
    uvc = UV[T].mean(1)
    tc = col[np.clip(uvc[:, 1] * th, 0, th - 1).astype(int), np.clip(uvc[:, 0] * tw, 0, tw - 1).astype(int)]
    lum = tc @ [0.3, 0.55, 0.15]
    warm = np.clip((tc[:, 0] - tc[:, 2]) / 0.25, 0, 1)
    zc = c[:, 2]
    region = np.where(zc > 4.6e-3, 0, np.where(zc > -1.2e-3, 1, 2))     # 0 head, 1 thorax, 2 abdomen
    dens = np.where(region == 1, 1.0, np.where(region == 0, 0.45, 0.35)) * (0.25 + 0.75 * warm) * (lum > 0.12)
    dens = dens * keepT * (c[:, 1] > 1.2e-3)
    nh = opt('hairs', 140000)
    ti, bu, bv, bw = surface_samples(P, T, nh, dens)
    tri = T[ti]
    root = P[tri[:, 0]] * bu[:, None] + P[tri[:, 1]] * bv[:, None] + P[tri[:, 2]] * bw[:, None]
    nrm = Nn[tri[:, 0]] * bu[:, None] + Nn[tri[:, 1]] * bv[:, None] + Nn[tri[:, 2]] * bw[:, None]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    uvh = UV[tri[:, 0]] * bu[:, None] + UV[tri[:, 1]] * bv[:, None] + UV[tri[:, 2]] * bw[:, None]
    hc = col[np.clip(uvh[:, 1] * th, 0, th - 1).astype(int), np.clip(uvh[:, 0] * tw, 0, tw - 1).astype(int)]
    reg = region[ti]
    Lh = np.where(reg == 1, 0.00050, np.where(reg == 0, 0.00034, 0.00017)) * rng.uniform(0.6, 1.25, nh)
    back = np.array([0, 0.15, -1.0]); back /= np.linalg.norm(back)
    nseg = 5
    pts = np.zeros((nh, nseg, 3))
    d0 = nrm + rng.normal(0, 0.35, (nh, 3))
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    comb = np.where(reg[:, None] == 2, back * 0.9, back * 0.35)
    for k in range(nseg):
        t = k / (nseg - 1)
        dirk = d0 + comb * t * 1.5
        pts[:, k] = root + (dirk) * (Lh * t)[:, None]
    pts[:, 0] -= nrm * 0.00003
    W = np.tile(np.array([0.000011, 0.000009, 0.000007, 0.000005, 0.000002]), (nh, 1))
    # three fur colours from the texture luminance
    hl = hc @ [0.3, 0.55, 0.15]
    cls = np.where(hl > 0.42, 0, np.where(hl > 0.22, 1, 2))
    hair_cols = {0: [0.55, 0.33, 0.09], 1: [0.30, 0.15, 0.04], 2: [0.05, 0.03, 0.012]}

    for k in (0, 1, 2):
        sel = cls == k
        if not sel.any(): continue
        wp = to_world(pts[sel].reshape(-1, 3))
        write_curves(f'fur{k}', wp, W[sel].reshape(-1), np.full(int(sel.sum()), nseg))
        M[f'fur{k}'] = {'program': 'std/hair', 'inputs': {'color': hair_cols[k], 'roughness': 0.35, 'radial_roughness': 0.4, 'coat': 0.2}}
        N.append({'type': 'mesh', 'name': f'fur{k}', 'geometry': f'fur{k}', 'materials': [f'fur{k}']})

    # pollen grains caught in the fur (points render as spheres) and pollen loads on the hind legs
    npol = opt('pollen', 9000)
    pi_ = rng.choice(np.where(reg <= 1)[0], npol)
    pp = pts[pi_, rng.integers(1, nseg, npol)] + rng.normal(0, 0.00002, (npol, 3))
    # keep only grains close to the body surface (drop any on stray strands)
    sub = P[::max(1, len(P) // 30000)]
    dmin = np.full(npol, 9.0)
    for c0 in range(0, npol, 500):
        dmin[c0:c0 + 500] = np.sqrt(((pp[c0:c0 + 500, None, :] - sub[None]) ** 2).sum(-1)).min(1)
    pp = pp[dmin < 0.0004]; npol = len(pp)
    B['pollen_pos'] = {'file': f'{GD}/pollen_pos.bin', 'type': 'vec3', 'count': npol}
    (to_world(pp) * S).astype(np.float32).tofile(HERE / f'{GD}/pollen_pos.bin')
    (rng.uniform(0.000022, 0.000045, npol) * S).astype(np.float32).tofile(HERE / f'{GD}/pollen_w.bin')
    B['pollen_w'] = {'file': f'{GD}/pollen_w.bin', 'type': 'f32', 'count': npol}
    G['pollen'] = {'topology': 'points', 'attributes': {'POSITION': 'pollen_pos'}, 'widths': 'pollen_w'}
    M['pollen'] = {'inputs': {'base_color': [0.85, 0.55, 0.06], 'specular_roughness': 0.6, 'subsurface_weight': 0.3, 'subsurface_color': [0.9, 0.6, 0.1], 'subsurface_radius': 0.0005}}
    N.append({'type': 'mesh', 'name': 'pollen', 'geometry': 'pollen', 'materials': ['pollen']})

    # ---- wings: procedural membranes with veins, a thin-film sheen, hinged at the thorax
    for nm_, hind in ((('fwing', False), ('hwing', True)) if opt('wings', 1) else ()):
        tb = wing_texture(nm_, hind)
        M[nm_] = {'inputs': {'base_color': img(nm_ + '_c', tb + '_col.png'), 'transmission_weight': img(nm_ + '_t', tb + '_tr.png', 'Non-Color'),
                             'geometry_opacity': img(nm_ + '_o', tb + '_op.png', 'Non-Color'), 'alpha_cutoff': 0.5,
                             'geometry_thin_walled': True, 'specular_roughness': 0.08, 'specular_ior': 1.56,
                             'thin_film_weight': opt('wtfw', 0.35), 'thin_film_thickness': opt('wtf', 1.1), 'thin_film_ior': 1.5}}
        Lw = 0.0092 if not hind else 0.0064; Ww = Lw * 768 / 2048
        def wshape(X, Z, Lw=Lw): return (0 * X, 0.00025 * np.sin(np.pi * Z / Lw) - 0.0002 * (X / Ww) ** 2, 0 * X)
        a = np.linspace(-0.5, 0.5, 24); b = np.linspace(0, 1, 60)
        A_, B_ = np.meshgrid(a, b)
        Xw = A_ * Ww; Zw = B_ * Lw
        Pw = np.c_[Xw.ravel(), (0.00025 * np.sin(np.pi * B_) - 0.0002 * (2 * A_) ** 2).ravel(), Zw.ravel()]
        UVw = np.c_[B_.ravel(), (1 - (A_ + 0.5)).ravel()]
        Tw = grid_tris(24, 60)
        Nw = smooth_normals(Pw, Tw)
        if Nw[:, 1].mean() < 0: Tw = Tw[:, [0, 2, 1]]; Nw = -Nw
        write_geo(nm_, Pw, Nw, UVw, Tw, scale=1.0)
        for side in (-1, 1):
            # wing local +z = out along the wing; root at the thorax, swept back ~55 deg, raised 12 deg
            sweep = math.radians(opt('sweep', 34.0) + (6 if hind else 0))
            root = np.array([side * 0.0019, 0.0066 if not hind else 0.0063, 0.0012 if not hind else -0.0003])
            qw = qmul(qaxis([0, 1, 0], side * (math.pi - sweep) if side > 0 else -(math.pi - sweep)), qaxis([1, 0, 0], -math.radians(opt('wlift', 14.0))))
            if side < 0: qw = qmul(qw, qaxis([0, 0, 1], math.pi))
            N.append({'type': 'mesh', 'name': f'{nm_}{side}', 'geometry': nm_, 'materials': [nm_],
                      'translation': f3(to_world(root) * S), 'rotation': f3(qmul(qb, qw)), 'scale': [S, S, S]})

    # ---- the coneflower
    buckets = {}
    coneflower('hero', [0, 0, 0], 1.0, np.array([0, 0, 0, 1.0]), buckets)
    for k, (o, s) in enumerate([([-0.09, -0.02, -0.22], 1.0), ([0.13, 0.01, -0.35], 1.1), ([0.03, -0.05, -0.5], 1.0), ([-0.2, 0.03, -0.6], 1.2)]):
        coneflower(f'bg{k}', o, s, qaxis([1, 0, 0], rng.normal(0, 0.25)), buckets, cone_detail=False)
    # bract: a stiff spine, orange with a dark tip
    nb = 10
    ring = []
    for i in range(6):
        t = i / 5
        rr = 0.00045 * (1 - t) ** 0.8 + 0.00003
        for k in range(nb + 1):
            a = 2 * math.pi * k / nb
            ring.append([rr * math.cos(a) + 0.0006 * t * t, 0.0032 * t, rr * math.sin(a)])
    Pb = np.array(ring); Tb = grid_tris(nb + 1, 6)
    UVb = np.c_[np.tile(np.linspace(0, 1, nb + 1), 6), np.repeat(1 - np.linspace(0, 1, 6), nb + 1)]
    Nb = smooth_normals(Pb, Tb)
    if np.dot(Nb[3], Pb[3] - [0, Pb[3, 1], 0]) < 0: Tb = Tb[:, [0, 2, 1]]; Nb = -Nb
    write_geo('bract', Pb, Nb, UVb, Tb, scale=1.0)
    M['bract'] = {'inputs': {'base_color': img('bract_r', ramp_png('bract_ramp', [(0, (0.10, 0.02, 0.01)), (0.25, (0.55, 0.16, 0.02)), (0.7, (0.42, 0.13, 0.02)), (1, (0.20, 0.10, 0.02))])),
                             'specular_roughness': 0.28, 'specular_weight': 0.9, 'subsurface_weight': 0.35, 'subsurface_color': {'image': 'bract_r'}, 'subsurface_radius': 0.003}}
    # open floret: a short tube flaring to five lobes
    ring = []
    for i in range(7):
        t = i / 6
        rr = 0.00035 + 0.00045 * max(0, t - 0.6) / 0.4
        for k in range(11):
            a = 2 * math.pi * k / 10
            lobe = 1 + 0.25 * max(0, t - 0.7) / 0.3 * math.cos(5 * a)
            ring.append([rr * lobe * math.cos(a), 0.0030 * t, rr * lobe * math.sin(a)])
    Pf = np.array(ring); Tf = grid_tris(11, 7)
    UVf = np.c_[np.tile(np.linspace(0, 1, 11), 7), np.repeat(1 - np.linspace(0, 1, 7), 11)]
    write_geo('floret', Pf, smooth_normals(Pf, Tf), UVf, Tf, scale=1.0)
    M['floret'] = {'inputs': {'base_color': img('floret_r', ramp_png('floret_ramp', [(0, (0.45, 0.10, 0.20)), (0.4, (0.35, 0.10, 0.08)), (1, (0.25, 0.12, 0.03))])),
                              'specular_roughness': 0.45, 'geometry_thin_walled': True, 'subsurface_weight': 0.5, 'subsurface_color': {'image': 'floret_r'}}}
    dew_geo()
    M['anther'] = {'inputs': {'base_color': [0.55, 0.22, 0.01], 'specular_roughness': 0.55, 'subsurface_weight': 0.4, 'subsurface_color': [0.9, 0.5, 0.05], 'subsurface_radius': 0.002}}
    # petals: drooping, notched tip, longitudinal veins
    petal_texture('petal')
    M['petal'] = {'inputs': {'base_color': img('petal_c', 'tex/petal_col.png'), 'specular_roughness': 0.45, 'specular_weight': 0.5,
                             'geometry_thin_walled': True, 'subsurface_weight': 0.75, 'subsurface_color': {'image': 'petal_c'},
                             'subsurface_scatter_anisotropy': 0.3, 'fuzz_weight': 0.3, 'fuzz_color': [1.0, 0.8, 0.9], 'fuzz_roughness': 0.5}}
    for k in range(4):
        Lp = 0.034 * (0.9 + 0.08 * k); Wp = 0.0075
        droop = 0.55 + 0.15 * k
        def shp(X, Z, Lp=Lp, droop=droop, k=k):
            t = Z / Lp
            ang = droop * t ** 1.3 * 1.6
            y = -np.cumsum(np.sin(ang), axis=0) * (Lp / (Z.shape[0] - 1)) + 0.0006 * (2 * X / Wp) ** 2
            zz = np.cumsum(np.cos(ang), axis=0) * (Lp / (Z.shape[0] - 1)) - Z
            wid = np.clip(np.sin(np.pi * np.clip(t * 0.9 + 0.12, 0, 1)) ** 0.35, 0.25, 1) * (0.55 + 0.45 * np.clip(t * 3, 0, 1))
            groove = 0.00012 * np.cos(X / Wp * 2 * np.pi * 6)
            return X * (wid - 1), y + groove, zz - 0.0012 * np.clip(t - 0.95, 0, 1) * (np.abs(X) < 0.0012) * 20
        flat_card(f'petal{k}', Lp, Wp, 14, 60, shp)
    for (g, mat), (T_, R_, S_) in buckets.items():
        geom = 'dewdrop' if g == 'anther' else g
        instances(f'i_{g}', geom, mat, T_, R_, [s if np.ndim(s) else [s] * 3 for s in S_])
    M['stem'] = {'inputs': {'base_color': [0.08, 0.15, 0.03], 'specular_roughness': 0.45, 'subsurface_weight': 0.4, 'subsurface_color': [0.2, 0.4, 0.05], 'subsurface_radius': 0.01}}
    stem('stem_hero', [[0, -0.3, 0.002], [0, -0.1, 0.001], [0, 0.002, 0]], 0.0022, 'stem')
    for k, o in enumerate([[-0.09, -0.02, -0.22], [0.13, 0.01, -0.35], [0.03, -0.05, -0.5], [-0.2, 0.03, -0.6]]):
        stem(f'stem_bg{k}', [[o[0], -0.5, o[2]], [o[0], o[1] - 0.1, o[2]], [o[0], o[1] + 0.002, o[2]]], 0.0025, 'stem')
    bg_leaves(opt('nbg', 120), ((-0.4, 0.4), (-0.3, 0.02), (-0.9, -0.08)), ['leaf1', 'leaf3', 'ls014', 'ls022'], scale=(0.05, 0.12), dew_n=0, wet_frac=0)

    # ---- light: warm low sun behind (rims the fur, lights the wings), soft sky, a gentle front fill
    environment('env/forest_dawn.hdr', opt('env', 1.0), opt('envyaw', 0.0))
    sun(opt('sunaz', 200.0), opt('sunel', 18.0), opt('sun', 6.0), color=(1.0, 0.80, 0.55), angle_deg=1.0)
    softbox('key', [-0.20, 0.25, 0.30], [0, 0.01, 0], 0.4, opt('key', 160.0), color=(0.95, 0.97, 1.0))
    head = to_world(np.array([0.0, 0.0045, 0.0072]))
    if opt('clip', 0):
        # a slow slider move arcing around the bee, rising a little; focus held on the head
        OPT['lensanim'] = '0'
        camera_anim([(0.0, {'target': head, 'az': 30.0, 'el': 13.0, 'fw': 0.033, 'f': 11.0}),
                     (DUR, {'target': head, 'az': -4.0, 'el': 19.0, 'fw': 0.033, 'f': 11.0})],
                    [(0.0, {'focus': head}), (DUR, {'focus': head})])
    else:
        camera(target=to_world(np.array([0.0, 0.0040, 0.0005])), az_deg=opt('az', 15.0), el_deg=opt('el', 10.0), frame_w=opt('fw', 0.030),
               fstop=opt('f', 8.0), focus_target=head)
    compositor()


# ================================================================== shot: jumping spider
def shot_spider():
    L = 0.080
    def hf(X, Z):
        fold = 0.05 * np.sqrt(X * X + 0.002 ** 2)
        arch = -0.9 * (Z / L) ** 2 * 0.010
        droop = -np.clip((Z - 0.020) / 0.02, 0, None) ** 2 * 0.005
        ripple = 0.0003 * np.sin(X * 300 + Z * 120) * np.clip(np.abs(X) / 0.02, 0, 1)
        return fold + arch + droop + ripple
    P, Nn, UV, T, W, alpha = leaf_mesh('sp_leaf', 'leaf1', 0, L, hf, nu=160, nv=280)
    P[:, 2] -= 0.008
    write_geo('sp_leaf', P, Nn, UV, T)
    N.append({'type': 'mesh', 'name': 'sp_leaf', 'geometry': 'sp_leaf', 'materials': [leafmat('leaf_hero', 'leaf1', wet=True, sss=0.7)]})
    def leaf_y(x, z): return float(hf(np.array(x), np.array(z + 0.008)))
    parts, man = scan_parts('spider')
    q, p = parts[0]
    Ps = np.fromfile(HERE / 'geo/spider_m0_pos.bin', np.float32).reshape(-1, 3).astype(float) * 1000
    UVs = np.fromfile(HERE / 'geo/spider_m0_uv.bin', np.float32).reshape(-1, 2)
    col = np.asarray(Image.open(HERE / p['tex']['col']).convert('RGB'), np.float32) / 255
    th, tw = col.shape[:2]
    C = col[np.clip((UVs[:, 1] % 1) * th, 0, th - 1).astype(int), np.clip((UVs[:, 0] % 1) * tw, 0, tw - 1).astype(int)]
    eye = ((C @ [0.3, 0.55, 0.15] < 0.10) & (Ps[:, 2] > 3.3) & (Ps[:, 1] > 2.3) & (np.abs(Ps[:, 0]) < 2.7)).astype(float)
    rough = 0.55 - 0.52 * eye
    for nm, arr in (('eye', eye), ('rough', rough)):
        f = f'{GD}/spider_{nm}.bin'; arr.astype(np.float32).tofile(HERE / f)
        B[f'spider_{nm}'] = {'file': f, 'type': 'f32', 'count': len(arr)}
        G[q]['attributes'][nm] = f'spider_{nm}'
    M['spider'] = {'inputs': {'base_color': img('spider_c', p['tex']['col']), 'geometry_normal': img('spider_n', p['tex']['nrm'], 'Non-Color'),
                              'specular_roughness': {'attribute': 'rough'}, 'specular_weight': 0.8,
                              'coat_weight': {'attribute': 'eye'}, 'coat_roughness': 0.02, 'coat_ior': 1.5,
                              'subsurface_weight': 0.15, 'subsurface_color': {'image': 'spider_c'}, 'subsurface_radius': 0.001}}
    yaw = math.radians(opt('yaw', 8.0))
    spos = np.array([0.0, leaf_y(0.0, 0.0) + 0.0001, 0.0])
    N.append({'type': 'mesh', 'name': 'spider', 'geometry': q, 'materials': ['spider'], 'translation': f3(spos * S),
              'rotation': f3(qaxis([0, 1, 0], yaw)), 'scale': [S, S, S]})
    qy = qaxis([0, 1, 0], yaw)
    # glossy lens domes over the eyes (the scan's eyes are flat texture): two big anterior medians, two laterals
    dew_geo()
    M['spider_eye'] = {'inputs': {'base_color': [0.006, 0.005, 0.005], 'specular_roughness': 0.03, 'specular_weight': 1.0,
                                  'coat_weight': 1.0, 'coat_roughness': 0.01, 'coat_ior': 1.5}}
    eyes_T, eyes_R, eyes_S = [], [], []
    for ex, ey, er in ((-0.52, 3.2, 0.38), (0.52, 3.2, 0.38), (-1.25, 3.35, 0.20), (1.25, 3.35, 0.20)):
        near = (np.abs(Ps[:, 0] - ex) < 0.18) & (np.abs(Ps[:, 1] - ey) < 0.18)
        zf = Ps[near, 2].max() if near.any() else 3.5
        c = np.array([ex, ey, zf - 0.55 * er]) / 1000
        eyes_T.append(spos + qrot(qy, c)); eyes_R.append(qmul(qy, qaxis([1, 0, 0], math.pi / 2))); eyes_S.append([er / 1000] * 3)
    if opt('lenses', 1): instances('spider_eyes', 'dewdrop', 'spider_eye', eyes_T, eyes_R, eyes_S)
    def keep(pt): return not (abs(pt[0]) < 0.007 and -0.008 < pt[2] < 0.008)
    drops = dew_on_surface(P, Nn, UV, alpha, opt('dew', 200), 0.00010, 0.0005, big_frac=0.08, keep=keep)
    place_dew('leafdew', drops)
    bg_leaves(opt('nbg', 140), ((-0.35, 0.35), (-0.25, 0.08), (-0.75, -0.08)), ['leaf1', 'leaf3', 'ls014', 'ls022', 'ls026'], scale=(0.05, 0.12), dew_n=18)
    environment('env/forest_soft.hdr', opt('env', 0.9), opt('envyaw', 40.0))
    sun(opt('sunaz', 150.0), opt('sunel', 25.0), opt('sun', 5.0), color=(1.0, 0.86, 0.68), angle_deg=1.5)
    softbox('key', [-0.12, 0.16, 0.22], [0, 0.003, 0], 0.30, opt('key', 220.0), color=(0.95, 0.97, 1.0))
    softbox('fill', [0.20, 0.04, 0.18], [0, 0.003, 0], 0.25, opt('fill', 60.0), color=(1.0, 0.95, 0.9))
    eyes = spos + qrot(qy, np.array([0.0, opt('ey', 0.0036), opt('ez', 0.0029)]))
    if opt('clip', 0):
        # slow push-in on a slider; rack from the front legs to the eyes while the spider turns its body to the lens;
        # the leaf breathes in a breeze (leaf, dew and spider together)
        tgt = spos + qrot(qy, np.array([0.0, 0.0028, 0.0020]))
        legs = spos + qrot(qy, np.array([0.0, 0.0010, 0.0060]))
        camera_anim([(0.0, {'target': tgt, 'az': 12.0, 'el': 9.5, 'fw': 0.0205, 'f': 11.0}),
                     (DUR, {'target': tgt, 'az': 4.0, 'el': 7.0, 'fw': 0.0138, 'f': 11.0})],
                    [(0.0, {'focus': legs}), (1.3, {'focus': legs}), (2.7, {'focus': eyes}), (DUR, {'focus': eyes})])
        nfr = int(round(DUR * FPS)); tracks = {'sp_leaf': ([], []), 'leafdew': ([], []), 'spider': ([], [])}
        for k in range(0, nfr + 1):
            t = k / FPS
            sw = qaxis([1.0, 0, 0.25], math.radians(0.35) * (math.sin(2 * math.pi * t / 3.7) + 0.35 * math.sin(2 * math.pi * t / 1.6 + 1.3)))
            yw = yaw + math.radians(opt('turn', 11.0)) * (1 - smoother((t - 0.5) / 2.6))
            for nm, t0, q0 in (('sp_leaf', np.zeros(3), np.array([0, 0, 0, 1.0])), ('leafdew', np.zeros(3), np.array([0, 0, 0, 1.0])),
                               ('spider', spos, qaxis([0, 1, 0], yw))):
                tracks[nm][0].append([t, f3(qrot(sw, t0) * S)]); tracks[nm][1].append([t, f3(qmul(sw, q0))])
        scene['animation'].append({'tracks': [tr for nm, (tk, rk) in tracks.items() for tr in
                                              ({'path': ['nodes', nm, 'translation'], 'keys': tk}, {'path': ['nodes', nm, 'rotation'], 'keys': rk})]})
    else:
        camera(target=spos + qrot(qy, np.array([0.0, 0.0028, 0.0020])), az_deg=opt('az', 4.0), el_deg=opt('el', 7.0), frame_w=opt('fw', 0.016),
               fstop=opt('f', 8.0), focus_target=eyes)
    compositor()


# ================================================================== shot: golden-ringed dragonfly (ffish.asia scan) on a reed at dawn
SHOTS = {'spider': shot_spider, 'bee': shot_bee, 'beetle': shot_beetle}
SHOTS[SHOT]()
shutil.copytree(SOURCE / 'shaders', HERE / 'shaders', dirs_exist_ok=True)
(HERE / f'{OUT}.json').write_text(json.dumps(scene))
print('wrote', OUT, 'nodes', len(N), 'instances', STATS['instances'], 'tris', STATS['tris'])
