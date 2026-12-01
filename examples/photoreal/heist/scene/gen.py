#!/usr/bin/env python3
"""Build the Heist street, truck and posed crew from prepared assets."""
import json
import math
import subprocess
from shutil import copy2

import numpy as np

import crew
import mh
from paths import FONTS, GENERATED as HERE, SOURCE

GEO = HERE / 'geometry'
GEO.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

scene = {'version': 2, 'composition': {'space': '3d'},
         'render': {'resolution': [1920, 1080], 'camera': 'cam', 'background': 'environment'},
         'buffers': {}, 'geometry': {}, 'images': {}, 'materials': {}, 'nodes': []}
B, G, I, M, N = scene['buffers'], scene['geometry'], scene['images'], scene['materials'], scene['nodes']

# ------------------------------------------------------------------ math helpers
def norm(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)

def q_axis(axis, ang):
    a = norm(axis); s = math.sin(ang / 2)
    return [a[0] * s, a[1] * s, a[2] * s, math.cos(ang / 2)]

def q_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]

def q_yaw(a): return q_axis([0, 1, 0], a)

def q_from_to(u, v):
    u, v = norm(u), norm(v); d = float(np.dot(u, v))
    if d < -0.99999:
        ax = np.cross(u, [1, 0, 0]);
        if np.linalg.norm(ax) < 1e-6: ax = np.cross(u, [0, 0, 1])
        return q_axis(ax, math.pi)
    c = np.cross(u, v); q = np.array([c[0], c[1], c[2], 1 + d]); q /= np.linalg.norm(q)
    return q.tolist()

def rot(q, v):
    x, y, z, w = q; v = np.asarray(v, float); u = np.array([x, y, z])
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)

# ------------------------------------------------------------------ resources
def img(name, file, cs='sRGB'):
    I[name] = {'file': file, 'color_space': cs}; return name

def mat(name, **inputs):
    M[name] = {'inputs': inputs}; return name

def T(name): return {'image': name}

class Mesh:
    """Triangle mesh accumulated in Python, written as binary buffers."""
    def __init__(self): self.p, self.n, self.uv, self.idx = [], [], [], []
    def quad(self, a, b, c, d, uva=(0, 1), uvb=(1, 1), uvc=(1, 0), uvd=(0, 0), nrm=None):
        a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d))
        n = norm(np.cross(b - a, d - a)) if nrm is None else norm(nrm)
        k = len(self.p)
        self.p += [a, b, c, d]; self.n += [n] * 4; self.uv += [uva, uvb, uvc, uvd]
        self.idx += [k, k + 1, k + 2, k, k + 2, k + 3]
    def tri(self, a, b, c, uvs=((0, 0), (1, 0), (0, 1))):
        a, b, c = (np.asarray(x, float) for x in (a, b, c))
        n = norm(np.cross(b - a, c - a)); k = len(self.p)
        self.p += [a, b, c]; self.n += [n] * 3; self.uv += list(uvs); self.idx += [k, k + 1, k + 2]
    def box(self, lo, hi, tile=None):
        """Axis-aligned box; with tile, UVs are world metres / tile (no stretching)."""
        x0, y0, z0 = lo; x1, y1, z1 = hi
        def uv(u0, u1, v0, v1):
            if tile is None: return (0, 1), (1, 1), (1, 0), (0, 0)
            return (u0 / tile, -v0 / tile), (u1 / tile, -v0 / tile), (u1 / tile, -v1 / tile), (u0 / tile, -v1 / tile)
        self.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], *uv(x0, x1, y0, y1))   # +Z
        self.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], *uv(-x1, -x0, y0, y1)) # -Z
        self.quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], *uv(-z1, -z0, y0, y1)) # +X
        self.quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], *uv(z0, z1, y0, y1))   # -X
        self.quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], *uv(x0, x1, -z1, -z0)) # +Y
        self.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], *uv(x0, x1, z0, z1))   # -Y
    def save(self, name):
        p = np.asarray(self.p, np.float32); n = np.asarray(self.n, np.float32)
        uv = np.asarray(self.uv, np.float32); idx = np.asarray(self.idx, np.uint32)
        attrs = {}
        for key, arr, typ in (('POSITION', p, 'vec3'), ('NORMAL', n, 'vec3'), ('TEXCOORD_0', uv, 'vec2')):
            f = f'geometry/{name}_{key.lower()}.bin'; arr.tofile(HERE / f)
            B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}; attrs[key] = f'{name}_{key}'
        f = f'geometry/{name}_idx.bin'; idx.tofile(HERE / f)
        B[f'{name}_idx'] = {'file': f, 'type': 'u32', 'count': int(len(idx))}
        G[name] = {'attributes': attrs, 'indices': f'{name}_idx'}
        return name

def mesh(name, geometry, materials, t=(0, 0, 0), r=None, s=None, **kw):
    n = {'type': 'mesh', 'name': name, 'geometry': geometry, 'materials': materials if isinstance(materials, list) else [materials], 'translation': list(map(float, t))}
    if r is not None: n['rotation'] = [float(x) for x in r]
    if s is not None: n['scale'] = list(map(float, s))
    n.update(kw); return n

def group(name, children, t=(0, 0, 0), r=None, s=None):
    n = {'type': 'node', 'name': name, 'translation': list(map(float, t)), 'children': children}
    if r is not None: n['rotation'] = [float(x) for x in r]
    if s is not None: n['scale'] = list(map(float, s))
    return n

_uid = [0]
def uid(p):
    _uid[0] += 1; return f'{p}{_uid[0]}'

def std_geo(key, **opts):
    if key not in G: G[key] = dict(std=opts.pop('std'), **opts)
    return key

UNIT_BOX = std_geo('unit_box', std='box', size=[1, 1, 1])
def box(name, lo, hi, material, r=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return mesh(name, UNIT_BOX, material, (lo + hi) / 2, r, hi - lo)

def rbox(name, size, radius, material, t=(0, 0, 0), r=None, seg=4):
    key = 'rb_' + '_'.join(f'{v:.3f}' for v in list(size) + [radius])
    std_geo(key, std='rounded_box', size=list(map(float, size)), radius=float(radius), segments=seg)
    return mesh(name, key, material, t, r)

def limb(name, a, b, radius, material, r1=None, bulge=0.12):
    """Tapered limb: a swept circle from a (radius) to b (r1), with a soft muscle bulge, capped by spheres."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r1 = radius * 0.8 if r1 is None else r1
    K = 8
    path = [list(map(float, a + (b - a) * (k / K))) for k in range(K + 1)]
    scl = [float((radius + (r1 - radius) * (k / K)) * (1 + bulge * math.sin(math.pi * k / K) * (1 - k / K))) for k in range(K + 1)]
    circ = [[math.cos(t), math.sin(t)] for t in np.linspace(0, 2 * math.pi, 17)]
    key = uid(f'{name}_sw')
    G[key] = {'std': 'sweep', 'profile': circ, 'path': path, 'scale': scl, 'caps': True}
    sph = std_geo('joint_sphere', std='sphere', radius=1.0, segments=20, rings=12)
    return group(name + '_g', [mesh(name, key, material),
                               mesh(name + '_ja', sph, material, a, s=(scl[0],) * 3),
                               mesh(name + '_jb', sph, material, b, s=(scl[-1],) * 3)])

def bbox(name, lo, hi, material, radius=0.025):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return rbox(name, hi - lo, min(radius, float(min(hi - lo)) / 2 - 1e-4), material, (lo + hi) / 2, seg=3)

# ------------------------------------------------------------------ truck wheels (own meshes)
def tyre_mesh(R=0.515, W=0.28, r_bead=0.29, S=288):
    """Truck tyre around +Y: rounded sidewalls, rib tread with circumferential grooves and cross sipes."""
    prof = []
    for k in range(9):                       # inner sidewall, bead to shoulder
        t = k / 8; prof.append((r_bead + (R - 0.035 - r_bead) * t, -W / 2 - 0.014 * math.sin(math.pi * t), 'side'))
    for k in range(1, 7):                    # shoulder round
        ph = math.pi / 2 * (1 - k / 6)
        prof.append((R - 0.035 + 0.035 * math.cos(ph), -W / 2 + 0.035 - 0.035 * math.sin(ph), 'shoulder'))
    ys = np.linspace(-W / 2 + 0.04, W / 2 - 0.04, 29)
    for y in ys: prof.append((R, float(y), 'tread'))
    for (r_, y_, kind) in list(reversed(prof[:15])):
        prof.append((r_, -y_, kind))
    P, UV, tris = [], [], []
    nP = len(prof)
    for i in range(S + 1):
        a = i / S * 2 * math.pi
        for j, (r_, y_, kind) in enumerate(prof):
            rr = r_
            if kind == 'tread':
                yn = y_ / (W / 2)
                groove = min(abs(yn), abs(abs(yn) - 0.48)) < 0.06
                sipe = ((i * 3) % 8 == 0) and abs(abs(yn) - 0.75) < 0.2 or ((i * 3 + 4) % 8 == 0) and abs(yn) < 0.3
                rr = R - (0.014 if groove else (0.006 if sipe else 0.0))
            P.append((rr * math.cos(a), y_, rr * math.sin(a)))
            UV.append((i / S * 4, j / (nP - 1)))
    for i in range(S):
        for j in range(nP - 1):
            a0 = i * nP + j; b0 = a0 + nP
            tris += [(a0, a0 + 1, b0), (a0 + 1, b0 + 1, b0)]
    return smooth_save('tyre3', P, UV, tris)


def rim_mesh(S=72):
    """Steel disc wheel facing +Y: rim barrel, dished disc with a raised hub and ten stud bosses."""
    prof = [(0.302, -0.13), (0.29, -0.125), (0.285, -0.10), (0.285, 0.10), (0.29, 0.125), (0.302, 0.13), (0.296, 0.137),
            (0.27, 0.10), (0.235, 0.085), (0.20, 0.085), (0.175, 0.095), (0.12, 0.095), (0.10, 0.10), (0.06, 0.10), (0.055, 0.14), (0.0, 0.14)]
    P, UV, tris = [], [], []
    nP = len(prof)
    for i in range(S + 1):
        a = i / S * 2 * math.pi
        for j, (r_, y_) in enumerate(prof):
            P.append((r_ * math.cos(a), y_, r_ * math.sin(a))); UV.append((i / S, j / (nP - 1)))
    for i in range(S):
        for j in range(nP - 1):
            a0 = i * nP + j; b0 = a0 + nP
            tris += [(a0, a0 + 1, b0), (a0 + 1, b0 + 1, b0)]
    return smooth_save('rim3', P, UV, tris)

def save_part(name, p):
    """Write an mh.py part (P, N, UV, I) as buffers and geometry."""
    attrs = {}
    for key, arr, typ in (('POSITION', p['P'].astype(np.float32), 'vec3'), ('NORMAL', p['N'].astype(np.float32), 'vec3'), ('TEXCOORD_0', p['UV'].astype(np.float32), 'vec2')):
        f = f'geometry/{name}_{key.lower()}.bin'; arr.tofile(HERE / f)
        B[f'{name}_{key}'] = {'file': f, 'type': typ, 'count': int(len(arr))}; attrs[key] = f'{name}_{key}'
    f = f'geometry/{name}_idx.bin'; p['I'].astype(np.uint32).tofile(HERE / f)
    B[f'{name}_idx'] = {'file': f, 'type': 'u32', 'count': int(len(p['I']))}
    G[name] = {'attributes': attrs, 'indices': f'{name}_idx'}
    return name

def smooth_save(name, P, UV, tris):
    """Indexed mesh with smooth normals from triangles."""
    P = np.asarray(P, float); tris = np.asarray(tris, np.int64)
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    fn = np.cross(b - a, c - a); Nn = np.zeros_like(P)
    for k in range(3): np.add.at(Nn, tris[:, k], fn)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
    return save_part(name, {'P': P, 'N': Nn, 'UV': np.asarray(UV, float), 'I': tris.reshape(-1).astype(np.uint32)})

# ------------------------------------------------------------------ images and materials
img('asph_d', 'tex/asphalt_wet_diff.jpg'); img('asph_n', 'assets/asphalt_02/asphalt_02_nor_gl_2k.jpg', 'Non-Color')
img('asph_r', 'tex/asphalt_wet_rough.png', 'Non-Color'); img('puddle', 'tex/puddle_mask.png', 'Non-Color')
img('walk_d', 'assets/concrete_pavement/concrete_pavement_diff_1k.jpg'); img('walk_n', 'assets/concrete_pavement/concrete_pavement_nor_gl_1k.jpg', 'Non-Color')
img('walk_r', 'assets/concrete_pavement/concrete_pavement_rough_1k.jpg', 'Non-Color')
img('st_n', 'assets/white_stucco/white_stucco_nor_gl_2k.jpg', 'Non-Color'); img('st_r', 'assets/white_stucco/white_stucco_rough_2k.jpg', 'Non-Color')
img('livery', 'tex/livery_body_side.jpg'); img('livery_r', 'tex/livery_body_rough.jpg', 'Non-Color'); img('paint_n', 'tex/paint_nrm.jpg', 'Non-Color')
img('paint_d', 'tex/paint_diff.jpg'); img('paint_r', 'tex/paint_rough.jpg', 'Non-Color')
img('door_in', 'tex/door_inner.jpg'); img('door_out', 'tex/door_outer.jpg')
img('crate_lbl', 'tex/crate_label.jpg'); img('win_glow', 'tex/windows_glow.png')
img('blk_d', 'assets/acg_Metal027/Metal027_2K-JPG_Color.jpg'); img('blk_n', 'assets/acg_Metal027/Metal027_2K-JPG_NormalGL.jpg', 'Non-Color')
img('blk_r', 'assets/acg_Metal027/Metal027_2K-JPG_Roughness.jpg', 'Non-Color')
img('tread_n', 'tex/tread_nrm.png', 'Non-Color'); img('tread_r', 'tex/tread_rough.png', 'Non-Color')
img('bark_d', 'assets/palm_bark/palm_bark_diff_2k.jpg'); img('bark_n', 'assets/palm_bark/palm_bark_nor_gl_2k.jpg', 'Non-Color'); img('bark_r', 'assets/palm_bark/palm_bark_rough_2k.jpg', 'Non-Color')

mat('asphalt', base_color=T('asph_d'), geometry_normal=T('asph_n'), specular_roughness=T('asph_r'), specular_ior=1.45)
mat('puddle', base_color=[0.012, 0.012, 0.014], specular_roughness=0.012, specular_ior=1.333, geometry_opacity=T('puddle'))
mat('sidewalk', base_color=T('walk_d'), geometry_normal=T('walk_n'), specular_roughness=T('walk_r'))
mat('curb', base_color=T('walk_d'), geometry_normal=T('walk_n'), specular_roughness=0.6)
mat('paint_yellow', base_color=[0.62, 0.42, 0.05], specular_roughness=0.45)
mat('paint_white', base_color=[0.55, 0.55, 0.53], specular_roughness=0.45)
mat('far_ground', base_color=[0.04, 0.04, 0.05], specular_roughness=0.6)
STUCCO = {}
for c in ['pink', 'mint', 'peach', 'cream', 'lilac', 'aqua']:
    img(f'st_{c}', f'tex/stucco_{c}.jpg'); STUCCO[c] = mat(f'stucco_{c}', base_color=T(f'st_{c}'), geometry_normal=T('st_n'), specular_roughness=T('st_r'))
mat('deco_white', base_color=[0.62, 0.60, 0.56], geometry_normal=T('st_n'), specular_roughness=0.7)
for _c in ('teal', 'pink', 'orange'):
    img(f'aw_{_c}', f'tex/awning_{_c}.jpg'); mat(f'awning_{_c}', base_color=T(f'aw_{_c}'), specular_roughness=0.8, fuzz_weight=0.5)
mat('glass_dark', base_color=[0.015, 0.018, 0.02], specular_roughness=0.03, specular_ior=1.52)
mat('window_lit', base_color=[0.02, 0.02, 0.02], specular_roughness=0.05, emission_color=T('win_glow'), emission_luminance=4.0)
mat('shopfront', base_color=[0.02, 0.02, 0.02], specular_roughness=0.04, emission_color=[1.0, 0.66, 0.38], emission_luminance=3.0)
mat('frame_alu', base_color=[0.6, 0.6, 0.6], base_metalness=1.0, specular_roughness=0.35)
NEON = {k: mat(f'neon_{k}', base_weight=0, emission_color=c, emission_luminance=40.0) for k, c in
        {'pink': [1.0, 0.08, 0.45], 'cyan': [0.05, 0.85, 1.0], 'purple': [0.55, 0.12, 1.0], 'orange': [1.0, 0.35, 0.05], 'white': [1, 0.9, 0.85]}.items()}
mat('sign_back', base_color=[0.05, 0.05, 0.055], specular_roughness=0.4, base_metalness=0.6)

mat('truck_paint', base_color=T('paint_d'), geometry_normal=T('paint_n'), specular_roughness=T('paint_r'), coat_weight=0.6, coat_roughness=0.08)
mat('truck_livery', base_color=T('livery'), geometry_normal=T('paint_n'), specular_roughness=T('livery_r'), coat_weight=0.6, coat_roughness=0.08)
mat('door_outer', base_color=T('door_out'), geometry_normal=T('paint_n'), specular_roughness=T('livery_r'), coat_weight=0.6, coat_roughness=0.08)
mat('door_inner', base_color=T('door_in'), base_metalness=0.5, specular_roughness=0.45)
mat('lining', base_color=[0.16, 0.165, 0.17], base_metalness=1.0, specular_roughness=0.35, geometry_normal=T('blk_n'))
mat('chassis', base_color=T('blk_d'), geometry_normal=T('blk_n'), specular_roughness=T('blk_r'))
mat('chrome', base_color=[0.85, 0.85, 0.86], base_metalness=1.0, specular_roughness=0.12)
mat('steel', base_color=[0.5, 0.51, 0.52], base_metalness=1.0, specular_roughness=0.38, geometry_normal=T('blk_n'))
mat('rim_paint', base_color=[0.55, 0.56, 0.57], base_metalness=0.9, specular_roughness=0.3)
mat('rubber', base_color=[0.022, 0.022, 0.024], specular_roughness=0.7)
mat('tyre', base_color=[0.024, 0.024, 0.026], geometry_normal=T('tread_n'), specular_roughness=T('tread_r'))
mat('cab_glass', base_color=[0.008, 0.01, 0.012], specular_roughness=0.02, specular_ior=1.52)
mat('tail_red', base_color=[0.25, 0.0, 0.0], specular_roughness=0.08, emission_color=[1.0, 0.02, 0.01], emission_luminance=60)
mat('tail_lens', base_color=[0.35, 0.01, 0.01], specular_roughness=0.05)
mat('amber', base_color=[0.3, 0.1, 0.0], specular_roughness=0.1, emission_color=[1.0, 0.45, 0.02], emission_luminance=40)
mat('head_lamp', base_color=[0.8, 0.8, 0.8], emission_color=[1, 0.95, 0.85], emission_luminance=200)
mat('plate', base_color=[0.8, 0.8, 0.76], specular_roughness=0.35)
mat('alu', base_color=[0.78, 0.78, 0.8], base_metalness=1.0, specular_roughness=0.32, geometry_normal=T('blk_n'))
mat('diamond', base_color=[0.7, 0.7, 0.72], base_metalness=1.0, specular_roughness=0.25, geometry_normal=T('blk_n'))
mat('tape_red', base_color=[0.55, 0.01, 0.01], specular_roughness=0.25, coat_weight=1.0, coat_roughness=0.1)
mat('tape_white', base_color=[0.8, 0.8, 0.78], specular_roughness=0.25, coat_weight=1.0, coat_roughness=0.1)

mat('crate_plastic', base_color=[0.022, 0.023, 0.026], geometry_normal=T('blk_n'), specular_roughness=T('blk_r'))
mat('crate_hole', base_color=[0.002, 0.002, 0.002], specular_roughness=0.9)
mat('crate_label', base_color=T('crate_lbl'), specular_roughness=0.45)
mat('crate_foam', base_color=[0.35, 0.05, 0.12], specular_roughness=0.95, fuzz_weight=0.8, fuzz_color=[0.6, 0.2, 0.3])   # pink anti-static foam
mat('palm_trunk', base_color=T('bark_d'), geometry_normal=T('bark_n'), specular_roughness=T('bark_r'))
mat('palm_leaf', base_color=[0.075, 0.13, 0.035], specular_roughness=0.42, subsurface_weight=0.3, subsurface_color=[0.3, 0.5, 0.1], subsurface_radius=0.002)
mat('palm_leaf2', base_color=[0.11, 0.15, 0.04], specular_roughness=0.45, subsurface_weight=0.3, subsurface_color=[0.4, 0.5, 0.1], subsurface_radius=0.002)
mat('palm_dead', base_color=[0.25, 0.18, 0.10], specular_roughness=0.8)
mat('coconut', base_color=[0.20, 0.14, 0.05], specular_roughness=0.55)
mat('seawall', base_color=T('walk_d'), geometry_normal=T('walk_n'), specular_roughness=0.7)

# ------------------------------------------------------------------ street
m = Mesh()
m.quad([-5, 0, 15], [5, 0, 15], [5, 0, -170], [-5, 0, -170], (-5 / 3.5, 15 / 3.5), (5 / 3.5, 15 / 3.5), (5 / 3.5, -170 / 3.5), (-5 / 3.5, -170 / 3.5), nrm=[0, 1, 0])
N.append(mesh('road', m.save('road'), 'asphalt'))
m = Mesh()
m.quad([-5, 0.004, 12], [5, 0.004, 12], [5, 0.004, -32], [-5, 0.004, -32], (0, 1), (1, 1), (1, 0), (0, 0), nrm=[0, 1, 0])
N.append(mesh('puddles', m.save('puddles'), 'puddle'))
m = Mesh()
for x0, x1 in ((5.25, 9.5), (-9.5, -5.25)):
    m.quad([x0, 0.15, 15], [x1, 0.15, 15], [x1, 0.15, -170], [x0, 0.15, -170], (x0 / 2, 15 / 2), (x1 / 2, 15 / 2), (x1 / 2, -170 / 2), (x0 / 2, -170 / 2), nrm=[0, 1, 0])
N.append(mesh('sidewalks', m.save('sidewalks'), 'sidewalk'))
for nm, x0, x1 in (('curb_r', 5.0, 5.25), ('curb_l', -5.25, -5.0)):
    m = Mesh(); m.box([x0, 0, -170], [x1, 0.15, 15], tile=1.5); N.append(mesh(nm, m.save(nm), 'curb'))
m = Mesh()
def dashed(x, w, z0, z1, dash=None):
    z = z0
    while z > z1:
        ze = max(z1, z - (dash[0] if dash else z0 - z1))
        m.quad([x, 0.003, z], [x + w, 0.003, z], [x + w, 0.003, ze], [x, 0.003, ze], nrm=[0, 1, 0])
        z = ze - (dash[1] if dash else 0)
for x in (-0.2, 0.05):
    dashed(x, 0.11, 15, -170)
for x in (-4.7, 4.55):
    dashed(x, 0.13, 15, -170)
N.append(mesh('lines_y', m.save('lines'), 'paint_yellow'))
m = Mesh()
for i in range(10):
    x = -4.6 + i * 0.95
    m.quad([x, 0.003, -15], [x + 0.55, 0.003, -15], [x + 0.55, 0.003, -18.5], [x, 0.003, -18.5], nrm=[0, 1, 0])
N.append(mesh('crosswalk', m.save('crosswalk'), 'paint_white'))
m = Mesh()
m.quad([-3000, -0.05, 3000], [3000, -0.05, 3000], [3000, -0.05, -3000], [-3000, -0.05, -3000], nrm=[0, 1, 0])
N.append(mesh('far_ground', m.save('far_ground'), 'far_ground'))
m = Mesh(); m.box([-9.8, 0, -170], [-9.5, 0.95, 15], tile=1.5); N.append(mesh('seawall', m.save('seawall'), 'seawall'))
N.append(box('seawall_cap', [-9.9, 0.95, -170], [-9.4, 1.05, 15], 'deco_white'))

# ------------------------------------------------------------------ buildings (right side, facades face -X)
blocks = [(14, 2, 'mint', 9.5), (2, -11, 'pink', 12.5), (-11, -22, 'cream', 8.5), (-22, -36, 'aqua', 14),
          (-36, -47, 'peach', 10), (-47, -62, 'lilac', 12), (-62, -80, 'pink', 9), (-80, -100, 'mint', 13),
          (-100, -125, 'cream', 10), (-125, -160, 'peach', 15)]
for bi, (z1, z0, col, h) in enumerate(blocks):
    x0 = 9.5 + (0.6 if bi % 2 else 0)
    m = Mesh(); m.box([x0, 0, z0], [x0 + 14, h, z1], tile=3.0)
    N.append(mesh(f'bld{bi}', m.save(f'bld{bi}'), STUCCO[col]))
    floors = int((h - 1) // 3.4)
    for f in range(1, floors + 1):
        y = f * 3.4 - 0.2
        N.append(box(f'eyebrow{bi}_{f}', [x0 - 0.55, y, z0 + 0.3], [x0, y + 0.12, z1 - 0.3], 'deco_white'))
    N.append(box(f'parapet{bi}', [x0 - 0.12, h - 0.6, z0], [x0, h, z1], 'deco_white'))
    wm_dark, wm_lit, wm_frame = Mesh(), Mesh(), Mesh()
    for f in range(1, floors):
        y0 = f * 3.4 + 0.6
        n_w = int((z1 - z0 - 1.5) // 2.6)
        for k in range(n_w):
            zc = z0 + 1.2 + k * 2.6
            tgt = wm_lit if rng.random() < 0.35 else wm_dark
            tgt.quad([x0 + 0.12, y0, zc + 1.6], [x0 + 0.12, y0, zc], [x0 + 0.12, y0 + 1.7, zc], [x0 + 0.12, y0 + 1.7, zc + 1.6], nrm=[-1, 0, 0])
            # recess reveal (window set 12 cm into the wall) and a sill
            for (a_, b_) in (((y0, zc), (y0, zc + 1.6)), ((y0 + 1.7, zc), (y0 + 1.7, zc + 1.6))):
                wm_frame.quad([x0 - 0.001, a_[0], a_[1]], [x0 - 0.001, b_[0], b_[1]], [x0 + 0.12, b_[0], b_[1]], [x0 + 0.12, a_[0], a_[1]])
            wm_frame.quad([x0 - 0.001, y0, zc], [x0 - 0.001, y0 + 1.7, zc], [x0 + 0.12, y0 + 1.7, zc], [x0 + 0.12, y0, zc])
            wm_frame.quad([x0 - 0.001, y0 + 1.7, zc + 1.6], [x0 - 0.001, y0, zc + 1.6], [x0 + 0.12, y0, zc + 1.6], [x0 + 0.12, y0 + 1.7, zc + 1.6])
            wm_frame.box([x0 + 0.08, y0 + 0.82, zc], [x0 + 0.12, y0 + 0.88, zc + 1.6])
            wm_frame.box([x0 + 0.08, y0, zc + 0.77], [x0 + 0.12, y0 + 1.7, zc + 0.83])
            wm_frame.box([x0 - 0.06, y0 - 0.06, zc - 0.05], [x0 + 0.02, y0, zc + 1.65])
    if wm_dark.p: N.append(mesh(f'wind{bi}', wm_dark.save(f'wind{bi}'), 'glass_dark'))
    if wm_lit.p: N.append(mesh(f'winl{bi}', wm_lit.save(f'winl{bi}'), 'window_lit'))
    if wm_frame.p: N.append(mesh(f'winf{bi}', wm_frame.save(f'winf{bi}'), 'deco_white'))
    sm = Mesh(); sm.quad([x0 + 0.1, 0.4, z1 - 0.8], [x0 + 0.1, 0.4, z0 + 0.8], [x0 + 0.1, 2.6, z0 + 0.8], [x0 + 0.1, 2.6, z1 - 0.8], nrm=[-1, 0, 0])
    N.append(mesh(f'shop{bi}', sm.save(f'shop{bi}'), 'shopfront' if bi % 3 != 1 else 'glass_dark'))
    fm = Mesh()
    for zz in np.arange(z0 + 0.8, z1 - 0.79, 1.8):
        fm.box([x0 - 0.02, 0.4, zz - 0.04], [x0 + 0.1, 2.6, zz + 0.04])
    fm.box([x0 - 0.02, 2.58, z0 + 0.8], [x0 + 0.1, 2.66, z1 - 0.8]); fm.box([x0 - 0.02, 0.36, z0 + 0.8], [x0 + 0.1, 0.42, z1 - 0.8])
    N.append(mesh(f'shopf{bi}', fm.save(f'shopf{bi}'), 'frame_alu'))
    aw = Mesh(); za, zb = z1 - 1.0, max(z0 + 1.0, z1 - 8.0)
    aw.quad([x0 - 1.4, 2.75, za], [x0 - 1.4, 2.75, zb], [x0, 3.25, zb], [x0, 3.25, za], (0, 1), ((za - zb) / 2.0, 1), ((za - zb) / 2.0, 0), (0, 0))
    aw.quad([x0 - 1.4, 2.5, za], [x0 - 1.4, 2.5, zb], [x0 - 1.4, 2.75, zb], [x0 - 1.4, 2.75, za], (0, 1), ((za - zb) / 2.0, 1), ((za - zb) / 2.0, 0.8), (0, 0.8))
    N.append(mesh(f'awning{bi}', aw.save(f'awning{bi}'), ['awning_teal', 'awning_pink', 'awning_orange'][bi % 3]))
    if bi % 2 == 0:
        N.append(box(f'neonline{bi}', [x0 - 0.6, 3.15, z0 + 0.3], [x0 - 0.57, 3.18, z1 - 0.3], NEON['cyan' if bi % 4 == 0 else 'pink']))

def blade(name, x, z, ybase, letters, neon, tall=0.95):
    kids = []
    hgt = len(letters) * tall + 0.5
    kids.append(bbox(f'{name}_back', [-0.45, 0, -0.09], [0.45, hgt, 0.09], 'sign_back', 0.03))
    for i, ch in enumerate(letters):
        g = std_geo(f'ltr_{ch}', std='text', body=ch, font='Anton-Regular.ttf', size=0.85, extrude=0.025, align_x='center', align_y='bottom_baseline')
        kids.append(mesh(f'{name}_l{i}', g, neon, (0, hgt - 0.3 - (i + 1) * tall, 0.11)))
        kids.append(mesh(f'{name}_lb{i}', g, neon, (0, hgt - 0.3 - (i + 1) * tall, -0.11), q_yaw(math.pi)))
    path = [[-0.42, 0.05, 0.1], [0.42, 0.05, 0.1], [0.42, hgt - 0.05, 0.1], [-0.42, hgt - 0.05, 0.1], [-0.42, 0.05, 0.1]]
    circ = [[0.015 * math.cos(a), 0.015 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 9)]
    std_geo(f'{name}_tube', std='sweep', profile=circ, path=path, caps=False)
    kids.append(mesh(f'{name}_tube', f'{name}_tube', NEON['white' if neon != NEON['white'] else 'pink']))
    kids.append(box(f'{name}_arm1', [0.45, hgt - 0.4, -0.02], [1.0, hgt - 0.36, 0.02], 'steel'))
    kids.append(box(f'{name}_arm2', [0.45, 0.3, -0.02], [1.0, 0.34, 0.02], 'steel'))
    N.append(group(name, kids, (x, ybase, z)))

blade('sign_hotel', 8.6, -6.0, 3.6, list('DIMM'), NEON['pink'])
blade('sign_cache', 8.9, -28.0, 3.0, list('CACHE'), NEON['cyan'])
blade('sign_bar', 9.2, -55.0, 3.0, list('BYTE'), NEON['purple'])
def facade_text(name, body, x, y, z, size, neon, font='Fraunces-VF.ttf'):
    g = std_geo(f'{name}_g', std='text', body=body, font=font, size=size, extrude=0.03, align_x='center', align_y='center')
    N.append(mesh(name, g, neon, (x, y, z), q_yaw(-math.pi / 2)))
facade_text('txt_memory', 'Memory Lane', 9.3, 6.9, -4.5, 1.5, NEON['cyan'])
facade_text('txt_motel', 'MOTEL', 9.9, 8.6, -29.0, 1.6, NEON['pink'], 'Anton-Regular.ttf')
facade_text('txt_open', 'OPEN 24/7', 10.3, 2.9, -41.5, 0.7, NEON['orange'], 'Anton-Regular.ttf')

# ------------------------------------------------------------------ coconut palms (procedural, Poly Haven palm_bark)
def palm(name, pos, H, lean_dir, lean, seed, crown_s=1.0):
    r = np.random.default_rng(seed)
    ld = norm([math.cos(lean_dir), 0, math.sin(lean_dir)])
    K, S = 60, 16
    P, UV, tris = [], [], []
    spine = []
    for i in range(K + 1):
        t = i / K
        off = ld * lean * H * (t ** 1.7)
        spine.append(np.array([off[0], t * H, off[2]]))
    for i in range(K + 1):
        t = i / K
        c = spine[i]
        tang = norm(spine[min(i + 1, K)] - spine[max(i - 1, 0)])
        side = norm(np.cross(tang, [0, 0, 1])); fwd = np.cross(side, tang)
        rad = 0.25 - 0.04 * t + 0.14 * math.exp(-t * 18) + 0.006 * math.sin(i * 2.7)
        for j in range(S + 1):
            a = j / S * 2 * math.pi
            P.append(c + rad * (math.cos(a) * side + math.sin(a) * fwd))
            UV.append((j / S, -t * H / 0.9))
    for i in range(K):
        for j in range(S):
            a0 = i * (S + 1) + j; b0 = a0 + S + 1
            tris += [(a0, b0, a0 + 1), (a0 + 1, b0, b0 + 1)]
    trunk = smooth_save(f'{name}_trunk', P, UV, tris)
    top = spine[-1]
    kids = [mesh(f'{name}_t', trunk, 'palm_trunk'),
            {'type': 'asset', 'name': f'{name}_crown', 'file': 'assets/sf_fan_palm/realistic_hd_california_fan_palm_1625.glb',
             'translation': list(map(float, top - [0, 0.15, 0])), 'rotation': q_yaw(r.uniform(0, 6.28)), 'scale': [crown_s] * 3}]
    N.append(group(name, kids, pos, q_yaw(r.uniform(0, 6.28))))

for i, z in enumerate([-3.0, -16.0, -30.0, -43.0, -57.0, -72.0, -88.0, -106.0, -126.0]):
    palm(f'palm_l{i}', (-7.6 + rng.normal(0, 0.3), 0.15, z), rng.uniform(9.0, 15.0), rng.uniform(-0.4, 0.4) + math.pi * 0.05, rng.uniform(0.01, 0.05), 100 + i, rng.uniform(1.0, 1.25))
for i, z in enumerate([-7.0, -21.0, -38.0, -66.0, -90.0, -116.0]):
    palm(f'palm_r{i}', (7.7 + rng.normal(0, 0.2), 0.15, z), rng.uniform(10, 16), math.pi + rng.uniform(-0.3, 0.3), rng.uniform(0.01, 0.04), 200 + i, rng.uniform(1.0, 1.25))

# ------------------------------------------------------------------ street furniture (Poly Haven CC0)
for i, z in enumerate([-12.0, -32.0, -52.0, -72.0]):
    N.append({'type': 'asset', 'name': f'lamp_r{i}', 'file': 'assets/street_lamp_01/street_lamp_01_1k.gltf', 'translation': [8.3, 0.15, z]})
    N.append({'type': 'light', 'name': f'lamp_r{i}_light', 'shape': 'point', 'color': [1.0, 0.62, 0.3], 'energy': 120, 'radius': 0.12, 'translation': [8.3, 3.42, z]})
N.append({'type': 'asset', 'name': 'hydrant', 'file': 'assets/fire_hydrant/fire_hydrant_1k.gltf', 'translation': [6.0, 0.15, 3.2], 'rotation': q_yaw(-0.6),
          'nodes': {k: {'visible': False} for k in ['fire_hydrant', 'fire_hydrant_cap_01', 'fire_hydrant_cap_02', 'fire_hydrant_cap_03', 'fire_hydrant_chain']}})
N.append({'type': 'asset', 'name': 'utilbox', 'file': 'assets/utility_box_01/utility_box_01_1k.gltf', 'translation': [8.7, 0.15, 1.0], 'rotation': q_yaw(-math.pi / 2)})
N.append({'type': 'asset', 'name': 'trashcan', 'file': 'assets/metal_trash_can/metal_trash_can_1k.gltf', 'translation': [6.2, 0.15, -3.5], 'rotation': q_yaw(0.3)})
# ------------------------------------------------------------------ RAM sticks as instances
RAM_SIZE = (0.13335, 0.03125, 0.0035)      # DDR5 UDIMM outline; thickness incl. chips
DMM = 0.001
def _semicircle(cx, cy, r, a0, a1, n=8):
    return [[cx + r * math.cos(a), cy + r * math.sin(a)] for a in np.linspace(a0, a1, n)]
_W, _H = 133.35, 31.25
_out = [[1.0, 0], [61.2, 0], [61.2, 3.6], [62.8, 3.6], [62.8, 0], [_W - 1.0, 0], [_W, 1.0], [_W, 14.2]]
_out += _semicircle(_W, 16.5, 2.3, -math.pi / 2, -3 * math.pi / 2)[1:-1]
_out += [[_W, 18.8], [_W, _H], [0, _H], [0, 18.8]]
_out += _semicircle(0, 16.5, 2.3, math.pi / 2, -math.pi / 2)[1:-1]
_out += [[0, 14.2], [0, 1.0]]
G['dimm_pcb'] = {'std': 'extrude', 'outline': [[(x - _W / 2) * DMM, (y - _H / 2) * DMM] for x, y in _out], 'depth': 0.0012}
std_geo('dimm_chip', std='box', size=[0.0105, 0.0115, 0.0010])
std_geo('dimm_pmic', std='box', size=[0.005, 0.005, 0.0008])
m_ = Mesh(); m_.quad([-0.035, -0.009, 0], [0.035, -0.009, 0], [0.035, 0.009, 0], [-0.035, 0.009, 0]); m_.save('dimm_sticker')
img('dimm_col', 'tex/dimm_pcb.png'); img('dimm_met', 'tex/dimm_metal.png', 'Non-Color'); img('dimm_rgh', 'tex/dimm_rough.png', 'Non-Color')
img('chip_top', 'tex/chip_top.png'); img('dimm_stk', 'tex/dimm_sticker.png')
mat('dimm_pcb', base_color=T('dimm_col'), base_metalness=T('dimm_met'), specular_roughness=T('dimm_rgh'))
mat('dimm_chip', base_color=T('chip_top'), specular_roughness=0.55)
mat('dimm_sticker', base_color=T('dimm_stk'), specular_roughness=0.45)
# chip centres in module coordinates (x right, y up, origin at the board centre), from the silkscreen layout
CHIPS = [((8.0 + i * 15.6 + (3.0 if i >= 4 else 0) + 5.25 - _W / 2) * DMM, (_H - 16.2 - _H / 2) * DMM) for i in range(8)]

def ram_set(name, xforms, glow_mode=None, glow_mat=None, sticker=True):
    """Instance sets for DDR5 modules: board, eight chips, PMIC, rear sticker. xforms: (centre, quat)."""
    def inst(nm, geo, matn, T_, R_):
        B[nm + '_T'] = {'type': 'vec3', 'data': [list(map(float, t)) for t in T_]}
        B[nm + '_R'] = {'type': 'vec4', 'data': [list(map(float, r)) for r in R_]}
        return {'type': 'mesh', 'name': nm, 'geometry': geo, 'materials': [matn], 'instances': {'attributes': {'TRANSLATION': nm + '_T', 'ROTATION': nm + '_R'}}}
    P = [np.asarray(p, float) for p, q in xforms]; Q = [list(q) for p, q in xforms]
    out = [inst(f'{name}_pcb', 'dimm_pcb', 'dimm_pcb', P, Q)]
    ct, cq = [], []
    for p, q in zip(P, Q):
        for cx, cy in CHIPS:
            ct.append(p + rot(q, [cx, cy, 0.0006 + 0.0005])); cq.append(q)
    out.append(inst(f'{name}_chips', 'dimm_chip', 'dimm_chip', ct, cq))
    out.append(inst(f'{name}_pmic', 'dimm_pmic', 'dimm_chip', [p + rot(q, [0.0, 0.0105, 0.001]) for p, q in zip(P, Q)], Q))
    if sticker:
        out.append(inst(f'{name}_stk', 'dimm_sticker', 'dimm_sticker', [p + rot(q, [0, 0.003, -0.00062]) for p, q in zip(P, Q)], [q_mul(q, q_axis([0, 1, 0], math.pi)) for q in Q]))
    return out

# ------------------------------------------------------------------ crate of RAM
def crate(name, t=(0, 0, 0), r=None, full=True, glow='mixed'):
    """Black ESD tote: ribbed walls, rolled top lip, handle recesses, labels on both long sides, pink foam insert."""
    w, h, d = 0.5, 0.24, 0.4
    wt = 0.012
    P_ = 'crate_plastic'
    kids = [bbox(f'{name}_bot', [-w / 2 + 0.01, 0, -d / 2 + 0.01], [w / 2 - 0.01, 0.018, d / 2 - 0.01], P_, 0.006),
            bbox(f'{name}_wl', [-w / 2, 0.005, -d / 2], [-w / 2 + wt, h, d / 2], P_, 0.005),
            bbox(f'{name}_wr', [w / 2 - wt, 0.005, -d / 2], [w / 2, h, d / 2], P_, 0.005),
            bbox(f'{name}_wb', [-w / 2, 0.005, -d / 2], [w / 2, h, -d / 2 + wt], P_, 0.005),
            bbox(f'{name}_wf', [-w / 2, 0.005, d / 2 - wt], [w / 2, h, d / 2], P_, 0.005)]
    # rolled lip around the top
    for k_, (lo, hi) in enumerate((([-w / 2 - 0.008, h - 0.018, -d / 2 - 0.008], [w / 2 + 0.008, h, -d / 2 + 0.004]),
                                   ([-w / 2 - 0.008, h - 0.018, d / 2 - 0.004], [w / 2 + 0.008, h, d / 2 + 0.008]),
                                   ([-w / 2 - 0.008, h - 0.018, -d / 2], [-w / 2 + 0.004, h, d / 2]),
                                   ([w / 2 - 0.004, h - 0.018, -d / 2], [w / 2 + 0.008, h, d / 2]))):
        kids.append(bbox(f'{name}_lip{k_}', lo, hi, P_, 0.006))
    # vertical ribs on the long sides, handle recesses on the ends
    for sgn in (-1, 1):
        for xr in (-0.17, -0.06, 0.06, 0.17):
            z0_ = sgn * d / 2
            kids.append(bbox(f'{name}_rib{sgn}{xr}', [xr - 0.006, 0.02, min(z0_, z0_ + sgn * 0.007)], [xr + 0.006, h - 0.02, max(z0_, z0_ + sgn * 0.007)], P_, 0.003))
        x0_ = sgn * (w / 2 + 0.0005)
        kids.append(box(f'{name}_hdl{sgn}', [min(x0_, x0_ + sgn * 0.002), h - 0.07, -0.06], [max(x0_, x0_ + sgn * 0.002), h - 0.035, 0.06], 'crate_hole'))
    if full:
        kids.append(box(f'{name}_foam', [-w / 2 + wt, 0.018, -d / 2 + wt], [w / 2 - wt, h - 0.08, d / 2 - wt], 'crate_foam'))
    if 'crate_label_geo' not in G:
        lm = Mesh(); lm.quad([-0.13, 0.06, 0], [0.13, 0.06, 0], [0.13, 0.19, 0], [-0.13, 0.19, 0]); lm.save('crate_label_geo')
    kids.append(mesh(f'{name}_lbl', 'crate_label_geo', 'crate_label', (0.0, 0, d / 2 + 0.0085)))
    kids.append(mesh(f'{name}_lbl2', 'crate_label_geo', 'crate_label', (0.0, 0, -d / 2 - 0.0085), q_yaw(math.pi)))
    if full:
        xf = []
        for row in range(3):
            for col in range(15):
                z = -0.13 + row * 0.13
                xf.append(([-0.21 + col * 0.03, h - 0.08 + 0.012 + rng.normal(0, 0.003), z + rng.normal(0, 0.002)], q_mul(q_yaw(math.pi / 2), q_axis([0, 0, 1], rng.normal(0, 0.04)))))
        kids += ram_set(f'{name}_ram', xf, glow)
    return group(name, kids, t, r)

# ------------------------------------------------------------------ crew (MakeHuman CC0 bodies + CC0/CC-BY garments, posed here)
CMAT = crew.materials(img, mat, T)
C = crew

def person(name, shape, outfit, pose, t, yaw, crate_mode=None):
    parts, J = mh.build(shape, outfit, pose)
    kids = [{'type': 'mesh', 'name': f'{name}_{p["name"]}', 'geometry': save_part(f'{name}_{p["name"]}', p), 'materials': [CMAT[p['name']]]} for p in parts]
    if crate_mode:
        wl, wr = np.asarray(J['wrist.L']), np.asarray(J['wrist.R'])
        mid = (wl + wr) / 2
        span = wr - wl; ang = math.atan2(-span[2], span[0]) if crate_mode != 'end' else 0.0
        if crate_mode == 'carry':      # hands under the crate's ends, crate held in front
            c0 = mid + np.array([0, -0.035, 0.10])
        elif crate_mode == 'above':
            c0 = mid + np.array([0, 0.03, 0.12])
        else:
            c0 = mid + np.array([0, -0.035, 0.08])
        kids.append(crate(f'{name}_crate', c0, q_yaw(ang)))
    node = group(name, kids, t, q_yaw(yaw))
    return node, J

# ------------------------------------------------------------------ armored truck: Sketchfab CC-BY model (StlMaster), x3.3 to life size
# group frame: metres, origin at the model origin (1.096 m above the road), +Z toward the cab, rear door plane at z = -5.97
TS = 3.3
TT = np.array([-0.28, 1.096, -6.99])
TA = math.pi + math.radians(-15)
GY = -1.096                     # road height in the group frame
FLOOR = -0.066                  # cargo floor height in the group frame
REAR = -1.81 * TS
def truck_to_world(p):
    return TT + rot(q_yaw(TA), p)
TR = []
hide = ['Cylinder_6', 'Plane.007_52', 'Plane.005_53'] + [f'Text.{k:03d}_{k + 57}' for k in range(9, 18)]
TR.append({'type': 'asset', 'name': 'sf_truck', 'file': 'assets/sf_armored_truck/armored_truck_bank_security.glb', 'scale': [TS] * 3,
           'nodes': {h: {'visible': False} for h in hide},
           'materials': {'Material': 'truck_body', 'Material.004': 'chrome', 'Material.003': 'chassis'}})
img('livery4', 'tex/livery_side.jpg'); img('livery4_r', 'tex/livery_rough.jpg', 'Non-Color')
mat('truck_body', base_color=[0.006, 0.034, 0.040], specular_roughness=0.38, coat_weight=0.5, coat_roughness=0.12)
mat('livery4', base_color=T('livery4'), geometry_normal=T('paint_n'), specular_roughness=T('livery4_r'), coat_weight=0.6, coat_roughness=0.08)
# livery decal on the flat upper side panel facing the camera (model -X side); u runs rear -> cab
lx = -0.3765 * TS - 0.004
m = Mesh(); z0_, z1_, y0_, y1_ = -1.78 * TS, -0.62 * TS, 0.17 * TS, 0.62 * TS
m.quad([lx, y1_, z0_], [lx, y1_, z1_], [lx, y0_, z1_], [lx, y0_, z0_], (0, 0), (1, 0), (1, 1), (0, 1), nrm=[-1, 0, 0])
TR.append(mesh('truck_livery', m.save('truck_livery4'), 'livery4'))
# open rear door: hinged on the model's +X side of the doorway, swung out ~100 degrees
DW4, DH4, DT4 = 0.32 * TS, 0.57 * TS, 0.06
dk = [bbox('door4_slab', [-DW4, 0, -DT4], [0, DH4, 0], 'truck_body', 0.02)]
m = Mesh(); m.quad([-DW4, 0, -DT4 - 0.002], [0, 0, -DT4 - 0.002], [0, DH4, -DT4 - 0.002], [-DW4, DH4, -DT4 - 0.002], (1, 1), (0, 1), (0, 0), (1, 0), nrm=[0, 0, -1])
dk.append(mesh('door4_out', m.save('door4_out'), 'door_outer'))
m = Mesh(); m.quad([0, 0, 0.002], [-DW4, 0, 0.002], [-DW4, DH4, 0.002], [0, DH4, 0.002], (1, 1), (0, 1), (0, 0), (1, 0), nrm=[0, 0, 1])
dk.append(mesh('door4_in', m.save('door4_in'), 'door_inner'))
for k_, y_ in enumerate((0.2, 0.5, 1.5, 1.75)):
    dk.append(bbox(f'door4_rib{k_}', [-DW4 + 0.06, y_ - 0.025, 0], [-0.06, y_ + 0.025, 0.035], 'lining', 0.008))
dk.append(bbox('door4_lockbar', [-DW4 + 0.2, 0.05, 0.02], [-DW4 + 0.24, DH4 - 0.05, 0.06], 'steel', 0.01))
dk.append(box('door4_handle', [-DW4 + 0.1, DH4 * 0.45, -DT4 - 0.05], [-DW4 + 0.14, DH4 * 0.45 + 0.3, -DT4], 'chrome'))
TR.append(group('door4', dk, (0.16 * TS, -0.02 * TS, REAR), q_yaw(math.radians(-100))))
# vault interior: modules racked on both walls, LED strips, ceiling panel
xf_ram = []
for side in (-1, 1):
    xw = side * 1.13
    TR.append(box(f'rackback4{side}', [xw - 0.006, FLOOR + 0.1, REAR + 0.15], [xw + 0.006, 1.9, -2.3], 'chassis'))
    for y in np.arange(FLOOR + 0.16, 1.86, 0.040):
        for z in np.arange(REAR + 0.3, -2.4, 0.142):
            if rng.random() < 0.05: continue
            xf_ram.append(([xw - side * 0.008, y, z], q_yaw(-side * math.pi / 2)))
    TR.append(box(f'led4{side}', [side * 0.9 - 0.02, 1.93, REAR + 0.2], [side * 0.9 + 0.02, 1.95, -2.4], 'neon_white'))
TR += ram_set('tr_ram', xf_ram, sticker=False)
TR.append(box('vault_floor', [-1.2, FLOOR - 0.02, REAR], [1.2, FLOOR, -2.2], 'lining'))
TR.append({'type': 'light', 'name': 'tr_ceiling', 'shape': 'rectangle', 'size': 0.5, 'size_y': 3.2, 'energy': 260, 'color': [0.7, 0.88, 1.0],
           'translation': [0, 1.9, (REAR - 2.3) / 2], 'rotation': q_axis([1, 0, 0], -math.pi / 2)})
for i, (x, z) in enumerate([(-0.55, -3.0), (0.5, -3.6), (-0.5, -4.4)]):
    for k in range(3 if i % 2 == 0 else 2):
        TR.append(crate(f'tr_crate{i}_{k}', (x, FLOOR + k * 0.25, z), q_yaw(rng.normal(0, 0.08))))

# doorway: A on the cargo floor hands a crate down to B on the street (figures face +Z: rear-facing means yaw pi)
nA, JA = person('crew_a', C.SHAPE_A, [C.COVERALLS, C.VEST, C.BALACLAVA, C.EYES, C.GLOVES, C.BOOTS], C.hand_down(lean=38), (-0.05, FLOOR, REAR + 0.35), math.pi, crate_mode='end')
TR.append(nA)
nB, JB = person('crew_b', C.SHAPE_B, [C.JACKET, C.HELMET, C.BANDANA, C.GLOVES, C.SNEAKERS], C.receive(), (-0.1, GY, REAR - 1.05), 0.0)
TR.append(nB)
N.append(group('truck', TR, TT, q_yaw(TA)))

# hero: masked crew C walks a crate of DDR5 out of frame toward the getaway car behind the camera, in focus
HERO_POS = np.array([2.0, 0.0, 2.2])
nC, JC = person('crew_c', C.SHAPE_C, [C.COVERALLS, C.VEST, C.BALACLAVA, C.EYES, C.GLOVES, C.BOOTS], C.carry(stride=0.7, lean=6, crate_h=-0.3), HERO_POS, math.radians(48), crate_mode='carry')
N.append(nC)
nD, JD = person('crew_d', C.SHAPE_A, [C.SHIRT, C.BALACLAVA, C.EYES, C.GLOVES, C.SNEAKERS], C.lookout(), (2.9, 0.0, -2.6), math.radians(-100))
N.append(nD)

ht_pos = truck_to_world([-1.35, GY, REAR - 1.6])
N.append({'type': 'asset', 'name': 'handtruck', 'file': 'assets/hand_truck/hand_truck_1k.gltf', 'translation': list(map(float, ht_pos)), 'rotation': q_mul(q_yaw(math.radians(-15) + 2.6), q_axis([1, 0, 0], -0.12))})
for i in range(3):
    N.append(crate(f'ht_crate{i}', ht_pos + rot(q_yaw(math.radians(-15) + 2.6), [0, 0.05 + i * 0.25, 0.3]), q_yaw(math.radians(-15) + 2.6 + math.pi + rng.normal(0, 0.05))))

# foreground: one crate set down upright on the wet road, a second dropped on its side spilling modules toward the lens
cam_xz = np.array([2.35, 6.7])
up_c = np.array([1.3, 0.0, 3.05])
N.append(crate('set_crate', up_c, q_yaw(math.atan2(cam_xz[0] - up_c[0], cam_xz[1] - up_c[2]) + 0.25)))
drop = np.array([0.15, 0.0, 3.2])
dyaw = math.radians(135)   # opening (local -X after the tip) toward camera-right, spill fans across the view
tip = q_mul(q_yaw(dyaw), q_axis([0, 0, 1], math.pi / 2))
N.append(crate('drop_crate', drop + np.array([0, 0.258, 0]), tip, full=False))
xf = []
a0, a1 = truck_to_world([0.0, GY, REAR - 0.5]), np.array([1.6, 0, 4.2])
a0[1] = 0
for i in range(220):
    t = rng.beta(0.8, 1.2)
    p = a0 + (a1 - a0) * t + np.array([rng.normal(0, 0.35 + 0.4 * t), 0, rng.normal(0, 0.3 + 0.25 * t)])
    lift = abs(rng.normal(0, 0.3))
    q = q_mul(q_yaw(rng.uniform(0, 6.28)), q_axis([1, 0, 0], (-1 if rng.random() < 0.7 else 1) * (math.pi / 2 - lift)))
    p[1] = 0.0012 + math.sin(lift) * RAM_SIZE[1] / 2
    xf.append((p, q))
# modules sliding out of the dropped crate's mouth: a fanned pile on the road, some propped on each other
mouth_dir = rot(q_yaw(dyaw), [-1.0, 0, 0]); side_dir = np.array([-mouth_dir[2], 0, mouth_dir[0]])
for k in range(26):
    t = (k + rng.random()) / 26
    dist = 0.05 + 0.6 * t ** 0.8
    p = drop + mouth_dir * (0.22 + dist) + side_dir * rng.normal(0, 0.06 + 0.25 * t)
    lift = 0.0 if rng.random() < 0.6 else rng.uniform(0.15, 0.6)
    q = q_mul(q_yaw(rng.uniform(0, 6.28)), q_axis([1, 0, 0], -math.pi / 2 + lift))
    p[1] = 0.0018 + math.sin(lift) * RAM_SIZE[1] / 2 + (0.0035 if k % 3 == 0 else 0)
    xf.append((p, q))
for k in range(8):                       # still inside the crate, lying on the lower wall
    lp = np.array([-0.21, 0.04 + 0.025 * (k % 4), -0.12 + 0.07 * (k // 2)])
    xf.append((drop + np.array([0, 0.258, 0]) + rot(tip, lp), q_mul(tip, q_mul(q_axis([0, 0, 1], -math.pi / 2), q_axis([1, 0, 0], -math.pi / 2)))))
xf = [(p, q) for p, q in xf if math.hypot(p[0] - 2.35, p[2] - 6.7) > 2.7]
N += ram_set('spill_ram', xf)

# ------------------------------------------------------------------ lights, sky, camera
frag = json.loads((HERE / 'env/sky_fragment.json').read_text())
for k, v in frag['images'].items():
    I[k] = v
M.update(frag['materials'])
src = norm([0.536, 0.0, 0.844]); dst = norm([0.12, 0.0, -0.99])
SKY_Q = q_yaw(math.atan2(src[2], src[0]) - math.atan2(dst[2], dst[0]))
N.append({'type': 'light', 'name': 'sky', 'shape': 'environment', 'material': 'sky_radiance', 'energy': 0.15, 'rotation': SKY_Q})
SUN_DIR = norm([-0.45, 0.10, -0.89])
N.append({'type': 'light', 'name': 'sun', 'shape': 'sun', 'color': [1.0, 0.5, 0.18], 'energy': 16.0, 'angle': 0.012,
          'translation': list(map(float, SUN_DIR * 200)), 'target': [0, 0, 0]})
N.append({'type': 'light', 'name': 'neon_spill_pink', 'shape': 'rectangle', 'size': 1.0, 'size_y': 4.0, 'energy': 400, 'color': [1.0, 0.1, 0.5],
          'translation': [8.2, 4.5, -9.0], 'target': [6.5, 0, -11]})
N.append({'type': 'light', 'name': 'neon_spill_cyan', 'shape': 'rectangle', 'size': 1.0, 'size_y': 3.0, 'energy': 400, 'color': [0.1, 0.8, 1.0],
          'translation': [7.6, 3.5, -28.0], 'target': [0, 0, -24]})
N.append({'type': 'light', 'name': 'shop_spill', 'shape': 'rectangle', 'size': 6.0, 'size_y': 2.0, 'energy': 900, 'color': [1.0, 0.66, 0.38],
          'translation': [9.4, 1.6, 4.0], 'rotation': q_yaw(-math.pi / 2)})
# cool spill from the open vault doors, rimming the crew from behind
dsp = truck_to_world([0.0, 1.0, REAR - 0.6])
N.append({'type': 'light', 'name': 'vault_spill', 'shape': 'rectangle', 'size': 2.0, 'size_y': 2.0, 'energy': 220, 'color': [0.7, 0.85, 1.0],
          'translation': list(map(float, dsp)), 'target': list(map(float, HERO_POS + np.array([0, 1.3, 0]))), 'visible_glossy': False})
# getaway car behind camera-right, headlights on: the key light on the crew
for i, x in enumerate((7.0, 8.4)):
    N.append({'type': 'light', 'name': f'getaway_head{i}', 'shape': 'spot', 'color': [1.0, 0.86, 0.68], 'energy': 1300, 'radius': 0.07,
              'spot_size': 0.75, 'spot_blend': 0.5, 'translation': [x, 0.78, 8.2 - 0.5 * i], 'target': [1.4, 0.8, 3.0]})
mat('cop_paint', base_color=[0.01, 0.01, 0.012], specular_roughness=0.2, coat_weight=1.0, coat_roughness=0.03)
mat('cop_red', base_weight=0, emission_color=[1.0, 0.02, 0.02], emission_luminance=400)
mat('cop_blue', base_weight=0, emission_color=[0.05, 0.2, 1.0], emission_luminance=400)
for i, (x, z) in enumerate([(1.6, -62.0), (-2.2, -75.0)]):
    N.append(box(f'copbar_r{i}', [x - 0.6, 1.40, z - 0.2], [x - 0.05, 1.50, z + 0.05], 'cop_red'))
    N.append(box(f'copbar_b{i}', [x + 0.05, 1.40, z - 0.2], [x + 0.6, 1.50, z + 0.05], 'cop_blue'))
    prof = [[-2.45, 0.32], [2.45, 0.32], [2.5, 0.62], [2.3, 0.82], [1.0, 0.92], [0.55, 1.38], [-0.9, 1.40], [-1.55, 0.98], [-2.45, 0.9], [-2.5, 0.6]]
    std_geo('sedan_body', std='extrude', outline=prof, depth=1.86, bevel_depth=0.06, bevel_resolution=3)
    N.append(mesh(f'copcar{i}', 'sedan_body', 'cop_paint', (x, 0, z), q_yaw(-math.pi / 2)))
    for wx in (-1.5, 1.45):
        for wz in (-0.86, 0.86):
            N.append(mesh(f'copwheel{i}{wx}{wz}', std_geo('copwheel', std='cylinder', radius=0.33, height=0.24, segments=24), 'rubber', (x + wz, 0.33, z + wx), q_axis([0, 0, 1], math.pi / 2)))
    for hx in (-0.62, 0.62):
        N.append(bbox(f'cophead{i}{hx}', [x + hx - 0.17, 0.62, z + 2.44], [x + hx + 0.17, 0.72, z + 2.52], 'head_lamp', 0.02))
    N.append({'type': 'light', 'name': f'cop_lr{i}', 'shape': 'point', 'color': [1, 0.05, 0.05], 'energy': 600, 'radius': 0.2, 'translation': [x - 0.35, 1.8, z]})
    N.append({'type': 'light', 'name': f'cop_lb{i}', 'shape': 'point', 'color': [0.1, 0.25, 1], 'energy': 600, 'radius': 0.2, 'translation': [x + 0.35, 1.8, z]})

CAM_POS = np.array([2.35, 1.2, 6.7])
CAM_TGT = np.array([-0.8, 0.42, -2.5])
fwd = norm(CAM_TGT - CAM_POS)
hero_chest = HERO_POS + np.array([0, 1.2, 0])
focus = float(np.dot(hero_chest - CAM_POS, fwd))
LENS, FSTOP = 35.0, 5.6
M['cam_optics'] = {'program': 'std/camera', 'inputs': {'lens': LENS, 'use_dof': True, 'focus_distance': focus, 'aperture_fstop': FSTOP, 'aperture_blades': 9, 'clip_start': 0.05, 'clip_end': 3000.0}}
N.append({'type': 'camera', 'name': 'cam', 'translation': list(map(float, CAM_POS)), 'target': list(map(float, CAM_TGT)), 'material': 'cam_optics'})

# ------------------------------------------------------------------ compositor: bloom (lens glow), grade, grain
def bloom_chain(levels=6, threshold=1.0, strength=0.2):
    st = [{'name': 'orig', 'material': {'program': {'file': 'shaders/source.slang'},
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
scene['composition']['compositor'] = bloom_chain() + [{'name': 'grade', 'material': {'program': {'file': 'shaders/grade.slang'}, 'inputs': {'source': {'step': 'bloomed'}, 'depth': {'channel': 'depth'}}}}]
scene['composition']['view'] = {'program': 'std/agx', 'inputs': {'exposure': 0.2, 'look': 'medium_high_contrast'}}

# Bake the neon letter geometry so the prepared scene needs no fonts.
for name, geometry in list(G.items()):
    if geometry.get('std') != 'text':
        continue
    options = {key: value for key, value in geometry.items() if key != 'std'}
    options['name'] = name
    options['font'] = str(FONTS / options['font'])
    mesh_data = json.loads(subprocess.check_output(['vork', 'std', 'text', json.dumps(options)]))
    B.update(mesh_data['buffers'])
    G[name] = mesh_data['geometry'][name]

shader_dir = HERE / 'shaders'
shader_dir.mkdir(exist_ok=True)
for shader in (SOURCE / 'shaders').glob('*.slang'):
    copy2(shader, shader_dir / shader.name)

(HERE / 'scene.json').write_text(json.dumps(scene, indent=1) + '\n')
print('nodes', len(N), 'focus', round(focus, 2), 'buffers', len(B), 'geometry', len(G))
