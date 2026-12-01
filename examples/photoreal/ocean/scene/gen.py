#!/usr/bin/env python3
"""Bake one ocean shot at a specified time into generated/scene_<shot>.json.

The sea is a Tessendorf FFT field (ocean.py) baked into a camera-projected grid: vertices uniform in screen space
(about one per --px pixels) out to a 20 km horizon with earth curvature, displaced in numpy (height plus choppy
horizontal displacement), then closed into a water body (skirt + bottom). The body is std/openpbr water
(IOR 1.333, no tint) and a separate closed carrier just inside it holds the absorbing, scattering sea water
(water.slang). Foam comes from the displacement Jacobian with a few seconds of history; it lowers
transmission_weight (white diffuse base) through a vertex attribute. Unresolved slope variance (cascades finer than
the grid) goes into a roughness attribute. Boats are fal/Rodin generations (assets/boats/), flattened by glbx.py, set on the
surface by a plane fit over the hull footprint; the water under each hull is carved below the keel so open hulls
stay dry.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import glbx
import ocean as OC

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "generated"
GEO = GENERATED / "geo"
R_EARTH = 6.371e6

# ------------------------------------------------------------------ shots
SHOTS = {
    # weathered fishing boat riding a swell at golden hour, low sun glittering on the water
    'golden': dict(env='wasteland_clouds_puresky', hdr='env/wasteland_clouds_puresky_8k.hdr', env_energy=1.0,
                   sun_angle=0.012, sun_energy_mul=1.0, env_yaw=0.0,
                   sea=dict(U10=7.0, wind_dir_deg=-60, fetch=120e3, spread_s=5, chop=0.9, seed=3,
                            swell=dict(height=1.6, period=10.5, dir_deg=-75, spread_s=30)),
                   t=812.0, cam=dict(pos=[0, 1.75, 0], look_at_sun=True, yaw_off=-6.0, pitch=-1.0, lens=55, move=[-0.15, 0.0, 0.45]),
                   boats=[dict(model='fishing', length=6.2, dist=23.0, bearing=-9.0, yaw=72.0, draft=0.42, tilt=0.8, drift=[0.05, 0.0])],
                   water=dict(absorption=[0.32, 0.06, 0.035], scattering=[0.05, 0.06, 0.068], anisotropy=0.8),
                   foam=dict(lo=0.72, hi=0.79, gain=1.0), exposure=-1.0, fstop=None, contact=0.8),
    # calm dawn: a rowing boat on glassy water, mist and reflections
    'dawn': dict(env='qwantani_dawn_puresky', hdr='env/qwantani_dawn_puresky_8k.hdr', env_energy=1.0,
                 sun_angle=None, sun_energy_mul=1.0, env_yaw=0.0,
                 sea=dict(U10=1.6, wind_dir_deg=30, fetch=20e3, spread_s=8, chop=0.6, seed=8,
                          swell=dict(height=0.35, period=13.0, dir_deg=100, spread_s=60)),
                 t=300.0, cam=dict(pos=[0, 1.15, 0], yaw=200.0, pitch=-2.0, lens=40, move=[0.22, 0.0, 0.12]),
                 boats=[dict(model='rowing', length=4.3, dist=11.0, bearing=8.0, yaw=-25.0, draft=0.20, tilt=0.9, drift=[0.06, 0.03])],
                 water=dict(absorption=[0.30, 0.06, 0.04], scattering=[0.04, 0.05, 0.055], anisotropy=0.8),
                 foam=dict(lo=-1.0, hi=-0.5, gain=0.0), exposure=-0.3, fstop=None, contact=0.0,
                 fog=dict(size=[900.0, 40.0, 900.0], scattering=[0.012, 0.0125, 0.013], absorption=[0.0005] * 3,
                          anisotropy=0.6, falloff=0.35, base=-0.4)),
    # low over the water towards a sailboat at sunset, backlit crests
    'skim': dict(env='industrial_sunset_02_puresky', hdr='env/industrial_sunset_02_puresky_8k.hdr', env_energy=1.0,
                 sun_angle=0.012, sun_energy_mul=1.0, env_yaw=0.0,
                 sea=dict(U10=7.0, wind_dir_deg=200, fetch=80e3, spread_s=5, chop=0.95, seed=21, amp_scale=0.5,
                          swell=dict(height=0.8, period=9.0, dir_deg=170, spread_s=25)),
                 t=455.0, cam=dict(pos=[0, 0.9, 0], look_at_sun=True, yaw_off=4.0, pitch=1.5, lens=24, move=[0.0, 0.0, 1.6]),
                 boats=[dict(model='sail', length=8.5, dist=48.0, bearing=-3.0, yaw=95.0, draft=0.55, tilt=0.6, sailcloth=True)],
                 water=dict(absorption=[0.32, 0.06, 0.035], scattering=[0.05, 0.06, 0.068], anisotropy=0.8),
                 foam=dict(lo=0.74, hi=0.80, gain=1.0), exposure=-0.5, fstop=None, contact=0.4),
}
def resolution(value):
    try:
        width, height = map(int, value.lower().split("x"))
        if width > 0 and height > 0:
            return width, height
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a resolution such as 1920x1080")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("shot", choices=SHOTS)
parser.add_argument("--t", type=float, default=0.0, help="seconds into the shot")
parser.add_argument("--res", type=resolution, default="1920x1080", help="bake and render resolution")
parser.add_argument("--px", type=float, default=1.5, help="target grid spacing in pixels")
args = parser.parse_args()
if not math.isfinite(args.t):
    parser.error("--t must be finite")
if not math.isfinite(args.px) or args.px <= 0:
    parser.error("--px must be finite and positive")
SHOT, TCLIP, RES, PX = args.shot, args.t, args.res, args.px
S = SHOTS[SHOT]

if not (GENERATED / f'env/{S["env"]}_frag.json').is_file():
    parser.exit(1, "Prepare the skies first with python scene/prep.py.\n")
GEO.mkdir(exist_ok=True)
(GENERATED / 'tex').mkdir(exist_ok=True)

scene = {'version': 2,
         'composition': {'space': '3d', 'view': {'program': 'std/agx', 'inputs': {'exposure': S['exposure'], 'look': 'medium_high_contrast'}}},
         'render': {'resolution': list(RES), 'camera': 'cam', 'background': 'environment'},
         'programs': {'water': {'file': 'shaders/water.slang'}},
         'buffers': {}, 'geometry': {}, 'images': {}, 'materials': {}, 'nodes': []}
B, Gm, I, M, N = (scene[k] for k in ('buffers', 'geometry', 'images', 'materials', 'nodes'))
STATS = {'tris': 0}


def f3(v): return [float(x) for x in v]


def qaxis(ax, a):
    ax = np.asarray(ax, float); ax = ax / np.linalg.norm(ax); s = math.sin(a / 2)
    return np.array([*(ax * s), math.cos(a / 2)])


def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_q(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return np.array([s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if i == 1:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return np.array([(R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4, (R[1, 0] - R[0, 1]) / s])


def buf(name, arr, typ):
    f = f'geo/{SHOT}_{name}.bin'
    a = np.ascontiguousarray(arr, np.uint32 if typ == 'u32' else np.float32)
    a.tofile(GENERATED / f)
    B[f'{SHOT}_{name}'] = {'file': f, 'type': typ, 'count': int(len(a) if typ != 'u32' else a.size)}
    return f'{SHOT}_{name}'


def smooth_normals(P, T):
    Nn = np.zeros_like(P)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3): np.add.at(Nn, T[:, k], fn)
    return Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-20)


# ------------------------------------------------------------------ environment: HDRI + extracted sun (vork std environment)
frag = json.loads((GENERATED / f'env/{S["env"]}_frag.json').read_text())
I['environment_image'] = {'file': S['hdr'], 'color_space': 'Linear Rec.709', 'wrap_t': 'clamp_to_edge'}
I['environment_lighting_weight'] = {'file': f'env/{S["env"]}_w.exr', 'color_space': 'Non-Color', 'wrap_t': 'clamp_to_edge'}
M['environment_radiance'] = {'program': 'std/environment_image',
                             'inputs': {'image': {'image': 'environment_image'}, 'lighting_weight': {'image': 'environment_lighting_weight'}}}
QENV = qaxis([0, 1, 0], math.radians(S['env_yaw']))
SUN_DIR = None
for n in frag['nodes']:
    if n.get('shape') == 'environment':
        N.append({'type': 'light', 'shape': 'environment', 'name': 'sky', 'material': 'environment_radiance',
                  'energy': S['env_energy'], 'rotation': f3(qmul(QENV, n.get('rotation', [0, 0, 0, 1])))})
    elif n.get('shape') == 'sun':
        q = qmul(QENV, n['rotation'])
        SUN_DIR = qmat(q) @ np.array([0, 0, 1.0])
        N.append({'type': 'light', 'shape': 'sun', 'name': 'sun', 'angle': S['sun_angle'] or n['angle'],
                  'color': n['color'], 'energy': n['energy'] * S['sun_energy_mul'], 'rotation': f3(q), 'visible_camera': False})
print('sun dir', None if SUN_DIR is None else np.round(SUN_DIR, 3))

# ------------------------------------------------------------------ camera
C = S['cam']
CAM = np.array(C['pos'], float)
if C.get('down'):
    q = qmul(qaxis([1, 0, 0], -math.pi / 2), qaxis([0, 0, 1], math.radians(C.get('roll', 0))))
else:
    yaw = math.atan2(-SUN_DIR[0], -SUN_DIR[2]) if C.get('look_at_sun') else math.radians(C.get('yaw', 0.0))   # yaw so -Z points at the sun azimuth
    yaw += math.radians(C.get('yaw_off', 0))
    q = qmul(qaxis([0, 1, 0], yaw), qaxis([1, 0, 0], math.radians(C['pitch'])))
QCAM = q / np.linalg.norm(q); RCAM = qmat(QCAM)
CAM0 = CAM.copy(); RCAM0 = RCAM.copy()
# clip: a slow steady move in the camera's own frame (right, up, forward m/s), plus an optional slow pan
mv = np.array(C.get('move', [0, 0, 0]), float)
CAM = CAM0 + (RCAM0 @ np.array([mv[0], mv[1], -mv[2]])) * TCLIP
if C.get('pan'):
    QCAM = qmul(qaxis([0, 1, 0], math.radians(C['pan'] * TCLIP)), QCAM); RCAM = qmat(QCAM)
LENS = C['lens']; SW = 36.0; SH = SW * RES[1] / RES[0]
TX, TY = SW / 2 / LENS, SH / 2 / LENS        # tan of half fov
camin = {'lens': LENS, 'sensor_width': SW, 'clip_start': 0.05, 'clip_end': 30000.0}
if S.get('fstop'):
    camin.update({'use_dof': True, 'aperture_fstop': S['fstop'], 'focus_distance': S['focus'], 'aperture_blades': 7})
M['lens'] = {'program': 'std/camera', 'inputs': camin}
N.append({'type': 'camera', 'name': 'cam', 'translation': f3(CAM), 'rotation': f3(QCAM), 'material': 'lens'})


def screen_ray(sx, sy):
    d = np.stack([sx * TX, sy * TY, -np.ones_like(sx)], -1) @ RCAM.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


# ------------------------------------------------------------------ ocean field
sea = dict(S['sea'])
TSEA = S['t'] + TCLIP
O = OC.Ocean(**sea).at_time(TSEA)


def surface_point(xt, zt, spacing=0.02, iters=4, Oc=None):
    """displaced surface point whose displaced xz is (xt, zt) (fixed-point inversion of the choppy displacement)"""
    Oc = Oc or O
    x0, z0 = np.array(xt, float), np.array(zt, float)
    for _ in range(iters):
        s, _ = Oc.sample(x0, z0, spacing=spacing, keys=('h', 'dx', 'dz'))
        x0 = xt - s['dx']; z0 = zt - s['dz']
    s, _ = Oc.sample(x0, z0, spacing=spacing, keys=('h', 'dx', 'dz'))
    return np.stack([x0 + s['dx'], s['h'], z0 + s['dz']], -1)


if C.get('above') is not None:
    # camera height measured from the sea surface right under it (a low camera must not sit inside a crest)
    hs = float(surface_point(np.array([CAM[0]]), np.array([CAM[2]]), spacing=0.05)[0, 1])
    CAM[1] = hs + C['above']
    for n in N:
        if n.get('name') == 'cam': n['translation'] = f3(CAM)
    print('camera height', round(CAM[1], 2), 'surface', round(hs, 2))

# ------------------------------------------------------------------ boats (placed first: the sea is carved under them)
BOATS = []


def hull_maps(P, ywl=None, cell=0.02):
    """top-down maps of a hull in its local frame: inside mask, bottom (min y) and top (max y).
    The mask comes from the hull below the waterline only (overhanging gunwales and stems would carve open water)."""
    Pall_ = P
    if ywl is not None: P = P[P[:, 1] < ywl + 0.08]
    lo = P[:, [0, 2]].min(0) - 1.2; hi = P[:, [0, 2]].max(0) + 1.2
    nx, nz = (np.ceil((hi - lo) / cell).astype(int) + 1)
    ix = ((P[:, 0] - lo[0]) / cell).astype(int); iz = ((P[:, 2] - lo[1]) / cell).astype(int)
    bot = np.full((nz, nx), np.inf); top = np.full((nz, nx), -np.inf)
    np.minimum.at(bot, (iz, ix), P[:, 1]); np.maximum.at(top, (iz, ix), P[:, 1])
    m = np.isfinite(bot)
    # close the vertex splat into a solid footprint: dilate 3, fill rows between extremes, erode back
    def dil(a, r):
        o = a.copy()
        for dz in range(-r, r + 1):
            for dx in range(-r, r + 1):
                o |= np.roll(np.roll(a, dz, 0), dx, 1)
        return o
    m = dil(m, 3)
    # fill each row between first and last occupied cell (hulls are convex across the beam)
    fill = np.zeros_like(m)
    for j in range(nz):
        w = np.nonzero(m[j])[0]
        if len(w): fill[j, w[0]:w[-1] + 1] = True
    m = fill
    ero = ~dil(~m, 3 + 2)       # back to the hull outline, then 2 cells (4 cm) inside it
    # spread bottom/top values over the footprint (nearest filled neighbour, iterative)
    for a, fn in ((bot, np.minimum), (top, np.maximum)):
        for _ in range(40):
            bad = ~np.isfinite(a) & m
            if not bad.any(): break
            for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                r = np.roll(np.roll(a, sh[0], 0), sh[1], 1)
                a[bad & np.isfinite(r)] = r[bad & np.isfinite(r)]
    # distance (cells) outside the footprint, for contact foam: chamfer by repeated dilation
    dist = np.where(m, 0.0, np.inf)
    for k in range(1, 50):
        grown = dil(np.isfinite(dist), 1) & ~np.isfinite(dist)
        dist[grown] = k
    return dict(lo=lo, cell=cell, mask=m, carve=ero, bot=bot, top=top, dist=dist * cell)


def place_boat(b, idx):
    src = ROOT / f'assets/boats/{b["model"]}.glb'
    man = glbx.extract(src, f'boat_{b["model"]}', GENERATED, size=b['length'], size_axis='z', maxtex=4096)
    part = man['parts'][0]
    q = part['part']
    Pl = np.fromfile(GEO / f'{q}_pos.bin', np.float32).reshape(-1, 3).astype(float)
    nv, nt = part['verts'], part['tris']
    for a, key, t, cnt in (('pos', 'POSITION', 'vec3', nv), ('nrm', 'NORMAL', 'vec3', nv), ('uv', 'TEXCOORD_0', 'vec2', nv)):
        B[f'{q}_{key}'] = {'file': f'geo/{q}_{a}.bin', 'type': t, 'count': cnt}
    B[f'{q}_idx'] = {'file': f'geo/{q}_idx.bin', 'type': 'u32', 'count': nt * 3}
    Gm[q] = {'attributes': {'POSITION': f'{q}_POSITION', 'NORMAL': f'{q}_NORMAL', 'TEXCOORD_0': f'{q}_TEXCOORD_0'}, 'indices': f'{q}_idx'}
    tex = part['tex']
    inp = {'specular_roughness': 0.6, 'specular_weight': 0.6}
    if 'col' in tex: inp['base_color'] = {'image': q + '_c'}; I[q + '_c'] = {'file': tex['col']}
    if 'rough' in tex: inp['specular_roughness'] = {'image': q + '_r'}; I[q + '_r'] = {'file': tex['rough'], 'color_space': 'Non-Color'}
    if 'nrm' in tex: inp['geometry_normal'] = {'image': q + '_n'}; I[q + '_n'] = {'file': tex['nrm'], 'color_space': 'Non-Color'}
    M[q] = {'inputs': inp}
    STATS['tris'] += nt
    mats = [q]
    # per-triangle classes: 0 = as scanned, 1 = wet band (at and just above the waterline: darker, glossy),
    # 2 = sailcloth (Rodin's sail texture has dark seams; plain translucent cloth so a backlit sail glows)
    Ti = np.fromfile(GEO / f'{q}_idx.bin', np.uint32).reshape(-1, 3)
    yc = Pl[Ti, 1].mean(1)
    cls = np.where(yc < b['draft'] + b.get('wet', 0.10), 1, 0)
    if b.get('sailcloth'):
        UVq = np.fromfile(GEO / f'{q}_uv.bin', np.float32).reshape(-1, 2)
        tx = np.asarray(Image.open(GENERATED / tex['col']).convert('RGB'), np.float32) / 255
        uvc = UVq[Ti].mean(1) % 1.0
        px = tx[np.clip((uvc[:, 1] * tx.shape[0]).astype(int), 0, tx.shape[0] - 1), np.clip((uvc[:, 0] * tx.shape[1]).astype(int), 0, tx.shape[1] - 1)]
        lum = px.mean(1); sat = px.max(1) - px.min(1)
        sail = (yc > 0.22 * man['size'][1]) & (((lum > 0.6) & (sat < 0.12)) | (lum < 0.08))
        cls[sail] = 2
    # wet copy of the colour map: darker and a little more saturated
    col = np.asarray(Image.open(GENERATED / tex['col']).convert('RGB'), np.float32) / 255
    lin = col ** 2.2; gr = lin.mean(-1, keepdims=True); lin = np.clip((gr + (lin - gr) * 1.25) * 0.45, 0, 1)
    Image.fromarray((lin ** (1 / 2.2) * 255).astype(np.uint8)).save(GENERATED / f'tex/{q}_wet.jpg', quality=90)
    I[q + '_w'] = {'file': f'tex/{q}_wet.jpg'}
    M[q + '_wet'] = {'inputs': {**inp, 'base_color': {'image': q + '_w'}, 'specular_roughness': 0.18, 'coat_weight': 0.7,
                                'coat_roughness': 0.08}}
    M[q + '_sail'] = {'inputs': {'base_color': [0.86, 0.84, 0.80], 'specular_roughness': 0.6, 'specular_weight': 0.4,
                                 'geometry_thin_walled': True, 'subsurface_weight': 0.6, 'subsurface_color': [0.95, 0.9, 0.82]}}
    order = np.argsort(cls, kind='stable'); Ti = Ti[order]; cs = cls[order]
    Ti.astype(np.uint32).tofile(GEO / f'{q}_idx.bin')
    mats, ranges = [], []
    for c, mname in ((0, q), (1, q + '_wet'), (2, q + '_sail')):
        n_ = int((cs == c).sum())
        if n_ == 0: continue
        ranges.append({'start': int(np.searchsorted(cs, c)) * 3, 'count': n_ * 3, 'material_index': len(mats)})   # in indices
        mats.append(mname)
    Gm[q]['material_ranges'] = ranges
    print('boat classes', [int((cls == c).sum()) for c in range(3)])
    # where: either a world xz, or a distance and bearing from the camera's view direction
    if 'at' in b:
        bx, bz = b['at']
    else:
        fwd = RCAM0 @ np.array([0, 0, -1.0]); az = math.atan2(fwd[0], -fwd[2]) + math.radians(b['bearing'])
        bx, bz = CAM0[0] + b['dist'] * math.sin(az), CAM0[2] - b['dist'] * math.cos(az)
    dr_ = b.get('drift', [0.0, 0.0]); bx += dr_[0] * TCLIP; bz += dr_[1] * TCLIP
    yaw = math.radians(b['yaw'])
    Ry = qmat(qaxis([0, 1, 0], yaw))
    # plane fit of the sea surface over the hull footprint
    hm = hull_maps(Pl, b['draft'])
    js, is_ = np.nonzero(hm['mask'][::6, ::6])
    lx = hm['lo'][0] + is_ * 6 * hm['cell']; lz = hm['lo'][1] + js * 6 * hm['cell']
    wxz = (Ry @ np.stack([lx, np.zeros_like(lx), lz]))[[0, 2]].T + [bx, bz]
    # a hull responds to the waves with inertia: average the fit over +-0.3 s (heave, pitch and roll all follow it)
    fits = []
    for dt in (-0.3, 0.0, 0.3):
        Oc = O if dt == 0 else O.at_time_copy(TSEA + dt)
        sp = surface_point(wxz[:, 0], wxz[:, 1], spacing=0.05, Oc=Oc)
        A = np.c_[sp[:, 0] - bx, sp[:, 2] - bz, np.ones(len(sp))]
        fits.append(np.linalg.lstsq(A, sp[:, 1], rcond=None)[0])
    gx, gz, h0 = np.mean(fits, 0)
    nrm = np.array([-gx, 1.0, -gz]); nrm /= np.linalg.norm(nrm)
    nrm = np.array([0, 1.0, 0]) * (1 - b['tilt']) + nrm * b['tilt']; nrm /= np.linalg.norm(nrm)
    ax = np.cross([0, 1.0, 0], nrm); sa = np.linalg.norm(ax)
    Rt = qmat(qaxis(ax, math.asin(min(sa, 1.0)))) if sa > 1e-9 else np.eye(3)
    R = Rt @ Ry
    T = np.array([bx, h0, bz]) - R @ np.array([0, b['draft'], 0])
    qb = mat_to_q(R)
    N.append({'type': 'mesh', 'name': f'boat{idx}', 'geometry': q, 'materials': mats, 'translation': f3(T), 'rotation': f3(qb)})
    print(f'boat {b["model"]} at ({bx:.1f}, {h0:.2f}, {bz:.1f}) size {np.round(man["size"], 2)} tilt {math.degrees(math.asin(min(sa,1))):.1f} deg')
    BOATS.append(dict(R=R, T=T, maps=hm, xz=np.array([bx, bz]), radius=0.6 * b['length'] + 1.0))


for k, b in enumerate(S['boats']):
    place_boat(b, k)


# ------------------------------------------------------------------ sea surface on a camera-projected grid
def build_sea():
    W_, H_ = RES
    mu = 0.25                                         # margin beyond the frame (fraction of half-width)
    hor = []
    if C.get('down'):
        sy0, sy1 = -1 - mu, 1 + mu
    else:
        # screen y of the horizon at the frame centre column (direction with y = 0)
        fwd = RCAM @ np.array([0, 0, -1.0]); up = RCAM @ np.array([0, 1.0, 0])
        # solve for sy: (fwd + sy*TY*up).y = 0
        sy_h = -fwd[1] / (TY * up[1])
        # start the rows 0.6 m from the camera (below the frame), so near crests displaced towards the lens never
        # pull the grid edge into view
        tab = np.linspace(-60, 0, 200001); dt_ = screen_ray(np.zeros_like(tab), tab)
        dc = CAM[1] / np.maximum(-dt_[:, 1], 1e-9) * np.hypot(dt_[:, 0], dt_[:, 2])
        sy0 = min(-1 - mu, float(np.interp(0.6, dc, tab)))
        sy1 = min(sy_h - 1e-4, 1 + mu)
    nu = int(round(W_ * (1 + mu) / PX)) + 1
    sx = np.linspace(-1 - mu, 1 + mu, nu)
    if C.get('down'):
        sy = np.linspace(sy0, sy1, int(round(H_ / 2 * (sy1 - sy0) / PX)) + 1)
    else:
        # rows: one per PX pixels in screen space, but never more than ALPHA x the across spacing apart on the
        # sea (at grazing angles screen-uniform rows would sit metres apart and alias the wave crests)
        ALPHA = 6.0
        th = 2 * TX / W_ * PX
        tab = np.linspace(sy0, sy1, 200001)
        dtab = screen_ray(np.zeros_like(tab), tab)
        dist_c = CAM[1] / np.maximum(-dtab[:, 1], 1e-9) * np.hypot(dtab[:, 0], dtab[:, 2])
        rows = [sy0]; s_ = sy0
        while s_ < sy1:
            d_ = np.interp(s_, tab, dist_c)
            s_scr = s_ + PX * 2 / H_
            if s_ < -1 - mu:      # below the frame: only a margin, rows by distance
                s_scr = min(float(np.interp(d_ * 1.04 + 0.01, dist_c, tab)), -1 - mu)
                if s_scr <= s_: s_scr = -1 - mu
            s_geo = np.interp(d_ * (1 + ALPHA * th), dist_c, tab)
            s_ = min(s_scr if d_ > 200.0 else min(s_scr, s_geo), sy1); rows.append(s_)
            if len(rows) > 20000: break
        sy = np.array(rows)
    nv = len(sy)
    SX, SY = np.meshgrid(sx, sy)
    D = screen_ray(SX, SY)
    Rmax = 20000.0
    dy = np.minimum(D[..., 1], -CAM[1] / Rmax)
    t = CAM[1] / -dy
    hd = np.hypot(D[..., 0], D[..., 2])
    dist = np.minimum(t * hd, Rmax)
    X0 = CAM[0] + D[..., 0] / hd * dist; Z0 = CAM[2] + D[..., 2] / hd * dist
    # local vertex spacing (metres) from the undisplaced grid
    du = np.hypot(np.gradient(X0, axis=1), np.gradient(Z0, axis=1)); dv = np.hypot(np.gradient(X0, axis=0), np.gradient(Z0, axis=0))
    spacing = np.maximum(np.maximum(du, dv / 2), 1e-3)
    x0, z0, spc = X0.ravel(), Z0.ravel(), spacing.ravel()
    print(f'sea grid {nu} x {nv} = {nu * nv / 1e6:.2f} M verts; spacing {spc.min():.3f} .. {np.percentile(spc, 50):.3f} .. {spc.max():.0f} m')
    s, unres = O.sample(x0, z0, spacing=spc, skip=(len(O.cascades) - 1,))
    P = np.stack([x0 + s['dx'], s['h'], z0 + s['dz']], -1)
    dd = np.hypot(P[:, 0] - CAM[0], P[:, 2] - CAM[2])
    P[:, 1] -= dd * dd / (2 * R_EARTH)               # earth curvature
    # foam: folding (Jacobian) now and over the last few seconds, decaying; broken up by noise
    F = S['foam']
    foam = np.zeros(len(x0))
    wd = math.radians(sea.get('wind_dir_deg', 0.0)); wx, wz = math.cos(wd), math.sin(wd)
    drift = 0.9                                      # m/s: foam drifts downwind of the crest that made it
    ua = x0 * wx + z0 * wz; uc = -x0 * wz + z0 * wx
    # streaks: thin ridge lines of a noise stretched hard along the wind (foam is torn into downwind lines)
    na = OC.fbm(ua * 0.12, uc * 1.6, octaves=6, base=0.7, seed=11)
    brk = OC.fbm(ua * 0.5, uc * 1.2, octaves=4, base=1.0, seed=15)
    lacen = OC.fbm(ua * 1.0, uc * 3.2, octaves=5, base=2.2, seed=16)
    # torn lace: cells of a noise stretched 3:1 along the wind, plus a few broken downwind filaments
    streak = (np.clip((lacen - 0.60) / 0.07, 0, 1) + 0.7 * np.clip(1 - np.abs(na - 0.5) / 0.03, 0, 1) * np.clip((brk - 0.45) / 0.1, 0, 1))
    n2 = OC.fbm(x0, z0, octaves=4, base=3.0, seed=12)
    bub = OC.fbm(x0, z0, octaves=3, base=14.0, seed=14)          # fine bubbly texture
    for k, back in enumerate(np.r_[0.0, 0.4, np.arange(0.8, 8.0, 0.4)] if F['gain'] > 0 else []):
        Ok = O if back == 0 else O.at_time_copy(TSEA - back)
        xs_, zs_ = x0 - wx * drift * back, z0 - wz * drift * back
        # folding of the long waves (cascades 0-1) marks the breaking crest; folding of the metre-scale waves riding
        # them (cascade 2) breaks the crest into a ragged line
        sk, _ = Ok.sample(xs_, zs_, spacing=spc, keys=('jxx', 'jzz', 'jxz'), skip=(2, 3))
        J = (1 + sk['jxx']) * (1 + sk['jzz']) - sk['jxz'] ** 2
        s2, _ = Ok.sample(xs_, zs_, spacing=spc, keys=('jxx', 'jzz', 'jxz'), skip=(0, 1, 3))
        J2 = (1 + s2['jxx']) * (1 + s2['jzz']) - s2['jxz'] ** 2
        patch = np.clip((F['hi'] - J) / (F['hi'] - F['lo']), 0, 1)
        rag = np.clip((1.15 - J2) / 0.3, 0, 1) * 0.6 + 0.4
        if back <= 0.4:     # breaking now: a bright ragged crest line with bubbly texture
            fk = np.clip(patch * 2.5 - 0.9, 0, 1) * rag * (0.55 + 0.7 * bub)
        else:               # older: thin downwind streaks and lace, fading
            fk = np.clip(patch * 1.6 - 0.25 + 0.5 * (brk - 0.5), 0, 1) * np.clip(streak, 0, 1) * (0.4 + 0.8 * bub)
        foam = np.maximum(foam, fk * math.exp(-back / F.get('decay', 2.6)))
    foam = np.clip(foam * F['gain'], 0, 1)
    # boats: carve the water under each hull below its keel; contact foam around the hull
    for bt in BOATS:
        near = np.hypot(P[:, 0] - bt['xz'][0], P[:, 2] - bt['xz'][1]) < bt['radius']
        idx = np.nonzero(near)[0]
        L = (P[idx] - bt['T']) @ bt['R']             # world -> boat local
        hm = bt['maps']
        ix = np.clip(((L[:, 0] - hm['lo'][0]) / hm['cell']).astype(int), 0, hm['mask'].shape[1] - 1)
        iz = np.clip(((L[:, 2] - hm['lo'][1]) / hm['cell']).astype(int), 0, hm['mask'].shape[0] - 1)
        inb = (L[:, 0] > hm['lo'][0]) & (L[:, 2] > hm['lo'][1]) & (ix < hm['mask'].shape[1] - 1) & (iz < hm['mask'].shape[0] - 1)
        carve = inb & hm['carve'][iz, ix]
        L[carve, 1] = np.minimum(L[carve, 1], hm['bot'][iz[carve], ix[carve]] - 0.25)
        P[idx] = L @ bt['R'].T + bt['T']
        d = np.where(inb, hm['dist'][iz, ix], 9.0)
        # small rings around the hull where it bobs: a few mm-cm ripples that die out within ~1 m
        dr = np.minimum(np.nan_to_num(d, nan=8.0, posinf=8.0), 8.0)
        ring = S.get('rings', 0.012) * np.exp(-dr / 0.45) * np.sin(2 * math.pi * dr / 0.16 + 6 * n2[idx] - 2 * math.pi * 1.4 * TCLIP) * (~carve)
        P[idx, 1] += ring
        cf = S.get('contact', 0.5) * np.exp(-dr / 0.12) * np.clip(0.3 + 1.0 * bub[idx] * (0.4 + streak[idx]), 0, 1.5) * (~carve)
        foam[idx] = np.clip(np.maximum(foam[idx], cf * 0.85), 0, 1)
        print(f'carved {carve.sum()} verts under a hull')
    rough = np.clip(0.02 + np.sqrt(np.sqrt(unres)) * 0.9, 0.0, 0.6)
    rough = rough * (1 - foam) + 0.55 * foam
    twt = 1 - foam
    UV = np.stack([x0, z0], -1) / O.cascades[-1].L
    return P, nu, nv, twt, rough, foam, UV


P, nu, nv, twt, rough, foam, UV = build_sea()
nm, _ = OC.normal_map(O)
Image.fromarray(nm).save(GENERATED / f'tex/{SHOT}_ripple_nrm.png')
I['ripple_n'] = {'file': f'tex/{SHOT}_ripple_nrm.png', 'color_space': 'Non-Color'}
print(f'foam coverage {np.mean(foam > 0.3) * 100:.2f} % of verts')

DEPTH = 120.0


def close_grid(P, nu, nv):
    """triangulate an nu x nv top grid (faces up) and close it: boundary loop -> skirt to -DEPTH -> bottom fan.
    Shared vertices, so the body is watertight. Returns all positions, triangles and the boundary count."""
    i = (np.arange(nu - 1)[None, :] + nu * np.arange(nv - 1)[:, None]).reshape(-1)
    T = np.stack([np.stack([i, i + nu, i + 1], 1), np.stack([i + 1, i + nu, i + nu + 1], 1)], 1).reshape(-1, 3)
    fn = np.cross(P[T[1, 1]] - P[T[1, 0]], P[T[1, 2]] - P[T[1, 0]])
    if fn[1] < 0: T = T[:, [0, 2, 1]]
    loop = np.r_[np.arange(nu), nu * np.arange(1, nv) + nu - 1, nu * (nv - 1) + np.arange(nu - 2, -1, -1), nu * np.arange(nv - 2, 0, -1)]
    nb = len(loop); base = len(P)
    Pb = P[loop].copy(); Pb[:, 1] = -DEPTH
    ctr = np.array([Pb[:, 0].mean(), -DEPTH, Pb[:, 2].mean()])
    Pall = np.r_[P, Pb, ctr[None]]
    a = loop; b_ = np.roll(loop, -1); ab = base + np.arange(nb); bb = base + np.roll(np.arange(nb), -1)
    side = np.r_[np.stack([a, ab, b_], 1), np.stack([b_, ab, bb], 1)]
    cxz = np.array([P[loop, 0].mean(), P[loop, 2].mean()])
    sn = np.cross(Pall[side[:, 1]] - Pall[side[:, 0]], Pall[side[:, 2]] - Pall[side[:, 0]])
    mid = (Pall[side[:, 0]] + Pall[side[:, 1]] + Pall[side[:, 2]]) / 3
    outw = (sn[:, 0] * (mid[:, 0] - cxz[0]) + sn[:, 2] * (mid[:, 2] - cxz[1])) < 0
    side[outw] = side[outw][:, [0, 2, 1]]
    bot = np.stack([np.full(nb, base + nb), bb, ab], 1)
    bn = np.cross(Pall[bot[:, 1]] - Pall[bot[:, 0]], Pall[bot[:, 2]] - Pall[bot[:, 0]])
    bot[bn[:, 1] > 0] = bot[bn[:, 1] > 0][:, [0, 2, 1]]
    return Pall, np.r_[T, side, bot], nb


Pall, Tall, nb = close_grid(P, nu, nv)
Nall = smooth_normals(Pall, Tall)
twt_all = np.r_[twt, np.ones(nb + 1)]; rough_all = np.r_[rough, np.full(nb + 1, 0.3)]
Gm['sea'] = {'attributes': {'POSITION': buf('sea_pos', Pall, 'vec3'), 'NORMAL': buf('sea_nrm', Nall, 'vec3'),
                            'TEXCOORD_0': buf('sea_uv', np.r_[UV, np.zeros((nb + 1, 2))], 'vec2'), 'twt': buf('sea_twt', twt_all, 'f32'), 'rough': buf('sea_rough', rough_all, 'f32')},
             'indices': buf('sea_idx', Tall, 'u32')}
M['sea'] = {'inputs': {'geometry_normal': {'image': 'ripple_n'}, 'base_color': [0.86, 0.88, 0.88], 'base_weight': 1.0, 'transmission_weight': {'attribute': 'twt'},
                       'specular_ior': 1.333, 'specular_roughness': {'attribute': 'rough'}}}
N.append({'type': 'mesh', 'name': 'sea', 'geometry': 'sea', 'materials': ['sea']})
STATS['tris'] += len(Tall)
# water body carrier: the same closed shape a few centimetres inside
# (a coarser copy, every 3rd row and column, 8 cm down so it stays inside between its samples)
k_ = S.get('body_step', 3)
# each coarse vertex sits below every fine vertex within one coarse step (min-pool), so linear interpolation
# between coarse samples cannot poke above the crests (it did, as teal streaks near the horizon)
Pg = P.reshape(nv, nu, 3)
Hmin = Pg[..., 1].copy()
for dz_ in range(-k_, k_ + 1):
    for dx_ in range(-k_, k_ + 1):
        Hmin = np.minimum(Hmin, np.roll(np.roll(Pg[..., 1], dz_, 0), dx_, 1))
Ptop = Pg[::k_, ::k_].copy(); Ptop[..., 1] = Hmin[::k_, ::k_] - 0.08
Pc, Tc, _ = close_grid(Ptop.reshape(-1, 3), Ptop.shape[1], Ptop.shape[0])
Gm['seabody'] = {'attributes': {'POSITION': buf('body_pos', Pc, 'vec3')}, 'indices': buf('body_idx', Tc, 'u32')}
M['seawater'] = {'program': 'water', 'inputs': {k: v for k, v in S['water'].items()}}
N.append({'type': 'mesh', 'name': 'seabody', 'geometry': 'seabody', 'materials': ['seawater']})

if S.get('fog'):
    fg = S['fog']; scene['programs']['fog'] = {'file': 'shaders/fog.slang'}
    M['mist'] = {'program': 'fog', 'inputs': {'scattering': fg['scattering'], 'absorption': fg['absorption'], 'anisotropy': fg['anisotropy'],
                                              'local_offset': float(fg['size'][1] / 2), 'falloff': fg['falloff']}}
    N.append({'type': 'mesh', 'name': 'mist', 'geometry': {'std': 'box', 'size': fg['size']}, 'materials': ['mist'],
              'translation': [float(CAM[0]), float(fg['size'][1] / 2 + fg['base']), float(CAM[2])]})

out = GENERATED / f'scene_{SHOT}.json'
out.write_text(json.dumps(scene, indent=None))
print('wrote', out.name, 'tris', STATS['tris'])
