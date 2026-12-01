#!/usr/bin/env python3
"""Writes scene.json: the whole clip as one vork 2D scene.
  - The canvas holds only the hero car (pix/car*.png as 5x path fills), moved in whole grid pixels with STEP keys
    (camera drift, a one-pixel bob) and its three wheel frames switched by STEP visibility.
  - Compositor step "world" runs at 384x216, one invocation per pixel-art pixel. It is the pseudo-3D road: per-row
    depth, the bend, lane markings, kerbs, median, parapets and rails (ray against the wall plane), palm shadows,
    lamp pools, the car's shadow and tail-light spill, the rippled sky reflection and sun glitter on the water, the
    sky band panned by the bend, every roadside sprite picked from the atlas at its size step and z-tested, then the
    canvas car on top and a dithered fade. It only ever returns palette colours.
  - Compositor step "up" scales that 5x with point sampling to 1920x1080.
"""
import json, math, shutil
from pathlib import Path
from PIL import Image
import world as W
from palette import f3

HERE = Path(__file__).resolve().parent
GENERATED = HERE.parent / 'generated'
SHADERS = HERE / 'shaders'
PX = GENERATED / 'pix'
P5 = GENERATED / 'pix5'
P5.mkdir(parents=True, exist_ok=True)
S = W.PIX
SKY = Image.open(PX / 'sky.png'); SKY_W = SKY.width; SKY_CX = SKY_W // 2
REFL_H = Image.open(PX / 'refl.png').height
TAB = json.loads((PX / 'atlas.json').read_text())['entries']
CAR = json.loads((PX / 'car.json').read_text())
KIND = {'palm': 0, 'lamp': 3, 'onc': 4, 'ahead': 5}

scene = json.loads((HERE / 'scene.json').read_text())
scene['render'].update(resolution=[W.W_PX, W.H_PX], fps=W.FPS, duration=W.DUR)
scene['composition']['compositor'][0]['resolution'] = [W.PW, W.PH]


def car_pos(t):
    """Top-left of the car image on the grid at time t (camera drift + an occasional one-pixel bob)."""
    zc = W.CAR_AHEAD + 1.5
    dx = math.floor((W.CAR_U - W.cam_u(t)) * W.FOC / zc + 0.5) - math.floor((W.CAR_U - W.cam_u(0)) * W.FOC / zc + 0.5)
    bob = 1 if (t % 1.7) < 2 / W.FPS or ((t + 0.6) % 2.3) < 2 / W.FPS else 0
    return CAR['x'] + dx, CAR['y'] + bob


tracks = []
kids = []
for fi, f in enumerate(CAR['frames']):
    src = Image.open(PX / f)
    src.resize((src.width * S, src.height * S), Image.NEAREST).save(P5 / f)
    scene['images'][f'car{fi}'] = {'file': f'pix5/{f}'}
    kids.append({'type': 'path', 'name': f'car{fi}', 'd': f'M0 0H{src.width * S}V{src.height * S}H0Z',
                 'fill': {'image': f'car{fi}', 'fit': 'fill'}})
NF = W.NFRAMES + 1
pos_keys, vis = [], [[] for _ in CAR['frames']]
last = None
lastf = None
for fr in range(NF):
    t = fr / W.FPS
    x, y = car_pos(t)
    if (x, y) != last:
        pos_keys.append([round(t, 6), [x * S, y * S, 0]]); last = (x, y)
    fi = int(math.floor(t * CAR['wheel_fps'])) % len(CAR['frames'])
    if fi != lastf:
        for k in range(len(CAR['frames'])): vis[k].append([round(t, 6), k == fi])
        lastf = fi
scene['nodes'].append({'type': 'node', 'name': 'car', 'translation': pos_keys[0][1], 'children': kids})
tracks.append({'path': ['nodes', 'car', 'translation'], 'interpolation': 'STEP', 'keys': pos_keys})
for k in range(len(CAR['frames'])):
    tracks.append({'path': ['nodes', f'car{k}', 'visible'], 'interpolation': 'STEP', 'keys': vis[k]})
scene['animation'].append({'tracks': tracks})

# ---------------------------------------------------------------- the world program
inst = []
for (k, u, s, h, sh, _m) in W.instances():
    inst.append((KIND[k] + (sh if k == 'palm' else 0), u, s, h, 0.0))
for (u, s, v) in W.ONCOMING: inst.append((KIND['onc'], u, s, 1.35, -v))
for (u, s, v) in W.AHEAD: inst.append((KIND['ahead'], u, s, 1.35, v))
flat, base, count = [], [], []
for ent in TAB:
    base.append(len(flat)); count.append(len(ent)); flat += ent

RAMPS = [['a1', 'a2', 'a3', 'a4'], ['ln0', 'ln1', 'ln2', 'a4'], ['ly0', 'ly1', 'ln2', 'a4'], ['kb2', 'kb1', 'kb0', 'a4'],
         ['sw2', 'sw1', 'sw0', 'a4'], ['md1', 'md0', 'a2', 'a4'], ['as1', 'a1', 'a2', 'a4'], ['al0', 'a3', 'a3', 'a4'],
         ['al1', 'al0', 'a3', 'a4'], ['lnl', 'ln0', 'ln2', 'a4'], ['sw0', 'sw0', 'a2', 'a4'], ['at0', 'a2', 'a3', 'a4'],
         ['at1', 'a2', 'a3', 'a4'], ['as0', 'a1', 'a2', 'a4'], ['pw0', 'pw1', 'pw2', 'a4'], ['pw2', 'pw3', 'pw3', 'a4'],
         ['pw2', 'pw2', 'pw3', 'a4'], ['pw4', 'pw3', 'pw3', 'a4'],
         ['as2', 'a1', 'a2', 'a4'], ['ap0', 'a2', 'a3', 'a4'], ['ly0', 'ly1', 'ln2', 'a4']]


def fl(v): return f'{float(v):.6f}'


def arr(name, typ, items):
    """A lookup function (vork's Slang path refuses static const arrays): NAME(i) -> items[i]."""
    body = ''.join(f'    case {k}: return {v};\n' for k, v in enumerate(items))
    return f'{typ} {name}(int i) {{\n  switch (i) {{\n{body}    default: return {items[0]};\n  }}\n}}\n'


SRC = 'import vork;\n'
SRC += 'struct Inputs { Image canvas; Image sky; Image refl; Image atlas; float t = 0.0; };\n'
SRC += arr('RAMP', 'float3', [f3(n) for r in RAMPS for n in r])
SRC += arr('INST', 'float4', [f'float4({fl(k)},{fl(u)},{fl(s)},{fl(h)})' for (k, u, s, h, v) in inst])
SRC += arr('IVEL', 'float', [fl(v) for (*_, v) in inst])
SRC += arr('TB', 'int4', [f'int4({a},{b},{c},{d})' for (a, b, c, d, e, g) in flat])
SRC += arr('TA', 'int2', [f'int2({e},{g})' for (a, b, c, d, e, g) in flat])
SRC += arr('TBASE', 'int', [str(b) for b in base])
SRC += arr('TCOUNT', 'int', [str(c) for c in count])
consts = dict(FOC=W.FOC, CX=W.CX, HZ=W.HZ, CAMH=W.CAM_H, V=W.V, S0=W.S_START, CA=W.CURVE_A, CL=W.CURVE_L, CPH=W.CURVE_PH,
              SUNA=W.SUN_ALPHA, CARU=W.CAR_U, CARZ=W.CAR_AHEAD, WALLR=W.WALL_R, WALLL=W.WALL_L, PAR=W.PARAPET,
              RAIL0=W.RAIL[0], RAIL1=W.RAIL[1], POST=W.POST, ZMIN=W.ZMIN, ZMAX=W.ZMAX, FB0=W.FOG_B[0], FB1=W.FOG_B[1],
              FB2=W.FOG_B[2], DUR=W.DUR, SKYCX=SKY_CX, H5=W.H5)
SRC += ''.join(f'static const float {k} = {fl(v)};\n' for k, v in consts.items())
SRC += f'static const int N5 = {W.N5};\nstatic const int NINST = {len(inst)};\nstatic const int SKYW = {SKY_W};\nstatic const int REFLH = {REFL_H};\n'
SRC += f'static const int PW = {W.PW};\nstatic const int PH = {W.PH};\nstatic const int BLOCK = {S};\n'
SRC += ''.join(f'static const float3 C_{n} = {f3(n)};\n' for n in ('w7', 'w11', 'w12', 'w13'))
src_body = (SHADERS / 'world.slang').read_text()
(GENERATED / 'world.slang').write_text(SRC + '\n' + src_body)
shutil.copyfile(SHADERS / 'up.slang', GENERATED / 'up.slang')

scene['animation'].append({'tracks': [{'path': ['materials', 'world_mat', 'inputs', 't'], 'interpolation': 'LINEAR',
                                       'keys': [[0.0, 0.0], [W.DUR, W.DUR]]}]})
(GENERATED / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n')
print('scene.json: instances', len(inst), 'atlas entries', len(flat), 'car keys', len(pos_keys))
