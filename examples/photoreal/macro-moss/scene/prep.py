#!/usr/bin/env python3
"""Convert the downloaded scans, atlases and sky into local render inputs."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import glbx
import hdr

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parents[1] / 'generated'
LIB = HERE.parent / 'assets'
GEO, TEX, ENV = HERE / 'geo', HERE / 'tex', HERE / 'env'

# Extraction sizes are in metres along size_axis.
SCANS = {
    'acorn': ('forest-floor/sf-red-oak-acorn-disc3d/red_oak_acorn.glb', dict(rot=[('x', 90)], size=0.024)),
    'cone': ('forest-floor/sf-pine-cone-2-disc3d/pine_cone_2.glb', dict(size=0.07)),
    'mush': ('forest-floor/sf-bunch-of-mushrooms-3dhdscan/bunch_of_mushrooms.glb', dict(size=0.32, size_axis='xz')),
    'gymno': ('forest-floor/sf-gymnopilus-junonius-daicha2021/gymnopilus_junonius.glb', dict(size=0.22, size_axis='xz')),
    'applemoss': ('forest-floor/sf-cc0-apple-moss-bartramia-pomiformis-ffishasia-and-florazia/cc0__apple_moss_bartramia_pomiformis.glb', dict(skip_mats=(0,))),
    'rosemoss': ('forest-floor/sf-cc0-rose-moss-rhodobryum-giganteum-ffishasia-and-florazia/cc0__rose_moss_rhodobryum_giganteum.glb', dict(skip_mats=(0,))),
    'mossclump': ('forest-floor/sf-moss-clump-3d-scan-arkify/moss_clump_3d_scan.glb', dict(size=0.30)),
    'stone1': ('rocks/sf-mossy-stone-01-scan-mid-poly-martinwaters/mossy_stone_01__scan__mid_poly.glb', dict(size=0.5)),
    'stone2': ('rocks/sf-mossy-wet-stone-1-3dhdscan/mossy_wet_stone_1.glb', dict(size=0.45)),
    'twigs': ('plants/dry_branches_medium_01/dry_branches_medium_01_4k.gltf', dict()),
}
LEAFSETS = [7, 8, 11, 28, 30]


def save(src, dst, size, mode=None):
    im = Image.open(src)
    if im.mode in ('I;16', 'I', 'I;16B'):
        a = np.asarray(im, np.float32); a = a / max(a.max(), 1); im = Image.fromarray((a * 255).astype(np.uint8))
    im = im.convert(mode or ('L' if im.mode in ('L', 'I;16') else 'RGB'))
    if max(im.size) > size:
        im = im.resize((size, size * im.size[1] // im.size[0]), Image.LANCZOS)
    im.save(dst, quality=92)


def components(mask):
    """4-connected labels of a boolean array (small arrays): returns list of (y0,y1,x0,x1,area)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    out = []
    ys, xs = np.nonzero(mask)
    cur = 0
    for y, x in zip(ys, xs):
        if lab[y, x]:
            continue
        cur += 1
        st = [(y, x)]; lab[y, x] = cur
        y0 = y1 = y; x0 = x1 = x; area = 0
        while st:
            cy, cx = st.pop(); area += 1
            y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = cur; st.append((ny, nx))
        out.append((y0, y1, x0, x1, area))
    return out


def leaves():
    res = []
    for n in LEAFSETS:
        d = LIB / f'material/acg-leafset{n:03d}'
        pre = f'LeafSet{n:03d}_4K-JPG'
        name = f'ls{n:03d}'
        for role, suf, mode in (('col', 'Color', 'RGB'), ('nrm', 'NormalGL', 'RGB'), ('rough', 'Roughness', 'L'), ('op', 'Opacity', 'L')):
            save(d / f'{pre}_{suf}.jpg', TEX / f'{name}_{role}.jpg' if role != 'op' else TEX / f'{name}_op.png', 2048, mode)
        op = Image.open(d / f'{pre}_Opacity.jpg').convert('L').resize((512, 512), Image.BILINEAR)
        m = np.asarray(op) > 128
        comps = [c for c in components(m) if c[4] > 400]
        rects = []
        for y0, y1, x0, x1, a in comps:
            pad = 3
            u0, u1 = max(x0 - pad, 0) / 512, min(x1 + 1 + pad, 512) / 512
            v0, v1 = max(y0 - pad, 0) / 512, min(y1 + 1 + pad, 512) / 512
            rects.append([u0, v0, u1, v1, a / ((x1 - x0 + 1) * (y1 - y0 + 1))])
        res.append({'set': name, 'green': False, 'rects': rects})
        print(name, len(rects), 'leaves')
    (HERE / 'geo').mkdir(exist_ok=True)
    (HERE / 'geo/leaves.json').write_text(json.dumps(res, indent=1))


FOLIAGE = [2, 3]


def foliage():
    res = []
    for n in FOLIAGE:
        d = LIB / f'material/acg-foliage{n:03d}'
        pre = f'Foliage{n:03d}_4K-JPG'
        name = f'fo{n:03d}'
        for role, suf, mode in (('col', 'Color', 'RGB'), ('nrm', 'NormalGL', 'RGB'), ('op', 'Opacity', 'L')):
            save(d / f'{pre}_{suf}.jpg', TEX / f'{name}_{role}.jpg' if role != 'op' else TEX / f'{name}_op.png', 2048, mode)
        op = Image.open(d / f'{pre}_Opacity.jpg').convert('L').resize((512, 512), Image.BILINEAR)
        m = np.asarray(op) > 100
        rects = []
        for y0, y1, x0, x1, a in components(m):
            if a < 150 or (y1 - y0) < 60: continue
            rects.append([max(x0 - 2, 0) / 512, max(y0 - 2, 0) / 512, min(x1 + 3, 512) / 512, min(y1 + 3, 512) / 512, a])
        res.append({'set': name, 'rects': rects})
        print(name, len(rects), 'stalks')
    (HERE / 'geo/foliage.json').write_text(json.dumps(res, indent=1))


def trim_gymno():
    # the Gymnopilus scan carries a teal moss mound under the mushrooms; drop triangles whose texel is teal
    man = json.loads((HERE / 'geo/gymno.json').read_text()); p = man['parts'][0]; q = p['part']
    col = np.asarray(Image.open(HERE / p['tex']['col']).convert('RGB'), np.float32) / 255
    H, W_, _ = col.shape
    uv = np.fromfile(HERE / f'geo/{q}_uv.bin', np.float32).reshape(-1, 2)
    idx = np.fromfile(HERE / f'geo/{q}_idx.bin', np.uint32).reshape(-1, 3)
    c = uv[idx].mean(1)
    rgb = col[(np.clip(c[:, 1] % 1, 0, 0.9999) * H).astype(int), (np.clip(c[:, 0] % 1, 0, 0.9999) * W_).astype(int)]
    drop = (rgb[:, 1] > rgb[:, 0] * 0.97) & (rgb[:, 2] > rgb[:, 0] * 0.75)
    idx[~drop].tofile(HERE / f'geo/{q}_idx.bin'); p['tris'] = int((~drop).sum())
    (HERE / 'geo/gymno.json').write_text(json.dumps(man, indent=1))


def underlay():
    d = LIB / 'material/acg-moss003'
    save(d / 'Moss003_4K-JPG_Color.jpg', TEX / 'moss_col.jpg', 2048, 'RGB')
    save(d / 'Moss003_4K-JPG_NormalGL.jpg', TEX / 'moss_nrm.jpg', 2048, 'RGB')


def ramps():
    """Shoot ramp: u picks a colour variant (64 columns), v runs base (v=1) -> tip (v=0):
    dead brown base, olive mid, bright yellow-lime young tips. Sporophyte ramp: u = variant, v: seta base -> capsule."""
    rng = np.random.default_rng(1)
    H, Wd = 256, 64
    v = np.linspace(0, 1, H)[:, None]          # 0 = tip, 1 = base
    out = np.zeros((H, Wd, 3))
    for c in range(Wd):
        hue = rng.normal(0, 1)
        tip = np.array([0.62, 0.78, 0.16]) + hue * np.array([0.06, 0.03, 0.02])
        mid = np.array([0.24, 0.42, 0.07]) + hue * np.array([0.03, 0.03, 0.01])
        base = np.array([0.20, 0.13, 0.06]) * rng.uniform(0.7, 1.2)
        if rng.random() < 0.15:  # some reddish-bronze shoots
            tip = np.array([0.70, 0.55, 0.18]); mid = np.array([0.36, 0.30, 0.08])
        t1 = np.clip(v[:, 0] / 0.35, 0, 1); t2 = np.clip((v[:, 0] - 0.35) / 0.5, 0, 1)
        col = tip[None] * (1 - t1[:, None]) + mid[None] * t1[:, None]
        col = col * (1 - t2[:, None]) + base[None] * t2[:, None]
        out[:, c] = col * (1 + rng.normal(0, 0.06, (H, 1)))
    Image.fromarray((np.clip(out, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(TEX / 'shoot_ramp.png')
    out = np.zeros((H, Wd, 3))
    for c in range(Wd):
        seta_lo = np.array([0.22, 0.05, 0.02]); seta_hi = np.array([0.60, 0.22, 0.05]) * rng.uniform(0.8, 1.1)
        cap = np.array([0.55, 0.42, 0.08]) if rng.random() < 0.5 else np.array([0.32, 0.45, 0.07])
        if rng.random() < 0.3: cap = np.array([0.62, 0.25, 0.05])
        vv = v[:, 0]
        seta = seta_lo[None] * vv[:, None] + seta_hi[None] * (1 - vv[:, None])
        col = np.where((vv < 0.25)[:, None], cap[None] * (0.8 + 0.8 * (0.25 - vv[:, None])), seta)
        out[:, c] = col
    Image.fromarray((np.clip(out, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(TEX / 'spore_ramp.png')


def sky():
    a = np.minimum(hdr.read_hdr(LIB / 'hdri/misty_pines/misty_pines_4k.hdr'), 6.0)
    def rs(x, w, h, f): return np.stack([np.asarray(Image.fromarray(x[..., c]).resize((w, h), f)) for c in range(3)], -1)
    # at beetle scale the forest behind is pure bokeh: keep only soft light and colour (a 24x12 blur), so the
    # HDRI's trunks don't read as sharp giants through a lens focused at 2 cm
    soft = np.maximum(rs(rs(a, 24, 12, Image.BOX), 1024, 512, Image.BICUBIC), 0)
    # dawn: warm the dome (misty_pines is an overcast, neutral sky)
    el = (0.5 - (np.arange(512) + 0.5) / 512)[:, None, None]
    warm = np.array([1.0, 0.80, 0.58]) * (1 - np.clip(el * 3, 0, 0.6)) + np.array([0.75, 0.80, 0.9]) * np.clip(el * 3, 0, 0.6)
    hdr.write_hdr(ENV / 'sky.hdr', soft * warm)


if __name__ == '__main__':
    for directory in (GEO, TEX, ENV):
        directory.mkdir(parents=True, exist_ok=True)
    for name, (file, settings) in SCANS.items():
        mesh = glbx.extract(LIB / file, name, **settings)
        print(name, [round(x, 3) for x in mesh['size']], [(p['part'], p['tris']) for p in mesh['parts']])
    trim_gymno()
    leaves()
    foliage()
    underlay()
    ramps()
    sky()
    print('Prepared scans, textures and sky in generated/')
