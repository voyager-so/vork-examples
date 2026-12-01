#!/usr/bin/env python3
"""Prepare scan buffers, foliage textures and the sky domes from assets/."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

import glbx
import hdr

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
GENERATED = ROOT / 'generated'
GEO, TEX, ENV = (GENERATED / name for name in ('geo', 'tex', 'env'))


def meshes():
    scans = (
        ('carabus', 'sf-carabus-auronitens-disc3d', 0.026, [('y', 90)]),
        ('spider', 'sf-prismatic-jumping-spider-3d-model-free-rt699448', 0.012, []),
    )
    for name, slug, size, rotation in scans:
        glbx.extract(ASSETS / 'insects' / slug / f'{slug}.glb', name,
                     rot=rotation, size=size, maxtex=4096)
    glbx.extract(ASSETS / 'generated/gen2-honeybee-worker/honeybee-worker.glb', 'bee',
                 rot=[('y', -90)], size=0.020, maxtex=4096)


def save(src, dst, size, mode, crop=None):
    im = Image.open(src)
    if crop: im = im.crop(crop)
    im = im.convert(mode)
    if max(im.size) > size: im = im.resize((size, size * im.size[1] // im.size[0]), Image.LANCZOS)
    im.save(dst, quality=93)


def leaf_rects(op, thresh=128):
    """bounding boxes (u0, v0, u1, v1) of opaque islands in an opacity atlas, by recursive projection splits"""
    a = np.asarray(Image.open(op).convert('L').resize((512, 512))) > thresh
    def runs(m):
        out, st = [], None
        for i, v in enumerate(list(m) + [False]):
            if v and st is None: st = i
            if not v and st is not None: out.append((st, i)); st = None
        return out
    out = []
    def split(y0, y1, x0, x1, axis):
        sub = a[y0:y1, x0:x1]
        r = runs(sub.any(0) if axis == 1 else sub.any(1))
        if len(r) == 1:
            if axis == 1:
                ry = runs(sub.any(1))
                if len(ry) == 1:
                    yy, xx = ry[0], r[0]
                    if (yy[1] - yy[0]) * (xx[1] - xx[0]) >= 400: out.append(((x0 + xx[0]) / 512, (y0 + yy[0]) / 512, (x0 + xx[1]) / 512, (y0 + yy[1]) / 512))
                    return
            return split(y0, y1, x0, x1, 1 - axis) if axis == 0 else split(y0, y1, x0, x1, 0)
        for s0, s1 in r:
            if axis == 1: split(y0, y1, x0 + s0, x0 + s1, 0)
            else: split(y0 + s0, y0 + s1, x0, x1, 1)
    split(0, 512, 0, 512, 1)
    return sorted(out)


def tex():
    rects = {}
    for k, d, nm in (('leaf1', 'acg-leaf001', 'Leaf001'), ('leaf3', 'acg-leaf003', 'Leaf003')):
        p = ASSETS / 'material' / d
        save(p / f'{nm}_4K-JPG_Color.jpg', TEX / f'{k}_col.jpg', 4096, 'RGB')
        save(p / f'{nm}_4K-JPG_NormalGL.jpg', TEX / f'{k}_nrm.jpg', 4096, 'RGB')
        save(p / f'{nm}_4K-JPG_Roughness.jpg', TEX / f'{k}_rough.jpg', 2048, 'L')
        save(p / f'{nm}_4K-JPG_Opacity.jpg', TEX / f'{k}_op.png', 4096, 'L')
        rects[k] = leaf_rects(TEX / f'{k}_op.png')
    for s in ('014', '022', '026'):
        p = ASSETS / 'material' / f'acg-leafset{s}'
        base = f'LeafSet{s}_4K-JPG'
        save(p / f'{base}_Color.jpg', TEX / f'ls{s}_col.jpg', 2048, 'RGB')
        save(p / f'{base}_Opacity.jpg', TEX / f'ls{s}_op.png', 2048, 'L')
        save(p / f'{base}_NormalGL.jpg', TEX / f'ls{s}_nrm.jpg', 2048, 'RGB')
        rects[f'ls{s}'] = leaf_rects(TEX / f'ls{s}_op.png')
    (GEO / 'rects.json').write_text(json.dumps(rects, indent=1))
    print(f"Prepared {sum(map(len, rects.values()))} foliage atlas regions")


def env():
    a = np.minimum(hdr.read_hdr(ASSETS / 'hdri/forest_grove/forest_grove_4k.hdr'), 20.0)
    def rs(x, w, h, f): return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(x[..., c])).resize((w, h), f)) for c in range(3)], -1)
    soft = np.maximum(rs(rs(a, 48, 24, Image.BOX), 1024, 512, Image.BICUBIC), 0)
    hdr.write_hdr(ENV / 'forest_soft.hdr', soft)
    # warmer dawn variant
    el = (0.5 - (np.arange(512) + 0.5) / 512)[:, None, None]
    warm = np.array([1.0, 0.82, 0.60]) * (1 - np.clip(el * 3, 0, 0.6)) + np.array([0.8, 0.85, 0.95]) * np.clip(el * 3, 0, 0.6)
    hdr.write_hdr(ENV / 'forest_dawn.hdr', soft * warm)


if __name__ == '__main__':
    for folder in (GEO, TEX, ENV):
        folder.mkdir(parents=True, exist_ok=True)
    meshes()
    tex()
    env()
    print('Prepared insect meshes, foliage maps and forest lighting')
