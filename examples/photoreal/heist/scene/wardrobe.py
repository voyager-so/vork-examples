#!/usr/bin/env python3
"""Prepare the crew's clothing maps and a procedural knit normal map."""
import numpy as np
from PIL import Image

from paths import ASSETS, TEXTURES


def colour(source, target, multiplier, size):
    image = Image.open(ASSETS / source).convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    rgb = np.asarray(image, np.float32) * multiplier
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(TEXTURES / target, quality=93)


def save_normal(xy, target):
    length_sq = np.sum(xy * xy, axis=-1, keepdims=True)
    z = np.sqrt(np.maximum(0, 1 - length_sq))
    normal = np.concatenate((xy, z), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1)
    pixels = np.clip((normal * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(pixels).save(TEXTURES / target, quality=93)


def normal(source, target, strength):
    image = Image.open(ASSETS / source).convert('RGBA').resize((2048, 2048), Image.Resampling.LANCZOS)
    pixels = np.asarray(image, np.float32)
    xy = (pixels[:, :, :2] / 127.5 - 1) * (pixels[:, :, 3:4] / 255)
    save_normal(xy * strength, target)


def knit():
    u = np.arange(1024)[None, :] * (2 * np.pi * 160 / 1024)
    v = np.arange(1024)[:, None] * (2 * np.pi * 440 / 1024)
    stitch = v + 0.9 * np.cos(u)
    x = -0.39 * np.cos(u) + 0.17 * np.sin(stitch) * np.sin(u)
    y = 0.18 * np.sin(stitch) + 0.05 * np.sin(2 * stitch)
    save_normal(np.stack((x, y), axis=-1), 'knit_nrm.png')


def main():
    coveralls = 'mh_elvs_male_coveralls_1/'
    vest = 'mh_mindfront_tactical_vest_male/'
    colour(coveralls + 'overallstexture1.png', 'mh_coveralls_dark.jpg', [0.49, 0.50, 0.53], 2048)
    colour(vest + 'Tactical_Vest.png', 'mh_vest_diff.jpg', [0.30, 0.39, 0.46], 2048)
    colour('mh_eyes_high-poly/brown_eye.png', 'mh_eye_dark.jpg', 0.38, 1024)
    normal(coveralls + 'normals.png', 'mh_cov_nrm.jpg', 1.25)
    normal(vest + 'Tactical_Vest_NRM.png', 'mh_vest_nrm2.jpg', 1.5)
    for style in ('03', '05'):
        shirt = f'male_casualsuit{style}'
        normal(f'mh_{shirt}/{shirt}_normal.png', f'mh_casual{style}_nrm2.jpg', 1.6)
    knit()


if __name__ == '__main__':
    main()
