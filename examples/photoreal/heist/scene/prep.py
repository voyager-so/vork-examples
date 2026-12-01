#!/usr/bin/env python3
"""Prepare textures and copy the source files the generated scene reads."""
import json
from shutil import copy2
import subprocess
import sys

import numpy as np
import OpenEXR

from paths import ASSETS, GENERATED, SOURCE, TEXTURES


# Loose model files keep their glTF-relative layout.
MODELS = (
    'fire_hydrant/fire_hydrant_1k.gltf',
    'hand_truck/hand_truck_1k.gltf',
    'metal_trash_can/metal_trash_can_1k.gltf',
    'sf_armored_truck/armored_truck_bank_security.glb',
    'sf_fan_palm/realistic_hd_california_fan_palm_1625.glb',
    'street_lamp_01/street_lamp_01_1k.gltf',
    'utility_box_01/utility_box_01_1k.gltf',
)
SKY = 'the_sky_is_on_fire/the_sky_is_on_fire_4k.hdr'


def copy_asset(file):
    target = GENERATED / 'assets' / file
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(ASSETS / file, target)


def prepare_sky():
    directory = GENERATED / 'env'
    directory.mkdir(exist_ok=True)
    # The original lighting mask caps four bright texels for sampling only.
    # Keep the full HDR for camera rays and retain the separately placed sun.
    weight = np.ones((2048, 4096), dtype=np.float32)
    weight[1014, 231:235] = [0.3448276, 0.4040404, 0.5405405, 0.18604651]
    header = {'compression': OpenEXR.ZIP_COMPRESSION}
    with OpenEXR.File(header, dict.fromkeys('RGB', weight)) as image:
        image.write(str(directory / 'sky_weight.exr'))
    fragment = {
        'images': {
            'sky_image': {'file': 'assets/' + SKY, 'color_space': 'Linear Rec.709', 'wrap_t': 'clamp_to_edge'},
            'sky_lighting_weight': {
                'file': 'env/sky_weight.exr', 'color_space': 'Non-Color', 'wrap_t': 'clamp_to_edge',
            },
        },
        'materials': {
            'sky_radiance': {
                'program': 'std/environment_image',
                'inputs': {'image': {'image': 'sky_image'}, 'lighting_weight': {'image': 'sky_lighting_weight'}},
            },
        },
    }
    (directory / 'sky_fragment.json').write_text(json.dumps(fragment))


def main():
    TEXTURES.mkdir(parents=True, exist_ok=True)
    for script in ('textures.py', 'paint.py', 'livery.py', 'wardrobe.py'):
        subprocess.run([sys.executable, SOURCE / script], check=True)

    copy_asset(SKY)
    prepare_sky()

    for file in MODELS:
        copy_asset(file)
        if file.endswith('.gltf'):
            asset = ASSETS / file
            model = json.loads(asset.read_text())
            for item in model['buffers'] + model['images']:
                sidecar = asset.parent / item['uri']
                copy_asset(sidecar.relative_to(ASSETS))

    for directory, patterns in {
        'acg_Metal027': ('*Color.jpg', '*NormalGL.jpg', '*Roughness.jpg'),
        'asphalt_02': ('*nor_gl_2k.jpg',),
        'concrete_pavement': ('*.jpg',),
        'mh_culturalibre_bandana_mask': ('bandana.jpg', 'bandana_normal.png'),
        'mh_male_casualsuit03': ('*diffuse.png',),
        'mh_male_casualsuit05': ('*diffuse.png',),
        'mh_shoes03': ('*diffuse.png',),
        'mh_shoes06': ('*diffuse.png',),
        'mh_skin_young_caucasian_male': ('*diffuse.png',),
        'palm_bark': ('*.jpg',),
        'white_stucco': ('*nor_gl_2k.jpg', '*rough_2k.jpg'),
    }.items():
        for pattern in patterns:
            for asset in (ASSETS / directory).glob(pattern):
                copy_asset(asset.relative_to(ASSETS))


if __name__ == '__main__':
    main()
