"""Build portable prop and texture inputs from the example's verified downloads."""
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

import glbx

EXAMPLE = Path(__file__).resolve().parents[1]
ASSETS = EXAMPLE / 'assets'
GENERATED = EXAMPLE / 'generated'
TEX = GENERATED / 'tex'

MATERIALS = {
    'floor': 'old_wood_floor',
    'plaster': 'worn_plaster_wall',
    'plaster2': 'damaged_plaster',
    'beam': 'rough_wood',
    'roof': 'weathered_planks',
    'bench': 'wood_table_worn',
    'raw': 'raw_plank_wall',
    'bark2': 'bark_platanus',
}
BACKGROUND_PROPS = {
    'wooden_bookshelf_worn', 'Barrel_01', 'treasure_chest', 'vintage_wooden_drawer_01', 'wooden_ladder',
    'spinning_wheel_01', 'vintage_suitcase', 'wooden_crate_01', 'wooden_crate_02', 'wooden_bucket_01',
    'wicker_basket_01', 'wooden_stool_01', 'Lantern_01', 'mantel_clock_01', 'jug_01', 'oil_tin',
    'can_rusted', 'cleaner_tin_01', 'wooden_bowl_01', 'pull_chain_light_socket',
}


def bounds(model, buffers):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)

    def walk(index, transform):
        nonlocal lo, hi
        node = model['nodes'][index]
        transform = transform @ glbx.matrix(node)
        if 'mesh' in node:
            for primitive in model['meshes'][node['mesh']]['primitives']:
                positions = glbx.accessor(model, buffers, primitive['attributes']['POSITION'])
                world = np.c_[positions, np.ones(len(positions))] @ transform.T
                lo = np.minimum(lo, world[:, :3].min(axis=0))
                hi = np.maximum(hi, world[:, :3].max(axis=0))
        for child in node.get('children', []):
            walk(child, transform)

    scene = model['scenes'][model.get('scene', 0)]
    for root in scene['nodes']:
        walk(root, np.eye(4))
    return lo.round(4).tolist(), hi.round(4).tolist()


def prepare_props():
    manifest = json.loads((EXAMPLE / 'example.json').read_text())
    props = {}
    for entry in manifest['assets']:
        source = ASSETS / entry['file']
        if source.suffix not in ('.glb', '.gltf'):
            continue
        slug = source.parent.name
        if slug == 'half-carved-wren':
            slug = 'carving'
        folder = GENERATED / 'assets' / slug
        folder.mkdir(parents=True, exist_ok=True)
        model, buffers, _ = glbx.load(source)
        shutil.copyfile(source, folder / source.name)
        for resource in model.get('buffers', []) + model.get('images', []):
            uri = resource.get('uri')
            if not uri or uri.startswith('data:'):
                continue
            destination = folder / uri
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.parent / uri, destination)
            if slug in BACKGROUND_PROPS and destination.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                with Image.open(destination) as image:
                    width, height = image.size
                    edge = max(width, height)
                    if edge > 1024:
                        image.resize((1024 * width // edge, 1024 * height // edge), Image.LANCZOS).save(
                            destination, quality=92)
        lo, hi = bounds(model, buffers)
        file = (folder / source.name).relative_to(GENERATED).as_posix()
        props[slug] = {'file': file, 'lo': lo, 'hi': hi}
    (GENERATED / 'assets/bbox.json').write_text(json.dumps(props, indent=2) + '\n')


def texture(source, destination, mode):
    with Image.open(source) as image:
        image.convert(mode).resize((2048, 2048), Image.LANCZOS).save(destination, quality=92)


def prepare_textures():
    for name, slug in MATERIALS.items():
        folder = ASSETS / 'material' / slug
        for role, suffix, mode in (('col', 'diff', 'RGB'), ('nrm', 'nor_gl', 'RGB'), ('rough', 'rough', 'L')):
            source, = folder.glob(f'{slug}_{suffix}_*.jpg')
            texture(source, TEX / f'{name}_{role}.jpg', mode)

    for number in (16, 24):
        folder = ASSETS / 'material' / f'acg-leafset{number:03d}'
        prefix = f'LeafSet{number:03d}_4K-JPG'
        name = f'ls{number:03d}'
        for role, suffix, extension, mode in (
            ('col', 'Color', 'jpg', 'RGB'), ('nrm', 'NormalGL', 'jpg', 'RGB'),
            ('rough', 'Roughness', 'jpg', 'L'), ('op', 'Opacity', 'png', 'L'),
        ):
            texture(folder / f'{prefix}_{suffix}.jpg', TEX / f'{name}_{role}.{extension}', mode)


if __name__ == '__main__':
    TEX.mkdir(parents=True, exist_ok=True)
    prepare_props()
    prepare_textures()
