"""Stage the verified textures, rock meshes and shaders next to the scene."""

import json
from pathlib import Path
from shutil import copyfile

EXAMPLE = Path(__file__).resolve().parents[1]
GENERATED = EXAMPLE / 'generated'
ROCKS = [f'moon_rock_{index:02d}' for index in range(1, 8)]


def rock_file(asset):
    return Path('assets/polyhaven') / asset / f'{asset}.lod0.gltf'


def main():
    manifest = json.loads((EXAMPLE / 'example.json').read_text())
    for asset in manifest['assets']:
        relative = Path('assets') / asset['file']
        source = EXAMPLE / relative
        if source.suffix != '.gltf':
            target = GENERATED / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)

    for rock in ROCKS:
        document = json.loads((EXAMPLE / 'assets/polyhaven' / rock / f'{rock}_4k.gltf').read_text())
        scene = document['scenes'][document.get('scene', 0)]
        lod0, = [index for index in scene['nodes'] if document['nodes'][index]['name'].endswith('LOD0')]
        scene['nodes'] = [lod0]
        target = GENERATED / rock_file(rock)
        target.write_text(json.dumps(document, separators=(',', ':')) + '\n')

    shaders = GENERATED / 'shaders'
    shaders.mkdir(parents=True, exist_ok=True)
    for source in sorted((EXAMPLE / 'scene/shaders').glob('*.slang')):
        copyfile(source, shaders / source.name)


if __name__ == '__main__':
    main()
