"""Step 22: turn the scanned rocks into instancing prototypes.

Reads the Poly Haven glTF scans in assets/polyhaven, splits multi-stone sets into single stones,
seats each stone on y=0 centred in x/z, scales it to unit horizontal size and writes
  generated/film/rocks/<proto>_{P,N,UV,I}.bin      geometry buffers
  generated/film/tex/<asset>_{diff,nor,arm}.jpg     its texture set
  generated/work/rocks/library.json                 prototypes: size class, proportions, buffers, textures

Run:  python3 scene/22_rock_library.py
"""
import json
import shutil
import struct
import sys

import numpy as np

from common import ASSETS, FILM, WORK, Buffers, write_json

# asset -> (class tags, which nodes: 'all' or LOD policy)
ROCKS = {
    'boulder_01': 'boulder', 'namaqualand_boulder_02': 'boulder', 'namaqualand_boulder_03': 'boulder',
    'namaqualand_boulder_04': 'boulder', 'namaqualand_boulder_05': 'boulder', 'namaqualand_boulder_06': 'boulder',
    'rock_07': 'stone', 'rock_09': 'stone', 'stone_01': 'stone',
    'moon_rock_01': 'stone', 'moon_rock_02': 'stone', 'moon_rock_03': 'stone', 'moon_rock_04': 'stone',
    'moon_rock_05': 'stone', 'moon_rock_06': 'stone', 'moon_rock_07': 'stone',
    'namaqualand_rocks_01': 'cobble', 'namaqualand_stones_01': 'cobble',
    'namaqualand_cliff_01': 'cliff', 'namaqualand_cliff_02': 'cliff',
}
CT = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def accessor(g, blobs, i):
    a = g['accessors'][i]; bv = g['bufferViews'][a['bufferView']]
    dt = np.dtype(CT[a['componentType']]); n = NC[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = bv.get('byteStride', 0)
    data = blobs[bv['buffer']]
    if stride and stride != dt.itemsize * n:
        raw = np.frombuffer(data, dtype=np.uint8, count=stride * a['count'], offset=off).reshape(a['count'], stride)
        arr = raw[:, :dt.itemsize * n].copy().view(dt).reshape(a['count'], n)
    else:
        arr = np.frombuffer(data, dtype=dt, count=a['count'] * n, offset=off).reshape(a['count'], n)
    return arr


def quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    B = Buffers('rocks')
    (FILM / 'tex').mkdir(parents=True, exist_ok=True)
    lib = []
    for asset, cls in ROCKS.items():
        d = ASSETS / 'polyhaven' / asset
        g = json.load(open(d / f'{asset}_2k.gltf'))
        blobs = [(d / b['uri']).read_bytes() for b in g['buffers']]
        tex = {}
        mat = g['materials'][0]
        imgs = g['images']; texs = g['textures']
        def uri(ti):
            return imgs[texs[ti]['source']]['uri']
        for key, ti in (('diff', mat['pbrMetallicRoughness']['baseColorTexture']['index']),
                        ('nor', mat['normalTexture']['index']),
                        ('arm', mat['pbrMetallicRoughness']['metallicRoughnessTexture']['index'])):
            dst = FILM / 'tex' / f'{asset}_{key}.jpg'
            if not dst.exists():
                shutil.copy(d / uri(ti), dst)
            tex[key] = f'tex/{asset}_{key}.jpg'
        nodes = [n for n in g['nodes'] if 'mesh' in n]
        lods = [n for n in nodes if 'LOD' in n.get('name', '')]
        if lods:
            keep = [n for n in lods if n['name'].endswith('LOD0')] + [n for n in lods if n['name'].endswith('LOD2')]
        else:
            keep = nodes
        for n in keep:
            prim = g['meshes'][n['mesh']]['primitives'][0]
            P = accessor(g, blobs, prim['attributes']['POSITION']).astype(np.float64)
            N = accessor(g, blobs, prim['attributes']['NORMAL']).astype(np.float64)
            UV = accessor(g, blobs, prim['attributes']['TEXCOORD_0']).astype(np.float64)
            I = accessor(g, blobs, prim['indices']).astype(np.uint32).reshape(-1)
            if 'rotation' in n:
                R = quat_matrix(n['rotation']); P = P @ R.T; N = N @ R.T
            if 'scale' in n:
                P = P * np.array(n['scale'])
            lo, hi = P.min(0), P.max(0)
            size = hi - lo
            unit = max(size[0], size[2])
            P = (P - np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])) / unit
            name = n['name'].replace('.', '_')
            lod = 2 if name.endswith('LOD2') else 0
            geo = B.mesh(name, P, I, N, UV)
            lib.append({'name': name, 'asset': asset, 'class': cls, 'lod': lod, 'tris': int(len(I) // 3),
                        'scan_size_m': float(unit), 'height': float(size[1] / unit), 'depth': float(min(size[0], size[2]) / unit),
                        'geometry': geo, 'tex': tex})
            print(name, cls, 'tris', len(I) // 3, 'scan size', round(float(unit), 2), 'h', round(float(size[1] / unit), 2))
    (WORK / 'rocks').mkdir(parents=True, exist_ok=True)
    write_json(WORK / 'rocks' / 'library.json', {'prototypes': lib, 'buffers': B.table})
    print(len(lib), 'prototypes')


if __name__ == '__main__':
    sys.exit(main())
