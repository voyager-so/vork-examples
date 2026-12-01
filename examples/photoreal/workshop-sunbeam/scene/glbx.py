"""Read glTF and GLB geometry for prop placement."""
import json
import struct
from pathlib import Path

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def load(src):
    src = Path(src)
    if src.suffix == '.glb':
        d = src.read_bytes()
        n = struct.unpack('<I', d[12:16])[0]
        j = json.loads(d[20:20 + n])
        o = 20 + n
        bn = struct.unpack('<I', d[o:o + 4])[0]
        bins = [d[o + 8:o + 8 + bn]]
    else:
        j = json.loads(src.read_text())
        bins = [(src.parent / b['uri']).read_bytes() for b in j['buffers']]
    return j, bins, src.parent


def accessor(j, bins, i):
    a = j['accessors'][i]
    bv = j['bufferViews'][a['bufferView']]
    buf = bins[bv.get('buffer', 0)]
    dt = np.dtype(CT[a['componentType']])
    nc = NC[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = bv.get('byteStride', 0) or dt.itemsize * nc
    cnt = a['count']
    if stride == dt.itemsize * nc:
        arr = np.frombuffer(buf, dt, cnt * nc, off).reshape(cnt, nc)
    else:
        raw = np.frombuffer(buf, np.uint8, stride * (cnt - 1) + dt.itemsize * nc, off)
        arr = np.lib.stride_tricks.as_strided(raw, (cnt, dt.itemsize * nc), (stride, 1)).copy().view(dt).reshape(cnt, nc)
    arr = arr.astype(np.float64) if dt != np.uint32 else arr
    if a.get('normalized'):
        arr = arr / float(np.iinfo(dt).max)
    return arr


def matrix(n):
    if 'matrix' in n:
        return np.array(n['matrix'], float).reshape(4, 4).T
    t = np.array(n.get('translation', [0, 0, 0]), float)
    x, y, z, w = n.get('rotation', [0, 0, 0, 1])
    s = np.array(n.get('scale', [1, 1, 1]), float)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4); M[:3, :3] = R * s; M[:3, 3] = t
    return M
