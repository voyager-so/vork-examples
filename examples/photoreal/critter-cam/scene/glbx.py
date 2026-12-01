#!/usr/bin/env python3
"""glTF/GLB -> flat vork buffers + textures.

extract(src, name, ...) bakes every node transform into the vertices, merges primitives by material,
re-centres (x,z centre at 0, min y at 0), optionally rotates and scales to a target size, writes
geo/<name>_<mat>_{pos,nrm,uv,idx}.bin and tex/<name>_<mat>_{col,nrm,rough}.jpg, and returns a manifest dict.
Only plain float/uint accessors (no Draco/meshopt), which is what every library asset uses.
"""
import io, json, math, struct
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parents[1] / 'generated'
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def _load(src):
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


def _acc(j, bins, i):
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


def _mat(n):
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


def _image(j, bins, base, ti):
    tex = j['textures'][ti]
    im = j['images'][tex['source']]
    if 'uri' in im:
        return Image.open(base / im['uri'])
    bv = j['bufferViews'][im['bufferView']]
    b = bins[bv.get('buffer', 0)][bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']]
    return Image.open(io.BytesIO(b))


def _save_img(im, path, maxsize, mode='RGB', quality=92):
    im = im.convert(mode)
    if max(im.size) > maxsize:
        s = maxsize / max(im.size)
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
    path.parent.mkdir(exist_ok=True)
    im.save(path, quality=quality)


def rot_matrix(spec):
    """spec: list of (axis, degrees) applied in order."""
    M = np.eye(3)
    for ax, deg in spec or []:
        a = math.radians(deg); c, s = math.cos(a), math.sin(a)
        R = {'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax]
        M = np.array(R) @ M
    return M


def extract(src, name, *, rot=None, size=None, size_axis='max', maxtex=2048, skip_nodes=(), skip_mats=(), keep_mats=None,
            decimate_to=None, center=True):
    j, bins, base = _load(src)
    groups = {}  # material index -> lists

    def walk(ni, M):
        n = j['nodes'][ni]
        if any(k in (n.get('name') or '') for k in skip_nodes):
            return
        M = M @ _mat(n)
        if 'mesh' in n:
            for pr in j['meshes'][n['mesh']]['primitives']:
                if pr.get('mode', 4) != 4:
                    continue
                at = pr['attributes']
                P = _acc(j, bins, at['POSITION'])
                Nn = _acc(j, bins, at['NORMAL']) if 'NORMAL' in at else None
                UV = _acc(j, bins, at['TEXCOORD_0']) if 'TEXCOORD_0' in at else np.zeros((len(P), 2))
                I = _acc(j, bins, pr['indices']).reshape(-1).astype(np.int64) if 'indices' in pr else np.arange(len(P))
                Pw = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
                if np.linalg.det(M[:3, :3]) < 0:
                    I = I.reshape(-1, 3)[:, ::-1].reshape(-1)
                if Nn is not None:
                    Nw = Nn @ np.linalg.inv(M[:3, :3])
                else:
                    Nw = None
                g = groups.setdefault(pr.get('material', -1), {'P': [], 'N': [], 'UV': [], 'I': [], 'n': 0})
                g['P'].append(Pw); g['N'].append(Nw); g['UV'].append(UV); g['I'].append(I + g['n']); g['n'] += len(P)
        for c in n.get('children', []):
            walk(c, M)

    sc = j.get('scenes', [{'nodes': list(range(len(j['nodes'])))}])[j.get('scene', 0)]
    for r in sc['nodes']:
        walk(r, np.eye(4))

    R = rot_matrix(rot)
    allP = np.concatenate([np.concatenate(g['P']) for k, g in groups.items() if k not in skip_mats]) @ R.T
    lo, hi = allP.min(0), allP.max(0)
    ext = hi - lo
    s = 1.0
    if size is not None:
        ref = {'max': ext.max(), 'x': ext[0], 'y': ext[1], 'z': ext[2], 'xz': max(ext[0], ext[2])}[size_axis]
        s = size / ref
    off = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) if center else np.zeros(3)
    out = {'name': name, 'src': src.name, 'parts': [], 'size': (ext * s).tolist()}
    for k, g in groups.items():
        if k in skip_mats or (keep_mats is not None and k not in keep_mats):
            continue
        P = (np.concatenate(g['P']) @ R.T - off) * s
        I = np.concatenate(g['I']).reshape(-1, 3)
        if any(x is None for x in g['N']):
            Nn = np.zeros_like(P)
            fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
            for c in range(3):
                np.add.at(Nn, I[:, c], fn)
        else:
            Nn = np.concatenate(g['N']) @ R.T
        Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
        UV = np.concatenate(g['UV'])
        part = f'{name}_m{k if k >= 0 else "x"}'
        geo = HERE / 'geo'; geo.mkdir(exist_ok=True)
        P.astype(np.float32).tofile(geo / f'{part}_pos.bin')
        Nn.astype(np.float32).tofile(geo / f'{part}_nrm.bin')
        UV.astype(np.float32).tofile(geo / f'{part}_uv.bin')
        I.astype(np.uint32).tofile(geo / f'{part}_idx.bin')
        tex = {}
        if k >= 0:
            m = j['materials'][k]
            pbr = m.get('pbrMetallicRoughness', {})
            if 'baseColorTexture' in pbr:
                im = _image(j, bins, base, pbr['baseColorTexture']['index'])
                if im.mode in ('RGBA', 'LA') and np.asarray(im.getchannel('A')).min() < 250:
                    _save_img(im.getchannel('A'), HERE / f'tex/{part}_alpha.png', maxtex, 'L')
                    tex['alpha'] = f'tex/{part}_alpha.png'
                _save_img(im, HERE / f'tex/{part}_col.jpg', maxtex); tex['col'] = f'tex/{part}_col.jpg'
            if 'normalTexture' in m:
                _save_img(_image(j, bins, base, m['normalTexture']['index']), HERE / f'tex/{part}_nrm.jpg', maxtex); tex['nrm'] = f'tex/{part}_nrm.jpg'
            if 'metallicRoughnessTexture' in pbr:
                im = _image(j, bins, base, pbr['metallicRoughnessTexture']['index']).convert('RGB').getchannel('G')
                _save_img(im, HERE / f'tex/{part}_rough.jpg', maxtex, 'L'); tex['rough'] = f'tex/{part}_rough.jpg'
            out_m = {'base_color': pbr.get('baseColorFactor', [1, 1, 1, 1])[:3], 'roughness': pbr.get('roughnessFactor', 1.0),
                     'double_sided': m.get('doubleSided', False), 'alpha_mode': m.get('alphaMode', 'OPAQUE'),
                     'alpha_cutoff': m.get('alphaCutoff', 0.5)}
        else:
            out_m = {'base_color': [0.8, 0.8, 0.8], 'roughness': 1.0}
        out['parts'].append({'part': part, 'verts': int(len(P)), 'tris': int(len(I)), 'tex': tex, 'mat': out_m})
    (HERE / 'geo').mkdir(exist_ok=True)
    (HERE / f'geo/{name}.json').write_text(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    import sys
    print(json.dumps(extract(sys.argv[1], sys.argv[2]), indent=1))
