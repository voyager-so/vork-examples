"""Mesh helpers: bevelled boxes with per-face materials and tiling UVs, coloured spheres, glTF import.
Geometry buffers go to binary sidecars under geo/."""
import json, math, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
SHARED = HERE.parent / 'assets'
GEO = HERE / 'geo'


def link(rel):
    """Hard-link a shared asset into ./assets (same file on disk, never a copy). Returns scene-relative path."""
    src = SHARED / rel
    dst = HERE / 'assets' / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
    return 'assets/' + rel


def write_geometry(key, P, N, UV=None, groups=None, colors=None):
    """groups: list of (material_index, int array of triangle vertex indices)."""
    GEO.mkdir(exist_ok=True)
    P = np.asarray(P, '<f4'); N = np.asarray(N, '<f4')
    if groups is None:
        groups = [(0, np.arange(len(P), dtype='<u4'))]
    blob = bytearray()
    def put(arr, typ):
        off = len(blob)
        blob.extend(np.ascontiguousarray(arr).tobytes())
        return {'type': typ, 'file': f'geo/{key}.bin', 'offset': off, 'count': len(arr)}
    attrs = {'POSITION': put(P, 'vec3'), 'NORMAL': put(N, 'vec3')}
    if UV is not None:
        attrs['TEXCOORD_0'] = put(np.asarray(UV, '<f4'), 'vec2')
    if colors is not None:
        attrs['COLOR_0'] = put(np.asarray(colors, '<f4'), 'vec3')
    idx = np.concatenate([np.asarray(g[1], '<u4') for g in groups])
    g = {'topology': 'triangles', 'attributes': attrs, 'indices': put(idx, 'u32')}
    if len(groups) > 1:
        ranges, start = [], 0
        for mi, tri in groups:
            ranges.append({'start': start, 'count': len(tri), 'material_index': mi})
            start += len(tri)
        g['material_ranges'] = ranges
    (GEO / f'{key}.bin').write_bytes(bytes(blob))
    return g


AX = [np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
UP = [np.array(v, float) for v in ((0, 1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1), (0, 1, 0), (0, 1, 0))]


def box_arrays(size, bevel=0.003, mats=0, uv='fit', centre=(0, 0, 0), uv_turn=None):
    """Chamfered box with face normals kept on the flats (reads as a soft rounded edge).
    mats: one index or six (+x,-x,+y,-y,+z,-z). uv: 'fit' (0..1 per face) or tile size in metres.
    uv_turn: optional set of face indices whose texture is turned a quarter."""
    h = np.asarray(size, float) / 2
    b = min(bevel, 0.45 * h.min())
    mats = [mats] * 6 if isinstance(mats, int) else list(mats)
    P, N, UV, vid = [], [], [], {}
    faces = []
    for f in range(6):
        n, up = AX[f], UP[f]
        r = np.cross(up, n)
        hn, hr, hu = abs(n @ h), abs(r @ h), abs(up @ h)
        quad = []
        for sr, su in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = n * hn + r * sr * (hr - b) + up * su * (hu - b)
            corner = tuple(int(round(v)) for v in np.sign(n * 2 + r * sr + up * su))
            vid[(f, corner)] = len(P)
            quad.append(len(P))
            P.append(p); N.append(n)
            if uv == 'fit':
                uu, vv = (sr * (hr - b) / hr + 1) / 2, 1 - (su * (hu - b) / hu + 1) / 2
            else:
                uu, vv = (p @ r) / uv, -(p @ up) / uv
            if uv_turn and f in uv_turn:
                uu, vv = vv, 1 - uu
            UV.append((uu, vv))
        faces.append(quad)
    P = np.array(P); N = np.array(N); UV = np.array(UV)
    tris = {m: [] for m in set(mats)}
    def add(m, a, b_, c):
        cen = (P[a] + P[b_] + P[c]) / 3
        nn = np.cross(P[b_] - P[a], P[c] - P[a])
        tris[m].extend([a, b_, c] if nn @ cen > 0 else [a, c, b_])
    for f, q in enumerate(faces):
        add(mats[f], q[0], q[1], q[2]); add(mats[f], q[0], q[2], q[3])
    if b > 0:
        axf = {(0, 1): 0, (0, -1): 1, (1, 1): 2, (1, -1): 3, (2, 1): 4, (2, -1): 5}
        for a in range(3):
            for bb in range(a + 1, 3):
                c = 3 - a - bb
                for sa in (1, -1):
                    for sb in (1, -1):
                        fa, fb = axf[(a, sa)], axf[(bb, sb)]
                        cs = []
                        for sc in (-1, 1):
                            k = [0, 0, 0]; k[a] = sa; k[bb] = sb; k[c] = sc
                            cs.append(tuple(k))
                        v = [vid[(fa, cs[0])], vid[(fa, cs[1])], vid[(fb, cs[1])], vid[(fb, cs[0])]]
                        add(mats[fa], v[0], v[1], v[2]); add(mats[fa], v[0], v[2], v[3])
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    k = (sx, sy, sz)
                    add(mats[axf[(0, sx)]], vid[(axf[(0, sx)], k)], vid[(axf[(1, sy)], k)], vid[(axf[(2, sz)], k)])
    P = P + np.asarray(centre, float)
    return P, N, UV, [(m, np.array(t, '<u4')) for m, t in sorted(tris.items())]


def merge(parts):
    """parts: list of (P,N,UV,groups) -> one set of arrays with groups merged by material index."""
    Ps, Ns, UVs, by = [], [], [], {}
    off = 0
    for P, N, UV, groups in parts:
        Ps.append(P); Ns.append(N); UVs.append(UV)
        for m, t in groups:
            by.setdefault(m, []).append(np.asarray(t) + off)
        off += len(P)
    return np.concatenate(Ps), np.concatenate(Ns), np.concatenate(UVs), [(m, np.concatenate(t)) for m, t in sorted(by.items())]


def transform(part, R=None, t=(0, 0, 0)):
    P, N, UV, groups = part
    if R is not None:
        R = np.asarray(R, float)
        P = P @ R.T; N = N @ R.T
    return P + np.asarray(t, float), N, UV, groups


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def sphere_arrays(r, seg=48, rings=32, color=None, squash=1.0, dimple=0.0):
    """UV sphere with optional per-vertex colour function color(dir)->rgb and a stem dimple at +y."""
    P, N, UV, C = [], [], [], []
    for j in range(rings + 1):
        th = math.pi * j / rings
        for i in range(seg + 1):
            ph = 2 * math.pi * i / seg
            d = np.array([math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)])
            rr = r * (1 - dimple * math.exp(-(th / 0.35) ** 2) - 0.5 * dimple * math.exp(-((math.pi - th) / 0.3) ** 2))
            P.append(d * rr * np.array([1, squash, 1])); N.append(d); UV.append((i / seg, j / rings))
            if color:
                C.append(color(d))
    idx = []
    for j in range(rings):
        for i in range(seg):
            a = j * (seg + 1) + i; b = a + 1; c = a + seg + 1; d_ = c + 1
            idx.extend([a, b, c, b, d_, c])
    return np.array(P), np.array(N), np.array(UV), [(0, np.array(idx, '<u4'))], (np.array(C) if color else None)


def gltf_arrays(aid, node=None, scale=1.0, R=None, recentre=True):
    """Read one mesh node (or all) of a Poly Haven glTF into arrays. Returns part, material textures dict."""
    d = SHARED / 'polyhaven' / aid
    f = sorted(d.glob('*.gltf'))[0]
    g = json.loads(f.read_text())
    bins = [np.frombuffer((d / b['uri']).read_bytes(), 'u1') for b in g['buffers']]
    CT = {5126: ('<f4', 4), 5123: ('<u2', 2), 5125: ('<u4', 4), 5121: ('u1', 1)}
    NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

    def acc(i):
        a = g['accessors'][i]; bv = g['bufferViews'][a['bufferView']]
        dt, sz = CT[a['componentType']]; nc = NC[a['type']]
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = bv.get('byteStride', sz * nc)
        raw = bins[bv['buffer']]
        if stride == sz * nc:
            return np.frombuffer(raw[off:off + a['count'] * stride].tobytes(), dt).reshape(a['count'], nc).astype(float if dt == '<f4' else np.int64)
        out = np.zeros((a['count'], nc))
        for k in range(a['count']):
            out[k] = np.frombuffer(raw[off + k * stride: off + k * stride + sz * nc].tobytes(), dt)
        return out
    from tools.gltf_info import mat as nmat
    parts, tex = [], None

    def walk(i, m):
        nonlocal tex
        n = g['nodes'][i]; m2 = m @ nmat(n)
        if 'mesh' in n and (node is None or n.get('name') == node):
            for p in g['meshes'][n['mesh']]['primitives']:
                P = acc(p['attributes']['POSITION']); Nn = acc(p['attributes']['NORMAL'])
                UV = acc(p['attributes']['TEXCOORD_0'])
                idx = acc(p['indices']).reshape(-1).astype('<u4')
                P = P @ m2[:3, :3].T + m2[:3, 3]
                Nn = Nn @ np.linalg.inv(m2[:3, :3])
                Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
                parts.append((P, Nn, UV, [(0, idx)]))
                if tex is None and 'material' in p:
                    mm = g['materials'][p['material']]
                    def uri(t):
                        return str(Path('polyhaven') / aid / g['images'][g['textures'][t['index']]['source']]['uri'])
                    tex = {}
                    pb = mm.get('pbrMetallicRoughness', {})
                    if 'baseColorTexture' in pb: tex['diff'] = uri(pb['baseColorTexture'])
                    if 'metallicRoughnessTexture' in pb: tex['arm'] = uri(pb['metallicRoughnessTexture'])
                    if 'normalTexture' in mm: tex['nor'] = uri(mm['normalTexture'])
        for c in n.get('children', []):
            walk(c, m2)
    for r in g['scenes'][g.get('scene', 0)]['nodes']:
        walk(r, np.eye(4))
    P, Nn, UV, groups = merge(parts)
    if recentre:
        P = P - (P.min(0) + P.max(0)) / 2
    if R is not None:
        P = P @ np.asarray(R).T; Nn = Nn @ np.asarray(R).T
    s = np.asarray(scale, float) * np.ones(3)
    P = P * s
    Nn = Nn / s; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    return (P, Nn, UV, groups), tex
