"""Shared helpers: paths, binary buffers, hashing noise, quaternions.

Every script in scene/ is run from the film folder (the parent of scene/):
    python3 scene/NN_name.py
Outputs go to generated/ (scene inputs) and renders/ (pictures); nothing is absolute.
"""
import json
import os
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
GEN = pathlib.Path(os.environ.get('TERMINATOR_GEN', ROOT / 'generated'))
FILM = GEN / 'film'        # the scene folder: scene.json, buffers, textures, programs (synced to the GPU)
WORK = GEN / 'work'        # intermediate grids and tables
ASSETS = ROOT / 'assets'

# ---------------------------------------------------------------- world frame
# Y up. The star sits fixed on the +X horizon; the night side is -X.
# Surface wind blows from the night side toward the day side (-X -> +X).
SUN_AZ = np.array([1.0, 0.0, 0.0])
PLANET_RADIUS = 6.1e6          # metres (0.96 Earth radii)


# ---------------------------------------------------------------- buffers
class Buffers:
    """Collects named arrays, writes them as little-endian .bin files under GEN/sub and
    returns the scene 'buffers' table that refers to them (paths relative to the scene file)."""

    def __init__(self, sub, root=None):
        self.sub = sub
        self.dir = (root or FILM) / sub
        self.dir.mkdir(parents=True, exist_ok=True)
        self.table = {}

    def add(self, name, array, kind=None):
        a = np.asarray(array)
        if kind is None:
            if a.dtype.kind == 'u' or a.dtype.kind == 'i':
                a = a.astype('<u4'); kind = 'u32'
            else:
                a = a.astype('<f4')
                kind = 'f32' if a.ndim == 1 else f'vec{a.shape[1]}'
        elif kind == 'u32':
            a = a.astype('<u4')
        else:
            a = a.astype('<f4')
        assert np.isfinite(a).all() if a.dtype.kind == 'f' else True, name
        path = self.dir / f'{name}.bin'
        a.tofile(path)
        count = int(a.shape[0]) if kind != 'u32' or a.ndim == 1 else int(a.size)
        self.table[name] = {'type': kind, 'file': f'{self.sub}/{name}.bin', 'count': count}
        return name

    def mesh(self, name, pos, idx, normal=None, uv=None, extra=None):
        """Adds a triangle geometry and returns its scene 'geometry' entry."""
        attrs = {'POSITION': self.add(f'{name}_P', pos, 'vec3')}
        if normal is not None:
            attrs['NORMAL'] = self.add(f'{name}_N', normal, 'vec3')
        if uv is not None:
            attrs['TEXCOORD_0'] = self.add(f'{name}_UV', uv, 'vec2')
        for k, v in (extra or {}).items():
            attrs[k] = self.add(f'{name}_{k.strip("_")}', v)
        return {'attributes': attrs, 'indices': self.add(f'{name}_I', np.asarray(idx).reshape(-1), 'u32')}


def write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, separators=(',', ':'))


# ---------------------------------------------------------------- hashing / noise
def hash_u32(*keys):
    """Vectorised integer hash of integer arrays -> uint32."""
    h = np.uint32(0x9E3779B9)
    with np.errstate(over='ignore'):
        for k in keys:
            k = np.asarray(k).astype(np.int64).astype(np.uint32)
            h = (h ^ k) * np.uint32(0x85EBCA6B)
            h ^= h >> np.uint32(13)
            h = h * np.uint32(0xC2B2AE35)
            h ^= h >> np.uint32(16)
    return h


def hash01(*keys):
    return hash_u32(*keys).astype(np.float64) / 4294967296.0


_COS_T = np.cos(np.arange(4096) * (2 * np.pi / 4096))
_SIN_T = np.sin(np.arange(4096) * (2 * np.pi / 4096))


def value_noise2(x, z, seed=0):
    """Gradient (Perlin) noise in about [-1,1] at arbitrary points. The name is historical."""
    x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    x, z = np.broadcast_arrays(x, z)
    xf = np.floor(x); zf = np.floor(z)
    fx = x - xf; fz = z - zf
    ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10)
    xi = xf.astype(np.int64); zi = zf.astype(np.int64)

    def corner(dx, dz):
        h = (hash_u32(xi + dx, zi + dz, seed) >> np.uint32(20)).astype(np.intp)
        return _COS_T[h] * (fx - dx) + _SIN_T[h] * (fz - dz)

    a = corner(0, 0); b = corner(1, 0); c = corner(0, 1); d = corner(1, 1)
    return (a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz) * 1.5


_OCT_ROT = [(np.cos(0.6435 * o), np.sin(0.6435 * o)) for o in range(16)]


def fbm2(x, z, octaves=5, lacunarity=2.03, gain=0.5, seed=0):
    """Fractal gradient noise, roughly in [-1,1]; each octave is rotated so no grid shows."""
    total = 0.0; amp = 1.0; norm = 0.0; f = 1.0
    for o in range(octaves):
        c, s = _OCT_ROT[o]
        total = total + amp * value_noise2((x * c - z * s) * f + 17.3 * o, (x * s + z * c) * f - 9.1 * o, seed + 101 * o)
        norm += amp; amp *= gain; f *= lacunarity
    return total / norm * 1.25


def ridged2(x, z, octaves=5, lacunarity=2.03, gain=0.5, seed=0):
    total = 0.0; amp = 1.0; norm = 0.0; f = 1.0
    for o in range(octaves):
        c, s = _OCT_ROT[o]
        n = 1.0 - np.abs(value_noise2((x * c - z * s) * f + 31.7 * o, (x * s + z * c) * f + 5.3 * o, seed + 211 * o))
        total = total + amp * n * n
        norm += amp; amp *= gain; f *= lacunarity
    return total / norm


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- quaternions (x,y,z,w)
def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = np.asarray(angle, dtype=np.float64)
    s = np.sin(angle / 2)[..., None]
    return np.concatenate([axis * s, np.cos(angle / 2)[..., None]], axis=-1)


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def quat_from_matrix(m):
    """3x3 rotation matrices (..., 3, 3) with columns = images of x,y,z axes -> quaternions."""
    m = np.asarray(m, dtype=np.float64)
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = np.zeros(m.shape[:-2] + (4,))
    w = np.sqrt(np.maximum(0, 1 + t)) / 2
    x = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2])) / 2
    x = np.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    y = np.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    z = np.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    q[..., 0], q[..., 1], q[..., 2], q[..., 3] = x, y, z, w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_rotate(q, v):
    q = np.asarray(q, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    u = q[..., :3]; w = q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def grid_normals(h, dx, dz=None):
    """Normals of a height grid h[row=z, col=x] with spacing dx (and dz)."""
    dz = dx if dz is None else dz
    gz, gx = np.gradient(h, dz, dx)
    n = np.stack([-gx, np.ones_like(h), -gz], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def grid_indices(rows, cols, mask=None):
    """Triangle indices for a rows x cols vertex grid (row-major, x contiguous).
    mask: optional (rows-1, cols-1) boolean of cells to keep."""
    r = np.arange(rows - 1)[:, None]; c = np.arange(cols - 1)[None, :]
    a = (r * cols + c)
    if mask is not None:
        a = a[mask]
    a = a.reshape(-1)
    b = a + 1; d = a + cols; e = d + 1
    # counter-clockwise seen from +Y (x right, z toward viewer): a, d, b / b, d, e
    return np.stack([a, d, b, b, d, e], axis=-1).astype(np.uint32).reshape(-1)
