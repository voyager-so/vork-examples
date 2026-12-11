"""Shared helpers: paths, packed buffers, noise, quaternions. No absolute paths:
everything resolves from this file's location."""
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
GEN = ROOT / "generated"
FILM = GEN / "film"          # the tree synced to the renderer (scene JSON, .bin, shaders, textures)
ASSETS = ROOT / "assets"


# ----------------------------------------------------------------------------- buffers
class Pack:
    """Appends little-endian arrays to one .bin and hands back vork buffer records."""

    TYPES = {"f32": (np.float32, 1), "u32": (np.uint32, 1), "vec2": (np.float32, 2),
             "vec3": (np.float32, 3), "vec4": (np.float32, 4)}

    def __init__(self, path, rel=None):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rel = rel or self.path.name
        self.f = open(self.path, "wb")
        self.offset = 0

    def add(self, kind, array):
        dtype, width = self.TYPES[kind]
        a = np.ascontiguousarray(array, dtype=dtype)
        count = a.size // width
        assert a.size == count * width, (kind, a.shape)
        self.f.write(a.tobytes())
        rec = {"type": kind, "file": self.rel, "offset": self.offset, "count": int(count)}
        self.offset += a.nbytes
        return rec

    def mesh(self, pos, idx, normal=None, uv=None, **attrs):
        """A geometry record. attrs: name -> (kind, array)."""
        g = {"attributes": {"POSITION": self.add("vec3", pos)}, "indices": self.add("u32", idx)}
        if normal is not None:
            g["attributes"]["NORMAL"] = self.add("vec3", normal)
        if uv is not None:
            g["attributes"]["TEXCOORD_0"] = self.add("vec2", uv)
        for name, (kind, arr) in attrs.items():
            g["attributes"][name] = self.add(kind, arr)
        return g

    def close(self):
        self.f.close()


def write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))


# ----------------------------------------------------------------------------- hashing / noise
def hash_u32(*keys):
    """Integer hash of broadcastable integer arrays -> uint32."""
    h = np.uint32(0x9E3779B9)
    with np.errstate(over="ignore"):
        for k in keys:
            k = np.asarray(k).astype(np.int64).astype(np.uint32)
            h = (h ^ k) * np.uint32(0x85EBCA6B)
            h ^= h >> np.uint32(13)
            h = h * np.uint32(0xC2B2AE35)
            h ^= h >> np.uint32(16)
    return h


def hash01(*keys):
    return hash_u32(*keys).astype(np.float64) / 4294967296.0


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def vnoise2(x, y, seed=0):
    """2-D value noise in [-1, 1], C2 continuous."""
    xi = np.floor(x); yi = np.floor(y)
    fx = _fade(x - xi); fy = _fade(y - yi)
    xi = xi.astype(np.int64); yi = yi.astype(np.int64)
    a = hash01(xi, yi, seed); b = hash01(xi + 1, yi, seed)
    c = hash01(xi, yi + 1, seed); d = hash01(xi + 1, yi + 1, seed)
    return (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy) * 2 - 1


def gnoise2(x, y, seed=0):
    """2-D gradient noise in about [-1, 1]: no lattice-aligned plateaus."""
    xi = np.floor(x); yi = np.floor(y)
    tx = x - xi; ty = y - yi
    fx = _fade(tx); fy = _fade(ty)
    xi = xi.astype(np.int64); yi = yi.astype(np.int64)

    def corner(ix, iy, dx, dy):
        a = hash01(ix, iy, seed) * (2 * np.pi)
        return np.cos(a) * dx + np.sin(a) * dy
    a = corner(xi, yi, tx, ty); b = corner(xi + 1, yi, tx - 1, ty)
    c = corner(xi, yi + 1, tx, ty - 1); d = corner(xi + 1, yi + 1, tx - 1, ty - 1)
    return (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy) * 1.5


def fbm2(x, y, octaves=5, lacunarity=2.03, gain=0.5, seed=0, ridged=False):
    total = np.zeros(np.broadcast(x, y).shape)
    amp = 1.0; norm = 0.0; f = 1.0
    for o in range(octaves):
        n = gnoise2(x * f + 17.13 * o, y * f - 9.7 * o, seed + 101 * o)
        if ridged:
            n = 1 - 2 * np.abs(n)
        total += amp * n
        norm += amp
        amp *= gain; f *= lacunarity
    return total / norm


def worley2(x, y, seed=0, jitter=1.0):
    """F1, F2 distances and the id hash of the nearest feature point."""
    xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64)
    f1 = np.full(np.broadcast(x, y).shape, 9.0); f2 = f1.copy()
    ident = np.zeros(f1.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx = xi + dx; cy = yi + dy
            px = cx + 0.5 + jitter * (hash01(cx, cy, seed) - 0.5)
            py = cy + 0.5 + jitter * (hash01(cx, cy, seed + 7) - 0.5)
            d = np.hypot(px - x, py - y)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            ident = np.where(closer, hash01(cx, cy, seed + 13), ident)
            f1 = np.where(closer, d, f1)
    return f1, f2, ident


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- rotations
def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    s = np.sin(np.asarray(angle) / 2)[..., None]
    return np.concatenate([axis * s, np.cos(np.asarray(angle) / 2)[..., None]], -1)


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a, float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_rotate(q, v):
    q = np.asarray(q, float); v = np.asarray(v, float)
    u = q[..., :3]; w = q[..., 3:4]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def quat_from_to(a, b):
    """Shortest rotation taking unit vectors a to b."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    c = np.cross(a, b)
    w = 1 + np.sum(a * b, -1, keepdims=True)
    q = np.concatenate([c, w], -1)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-9, q / np.maximum(n, 1e-12), np.array([1.0, 0, 0, 0]))


def look_quaternion(forward, up=(0, 1, 0)):
    """Quaternion for a node whose local -Z should point along forward (camera/light)."""
    f = np.asarray(forward, float); f = f / np.linalg.norm(f)
    u = np.asarray(up, float)
    r = np.cross(f, u); r /= np.linalg.norm(r)
    u2 = np.cross(r, f)
    m = np.array([r, u2, -f]).T  # columns: local x, y, z in world
    return mat_to_quat(m)


def mat_to_quat(m):
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def dir_from_az_el(az_deg, el_deg):
    """Azimuth measured from -Z toward +X, elevation above the horizon."""
    az = math.radians(az_deg); el = math.radians(el_deg)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)])


# ----------------------------------------------------------------------------- mesh helpers
def grid_indices(nx, nz):
    """Triangles for an nz-by-nx vertex grid (row-major, x contiguous), CCW seen from +Y
    when x runs along +X and rows along +Z."""
    i = np.arange(nx - 1)[None, :] + nx * np.arange(nz - 1)[:, None]
    a = i; b = i + 1; c = i + nx; d = i + nx + 1
    tris = np.stack([a, c, b, b, c, d], -1)
    return tris.reshape(-1).astype(np.uint32)


def vertex_normals(pos, idx):
    p = pos.reshape(-1, 3).astype(np.float64)
    t = idx.reshape(-1, 3)
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    out = np.zeros_like(p)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(ln, 1e-20)).astype(np.float32)
