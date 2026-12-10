"""Turn parts into vork scene JSON plus a packed geometry file."""
import json
import pathlib

import numpy as np

MOVEMENT_TO_WORLD = [-0.7071067811865476, 0.0, 0.0, 0.7071067811865476]   # z-up mm -> Y-up
MM = 0.001


class Part:
    """A rigid assembly with one pivot; `drive` names the animation channel that turns it."""

    def __init__(self, name, mesh, pivot=(0.0, 0.0, 0.0), drive=None, group='movement',
                 axis='z', attributes=None, rotation=None, parent=None, slide=None):
        self.name = name
        self.mesh = mesh
        self.pivot = np.asarray(pivot, float)
        self.drive = drive            # (channel, ratio, offset) -> angle = offset + ratio * channel
        self.group = group
        self.axis = axis
        self.attributes = attributes or {}     # finish -> {name: array}
        self.rotation = rotation               # static quaternion (x, y, z, w) applied before drive
        self.parent = parent                   # name of the part whose frame this one lives in
        self.slide = slide                     # (channel, vector): translation = pivot + vector * channel


class GeometryStore:
    """Packs vertex and index arrays into one little-endian file with 4-byte alignment."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, 'wb')
        self.offset = 0
        self.buffers = {}
        self.geometry = {}

    def _put(self, name, array, kind):
        data = np.ascontiguousarray(array)
        self.file.write(data.tobytes())
        count = data.shape[0]
        self.buffers[name] = {'type': kind, 'file': self.path.name, 'offset': self.offset, 'count': int(count)}
        self.offset += data.nbytes
        return name

    def add(self, name, mesh, attributes=None):
        """Store one geometry with a material range per finish; returns the finish order."""
        arrays = mesh.arrays()
        finishes = sorted(arrays)
        positions, normals, indices, ranges, extra = [], [], [], [], {}
        base = start = 0
        for slot, finish in enumerate(finishes):
            p, n, t = arrays[finish]
            positions.append(p)
            normals.append(n)
            indices.append(t + base)
            ranges.append({'start': start, 'count': int(t.size), 'material_index': slot})
            for key, values in (attributes or {}).get(finish, {}).items():
                extra.setdefault(key, []).append(np.asarray(values))
            base += len(p)
            start += t.size
        attrs = {
            'POSITION': self._put(name + '.p', np.concatenate(positions).astype('<f4'), 'vec3'),
            'NORMAL': self._put(name + '.n', np.concatenate(normals).astype('<f4'), 'vec3'),
        }
        for key, chunks in extra.items():
            values = np.concatenate(chunks).astype('<f4')
            kind = {1: 'f32', 2: 'vec2', 3: 'vec3', 4: 'vec4'}[1 if values.ndim == 1 else values.shape[1]]
            attrs[key] = self._put(name + '.' + key, values, kind)
        self.geometry[name] = {
            'attributes': attrs,
            'indices': self._put(name + '.i', np.concatenate(indices).astype('<u4').reshape(-1), 'u32'),
            'material_ranges': ranges,
        }
        return finishes

    def close(self):
        self.file.close()


def quat_z(angle):
    return [0.0, 0.0, float(np.sin(angle / 2)), float(np.cos(angle / 2))]


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def write_json(path, scene):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(scene, f, separators=(',', ':'))
