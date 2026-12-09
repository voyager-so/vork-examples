"""Decode native rigid take columns and sample their recorded timeline."""
import json
import struct

import numpy as np


def column_bytes(archive, column, components):
    # Vork native format, as decoded by crates/vork-cli/tests/vtake_bytes.py.
    count = column["array"]["count"]
    stride = 4 * components
    offset = column["offset"]
    data = archive[offset:offset + stride * count]
    if not column.get("patches"):
        return data
    data = bytearray(data)
    for offset, length in column["patches"]:
        end = offset + length
        while offset < end:
            row, = struct.unpack_from("<I", archive, offset)
            offset += 4
            if row >= count:
                raise ValueError("invalid delta row")
            for component in range(components):
                diff, = struct.unpack_from("<h", archive, offset)
                offset += 2
                target = row * stride + component * 4
                if diff == -32768:
                    value, = struct.unpack_from("<I", archive, offset)
                    offset += 4
                else:
                    old, = struct.unpack_from("<I", data, target)
                    value = (old + diff) & 0xffffffff
                struct.pack_into("<I", data, target, value)
        if offset != end:
            raise ValueError("truncated component delta")
    return data


def footer(raw):
    if len(raw) < 16 or raw[-8:] not in (b'VTAKE001', b'VTAKE002'):
        raise ValueError("Unrecognized native take footer")
    start, = struct.unpack_from('<Q', raw, len(raw) - 16)
    return json.loads(raw[start:-16])


def array(raw, column, dtype='<f4'):
    components = column['array'].get('components', 1)
    data = column_bytes(raw, column, components)
    return np.frombuffer(data, dtype).reshape(-1, components)


def nearest(times, targets):
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.maximum(0, right - 1)
    return np.where(times[right] - targets < targets - times[left], right, left)


def cadence(times, hz):
    grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * hz)) + 1) / hz
    return np.unique(nearest(times, grid))


def body_motion(raw, outputs, sample_ticks, nbodies):
    nsamp = len(sample_ticks)
    pos_all = np.zeros((nsamp, nbodies, 3), dtype=np.float32)
    vel_all = np.zeros((nsamp, nbodies, 3), dtype=np.float32)

    for frames in outputs.values():
        if not frames:
            continue
        names = {c["array"]["semantic"] for c in frames[0]["columns"]}
        if not {"POSITION", "velocity", "id"}.issubset(names):
            continue
        for si, ti in enumerate(sample_ticks):
            cols = {c["array"]["semantic"]: c for c in frames[ti]["columns"]}
            ids = array(raw, cols["id"], "<u4").ravel()
            p = array(raw, cols["POSITION"])
            v = array(raw, cols["velocity"])
            valid = ids < nbodies
            pos_all[si, ids[valid]] = p[valid]
            vel_all[si, ids[valid]] = v[valid]
    return pos_all, vel_all
