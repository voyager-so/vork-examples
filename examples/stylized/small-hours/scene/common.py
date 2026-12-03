"""Helpers shared by the scene assembly: the sky and sun from the time of day, and rotations."""
import json, math, subprocess
import numpy as np


_sky_cache = {}


def sky(elev, rot):
    key = (round(elev, 5), round(rot, 5))
    if key not in _sky_cache:
        out = subprocess.run(["vork", "std", "sky", json.dumps({"sun_elevation": elev, "sun_rotation": rot})],
                             capture_output=True, text=True, check=True).stdout
        d = json.loads(out)
        s = d["nodes"][1]
        _sky_cache[key] = (s["energy"], s["color"], s["rotation"])
    return _sky_cache[key]


# Time of day (hours) -> sun elevation/azimuth for a mid-latitude late-summer day.  Azimuth in std/sky
# rotation: 0 = sun toward -Z (north), pi/2 = +X (east).  Sun rises in the east, south (+Z) at noon.
def sun_at(hours):
    h = (hours - 12.0) / 12.0 * math.pi          # hour angle
    lat, dec = math.radians(46), math.radians(12)
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(h))
    az = math.atan2(-math.sin(h), math.tan(dec) * math.cos(lat) - math.sin(lat) * math.cos(h))  # from south, + toward west
    # convert: south (+Z) = rotation pi, west (-X) = rotation -pi/2 = 3pi/2
    rot = math.pi + az
    return el, rot


def yaw_quat(dx, dz):
    th = math.atan2(-dz, dx)
    return [0.0, math.sin(th / 2), 0.0, math.cos(th / 2)]


def quat_from_basis(ex, ez):
    """Rotation whose local +X is ex and local +Z is ez (Y = ez x ex)."""
    ex = np.asarray(ex, float); ez = np.asarray(ez, float)
    ey = np.cross(ez, ex)
    Mx = np.stack([ex, ey, ez], 1)
    tr = Mx[0, 0] + Mx[1, 1] + Mx[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s; x = (Mx[2, 1] - Mx[1, 2]) / s; y = (Mx[0, 2] - Mx[2, 0]) / s; z = (Mx[1, 0] - Mx[0, 1]) / s
    elif Mx[0, 0] > Mx[1, 1] and Mx[0, 0] > Mx[2, 2]:
        s = math.sqrt(1.0 + Mx[0, 0] - Mx[1, 1] - Mx[2, 2]) * 2
        w = (Mx[2, 1] - Mx[1, 2]) / s; x = 0.25 * s; y = (Mx[0, 1] + Mx[1, 0]) / s; z = (Mx[0, 2] + Mx[2, 0]) / s
    elif Mx[1, 1] > Mx[2, 2]:
        s = math.sqrt(1.0 + Mx[1, 1] - Mx[0, 0] - Mx[2, 2]) * 2
        w = (Mx[0, 2] - Mx[2, 0]) / s; x = (Mx[0, 1] + Mx[1, 0]) / s; y = 0.25 * s; z = (Mx[1, 2] + Mx[2, 1]) / s
    else:
        s = math.sqrt(1.0 + Mx[2, 2] - Mx[0, 0] - Mx[1, 1]) * 2
        w = (Mx[1, 0] - Mx[0, 1]) / s; x = (Mx[0, 2] + Mx[2, 0]) / s; y = (Mx[1, 2] + Mx[2, 1]) / s; z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def axis_angle(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    s = math.sin(ang / 2)
    return [float(a[0] * s), float(a[1] * s), float(a[2] * s), float(math.cos(ang / 2))]
