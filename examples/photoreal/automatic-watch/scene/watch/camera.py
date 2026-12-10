"""Camera helpers: poses from eye / target / up in movement coordinates (mm)."""
import numpy as np

MM = 0.001


def to_world(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0] * MM, p[..., 2] * MM, -p[..., 1] * MM], -1)


def dir_to_world(v):
    v = np.asarray(v, float)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def look_quaternion(eye, target, up=(0, 0, 1)):
    """Quaternion (x, y, z, w) of a camera at eye looking at target; all in movement mm."""
    e, t = to_world(eye), to_world(target)
    z = e - t
    z /= np.linalg.norm(z)
    upw = dir_to_world(up)
    x = np.cross(upw, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.stack([x, y, z], -1)
    return matrix_to_quat(m)


def matrix_to_quat(m):
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return [float(v) for v in q]


def catmull(points, u):
    """Catmull-Rom through points (n, d) at parameter u in [0, n-1]."""
    p = np.asarray(points, float)
    n = len(p)
    if n == 1:
        return np.repeat(p, len(np.atleast_1d(u)), axis=0)
    u = np.clip(np.atleast_1d(u), 0, n - 1 - 1e-9)
    i = np.floor(u).astype(int)
    f = (u - i)[:, None]
    p0 = p[np.clip(i - 1, 0, n - 1)]
    p1 = p[i]
    p2 = p[np.clip(i + 1, 0, n - 1)]
    p3 = p[np.clip(i + 2, 0, n - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


def framing(width_mm, depth_mm, lens=105.0, sensor=36.0, pixels=1920, blur_px=2.0):
    """Camera distance and f-number for a field `width_mm` wide at the focus plane.

    depth_mm is the total depth that stays within blur_px. vork's camera is a thin lens
    focused by distance, so the f-number here is the effective one at this magnification;
    it is much larger than the number engraved on a macro lens for the same depth of field.
    """
    distance = width_mm * lens / sensor
    fstop = sensor * (depth_mm / 2) * (pixels / blur_px) / width_mm ** 2
    return distance, fstop
