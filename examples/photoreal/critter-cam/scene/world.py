"""Shared layout for the crittercam shot: terrain, log, camera path. Y up, metres; the run heads along -Z.
The sun sits low ahead and a little right, so the whole run is contre-jour."""
import math
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1] / 'generated'
FPS, DUR = 24, 18.0
NFRAMES = int(round(FPS * DUR))
RES = (1920, 1080)

# ---------------------------------------------------------------- terrain
GND_TILE = 1.6           # metres per repeat of the forest-floor texture set
DISP_AMP = 0.022         # metres of relief from the texture's height map
NEAR = (-3.2, 3.6, -7.4, 1.6)   # x0, x1, z0, z1 of the dense, displaced ground
LOG_POS = (0.30, -5.30)  # centre of the mossy log (x, z)
LOG_YAW = math.radians(-6)
CLEARING = (0.9, -14.0, 6.0)  # centre x, z, radius


def h_low(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    h = (0.10 * np.sin(0.31 * x + 0.7) * np.cos(0.27 * z + 0.2) + 0.05 * np.sin(0.83 * x - 0.41 * z + 1.3)
         + 0.025 * np.sin(1.9 * x + 1.6 * z + 0.4) + 0.012 * np.sin(4.1 * x - 3.3 * z + 2.0))
    # the clearing dips a little and opens up
    cx, cz, r = CLEARING
    d = np.hypot(x - cx, z - cz)
    h = h - 0.15 * np.exp(-(d / r) ** 2)
    return h


_disp = None
def disp(x, z):
    global _disp
    if _disp is None:
        _disp = np.asarray(Image.open(HERE / 'tex/gnd_disp.png').convert('L'), np.float32) / 255.0
    H, W = _disp.shape
    u = (np.asarray(x) / GND_TILE) % 1.0 * W
    v = (np.asarray(z) / GND_TILE) % 1.0 * H   # same mapping as the mesh UV (v = z / tile)
    u0 = np.floor(u).astype(int) % W; v0 = np.floor(v).astype(int) % H
    fu = u - np.floor(u); fv = v - np.floor(v)
    u1 = (u0 + 1) % W; v1 = (v0 + 1) % H
    a = _disp[v0, u0] * (1 - fu) + _disp[v0, u1] * fu
    b = _disp[v1, u0] * (1 - fu) + _disp[v1, u1] * fu
    return a * (1 - fv) + b * fv


def near_weight(x, z):
    """1 inside the dense region, fading to 0 over its last 0.4 m."""
    x0, x1, z0, z1 = NEAR
    e = np.minimum.reduce([np.asarray(x) - x0, x1 - np.asarray(x), np.asarray(z) - z0, z1 - np.asarray(z)])
    return np.clip(e / 0.4, 0, 1)


def height(x, z):
    """Ground surface height as the camera and placements see it (dense region includes the relief)."""
    return h_low(x, z) + near_weight(x, z) * DISP_AMP * (disp(x, z) - 0.5)


# ---------------------------------------------------------------- log profile (filled in by gen.py from the scan)
LOG_PROFILE = None   # function z -> top-of-log height at the camera's x, or None


# ---------------------------------------------------------------- camera
# keys: t, x, z, height (above ground, or absolute when abs=True), yaw, pitch, roll (degrees; yaw + = turn left)
def camera_keys(log_top):
    """log_top(z): absolute top height of the log along the camera's line; returns key list."""
    zf = LOG_POS[1] + 0.55            # front face of the log (approx; refined from the profile in gen.py)
    K = [
        (0.00, 0.00, 0.00, 0.095, 0, -7, 0, False),
        (0.35, 0.00, -0.02, 0.10, 2, -6, 0, False),
        (1.10, 0.12, -1.15, 0.075, -5, -9, 3, False),       # burst 1
        (1.45, 0.12, -1.18, 0.125, 32, 3, -5, False),       # sit up, look left at the gilled mushrooms
        (2.00, 0.12, -1.19, 0.13, 36, 7, -7, False),
        (2.30, 0.12, -1.19, 0.10, 0, -5, 0, False),
        (3.05, -0.18, -2.45, 0.075, 10, -9, -3, False),     # burst 2, curving left
        (3.40, -0.18, -2.47, 0.13, -40, 12, 6, False),      # look right and up the big trunk, into the light
        (4.20, -0.18, -2.48, 0.135, -44, 17, 7, False),
        (4.45, -0.18, -2.48, 0.10, -4, -6, 0, False),
        (5.10, 0.03, -3.45, 0.065, 0, -11, 2, False),       # burst 3, low past the moss
        (5.70, 0.03, -3.48, 0.08, 14, -16, 0, False),       # peek down at moss and dew
        (6.40, 0.05, zf + 0.08, 0.08, 0, -3, 0, False),     # burst 4 to the log
        (6.70, 0.05, zf + 0.06, 0.10, 0, 40, 0, False),     # look up the log face
    ]
    return K


def smoother(t):
    return t * t * t * (t * (6 * t - 15) + 10)


def q_from_ypr(yaw, pitch, roll):
    """yaw about +Y, then pitch about local +X, then roll about local -Z (forward). radians -> [x,y,z,w]."""
    def qa(ax, a):
        s = math.sin(a / 2); return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(a / 2)])
    def mul(a, b):
        ax, ay, az, aw = a; bx, by, bz, bw = b
        return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])
    q = mul(qa([0, 1, 0], yaw), qa([1, 0, 0], pitch))
    q = mul(q, qa([0, 0, 1], -roll))
    return q / np.linalg.norm(q)
