"""The camera's journey: one take, from the frost in the ridge's shadow to the air above the braid plain.

Keys are (seconds, x, lateral offset from the hero stream, height above ground, yaw, pitch).
x points at the star; yaw 0 looks at the star, positive toward +z; pitch positive looks up. Degrees.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import world

FPS = 24
DURATION = 72.0
KEYS = np.array([
    # t,    x,     zoff,  h,      yaw,    pitch
    [0.0,  -13.0,  1.9,   0.40, -176.0,   8.0],     # looking back at the night side from the ridge's shadow
    [4.0,  -12.0,  1.8,   0.36, -152.0,   5.0],
    [10.0,  -9.0,  1.2,   0.24,  -14.0,  -3.0],     # the pan ends on the notch
    [16.0,  -4.0,  0.6,   0.22,    1.0,  -2.0],
    [23.5,  13.0,  0.3,   0.50,    0.0,  -1.0],     # through the notch
    [28.0,  23.0,  0.5,   0.65,   -5.0,  -2.0],
    [34.0,  36.0,  3.0,   0.90,  -24.0,  -4.0],     # across the pool
    [40.0,  58.0,  2.0,   1.40,   -8.0,  -2.0],
    [48.0, 100.0,  0.0,   4.50,    0.0,  -3.0],     # the avenue
    [55.5, 165.0, -10.0, 38.0,     8.0, -10.0],
    [62.0, 250.0, -22.0, 85.0,    22.0,  -9.0],     # the braid plain
    [72.0, 335.0, -34.0, 122.0,   40.0,  -8.5],     # the river runs on toward the star
])
# seconds -> focus distance (m) and f-stop
FOCUS_KEYS = [(0.0, 9.0), (6.0, 6.0), (10.5, 2.2), (16.0, 2.0), (23.5, 7.0), (28.0, 6.0), (34.0, 5.0), (40.0, 10.0), (48.0, 50.0), (55.5, 300.0), (72.0, 1500.0)]
FSTOP_KEYS = [(0.0, 4.0), (10.5, 4.5), (23.5, 5.6), (48.0, 6.3), (72.0, 8.0)]
SHUTTER = 0.3                  # frames: a 108 degree shutter, for crisper detail close to the ground


def track(fps=FPS, pad=1.0):
    """Dense samples of the ground track and aim: dict of arrays over frames (with `pad` s either side)."""
    n0 = int(round(pad * fps))
    t = (np.arange(int(round((DURATION + 2 * pad) * fps)) + 1) - n0) / fps
    tk = KEYS[:, 0]
    def interp(col, sigma_s):
        f = PchipInterpolator(tk, KEYS[:, col], extrapolate=True)
        v = f(np.clip(t, tk[0] - pad, tk[-1] + pad))
        # extrapolate linearly outside for stable ends
        return gaussian_filter1d(v, sigma_s * fps, mode='nearest')
    x = interp(1, 0.9)
    zoff = interp(2, 0.9)
    h = np.exp(gaussian_filter1d(PchipInterpolator(tk, np.log(KEYS[:, 3]), extrapolate=True)(t), 0.9 * fps, mode='nearest'))
    yaw = interp(4, 1.1)
    pitch = interp(5, 1.1)
    # lateral position: follow the stream early on, free of it once airborne
    follow = 1.0 - world.smoothstep(60.0, 110.0, x)
    zs = gaussian_filter1d(world.hero_stream_z(x), 0.8 * fps, mode='nearest')
    z = zs * follow + zoff
    return {'t': t, 'x': x, 'z': z, 'h': h, 'yaw': yaw, 'pitch': pitch}


def clearance(x, z):
    """Distance from points to the ground track, and the camera height above ground at the nearest track point."""
    tr = track()
    x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    best = np.full(x.shape, 1e9); hh = np.full(x.shape, 1e9)
    step = 2
    for i in range(0, len(tr['x']), step):
        d = np.hypot(x - tr['x'][i], z - tr['z'][i])
        m = d < best
        best[m] = d[m]; hh[m] = tr['h'][i]
    return best, hh
