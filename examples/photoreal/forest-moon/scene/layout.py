"""Where things are on the ground: the camera's ground track, the springs, the hot pools
and the runoff channels. Terrain, scatter, camera, fog and sound all read this file."""
import numpy as np

# Ground track of the camera (x, z) in metres. It starts deep in the stalk forest heading
# north-east, half toward the sun, bends north past a hot pool and leaves the forest at the
# spring line, where the bench drops away in terraces toward -Z under the giant.
TRACK = np.array([
    (-25.0, 60.0),
    (-21.0, 55.0),
    (-13.0, 45.5),
    (-4.0, 35.0),
    (4.5, 24.0),
    (8.0, 12.0),
    (6.0, 0.0),
    (2.5, -10.0),
    (0.5, -22.0),
    (-0.5, -36.0),
    (-1.0, -52.0),
])

SPRING_Z = -14.0             # the spring line: head of the terraces
SPRING_HALF_WIDTH = 9.0      # springs emerge along x in [-9, 9]

# Hot pools on the forest bench: (x, z, radius, depth). The first is passed close on the right.
POOLS = [
    (11.5, 21.0, 2.6, 1.6),
    (-9.0, 8.0, 1.7, 0.9),
    (19.0, 7.0, 3.0, 2.0),
    (-30.0, 30.0, 2.2, 1.2),
]

# Runoff channels: polylines (x, z) from a pool toward the spring line, with half-width.
CHANNELS = [
    (np.array([(11.5, 21.0), (9.5, 16.0), (11.0, 10.0), (9.0, 4.0), (10.5, -1.0), (9.0, -6.0)]), 0.55),
    (np.array([(-9.0, 8.0), (-7.0, 3.0), (-8.5, -2.0), (-6.5, -6.0)]), 0.4),
    (np.array([(19.0, 7.0), (17.0, 1.0), (14.5, -4.0), (12.0, -8.0)]), 0.6),
]

# Shallow rain puddles on the path's first stretch: (x, z, radius).
PUDDLES = [
    (-22.6, 55.2, 0.75), (-19.9, 56.6, 0.5), (-20.6, 52.6, 0.95), (-17.4, 50.6, 0.6), (-15.6, 46.9, 1.1),
    (-11.2, 44.6, 0.7), (-9.6, 40.2, 0.9), (-5.6, 38.6, 0.55), (-3.2, 33.0, 1.2), (0.4, 31.5, 0.6),
    (2.6, 25.0, 0.8), (6.2, 18.5, 0.7), (5.6, 9.0, 1.0), (8.6, 5.0, 0.6),
]


def catmull_rom(points, samples_per_segment=64):
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, samples_per_segment, endpoint=False)[:, None]
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2][None])
    return np.vstack(out)


class Track:
    """The ground track resampled by arc length."""

    def __init__(self, step=0.05):
        dense = catmull_rom(TRACK, 200)
        seg = np.hypot(*np.diff(dense, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(s[-1])
        self.s = np.arange(0, self.length, step)
        self.xz = np.stack([np.interp(self.s, s, dense[:, 0]), np.interp(self.s, s, dense[:, 1])], 1)
        d = np.gradient(self.xz, axis=0)
        self.tangent = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], 1)  # to the left? (x,z) rotated

    def at(self, s):
        s = np.clip(s, 0, self.length - 1e-6)
        x = np.interp(s, self.s, self.xz[:, 0]); z = np.interp(s, self.s, self.xz[:, 1])
        tx = np.interp(s, self.s, self.tangent[:, 0]); tz = np.interp(s, self.s, self.tangent[:, 1])
        n = np.hypot(tx, tz)
        return np.stack([x, z], -1), np.stack([tx / n, tz / n], -1)

    def distance(self, x, z, stride=10):
        """Distance from points to the track and the arc length of the nearest track point."""
        pts = self.xz[::stride]
        x = np.asarray(x, float); z = np.asarray(z, float)
        best = np.full(x.shape, 1e9); arg = np.zeros(x.shape)
        flat_x = x.reshape(-1); flat_z = z.reshape(-1)
        bd = best.reshape(-1); ba = arg.reshape(-1)
        chunk = 200000
        for i in range(0, flat_x.size, chunk):
            dx = flat_x[i:i + chunk, None] - pts[None, :, 0]
            dz = flat_z[i:i + chunk, None] - pts[None, :, 1]
            d2 = dx * dx + dz * dz
            j = np.argmin(d2, axis=1)
            bd[i:i + chunk] = np.sqrt(d2[np.arange(j.size), j])
            ba[i:i + chunk] = self.s[::stride][j]
        return bd.reshape(x.shape), ba.reshape(x.shape)


def polyline_distance(x, z, pts):
    """Distance from points to a polyline (dense resample) and the fraction along it."""
    dense = catmull_rom(pts, 24)
    x = np.asarray(x, float); z = np.asarray(z, float)
    fx = x.reshape(-1); fz = z.reshape(-1)
    out = np.empty(fx.size); frac = np.empty(fx.size)
    chunk = 400000
    for i in range(0, fx.size, chunk):
        dx = fx[i:i + chunk, None] - dense[None, :, 0]
        dz = fz[i:i + chunk, None] - dense[None, :, 1]
        d2 = dx * dx + dz * dz
        j = np.argmin(d2, axis=1)
        out[i:i + chunk] = np.sqrt(d2[np.arange(j.size), j])
        frac[i:i + chunk] = j / (len(dense) - 1)
    return out.reshape(x.shape), frac.reshape(x.shape)


if __name__ == "__main__":
    t = Track()
    print("track length %.1f m" % t.length)
    # minimum radius of curvature
    d1 = np.gradient(t.xz, t.s, axis=0); d2 = np.gradient(d1, t.s, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T) ** 3, 1e-9)
    print("min radius of curvature %.1f m at s=%.1f" % (1 / k[50:-50].max(), t.s[50 + int(np.argmax(k[50:-50]))]))
