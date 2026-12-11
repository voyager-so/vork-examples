"""The take: one continuous move, as flown on a stabilised gimbal that becomes a drone.

It starts a hand above the moss, walks the forest floor, looks up the stalks beside the hot
pool, leaves the forest at the spring line and climbs over the terraces to face the giant.
Everything is a function of time so the sound design can read the same numbers."""
import numpy as np

from common import fbm2, look_quaternion, quat_axis_angle, quat_mul, smoothstep
import layout as L
import terrain as T
import world as W

LENS = 20.0          # mm on a 36 mm sensor: 84 degrees across
START_S = 18.0       # metres along the ground track where the take begins


def _spline(t, keys):
    """Smooth monotone-ish interpolation through (time, value) keys (Catmull-Rom on time)."""
    kt = np.array([k[0] for k in keys], float); kv = np.array([k[1] for k in keys], float)
    t = np.clip(t, kt[0], kt[-1])
    i = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(kt) - 2)
    t0 = kt[i]; t1 = kt[i + 1]
    u = (t - t0) / (t1 - t0)
    m = np.gradient(kv, kt)                     # finite-difference tangents
    m[0] = 0.0 if len(kt) < 3 else m[0]
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
    return h00 * kv[i] + h10 * (t1 - t0) * m[i] + h01 * kv[i + 1] + h11 * (t1 - t0) * m[i + 1]


SPEED_KEYS = [(0, 0.45), (8, 1.25), (16, 1.7), (30, 1.75), (38, 1.8), (43, 2.0), (50, 2.3), (56, 2.0), (60, 1.5)]
HEIGHT_KEYS = [(0, 0.30), (5, 0.36), (10, 0.7), (16, 1.2), (22, 1.5), (36, 1.6), (42, 1.7), (46, 2.6), (50, 5.6),
               (55, 10.0), (60, 13.0)]
PITCH_KEYS = [(0, -11.0), (5, -8.0), (10, -3.0), (16, 4.0), (21, 16.0), (25, 24.0), (30, 13.0), (35, 3.0), (40, 0.0),
              (45, 1.0), (50, 4.0), (55, 7.5), (60, 10.0)]
YAW_KEYS = [(0, 6.0), (8, 0.0), (17, 4.0), (23, 9.0), (29, 3.0), (36, 0.0), (45, -3.0), (52, -8.0), (60, -11.0)]
FOCUS_KEYS = [(0, 0.85), (5, 1.3), (10, 2.6), (16, 6.0), (22, 14.0), (30, 22.0), (38, 40.0), (46, 120.0), (60, 400.0)]
FSTOP_KEYS = [(0, 2.8), (12, 2.8), (24, 4.0), (44, 5.6), (60, 5.6)]
EXPOSURE_KEYS = [(0, 3.3), (14, 3.1), (20, 2.3), (26, 1.7), (32, 1.3), (37, 0.9), (41, 0.45), (45, 0.15), (49, 0.0), (60, 0.0)]   # stops over the open-sky exposure


class Take:
    def __init__(self):
        self.track = L.Track()
        tt = np.linspace(0, W.DURATION, 6001)
        v = _spline(tt, SPEED_KEYS)
        s = START_S + np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) * 0.5 * np.diff(tt))])
        self._tt, self._s = tt, s
        assert s[-1] < self.track.length - 0.5, (s[-1], self.track.length)
        # ground reference under the track: the smooth bench, held level past the springs
        ss = self.track.s
        xz = self.track.xz
        # the real ground under the lens: the highest point within a forearm either side and a
        # stride ahead and behind, then smoothed, so the rig rides over lobes instead of into them
        tan = self.track.tangent
        g = np.full(len(ss), -1e9)
        for w in (-0.3, 0.0, 0.3):
            g = np.maximum(g, T.evaluate(xz[:, 0] - tan[:, 1] * w, xz[:, 1] + tan[:, 0] * w, 0.1)["h"])
        win = 16                                             # 0.8 m at 5 cm steps
        gp = np.pad(g, win, mode="edge")
        g = np.max(np.lib.stride_tricks.sliding_window_view(gp, 2 * win + 1), axis=1)
        past = xz[:, 1] < L.SPRING_Z + 4.0
        if past.any():
            g[np.argmax(past):] = g[np.argmax(past)]
        k = np.hanning(121); k /= k.sum()
        self._ground = np.convolve(np.pad(g, 60, mode="edge"), k, mode="valid")
        self.spring_time = float(np.interp(ss[np.argmax(xz[:, 1] < L.SPRING_Z)], s, tt))

    def arc(self, t):
        return np.interp(t, self._tt, self._s)

    def pose(self, t):
        """Position (n,3) and quaternion (n,4) at times t (array)."""
        t = np.atleast_1d(np.asarray(t, float))
        s = self.arc(t)
        c, tan = self.track.at(s)
        ground = np.interp(s, self.track.s, self._ground)
        y = ground + _spline(t, HEIGHT_KEYS)
        # look where the track goes a few metres ahead (more ahead when faster and higher)
        ahead, _ = self.track.at(s + 5.0 + 0.4 * _spline(t, HEIGHT_KEYS))
        d = ahead - c
        # past the end of the track keep the last heading
        n = np.hypot(d[:, 0], d[:, 1])
        d = np.where(n[:, None] > 1e-3, d / np.maximum(n[:, None], 1e-9), tan)
        yaw = np.arctan2(d[:, 0], -d[:, 1]) + np.radians(_spline(t, YAW_KEYS))
        pitch = np.radians(_spline(t, PITCH_KEYS))
        # the operator's float: slow drift a stabiliser leaves in, and a trace of footfall low down
        low = 1 - smoothstep(42.0, 47.0, t)
        nx = fbm2(t * 0.35, t * 0 + 1.3, 3, seed=201) * 0.018
        ny = fbm2(t * 0.45, t * 0 + 5.1, 3, seed=202) * 0.014 + low * 0.006 * np.sin(2 * np.pi * 1.55 * t) * smoothstep(8, 14, t)
        nz = fbm2(t * 0.35, t * 0 + 9.7, 3, seed=203) * 0.018
        yaw = yaw + np.radians(0.35) * fbm2(t * 0.30, t * 0 + 2.2, 3, seed=204) + np.radians(0.6) * fbm2(t * 0.07, t * 0 + 3.2, 2, seed=207)
        pitch = pitch + np.radians(0.30) * fbm2(t * 0.33, t * 0 + 4.4, 3, seed=205)
        # bank a little into the bends
        dyaw = np.gradient(np.unwrap(np.arctan2(d[:, 0], -d[:, 1])), t) if len(t) > 2 else np.zeros_like(t)
        roll = np.clip(-0.12 * dyaw, -0.04, 0.04) + np.radians(0.25) * fbm2(t * 0.25, t * 0 + 6.6, 3, seed=206)
        pos = np.stack([c[:, 0] + nx, y + ny, c[:, 1] + nz], -1)
        q = []
        for yy, pp, rr in zip(yaw, pitch, roll):
            fwd = np.array([np.sin(yy) * np.cos(pp), np.sin(pp), -np.cos(yy) * np.cos(pp)])
            base = look_quaternion(fwd)
            q.append(quat_mul(base, quat_axis_angle([0, 0, 1], rr)))
        return pos, np.array(q)

    def focus(self, t):
        return _spline(np.asarray(t, float), FOCUS_KEYS)

    def fstop(self, t):
        return _spline(np.asarray(t, float), FSTOP_KEYS)

    def exposure(self, t):
        return _spline(np.asarray(t, float), EXPOSURE_KEYS)


if __name__ == "__main__":
    k = Take()
    print("spring line crossed at t=%.1f s; arc end %.1f of %.1f m" % (k.spring_time, k.arc(60.0), k.track.length))
    for t in (0, 5, 10, 20, 30, 40, 45, 50, 55, 60):
        p, q = k.pose([t - 0.01, t, t + 0.01])
        print("t=%2d  pos %7.2f %6.2f %7.2f  s=%.1f" % (t, p[1][0], p[1][1], p[1][2], k.arc(t)))
