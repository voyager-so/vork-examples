"""Animation toolkit and Pip's rig.

Curves: keyed channels with per-segment easing (no overshoot unless asked), plus springs for follow-through.
Rig: forward kinematics of Pip's rigid parts from a pose (body placement, squash, eye, hands and feet by IK).
Everything is evaluated in Python per sample time; the scene gets baked LINEAR tracks.
"""
import math
import numpy as np
import robot as RB
from mesh import T, S, Rx, Ry, Rz

# ------------------------------------------------------------------ easing curves
EASE = {
    'lin': lambda x: x,
    'smooth': lambda x: x * x * (3 - 2 * x),
    'smoother': lambda x: x * x * x * (x * (x * 6 - 15) + 10),
    'in': lambda x: x * x * x,
    'in2': lambda x: x * x,
    'out': lambda x: 1 - (1 - x) ** 3,
    'out2': lambda x: 1 - (1 - x) ** 2,
    'hold': lambda x: 0.0 * x,
    'step': lambda x: 1.0 if x >= 1 else 0.0,
}


class Curve:
    """keys: list of (t, value, ease_into_this_key). Value scalar or vector."""

    def __init__(self, keys):
        self.k = sorted([(float(t), np.asarray(v, float), e) for t, v, e in
                         [(k + ('smooth',))[:3] if len(k) == 2 else k for k in keys]], key=lambda a: a[0])

    def __call__(self, t):
        k = self.k
        if t <= k[0][0]:
            return k[0][1].copy()
        for i in range(1, len(k)):
            if t <= k[i][0]:
                t0, v0, _ = k[i - 1]; t1, v1, e = k[i]
                x = (t - t0) / max(t1 - t0, 1e-9)
                return v0 + (v1 - v0) * EASE[e](x)
        return k[-1][1].copy()


def C(*keys):
    return Curve(list(keys))


def const(v):
    return Curve([(0.0, v, 'lin')])


def arc(p0, p1, apex, x):
    """Point on a parabolic arc from p0 to p1 rising 'apex' metres above the straight line, x in [0, 1]."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    return p0 + (p1 - p0) * x + np.array([0, apex * 4 * x * (1 - x), 0])


class Spring:
    """Damped spring driven by a target signal; simulated on a fine clock from t0. Returns value(t)."""

    def __init__(self, target_fn, t0, t1, freq=4.0, damp=0.35, dt=1 / 960.0, init=None):
        self.t0 = t0; self.dt = dt
        n = int(math.ceil((t1 - t0) / dt)) + 2
        x = np.asarray(target_fn(t0) if init is None else init, float).copy(); v = np.zeros_like(x)
        w = 2 * math.pi * freq
        out = np.zeros((n,) + x.shape)
        for i in range(n):
            tt = t0 + i * dt
            g = np.asarray(target_fn(tt), float)
            a = w * w * (g - x) - 2 * damp * w * v
            v = v + a * dt; x = x + v * dt
            out[i] = x
        self.out = out

    def __call__(self, t):
        f = (t - self.t0) / self.dt
        i = int(np.clip(math.floor(f), 0, len(self.out) - 2)); a = np.clip(f - i, 0, 1)
        return self.out[i] * (1 - a) + self.out[i + 1] * a


# ------------------------------------------------------------------ quaternions / frames
def quat(m):
    m = np.asarray(m)[:3, :3]
    # orthonormalise (scale-free rotation part)
    u, _, vt = np.linalg.svd(m); r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1; r = u @ vt
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s; y = (r[0, 2] - r[2, 0]) / s; z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w = (r[2, 1] - r[1, 2]) / s; x = 0.25 * s; y = (r[0, 1] + r[1, 0]) / s; z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w = (r[0, 2] - r[2, 0]) / s; x = (r[0, 1] + r[1, 0]) / s; y = 0.25 * s; z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w = (r[1, 0] - r[0, 1]) / s; x = (r[0, 2] + r[2, 0]) / s; y = (r[1, 2] + r[2, 1]) / s; z = 0.25 * s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def frame_y(origin, ydir, hint):
    """Matrix whose local -Y points along ydir (so a part modelled hanging along -Y spans origin -> origin+ydir)."""
    y = -np.asarray(ydir, float); y /= np.linalg.norm(y) + 1e-12
    z = np.asarray(hint, float) - y * np.dot(hint, y)
    if np.linalg.norm(z) < 1e-6:
        z = np.cross(y, [1, 0, 0])
    z /= np.linalg.norm(z); x = np.cross(y, z)
    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = y; m[:3, 2] = z; m[:3, 3] = origin
    return m


def frame_up(origin, ydir, hint):
    """Matrix whose local +Y points along ydir."""
    return frame_y(origin, -np.asarray(ydir, float), hint)


def two_bone(root, target, l1, l2, pole):
    """Analytic 2-bone IK; returns (elbow, wrist, reach_ok)."""
    root = np.asarray(root, float); target = np.asarray(target, float)
    d = target - root; L = np.linalg.norm(d)
    ok = L <= (l1 + l2) * 0.999
    L = np.clip(L, abs(l1 - l2) + 1e-4, (l1 + l2) * 0.999)
    dn = d / (np.linalg.norm(d) + 1e-12)
    wrist = root + dn * L
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - a * a, 0))
    pv = np.asarray(pole, float) - dn * np.dot(pole, dn)
    if np.linalg.norm(pv) < 1e-6:
        pv = np.cross(dn, [1, 0, 0])
    pv /= np.linalg.norm(pv)
    elbow = root + dn * a + pv * h
    return elbow, wrist, ok


# ------------------------------------------------------------------ Pip's rig
DEFAULT = {
    'pos': np.array([0, RB.STAND_H, 0.0]), 'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0, 'sq': 1.0,
    'lid': 0.15, 'gaze': np.zeros(2), 'flame': 1.0, 'warm': 0.0,
    'hL': np.array([0.17, -0.12, 0.02]), 'hR': np.array([-0.17, -0.12, 0.02]), 'hLw': 0.0, 'hRw': 0.0,
    'hLW': np.zeros(3), 'hRW': np.zeros(3), 'handrollL': 0.0, 'handrollR': 0.0,
    'fL': np.array([0.062, -RB.STAND_H, 0.0]), 'fR': np.array([-0.062, -RB.STAND_H, 0.0]),
    'fLw': 0.0, 'fRw': 0.0, 'fLW': np.zeros(3), 'fRW': np.zeros(3), 'fyawL': 0.0, 'fyawR': 0.0,
    'fpitchL': 0.0, 'fpitchR': 0.0,
    'chim': np.zeros(2), 'lidtilt': 0.0, 'poleL': None, 'poleR': None, 'frotL': None, 'frotR': None,
}


def body_matrix(p):
    sq = p['sq']; sx = 1 / math.sqrt(sq)
    Rm = Ry(p['yaw']) @ Rx(p['pitch']) @ Rz(p['roll'])
    return T(*p['pos']) @ Rm @ S(sx, sq, sx), T(*p['pos']) @ Rm


def pose_parts(p):
    """World matrices of every part for pose dict p, plus key points for the audit."""
    clear_hands(p)
    MB, MR = body_matrix(p)
    R3 = MR[:3, :3]
    W = {}; K = {}
    W['body'] = MB; W['trim'] = MB
    E = MB @ RB.eye_frame()
    W['bezel'] = E; W['dish'] = E; W['dome'] = E; W['pins'] = E
    W['beads'] = MB; W['dbeads'] = E
    # lid hinge: angle from 'lid' (0 open, 1 shut) with a small sideways tilt for expression
    a_open, a_shut = -1.25, 0.12
    W['lid'] = E @ Rz(p['lidtilt']) @ Rx(a_open + (a_shut - a_open) * p['lid'])
    gx, gy = p['gaze']
    fs = p['flame']
    W['flame'] = E @ T(gx, gy - 0.006, -0.02) @ S(0.75 + 0.25 * fs, 0.55 + 0.45 * fs, 0.75 + 0.25 * fs)
    W['core'] = W['flame']
    W['wick'] = E @ T(gx * 0.6, gy * 0.6 - 0.006, -0.02)
    top = MB @ np.array([0, RB.R * RB.EGG * 0.965, -0.03, 1])
    W['chimney'] = T(*top[:3]) @ (np.eye(4) if True else 0)
    W['chimney'][:3, :3] = R3 @ (Rx(p['chim'][0]) @ Rz(p['chim'][1]))[:3, :3] @ Rx(-0.12)[:3, :3]
    for s, sg in (("L", 1), ("R", -1)):
        sh = (MB @ np.r_[RB.SHOULDER * [sg, 1, 1], 1])[:3]
        W['shoulder' + s] = T(*sh) @ MR @ T(0, 0, 0) * 1
        W['shoulder' + s][:3, 3] = sh
        tgt_local = p['h' + s]
        tgt = (MR @ np.r_[tgt_local, 1])[:3]
        ww = p['h' + s + 'w']
        if ww > 0:
            tgt = tgt * (1 - ww) + np.asarray(p['h' + s + 'W']) * ww
            if ww < 0.999:   # keep blended targets out of the body
                ql = (np.linalg.inv(MR) @ np.r_[tgt, 1])[:3]
                q = ql / np.array([RB.R, RB.R * RB.EGG, RB.R]); r = np.linalg.norm(q)
                if r < 1.3:
                    tgt = (MR @ np.r_[ql * 1.3 / max(r, 1e-6), 1])[:3]
        pole = R3 @ (np.array([sg * 0.6, -0.4, -1.0]) if p.get('pole' + s) is None else np.asarray(p['pole' + s]))
        dist = np.linalg.norm(tgt - sh)
        ext = float(np.clip(dist - (RB.UPPER + RB.FORE) * 0.97, 0.0, RB.FORE_EXT))
        fl = RB.FORE + ext
        el, wr, ok = two_bone(sh, tgt, RB.UPPER, fl, pole)
        W['upper' + s] = frame_y(sh, el - sh, R3 @ [0, 0, 1])
        W['elbow' + s] = T(*el) @ np.eye(4); W['elbow' + s][:3, :3] = R3
        fdir = wr - el
        fdn = fdir / (np.linalg.norm(fdir) + 1e-12)
        hint = R3 @ np.array([0, 0, 1.0])
        W['fore' + s] = frame_y(el, fdir, hint)
        # piston: from the wrist back up into the sleeve; visible length = extension + overlap inside the sleeve
        plen = ext + 0.03
        W['fpiston' + s] = frame_up(wr, -fdir, hint) @ S(1, plen, 1)
        hm = frame_y(wr, fdir, hint) @ Ry(p['handroll' + s] + (0 if sg > 0 else math.pi))
        W['hand' + s] = hm; W['cuff' + s] = hm
        K['wrist' + s] = wr; K['elbow' + s] = el; K['shoulder' + s] = sh; K['reach' + s] = ok; K['ext' + s] = ext
        K['handc' + s] = (hm @ np.array([0, -RB.HAND_R * 0.95, 0, 1]))[:3]
        # legs
        hip = (MB @ np.r_[RB.HIP * [sg, 1, 1], 1])[:3]
        foot_local = p['f' + s]
        fw = (MR @ np.r_[foot_local, 1])[:3]
        wf = p['f' + s + 'w']
        if wf > 0:
            fw = fw * (1 - wf) + np.asarray(p['f' + s + 'W']) * wf
        yaw = p['yaw'] + p['fyaw' + s]
        FM = T(*fw) @ Ry(yaw) @ Rx(p['fpitch' + s])
        if p.get('frot' + s) is not None:
            FM = T(*fw); FM[:3, :3] = np.asarray(p['frot' + s])
        ankle = (FM @ np.array([0, RB.ANKLE, 0, 1]))[:3]
        legv = hip - ankle
        L = np.linalg.norm(legv)
        W['foot' + s] = FM; W['sole' + s] = FM
        W['hip' + s] = T(*hip) @ np.eye(4); W['hip' + s][:3, :3] = R3
        fwd = R3 @ np.array([0, 0, 1.0])
        W['sleeve' + s] = frame_y(hip, -legv, fwd)       # sleeve hangs from the hip toward the ankle
        W['piston' + s] = frame_up(ankle, legv, fwd) @ S(1, max(L - 0.035, 0.012), 1)   # piston rises from the ankle into the sleeve
        K['leglen' + s] = L; K['ankle' + s] = ankle; K['foot' + s] = FM; K['hip' + s] = hip
    K['body'] = MB; K['eye'] = E
    K['flame_world'] = (W['flame'] @ np.array([0, 0.012, 0, 1]))[:3]
    return W, K


class Pose:
    """A set of channel curves -> pose dicts. Missing channels use DEFAULT; extra procedural layers added after."""

    def __init__(self, **chans):
        self.ch = chans
        self.layers = []

    def __call__(self, t):
        p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in DEFAULT.items()}
        for k, c in self.ch.items():
            v = c(t)
            p[k] = v if np.ndim(v) else float(v)
        for f in self.layers:
            f(p, t)
        return p


def clear_hands(p, min_r=1.3):
    """Keep local hand targets outside the body (ellipsoid units), pushing radially outward."""
    for s in ("L", "R"):
        h = np.asarray(p['h' + s], float)
        q = h / np.array([RB.R, RB.R * RB.EGG, RB.R])
        r = np.linalg.norm(q)
        if r < min_r:
            p['h' + s] = h * (min_r / max(r, 1e-6))
    return p
