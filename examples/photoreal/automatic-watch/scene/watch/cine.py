"""Camera paths, watch motion and rotor motion for the shots.

Everything is in movement millimetres on a stage where the watch lies with its back up.
The watch may be held any way up in the world: gravity is then some direction in the plane
of the movement, which is all the rotor knows about.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from . import auto, design as D
from .camera import framing

DEG = np.pi / 180
TAU = 2 * np.pi
PIXELS = {'h': 1920, 'v': 1080}


def direction(az, el):
    az, el = np.asarray(az) * DEG, np.asarray(el) * DEG
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def smooth(keys_t, keys_v, t, kind='spline'):
    """Smooth curve through (keys_t, keys_v), evaluated at t; values may be vectors."""
    keys_t = np.asarray(keys_t, float)
    keys_v = np.asarray(keys_v, float)
    if len(keys_t) == 1:
        return np.repeat(keys_v[:1], len(t), axis=0)
    if kind == 'pchip' or len(keys_t) == 2:
        f = PchipInterpolator(keys_t, keys_v, extrapolate=True) if len(keys_t) > 2 else None
        if f is None:
            # two keys: ease in and out with a quintic so the move has weight at both ends
            x = np.clip((t - keys_t[0]) / (keys_t[1] - keys_t[0]), 0, 1)
            s = x ** 3 * (10 - 15 * x + 6 * x ** 2) if kind != 'linear' else x
            return keys_v[0] + (keys_v[1] - keys_v[0]) * (s[:, None] if keys_v.ndim > 1 else s)
        return f(np.clip(t, keys_t[0] - 0.3, keys_t[-1] + 0.3))
    f = CubicSpline(keys_t, keys_v, bc_type='natural')
    # a little past either end the move simply carries on, so a handle is never a held frame
    return f(np.clip(t, keys_t[0] - 0.3, keys_t[-1] + 0.3))


def camera_path(fmt, keys, lens=105.0, blur_px=2.0, kind='spline', roll=None, up=(0.0, 0.0, 1.0)):
    """A motion-control move through `keys`.

    Each key: dict(t, target=(x, y, z), az, el, width, depth[, upa][, focus]). width is the
    frame's horizontal field at the focus distance (mm), depth the zone kept sharp (mm);
    upa is the direction in the plane of the movement that points up in the picture (needed
    when looking nearly straight down). roll(t) adds a rotation of the picture (radians).
    Returns the camera description the scene builder takes.
    """
    kt = [k['t'] for k in keys]
    top = 'upa' in keys[0]
    up_axis = up                                   # (0, 0, -1) for views of the dial side

    def fn(t):
        t = np.asarray(t, float)
        target = smooth(kt, [k['target'] for k in keys], t, kind)
        az = smooth(kt, [k['az'] for k in keys], t, kind)
        el = smooth(kt, [k['el'] for k in keys], t, kind)
        width = np.exp(smooth(kt, [np.log(k['width']) for k in keys], t, kind))
        dist = width * lens / 36.0
        eye = target + direction(az, el) * dist[:, None]
        if top:
            upa = smooth(kt, [k['upa'] for k in keys], t, kind)
            up = np.stack([np.cos(upa * DEG), np.sin(upa * DEG), np.zeros_like(upa)], -1)
        else:
            up = np.tile(np.asarray(up_axis, float), (len(t), 1))
        if roll is not None:
            # turn the up vector about the viewing axis
            a = np.asarray(roll(t), float)
            view = target - eye
            view /= np.linalg.norm(view, axis=1)[:, None]
            up = up - view * np.sum(up * view, axis=1)[:, None]
            up /= np.linalg.norm(up, axis=1)[:, None]
            side = np.cross(view, up)
            up = up * np.cos(a)[:, None] + side * np.sin(a)[:, None]
        if any('focus' in k for k in keys):
            focus = smooth(kt, [k.get('focus', k['target']) for k in keys], t, kind)
        else:
            focus = target
        return eye, target, up, focus

    def fstop_fn(t):
        t = np.asarray(t, float)
        width = np.exp(smooth(kt, [np.log(k['width']) for k in keys], t, kind))
        depth = smooth(kt, [k['depth'] for k in keys], t, kind)
        return 36.0 * (depth / 2) * (PIXELS[fmt] / blur_px) / width ** 2

    return dict(fn=fn, lens=lens, fstop=float(fstop_fn(np.array([kt[0]]))[0]), fstop_fn=fstop_fn)


def view_at(cam, t):
    """Eye and target of a camera path at one time, as the light rig wants them."""
    eye, target, up, focus = cam['fn'](np.array([float(t)]))
    return dict(eye=tuple(eye[0]), target=tuple(target[0]), up=tuple(up[0]))


# ---------------------------------------------------------------------------- watch motion
def quat_z(angle):
    angle = np.asarray(angle, float)
    return np.stack([np.zeros_like(angle), np.zeros_like(angle), np.sin(angle / 2), np.cos(angle / 2)], -1)


def spin_pose(angle_fn, centre=(0.0, 0.0, 0.0)):
    """The watch turning about the rotor's axis (as it does on a swinging arm)."""
    def fn(t):
        return np.tile(np.asarray(centre, float), (len(t), 1)), quat_z(angle_fn(t))
    return fn


def arm_pose(angle_fn, arm_length=620.0, gravity_deg=180.0):
    """The watch at the end of a swinging arm: it moves along an arc and turns with it.

    The swing is in the plane of the movement; at angle 0 the arm hangs along gravity.
    """
    g = np.array([np.cos(gravity_deg * DEG), np.sin(gravity_deg * DEG)])

    def fn(t):
        a = np.asarray(angle_fn(t), float)
        c, s = np.cos(a), np.sin(a)
        # shoulder is one arm length "up" from the rest position; the wrist hangs from it
        hang = np.stack([c * g[0] - s * g[1], s * g[0] + c * g[1]], -1)
        pos = (hang - g) * arm_length
        return np.column_stack([pos, np.zeros(len(a))]), quat_z(a)
    return fn


def rotor_on(pose_fn, gravity_deg=180.0, settle=1.5, kick_deg=0.0, **sim):
    """Rotor angle (watch frame) for a watch moved by pose_fn under gravity along gravity_deg.

    Integrates the rotor's equation of motion (auto.simulate_rotor) with the apparent gravity
    seen in the watch: real gravity less the watch's own acceleration, turned into its frame.
    t is the shot's physical time; kick_deg starts the rotor that far from rest.
    """
    cache = {}

    def fn(t):
        t = np.asarray(t, float)
        key = (len(t), float(t[0]), float(t[-1]))
        if key in cache:
            return cache[key]
        # start early so the rotor has settled into its motion by the first frame
        dt = 1 / 1920.0
        tt = np.arange(t[0] - settle, t[-1] + dt, dt)
        pos, quat = pose_fn(tt)
        a = 2 * np.arctan2(quat[:, 2], quat[:, 3])
        a = np.unwrap(a)
        acc = np.gradient(np.gradient(pos[:, :2], tt, axis=0), tt, axis=0) * 1e-3      # m/s^2
        g = auto.G * np.array([np.cos(gravity_deg * DEG), np.sin(gravity_deg * DEG)])
        apparent = g[None, :] - acc
        # into the watch frame
        c, s = np.cos(-a), np.sin(-a)
        gx = c * apparent[:, 0] - s * apparent[:, 1]
        gy = s * apparent[:, 0] + c * apparent[:, 1]
        ang = np.unwrap(np.arctan2(gy, gx))
        ang += TAU * np.round((gravity_deg * DEG - a[0] - ang[0]) / TAU)       # same turn as the stated direction
        mag = np.hypot(gx, gy) / auto.G
        rate = np.gradient(a, tt)
        theta = auto.simulate_rotor(tt, ang, mag, case_rate=rate, theta0=ang[0] + kick_deg * DEG, substeps=2, **sim)
        out = np.interp(t, tt, theta)
        cache[key] = out
        return out
    return fn
