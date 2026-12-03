"""Where every moving piece is at clip time t (seconds), shared by the 3D build, the 2D preview and the sound.

Pose = (x, y, z, angle_z, turn_y, scale): in-plane position (m), depth (m), rotation about the pin in the sheet's
plane (rad, counter-clockwise), turn about the piece's vertical axis (rad; pi/2 is edge-on) and uniform scale.
"""
import math
import numpy as np
import layers as L

DUR = 20.0
FPS = 24


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def evening(t):
    """Clip seconds -> evening time (0 golden hour, 1 blue hour, 2 night), gentle at both ends."""
    u = t / DUR
    return 0.1 + 1.8 * (0.15 * u + 0.85 * ease(u))


def clip_time(ev):
    ts = np.linspace(0, DUR, 40001)
    return float(np.interp(ev, [evening(x) for x in ts], ts))


# ------------------------------------------------------------------------------------------------- windmill
def mill_angle(t):
    """Sails turn counter-clockwise; the evening wind drops from 0.16 to 0.07 turns a second."""
    # integral of speed(t) = a + (b - a) * ease(t / DUR), done numerically once
    return float(np.interp(t, _MT, _MA))


_MT = np.linspace(0, DUR + 1, 4001)
_sp = 0.16 + (0.07 - 0.16) * np.array([ease(x / DUR) for x in _MT])
_MA = 0.3 + 2 * math.pi * np.concatenate([[0], np.cumsum((_sp[1:] + _sp[:-1]) / 2 * np.diff(_MT))])


# ------------------------------------------------------------------------------------------------- train
TRAIN_T0, TRAIN_V = 7.2, 0.088        # the front buffer leaves the left edge at TRAIN_T0, metres a second
TRAIN_X0 = -0.30


def train_x(t):
    return TRAIN_X0 + TRAIN_V * (t - TRAIN_T0)


def train_pose(t):
    x = train_x(t)
    bob = 0.00012 * math.sin(2 * math.pi * 3.1 * t)       # rail joints
    return (x, L.RAIL_Y + bob, L.Z[1] - 0.0045, 0.0, 0.0, 1.0)


def train_chuffs():
    """Times the funnel lets out a puff (also the sound's chuff beats)."""
    beat = 0.14
    return [TRAIN_T0 - 1.0 + i * beat for i in range(int((DUR - TRAIN_T0 + 1.0) / beat) + 1)]


# ------------------------------------------------------------------------------------------------- smoke
def _puff_pose(t, t0, life, x0, y0, z, rise, drift, s0, s1, curl):
    u = (t - t0) / life
    if u < 0 or u > 1:
        return None
    x = x0 + drift * (u ** 1.4) + curl * math.sin(u * 5.0) * u
    y = y0 + rise * (1 - (1 - u) ** 1.6)
    s = s0 + (s1 - s0) * math.sqrt(u)
    fade = ease((u - 0.62) / 0.38)
    turn = (math.pi / 2) * fade                       # the puff turns edge-on and shrinks as it thins out
    s *= 1 - 0.75 * fade
    spin = 0.5 * u
    if u < 0.12:
        s *= ease(u / 0.12) * 0.7 + 0.3
    return (x, y, z, spin, turn, s)


def slot_poses(t, starts, n_slots, life, fn):
    """Recycle n_slots puff nodes over a list of start times: slot i takes starts i, i+n, i+2n..."""
    poses = []
    for i in range(n_slots):
        p = None
        for t0 in starts[i::n_slots]:
            p = fn(t, t0) or p if t0 <= t <= t0 + life else p
        # parked: tiny and edge-on just above the chimney, i.e. invisible
        poses.append(p)
    return poses


CHIMNEY_PERIOD, CHIMNEY_LIFE, CHIMNEY_SLOTS = 1.25, 6.0, 5


def chimney_poses(t, chimneys):
    out = []
    for ci, (cx, cy) in enumerate(chimneys):
        starts = [-6.0 + ci * 0.55 + k * CHIMNEY_PERIOD for k in range(int((DUR + 7) / CHIMNEY_PERIOD) + 1)]
        rng = np.random.default_rng(ci)
        cur = [rng.uniform(-0.002, 0.002) for _ in starts]

        def fn(t, t0, cx=cx, cy=cy, ci=ci):
            k = starts.index(t0)
            return _puff_pose(t, t0, CHIMNEY_LIFE, cx, cy + 0.002, L.Z[3] - 0.0035 - 0.0007 * (k % 3), 0.05, 0.035, 0.3, 1.5, cur[k])
        poses = slot_poses(t, starts, CHIMNEY_SLOTS, CHIMNEY_LIFE, fn)
        out.append([p if p else (cx, cy - 0.004, L.Z[3] - 0.0035, 0, math.pi / 2, 0.05) for p in poses])
    return out


TRAIN_PUFF_LIFE, TRAIN_PUFF_SLOTS = 2.0, 15


def train_puff_poses(t, funnel):
    starts = train_chuffs()
    fx, fy = funnel

    def fn(t, t0):
        hx, hy = train_x(t0) + fx, L.RAIL_Y + fy
        k = starts.index(t0)
        return _puff_pose(t, t0, TRAIN_PUFF_LIFE, hx, hy, L.Z[1] + 0.003 + 0.0005 * (k % 4), 0.03, -0.012, 0.25, 1.3, 0.001 * ((k * 7) % 3 - 1))
    poses = slot_poses(t, starts, TRAIN_PUFF_SLOTS, TRAIN_PUFF_LIFE, fn)
    hx = train_x(t) + fx
    return [p if p else (hx, L.RAIL_Y + fy - 0.004, L.Z[1] + 0.003, 0, math.pi / 2, 0.02) for p in poses]


# ------------------------------------------------------------------------------------------------- birds
BIRDS = [  # (start time, start y, scale, flap Hz, phase, depth)
    (0.4, 0.083, 1.0, 2.1, 0.0, 0.0),
    (0.75, 0.097, 0.9, 2.3, 1.3, 0.001),
    (0.95, 0.072, 0.95, 2.0, 2.2, 0.002),
    (1.5, 0.108, 0.8, 2.4, 0.7, 0.0015),
    (1.75, 0.089, 0.85, 2.2, 3.1, 0.0005),
    (2.6, 0.077, 0.75, 2.5, 1.9, 0.0025),
    (3.0, 0.1, 0.7, 2.6, 0.4, 0.003),
]
BIRD_V = 0.082


def bird_poses(t):
    """Body pose and wing angle per bird. They fly right to left, home to the trees, beating and gliding."""
    out = []
    for i, (t0, y0, s, hz, ph, dz) in enumerate(BIRDS):
        u = t - t0
        x = 0.33 - BIRD_V * (0.85 + 0.15 * s) * u
        y = y0 + 0.006 * math.sin(0.9 * u + ph) - 0.0022 * u
        # beat for ~1.4 s, glide ~0.8 s
        cyc = (u + ph * 0.3) % 2.2
        beating = cyc < 1.4
        if beating:
            wing = 0.75 * math.sin(2 * math.pi * hz * u + ph)      # in-plane flap about the shoulder pin
            bob = -0.0006 * s * math.sin(2 * math.pi * hz * u + ph)
        else:
            g = ease((cyc - 1.4) / 0.2) * (1 - ease((cyc - 2.0) / 0.2))
            wing = 0.75 * math.sin(2 * math.pi * hz * u + ph) * (1 - g) - 0.35 * g
            bob = 0.0
        pitch = 0.05 * math.sin(0.9 * u + ph)
        out.append(((x, y + bob, L.Z[7] + 0.009 + dz, pitch, 0.0, s), wing))
    return out


# ------------------------------------------------------------------------------------------------- clouds
CLOUDS = [  # (x at t=0, y, width, height, speed, depth)
    (0.02, 0.118, 0.17, 0.022, -0.0042, 0.0045),
    (0.24, 0.07, 0.12, 0.016, -0.0062, 0.003),
    (-0.2, 0.135, 0.14, 0.018, -0.0034, 0.006),
]


def cloud_poses(t):
    return [(x + v * t, y, L.Z[7] + dz, 0.0, 0.0, 1.0) for (x, y, w, h, v, dz) in CLOUDS]


# ------------------------------------------------------------------------------------------------- twig and lantern
TWIG_PIN = (0.3, 0.172)
LANTERN_HOOK = (-0.121, -0.029)     # in the twig's own frame: the underside of the main branch


def twig_angle(t):
    return 0.010 * math.sin(2 * math.pi * t / 4.6 + 0.4) + 0.004 * math.sin(2 * math.pi * t / 2.3 + 1.7)


def lantern_angle(t):
    return 0.07 * math.sin(2 * math.pi * t / 3.3 - 0.3) + 0.02 * math.sin(2 * math.pi * t / 1.9 + 0.8)


def twig_pose(t):
    return (TWIG_PIN[0], TWIG_PIN[1], -0.0016, twig_angle(t), 0.0, 1.0)


def lantern_pose(t):
    a = twig_angle(t)
    hx, hy = LANTERN_HOOK
    x = TWIG_PIN[0] + hx * math.cos(a) - hy * math.sin(a)
    y = TWIG_PIN[1] + hx * math.sin(a) + hy * math.cos(a)
    return (x, y, -0.0034, lantern_angle(t), 0.0, 1.0)


# ------------------------------------------------------------------------------------------------- camera
CAM0, CAM1 = [0.075, 0.012, 0.975], [-0.075, -0.004, 0.905]


def camera(t):
    f = ease(t / DUR)
    return [a + (b - a) * f for a, b in zip(CAM0, CAM1)]


# ------------------------------------------------------------------------------------------------- the stream's glint
GLINT_SPEED = -0.16      # rad/s: the wheel's top runs left to right, downstream


def glint_angle(t):
    return 0.4 + GLINT_SPEED * t


# ------------------------------------------------------------------------------------------------- fireflies
def _fireflies():
    """The night's event: fireflies rise out of the reeds by the stream and drift up over the bridge and the meadow,
    blinking. (emerge time, x at the reeds, depth, rise height, drift m/s, flash period, phase, size)"""
    rng = np.random.default_rng(77)
    out = []
    n = 22
    xs = np.linspace(-0.15, 0.14, n) + rng.uniform(-0.006, 0.006, n)
    order = rng.permutation(n)
    for i, k in enumerate(order):
        t0 = 15.6 + 2.2 * (i / n) ** 0.8 + rng.uniform(-0.12, 0.12)
        front = i % 2 == 0                                  # half in front of the bridge card, half behind it
        z = (L.Z[0] - 0.011) if front else (L.Z[1] - 0.008)
        rise = rng.uniform(0.02, 0.06) if front else rng.uniform(0.045, 0.1)   # the far ones climb over the meadow
        out.append((t0, float(xs[k]), z, rise, rng.uniform(-0.004, 0.004), rng.uniform(1.0, 1.7), rng.uniform(0, 1),
                    rng.uniform(0.85, 1.15)))
    return out


FIREFLIES = _fireflies()
FF_BASE_Y = -0.15


def firefly_flash(t, k):
    """0..1 brightness of firefly k: a soft glow with a bright flash once a period."""
    t0, x0, z, rise, drift, period, ph, s = FIREFLIES[k]
    u = t - t0
    if u < 0:
        return 0.0
    c = ((u / period) + ph) % 1.0
    flash = math.exp(-((c - 0.5) / 0.09) ** 2)
    return ease(u / 0.6) * (0.3 + 0.7 * flash)


def firefly_pose(t, k):
    t0, x0, z, rise, drift, period, ph, s = FIREFLIES[k]
    u = max(t - t0, 0.0)
    y = FF_BASE_Y + rise * (1 - math.exp(-u / 1.6)) + 0.003 * math.sin(1.7 * u + 3 * ph) + 0.0006 * u
    x = x0 + drift * u + 0.005 * math.sin(0.9 * u + 6 * ph) + 0.0015 * math.sin(2.3 * u + ph)
    g = firefly_flash(t, k)
    return (x, y, z, 0.0, 0.0, max(0.02, s * (0.35 + 0.65 * g) if g > 0 else 0.02))


def firefly_glints(t):
    """Number of fireflies flashing at t (for the sound)."""
    return [firefly_flash(t, k) for k in range(len(FIREFLIES))]
