"""The clock. Every beat of the shot is a function of time here; build.py bakes them into tracks and inputs.

Beats (seconds):
  0.0  open on the storm: the light far off, the boat lost in the swell in front of us
  2.2  beam B sweeps over us
  6.0  lightning: the whole sea for a moment
  8.4  beam A comes round again, passes over us, slows on the boat ...
  9.6  ... and holds it
  10.4 the boat answers: it turns for the harbour and makes way, into the light
"""
import math

import numpy as np

import waves

FPS = 24
DURATION = 16.0

CAM0 = np.array([-8.0, 0.0, 0.0])       # camera rest point on the sea (x, -, z)
CAM_RIDE = 6.0                          # metres above the smoothed swell
ROCK = np.array([-60.0, 0.0, -260.0])
LAMP_Y = 33.4
HARBOUR = np.array([-175.0, 0.0, -430.0])

T_FLASH = 6.0
T_HOLD = 9.6
T_TURN = 10.4
OMEGA = 2 * math.pi / 12.0              # beam rotation, rad/s (one turn per 12 s)
TILT_SWEEP = math.radians(6.0)
BEAM_PHASE = 0.0                        # solved below so the free beam would cross the boat mid-ease


def smoothstep(a, b, x):
    x = min(max((x - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ the boat
BOAT0 = np.array([13.0, -60.0])         # rest point at t=0 (x, z)
HARBOUR_HEADING = math.atan2(-(HARBOUR[2] - (-52.0)), HARBOUR[0] - 16.0)


def boat_heading(t):
    """Yaw about +Y (0: bow toward +X). Lost: wallowing near broadside. Then the turn for home."""
    lost = 0.12 + 0.22 * math.sin(0.55 * t + 0.4) + 0.08 * math.sin(1.3 * t + 1.1)
    u = smoothstep(T_TURN, T_TURN + 3.8, t)
    return lost + (HARBOUR_HEADING - lost) * u


def boat_speed(t):
    return 0.35 + 2.4 * smoothstep(T_TURN + 0.8, T_TURN + 4.5, t)


def boat_rest(t, dt=1 / 96):
    """Rest point: drifts with the sea, then steams along its heading. Integrated from t=0."""
    p = BOAT0.copy()
    s = 0.0
    while s < t - 1e-9:
        h = min(dt, t - s)
        psi = boat_heading(s)
        v = boat_speed(s)
        drift = np.array([-0.45, -0.1]) * (1 - smoothstep(T_TURN, T_TURN + 3, s))
        p = p + h * (v * np.array([math.cos(psi), -math.sin(psi)]) + drift)
        s += h
    return p


def boat_pose(t):
    """Translation and quaternion: heave from the sea at the hull centre, pitch and roll from a plane fitted to
    the sea under bow, stern and both sides."""
    c = boat_rest(t)
    psi = boat_heading(t)
    fwd = np.array([math.cos(psi), -math.sin(psi)])
    side = np.array([-fwd[1], fwd[0]])
    pts = [c, c + 4.2 * fwd, c - 4.2 * fwd, c + 1.8 * side, c - 1.8 * side]
    P = np.array([waves.surface(p[0], p[1], t) for p in pts], float)
    centre = P.mean(0)
    # least-squares plane through the five points
    A = np.c_[P[:, 0], P[:, 2], np.ones(len(P))]
    a, b, _ = np.linalg.lstsq(A, P[:, 1], rcond=None)[0]
    n = np.array([-a, 1.0, -b])
    n /= np.linalg.norm(n)
    # boat frame: bow along fwd projected on the plane
    f3 = np.array([fwd[0], 0.0, fwd[1]])
    f3 = f3 - n * np.dot(f3, n)
    f3 /= np.linalg.norm(f3)
    r3 = np.cross(f3, n)
    M = np.stack([f3, n, r3], axis=1)        # columns: local x, y, z in world
    return centre, M


def quat_from_matrix(M):
    m = M
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def smooth_series(ts, vals, tau):
    """Critically damped follow: inertia for the hull and the camera."""
    out = []
    x = np.array(vals[0], float)
    v = np.zeros_like(x)
    w = 2.0 / tau
    prev = ts[0]
    for t, target in zip(ts, vals):
        dt = t - prev
        prev = t
        if dt > 0:
            a = w * w * (np.asarray(target) - x) - 2 * w * v
            v = v + a * dt
            x = x + v * dt
        out.append(x.copy())
    return out


# ------------------------------------------------------------------ the beam
def beam_free(t):
    """Beam A heading without the keeper's hand (radians, atan2(z, x) convention)."""
    return -OMEGA * t + BEAM_PHASE


def boat_bearing(t):
    p = boat_rest(t)
    return math.atan2(p[1] - ROCK[2], p[0] - ROCK[0])


def _unwrap_near(a, ref):
    return ref + (a - ref + math.pi) % (2 * math.pi) - math.pi


def beam_angle(t):
    """Beam A heading. Free rotation, then an ease-out that lands on the boat's bearing at T_HOLD and follows it."""
    t1 = T_HOLD - 2.2
    if t <= t1:
        return beam_free(t)
    a1 = beam_free(t1)
    v1 = -OMEGA
    if t >= T_HOLD:
        return _unwrap_near(boat_bearing(t), a1 - 1.0)
    a2 = _unwrap_near(boat_bearing(T_HOLD), a1 - 1.0)
    h = T_HOLD - t1
    s = (t - t1) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    return h00 * a1 + h10 * h * v1 + h01 * a2


def beam_tilt(t):
    p = boat_rest(t)
    d = math.hypot(p[0] - ROCK[0], p[1] - ROCK[2])
    hold = math.atan2(LAMP_Y - 2.2, d)
    return TILT_SWEEP + (hold - TILT_SWEEP) * smoothstep(T_HOLD - 2.2, T_HOLD, t)


# ------------------------------------------------------------------ lightning
# (time, brightness) pulses: a leader, the main stroke, two restrikes, the fading glow.
FLASH = [(T_FLASH - 0.12, 0.0), (T_FLASH - 0.08, 0.25), (T_FLASH - 0.04, 0.0), (T_FLASH, 1.0), (T_FLASH + 0.042, 0.35),
         (T_FLASH + 0.083, 0.85), (T_FLASH + 0.125, 0.2), (T_FLASH + 0.21, 0.6), (T_FLASH + 0.29, 0.15),
         (T_FLASH + 0.42, 0.05), (T_FLASH + 0.6, 0.0)]


def flash(t):
    if t <= FLASH[0][0] or t >= FLASH[-1][0]:
        return 0.0
    for (ta, va), (tb, vb) in zip(FLASH, FLASH[1:]):
        if ta <= t <= tb:
            return va + (vb - va) * (t - ta) / (tb - ta)
    return 0.0


def _solve_phase():
    global BEAM_PHASE
    target = _unwrap_near(boat_bearing(T_HOLD - 1.1), -OMEGA * (T_HOLD - 1.1))
    BEAM_PHASE = target + OMEGA * (T_HOLD - 1.1)


_solve_phase()
