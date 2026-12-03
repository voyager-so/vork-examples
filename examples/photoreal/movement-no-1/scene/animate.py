"""Motion: the running train (cylinder, barrel, intermediate, fly), pins lifting comb teeth, and the explode.

Angles about +X use the 2D convention of gears.py: a point at angle phi sits at (y, z) = r (cos phi, sin phi) from
the axis. The cylinder's front (+Z, phi = pi/2) moves up, so the cylinder angle decreases while it plays."""
import math
import numpy as np
from mesh import T, Rx
import movement as mv
import score

FPS = 24
OMEGA = 2 * math.pi / score.TURN            # cylinder rad/s at playing speed

# ---------------------------------------------------------------- timeline (seconds)
# On the desk it plays the opening phrase to its cadence and stops; it lifts off the desk and comes apart while the
# room light gives way to the studio; it hangs; it goes back together, settles on the desk as the room light returns,
# and plays the last phrase (bars 13-16) into the downbeat of bar 1, where the train runs down.
RAMP = 0.25
TAU0 = -0.75               # music time at t = 0 (a pickup from the tune's last bar, then bar 1)
PLAY1 = (0.0, 5.45)        # plays bars 1-4; the cadence (music 4.5 s) lands at film 5.25 s
LIFT_H = 45.0              # mm the whole movement rises off the desk
LIFT_UP = (5.85, 7.15)
E0 = 6.65                  # explode script starts (screws first) while it is still rising
HANG = 4.3                 # seconds fully apart
LIFT_DOWN = (16.15, 17.35)
PLAY2_START = 17.55
TAU_RESUME = 17.80         # music time wanted when the second passage starts (just before bar 13)
TAU_END = 24.12            # where the train comes to rest: just past the downbeat of bar 1 (one full turn)
RUNDOWN = 1.0              # the spring runs down: a ritardando into the last chord
DURATION = 26.5
# light: the room (lamp, window) gives way to the studio set while the parts hang, and comes back for the ending
ROOM_DOWN = (6.0, 8.8)
ROOM_UP = (15.3, 17.9)
STUDIO_UP = (6.5, 9.0)
STUDIO_DOWN = (15.0, 17.5)
ROOM_FLOOR = 0.0


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


def _speed_raw(t, play2_end):
    t = np.asarray(t, float)
    s1 = np.where(t < PLAY1[1], 1.0, 1.0 - smooth((t - PLAY1[1]) / RAMP))
    s2 = smooth((t - PLAY2_START) / RAMP) * (1.0 - smooth((t - play2_end) / RUNDOWN))
    return np.where(t < PLAY2_START, s1, s2)


_TT = np.linspace(0, DURATION, int(DURATION * 2000) + 1)


def _tau(speed):
    return np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) * 0.5 * np.diff(_TT))])


# the hang turn: the cylinder is free of the train while apart, so it may turn any whole number of great-wheel teeth
# (1/72 turn = 1/3 s of tune) and still mesh again; choose the count that resumes the tune at TAU_RESUME, plus a turn
_tau_stop = TAU0 + _tau(_speed_raw(_TT, 1e9))[np.searchsorted(_TT, PLAY2_START)]
SKIP_TEETH = int(round((TAU_RESUME - _tau_stop) * 72 / score.TURN)) % 72
SKIP = SKIP_TEETH * score.TURN / 72          # tune seconds skipped by the hang turn
# the second passage runs until the cylinder (plus the skip) reaches TAU_END
PLAY2_END = float(PLAY2_START + RAMP / 2 + (TAU_END - RUNDOWN / 2 - (_tau_stop + SKIP)))
_TAU = _tau(_speed_raw(_TT, PLAY2_END))


def run_speed(t):
    """Cylinder speed factor 0..1."""
    return _speed_raw(t, PLAY2_END)


def music_time(t):
    """Seconds of tune played by time t (the cylinder angle in tune seconds)."""
    return TAU0 + np.interp(t, _TT, _TAU)


def cyl_angle(t):
    return -OMEGA * music_time(t)


# ---------------------------------------------------------------- pins and teeth
TOOTH_Y0 = mv.YC + mv.TOOTH_H


def _capsule_pts(phi, n=60, dy=0.0, dz=0.0):
    """Boundary samples (y, z) of a pin at angle phi, cylinder axis shifted by (dy, dz) from its seat relative to the
    comb: radial capsule from PIN_ROOT to PIN_TIP, radius PIN_R."""
    u = np.array([math.cos(phi), math.sin(phi)]); v = np.array([-u[1], u[0]])
    rr = np.linspace(mv.PIN_ROOT, mv.PIN_TIP, n)
    side = np.concatenate([rr[:, None] * u + mv.PIN_R * v, rr[:, None] * u - mv.PIN_R * v])
    a = np.linspace(-math.pi / 2, math.pi / 2, 25)
    cap = mv.PIN_TIP * u + mv.PIN_R * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    p = np.concatenate([side, cap])
    return np.c_[p[:, 0] + mv.YC + dy, p[:, 1] + dz]


def tooth_lift(phi, L, dy=0.0, dz=0.0):
    """Tooth rotation (rad, + lifts the tip) forced by a pin at angle phi with the cylinder shifted (dy, dz) relative
    to the comb; 0 when not in contact."""
    p = _capsule_pts(phi, dy=dy, dz=dz)
    zr = mv.TIP_Z + L
    under = (p[:, 1] >= mv.TIP_Z) & (p[:, 1] < zr) & (p[:, 0] > TOOTH_Y0)
    if not under.any():
        return 0.0
    q = p[under]
    return float(np.max(np.arctan2(q[:, 0] - TOOTH_Y0, zr - q[:, 1])))


def contact_window(L):
    """World pin angles (phi_on, phi_release) for a tooth of length L; the pin travels from larger to smaller phi."""
    ph = np.linspace(math.pi / 2 + 0.25, math.pi / 2 - 0.6, 4000)
    lift = np.array([tooth_lift(x, L) for x in ph])
    on = np.nonzero(lift > 0)[0]
    return ph[on[0]], ph[on[-1]], lift[on[-1]]


def pin_angles():
    """[(tooth, psi)] pin angles in the cylinder frame: each pin releases its tooth at its note's tune time."""
    out = []
    for tau, k in score.events():
        L = mv.tooth_len(k)
        _, rel, _ = contact_window(L)
        # world angle = psi + cyl_angle; release when world angle == rel at music time tau
        out.append((k, tau, rel + OMEGA * tau))
    return out


# ---------------------------------------------------------------- explode choreography
# (part, t0, t1, delta mm); deltas add up. Disassembly order follows what holds what.
BARREL = ('barrel', 'barrel_cap', 'mainspring', 'barrel_arbor')
EXPLODE = [
    # screws out of the comb, the cheek feet and the click
    ('screw_comb*', 0.00, 0.50, (0, 9, 0)),
    ('screw_cheek*', 0.05, 0.55, (0, 8, 0)),
    ('screw_click', 0.10, 0.55, (-7, 0, 0)),
    # click and ratchet slide off the barrel arbor
    (('click', 'screw_click'), 0.35, 0.95, (-16, 0, 0)),
    ('ratchet', 0.40, 1.00, (-20, 0, 0)),
    # comb moves forward away from the pins
    (('comb', 'screw_comb*'), 0.45, 1.15, (0, 0, 15)),
    # cheeks slide off the arbors
    (('cheek_left', 'screw_cheek0', 'screw_cheek1'), 0.70, 1.35, (-13, 0, 0)),
    (('cheek_right', 'screw_cheek2', 'screw_cheek3'), 0.70, 1.35, (20, 0, 0)),
    # train slides out axially, intermediate first (its wheel must clear the fly's hub)
    ('intermediate', 1.00, 1.60, (8, 0, 0)),
    ('fly', 1.15, 1.75, (6, 0, 0)),
    # barrel backs off W1 axially; then everything spreads into layers
    (BARREL, 1.20, 1.55, (-3, 0, 0)),
    ('cylinder', 1.45, 2.20, (0, 32, 5)),
    ('bedplate', 1.55, 2.35, (0, -13, 0)),
    (BARREL, 1.55, 2.20, (0, -1, -21)),
    ('barrel_cap', 1.90, 2.55, (-22, 0, 0)),
    ('mainspring', 1.95, 2.60, (-12, 0, 0)),
    (('comb', 'screw_comb*'), 1.60, 2.25, (0, 5, 0)),
    (('cheek_left', 'screw_cheek0', 'screw_cheek1', 'click', 'screw_click', 'ratchet'), 1.65, 2.30, (0, 9, 0)),
    (('cheek_right', 'screw_cheek2', 'screw_cheek3'), 1.65, 2.30, (0, 9, 0)),
    ('intermediate', 1.75, 2.35, (0, 13, 4)),
    ('fly', 1.70, 2.30, (0, 6, 10)),
]
E_END = E0 + max(s[2] for s in EXPLODE)
R0 = E_END + HANG  # reassembly starts
R_SPEED = 1.0      # reassembly runs the same moves backwards


def _names(sel, all_names):
    import fnmatch
    sel = sel if isinstance(sel, tuple) else (sel,)
    return [n for n in all_names if any(fnmatch.fnmatch(n, s) for s in sel)]


def explode_amount(t):
    """Map film time to explode-script time (0 = assembled, E_END - E0 = fully apart)."""
    span = E_END - E0
    if t < E0:
        return 0.0
    if t < R0:
        return min(t - E0, span)
    return max(span - (t - R0) * R_SPEED, 0.0)


def offsets(t, names):
    """Translation offsets (mm) of every part at film time t."""
    s = explode_amount(t)
    off = {n: np.zeros(3) for n in names}
    for sel, a, b, d in EXPLODE:
        u = smooth((s - a) / (b - a))
        if u <= 0:
            continue
        for n in _names(sel, names):
            off[n] = off[n] + np.array(d, float) * u
    # the whole movement lifts off the desk before it comes apart and settles back after
    lift = LIFT_H * (smooth((t - LIFT_UP[0]) / (LIFT_UP[1] - LIFT_UP[0])) - smooth((t - LIFT_DOWN[0]) / (LIFT_DOWN[1] - LIFT_DOWN[0])))
    if lift:
        for n in names:
            off[n] = off[n] + np.array([0.0, lift, 0.0])
    # a slow float while apart: each part bobs a fraction of a millimetre, out of phase
    amt = smooth((s - 2.6) / 0.4) if s > 2.6 else 0.0
    if amt > 0:
        for i, n in enumerate(sorted(names)):
            ph = 1.7 * i
            off[n] = off[n] + amt * np.array([0, 0.35 * math.sin(0.9 * t + ph), 0.2 * math.sin(0.7 * t + 2 * ph)])
    return off


def train_angles(t, G):
    """Rotation angles about +X (rad) of the running parts at film time t."""
    th_c = float(cyl_angle(t))          # the train (barrel, intermediate, fly) follows the playing angle only
    yc, zc = mv.CYL_C
    a12 = math.atan2(mv.INT_C[1] - zc, mv.INT_C[0] - yc)        # line of centres W1 -> p2, as an angle in (y,z)
    # W1 generated with its gap 0 toward p2: theta_W1 = a12 + phi1
    phi1 = th_c - a12
    th_p2 = a12 + G['off12'] - phi1 * mv.Z_W1 / mv.Z_P2
    # barrel B generated with gap 0 toward W1 and W1 as the generator
    ab1 = math.atan2(zc - mv.BARREL_C[1], yc - mv.BARREL_C[0])
    phiB = (ab1 + G['offB'] - th_c) * mv.Z_W1 / mv.Z_B
    th_b = ab1 + phiB
    # W2 (on the intermediate arbor) generated with gap 0 toward p3
    a23 = math.atan2(mv.FLY_C[1] - mv.INT_C[1], mv.FLY_C[0] - mv.INT_C[0])
    phi2 = th_p2 - a23
    th_p3 = a23 + G['off23'] - phi2 * mv.Z_W2 / mv.Z_P3
    # while apart the cylinder turns one turn plus SKIP_TEETH great-wheel teeth (W1 comes back in mesh, and the tune
    # resumes at TAU_RESUME)
    sp = E_END - E0
    t_a = E0 + 1.6; t_b = R0 + (sp - 1.6)
    spin = -2 * math.pi * (1 + SKIP_TEETH / 72) * float(smooth((t - t_a) / (t_b - t_a)))
    return {'cylinder': th_c + spin, 'barrel': th_b, 'intermediate': th_p2, 'fly': th_p3}


def teeth_lift(t, pins, names=None):
    """Lift angle of every tooth at film time t from the actual relative pose of the cylinder and the comb."""
    names = names or ['cylinder', 'comb']
    off = offsets(t, names)
    rel = off['cylinder'] - off['comb']
    th = train_angles(t, _G)['cylinder'] if _G else float(cyl_angle(t))
    out = np.zeros(mv.N_TEETH)
    if abs(rel[0]) > 1.0 or np.hypot(rel[1], rel[2]) > 3.0:
        return out
    for k, tau, psi in pins:
        w = psi + th
        w = (w - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi + math.pi / 2
        if abs(w - math.pi / 2) < 0.7:
            out[k] = max(out[k], tooth_lift(w, mv.tooth_len(k), rel[1], rel[2]))
    return out


_G = None


def set_gears(G):
    global _G
    _G = G


def tooth_drop_limit(phi, L, dy=0.0, dz=0.0):
    """How far (rad) a tooth may swing below rest before it touches a pin at angle phi (inf if none is under it)."""
    p = _capsule_pts(phi, dy=dy, dz=dz)
    zr = mv.TIP_Z + L
    under = (p[:, 1] >= mv.TIP_Z - 0.05) & (p[:, 1] < zr) & (p[:, 0] <= TOOTH_Y0)
    if not under.any():
        return np.inf
    q = p[under]
    return float(np.min(np.arctan2(TOOTH_Y0 - q[:, 0], zr - q[:, 1])))


KEY_DT = 1.0 / (FPS * 4)
RING_TAU = 0.07
_TT_CACHE = {}


def teeth_track(pins):
    """(times, angles[n, teeth], events): every tooth's rotation on the 96 Hz key grid. Pins lift teeth (exact
    geometry from the cylinder's pose relative to the comb); a released tooth rings down as a decaying alternation,
    and any swing below rest is clamped short of the next pin waiting under it (the pin acts as the damper)."""
    key = id(pins)
    if key in _TT_CACHE:
        return _TT_CACHE[key]
    import hashlib, os, pickle, inspect
    src = inspect.getsource(inspect.getmodule(teeth_track))
    h = hashlib.sha1((src + repr([tuple(map(float, p)) for p in pins]) + repr(_G is not None)).encode()).hexdigest()[:16]
    cf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'generated', '.teeth_%s.pkl' % h)
    if os.path.exists(cf):
        _TT_CACHE[key] = pickle.load(open(cf, 'rb'))
        return _TT_CACHE[key]
    times = np.round(np.arange(0, DURATION + 1e-9, KEY_DT), 6)
    names = ['cylinder', 'comb']
    lifts = np.zeros((len(times), mv.N_TEETH)); limit = np.full((len(times), mv.N_TEETH), np.inf)
    for j, t in enumerate(times):
        off = offsets(float(t), names); rel = off['cylinder'] - off['comb']
        if abs(rel[0]) > 1.0 or np.hypot(rel[1], rel[2]) > 3.0:
            continue
        th = train_angles(float(t), _G)['cylinder']
        for k, tau, psi in pins:
            w = (psi + th - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi + math.pi / 2
            if abs(w - math.pi / 2) < 0.7:
                L = mv.tooth_len(k)
                lifts[j, k] = max(lifts[j, k], tooth_lift(w, L, rel[1], rel[2]))
                limit[j, k] = min(limit[j, k], tooth_drop_limit(w, L, rel[1], rel[2]))
    ang = lifts.copy(); events = []
    for i in range(mv.N_TEETH):
        rel_idx = np.nonzero((lifts[:-1, i] > 0) & (lifts[1:, i] == 0))[0]
        for j in rel_idx:
            a0 = lifts[j, i]
            events.append((float(times[j + 1]), i, float(a0)))
            for q in range(1, 40):
                if j + q >= len(times) or lifts[j + q, i] > 0:
                    break
                ang[j + q, i] += a0 * 0.85 * math.exp(-q * KEY_DT / RING_TAU) * (-1) ** q
        down = np.where(np.isfinite(limit[:, i]), np.maximum(limit[:, i] - 0.004, 0.0), np.inf)
        ang[:, i] = np.maximum(ang[:, i], -down)
    events.sort()
    _TT_CACHE[key] = (times, ang, events)
    pickle.dump(_TT_CACHE[key], open(cf, 'wb'))
    return _TT_CACHE[key]


def teeth_angles_at(t, pins):
    times, ang, _ = teeth_track(pins)
    return np.array([np.interp(t, times, ang[:, i]) for i in range(mv.N_TEETH)])


def light_levels(t):
    """(room, studio) light levels 0..1 at film time t."""
    r = 1.0 - smooth((t - ROOM_DOWN[0]) / (ROOM_DOWN[1] - ROOM_DOWN[0])) + smooth((t - ROOM_UP[0]) / (ROOM_UP[1] - ROOM_UP[0]))
    r = ROOM_FLOOR + (1 - ROOM_FLOOR) * r
    s = smooth((t - STUDIO_UP[0]) / (STUDIO_UP[1] - STUDIO_UP[0])) - smooth((t - STUDIO_DOWN[0]) / (STUDIO_DOWN[1] - STUDIO_DOWN[0]))
    return float(r), float(s)
