"""The film, shot by shot, for both formats ('h' 1920x1080, 'v' 1080x1920).

Coordinates are movement millimetres on a stage where the watch lies back up (+z toward the
caseback, crown on -x). Each shot is rendered with a short handle before its nominal start
(PRE) and a few per cent after its nominal end, so that the cut can follow another voice
without rendering again; `anchor` ties a moment of the shot to a word of the voiceover.
"""
import numpy as np

from watch import design as D, auto
from watch import cine
from watch.cine import camera_path, view_at, DEG
from watch.lighting import rig

DEFAULT_SAMPLES = 96
FPS = 24
PRE = 0.25                                   # handle before the nominal start, seconds
B, E, P, F4, T3, BAR, CW = D.BALANCE, D.ESCAPE, D.PALLET, D.FOURTH, D.THIRD, D.BARREL, D.CROWN_WHEEL
ECC, PAWL, RED = D.ECCENTRIC, D.PAWL, D.REDUCTION
OPEN = {'holder', 'back_crystal', 'caseback'}                # in its case with the back off
CASED = {'holder'}
ENV = 'studio_small_08_2k.exr'
U = np.array([np.cos(D.ESCAPEMENT_AXIS_DEG * DEG), np.sin(D.ESCAPEMENT_AXIS_DEG * DEG)])

LEVER = auto.lever_geometry()
LEVER_BASE = np.degrees(LEVER['base'])
ZL = float(np.mean(D.Z['auto_lever']))


def K(t, target, az, el, width, depth, **kw):
    return dict(t=t + PRE, target=tuple(float(x) for x in target), az=az, el=el, width=width, depth=depth, **kw)


def shot(name, nominal, cams, post=None, hide=OPEN, rig_at=None, rig_kw=None, lens=105.0, anchor=None, labels=(), extra=(), rigs=None, **kw):
    """cams: {'h': [keys], 'v': [keys]} or (lens, keys) per format. Keys are in nominal time."""
    post = max(0.3, 0.10 * nominal) if post is None else post
    total = PRE + nominal + post
    out = dict(name=name, frames=int(np.ceil(total * FPS)), nominal=nominal, pre=PRE, hide=hide, cameras={}, rigs={},
               anchor=anchor or dict(local=0.0, word=None), labels=list(labels))
    for fmt, spec in cams.items():
        if isinstance(spec, dict) and 'fn' in spec:
            cam = spec                                         # a camera built elsewhere
        else:
            fl, keys, more = (spec.get('lens', lens), spec['keys'], {k: v for k, v in spec.items() if k not in ('lens', 'keys')}) \
                if isinstance(spec, dict) else (lens, spec, {})
            cam = camera_path(fmt, keys, lens=fl, **more)
        out['cameras'][fmt] = cam
        if rigs is not None:
            out['rigs'][fmt] = rigs
            continue
        v = view_at(cam, PRE + (nominal / 2 if rig_at is None else rig_at))
        kw_fmt = dict(rig_kw or {})
        kw_fmt.update(kw.get('rig_' + fmt, {}))
        lights, pieces = rig(v, **kw_fmt)
        out['rigs'][fmt] = (lights, pieces + list(extra))
    out.update({k: v for k, v in kw.items() if not k.startswith('rig_')})
    return out


def shifted(fn):
    """A motion written in nominal time, as a function of the shot's physical time."""
    return lambda s: fn(np.asarray(s, float) - PRE)


def swing(rest_deg, amplitude_deg, period, phase=0.0):
    return lambda s: (rest_deg + amplitude_deg * np.sin(2 * np.pi * s / period + phase)) * DEG


def keyed(keys, kind='pchip'):
    """Rotor angle (degrees) through (nominal time, degrees) keys."""
    kt = [k[0] for k in keys]
    kv = [k[1] for k in keys]
    return lambda s: cine.smooth(kt, kv, np.asarray(s, float), kind) * DEG


# ---------------------------------------------------------------- the lever, in numbers
# Rotor at rest hangs away from the lever train; the eccentric is phased so that this is
# mid-stroke. Swinging one way then pulls, swinging back pushes.
REST = 235.0
SWING = 73.0                                 # just over four teeth a stroke, so the wheel hardly falls back
PHI0 = (LEVER_BASE + REST + 90.0) * DEG


def _pull_sign():
    """+1 if the pull claw works while the rotor angle rises."""
    lever = auto.Lever(__import__('pathlib').Path(__file__).resolve().parent.parent)
    tooth = 2 * np.pi / D.AUTO['eccentric_wheel']
    phi0 = np.round(PHI0 / tooth) * tooth
    th = np.radians(REST + SWING * np.sin(np.linspace(0, 6 * np.pi, 2000)))
    r = lever.run(phi0 - th)
    rising = np.gradient(th) > 0
    moving = np.gradient(r['advance']) > 1e-7
    pull = (r['bearing'] & (1 << LEVER['roles']['pull'])) > 0
    return 1.0 if np.mean(pull[moving & rising]) > 0.5 else -1.0


PULL_RISING = _pull_sign()

# ---------------------------------------------------------------- camera positions
HUB = (0.0, 0.0, 3.3)
CLAWS = ((PAWL[0] + ECC[0]) / 2 + 0.35, PAWL[1] - 0.55, ZL)
PUSH_K = ECC + LEVER['length'] * np.array([np.cos(LEVER['base'] + LEVER['half_angle']), np.sin(LEVER['base'] + LEVER['half_angle'])])
PULL_K = ECC + LEVER['length'] * np.array([np.cos(LEVER['base'] - LEVER['half_angle']), np.sin(LEVER['base'] - LEVER['half_angle'])])
WALL_DEG = 176.0                             # where on the barrel wall the bridle is watched slipping
WALL = (BAR[0] + 5.0 * np.cos(WALL_DEG * DEG), BAR[1] + 5.0 * np.sin(WALL_DEG * DEG), 1.0)

FILM = []

# A. "This watch is powered by the movement of your arm."  The watch on a swinging arm, out
# of doors. The camera travels with the wrist, comes round from the dial to the back, and
# through the display back the rotor is thrown about by the swing.
STREET = 'potsdamer_platz_2k.hdr'


def arm_a(s):
    s = np.asarray(s, float)
    return 40.0 * DEG * np.sin(2 * np.pi * (s + 0.15) / 1.02) * (1.0 + 0.12 * np.sin(2 * np.pi * s / 2.9))


ARM = cine.arm_pose(shifted(arm_a))


def wrist_camera(fmt, width0, width1, lens=85.0, depth=11.0, follow=0.45, lag=0.006):
    """A rig carried along with the wrist: it trails the watch a little and takes up part of
    the arm's turning, and it comes round from the dial side to the back."""
    def parts(t):
        t = np.asarray(t, float)
        s = t - PRE
        pos, quat = ARM(t - lag)
        a = 2 * np.arctan2(quat[:, 2], quat[:, 3]) * follow
        gam = cine.smooth([-0.4, 0.45, 1.10, 1.75, 3.6, 4.2], [4.0, 14.0, 96.0, 171.0, 180.0, 181.0], s, 'pchip') * DEG
        rise = 0.40 * np.sin(gam) ** 2
        d = np.stack([rise, np.sin(gam), -np.cos(gam)], -1)
        d /= np.linalg.norm(d, axis=1)[:, None]
        c, sn = np.cos(a), np.sin(a)
        d = np.stack([c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1], d[:, 2]], -1)
        up = np.stack([c, sn, np.zeros_like(c)], -1)
        width = cine.smooth([-0.4, 1.2, 3.45, 4.2], [width0, width0 * 1.06, width1, width1 * 0.98], s, 'pchip')
        return pos, d, up, width

    def fn(t):
        pos, d, up, width = parts(t)
        target = pos + np.array([0.0, 0.0, 0.6])
        eye = target + d * (width * lens / 36.0)[:, None]
        return eye, target, up, target

    def fstop_fn(t):
        width = parts(t)[3]
        return 36.0 * (depth / 2) * (cine.PIXELS[fmt] / 2.0) / width ** 2

    return dict(fn=fn, lens=lens, fstop=float(fstop_fn(np.array([PRE]))[0]), fstop_fn=fstop_fn)


STREET_RIG = ([dict(name='street', shape='environment', energy=1.0, image=STREET, zenith=(1.0, 0.0, 0.0), turn=2.2),
               dict(name='sun', shape='sun', energy=2.0, angle=0.05, pos=(600.0, -350.0, 500.0), target=(0.0, 0.0, 0.0), temperature=5600)], [])
FILM.append(shot(
    'a_wrist', 3.45,
    dict(h=wrist_camera('h', 70.0, 58.0), v=wrist_camera('v', 52.0, 46.0)),
    hide=CASED, watch=ARM, rotor=cine.rotor_on(ARM, gravity_deg=180.0, wound_torque=2.0e-3, settle=2.0),
    wound=0.3, exposure=0.4, tau0=37.0 * 60 + 2.0, rigs=STREET_RIG, pose_keys_per_frame=8, show_surround=True,
    anchor=dict(local=0.36, word=('This', 0)), post=0.4))

# B1. "Inside is a heavy half-moon of metal on a bearing."  Along the rotor from its rim to the bearing.
rock_b1 = lambda s: 30.0 * DEG * np.sin(2 * np.pi * (s + 0.3) / 2.3)
FILM.append(shot(
    'b1_rotor', 3.35,
    dict(h=[K(0.0, (-13.2, 0.4, 4.0), 187, 24, 12.5, 1.6), K(1.7, (-7.0, 0.2, 3.9), 182, 30, 12.0, 1.6), K(3.35, (-0.4, 0.0, 3.7), 176, 36, 8.6, 1.3),
            K(3.8, (0.0, 0.0, 3.7), 175, 37, 8.2, 1.3)],
         v=[K(0.0, (-12.6, 0.2, 4.0), 184, 30, 9.5, 1.6), K(1.7, (-6.5, 0.1, 3.9), 181, 36, 9.0, 1.6), K(3.35, (-0.6, 0.0, 3.7), 178, 42, 6.6, 1.3),
            K(3.8, (-0.3, 0.0, 3.7), 178, 43, 6.4, 1.3)]),
    rotor=cine.rotor_on(cine.spin_pose(shifted(rock_b1)), gravity_deg=180.0, wound_torque=2.5e-3),
    wound=0.4, exposure=0.3, anchor=dict(local=0.3, word=('Inside', 0)),
    rig_kw=dict(with_table=False, env=ENV), rig_at=2.0))

# B2. "When your arm moves, it doesn't. Gravity holds it down, and the watch turns around it."
# The whole watch swings like a steering wheel in front of a still camera; the rotor hangs.
# Then the camera turns with the watch, and it is the rotor that seems to swing.
# The camera looks almost straight down the rotor's axis: from further off it, the open strap,
# which curls up toward the lens, swings across the watch.
BACKDROP = dict(name='backdrop', size=(900, 900), pos=(40.0, 0.0, -160.0), normal=(0, 0, 1),
                material={'program': 'softcard', 'inputs': dict(luminance=0.035, edge=0.45, color=[0.75, 0.86, 1.0], hot=[0.62, 0.35], hot_gain=5.0, hot_size=0.16)})
BACKDROP_DIAL = dict(BACKDROP, name='backdrop', pos=(-30.0, 20.0, 170.0), normal=(0, 0, -1))
LOCK = (4.35, 5.15)                           # nominal seconds over which the camera takes up the watch's turning


def arm_b2(s):
    grow = 52.0 + 22.0 * np.clip((s - 2.0) / 3.0, 0, 1)
    return grow * DEG * np.sin(2 * np.pi * (s + 0.2) / 1.9) * np.clip((s + 0.9) / 0.9, 0, 1)


def roll_b2(t):
    s = np.asarray(t, float) - PRE
    x = np.clip((s - LOCK[0]) / (LOCK[1] - LOCK[0]), 0, 1)
    return -(x * x * (3 - 2 * x)) * arm_b2(s)


FILM.append(shot(
    'b2_gravity', 5.8,
    dict(h=dict(keys=[K(0.0, (0, 0, 4.4), 180, 85.5, 62, 9, upa=0), K(3.0, (0, 0, 4.4), 180, 86, 55, 9, upa=0), K(6.3, (0, 0, 4.4), 180, 86.5, 44, 8, upa=0)], roll=roll_b2),
         v=dict(keys=[K(0.0, (-8.0, 0, 4.4), 180, 85.5, 48, 9, upa=0), K(3.0, (-8.0, 0, 4.4), 180, 86, 46, 9, upa=0), K(6.3, (-7.5, 0, 4.4), 180, 86.5, 43, 8, upa=0)], roll=roll_b2)),
    hide=CASED, watch=cine.spin_pose(shifted(arm_b2)),
    rotor=cine.rotor_on(cine.spin_pose(shifted(arm_b2)), gravity_deg=180.0, wound_torque=2.5e-3),
    wound=0.4, exposure=0.0, anchor=dict(local=0.18, word=('When', 0)), caption=dict(h=0.13, v=0.72),
    rig_kw=dict(with_table=False, env=ENV, fill=0.8), extra=[BACKDROP],
    labels=[dict(kind='gravity', start=('Gravity', 0, -0.15), end=('it.', 0, 0.5))]))

# C1. "That spin drives this little lever."  From the gear on the rotor's hub, across the
# eccentric wheel, out along the lever.
FILM.append(shot(
    'c1_drive', 2.5,
    dict(h=[K(0.0, (0.9, 0.4, 3.0), -8, 50, 7.6, 1.1), K(1.2, (3.3, 1.7, 3.05), -2, 54, 7.6, 1.1), K(2.5, (4.0, 4.6, 3.05), 4, 58, 8.6, 1.2),
            K(2.9, (4.1, 5.2, 3.05), 5, 59, 8.8, 1.2)],
         v=[K(0.0, (1.0, 0.3, 3.0), -78, 46, 6.2, 1.1), K(1.2, (3.2, 1.6, 3.05), -84, 52, 6.0, 1.1), K(2.5, (3.9, 4.4, 3.05), -90, 58, 6.6, 1.2),
            K(2.9, (4.0, 5.0, 3.05), -91, 59, 6.8, 1.2)]),
    rotor=shifted(swing(REST, SWING, 1.6, 0.6)), phi0=PHI0, wound=0.45, exposure=0.3,
    anchor=dict(local=0.33, word=('That', 0)), rig_kw=dict(with_table=False, fill=0.35, ramp_width=60, env=ENV)))

# C2. "It has two hooks: one pulls, one pushes."  The two claws on the pawl wheel. The rotor
# waits at the end of a swing, then swings across (the hook pulls) and back (the other pushes).
A0 = SWING * PULL_RISING
c2_rotor = keyed([(-0.4, REST - A0), (1.2, REST - A0 * 0.97), (1.62, REST - A0 * 0.92), (2.50, REST + A0), (2.85, REST + A0),
                  (3.65, REST - A0), (3.80, REST - A0), (4.5, REST + A0 * 0.6)])
BOTH = ((PUSH_K[0] + PULL_K[0]) / 2, (PUSH_K[1] + PULL_K[1]) / 2 + 0.2, ZL)
AT_PULL = (PULL_K[0] - 0.30, PULL_K[1] + 0.05, ZL)
AT_PUSH = (PUSH_K[0] + 0.30, PUSH_K[1] + 0.05, ZL)
low = lambda p, d: (p[0], p[1] - d, p[2])              # vertical frames: the subject sits above the middle
FILM.append(shot(
    'c2_hooks', 3.75,
    dict(h=dict(kind='pchip', keys=[
            K(-0.3, low(BOTH, 0.4), -90, 62, 7.6, 1.0, upa=90), K(1.20, BOTH, -90, 70, 5.6, 0.9, upa=90), K(1.72, AT_PULL, -90, 74, 3.6, 0.8, upa=90),
            K(2.50, AT_PULL, -90, 75, 3.4, 0.8, upa=90), K(2.95, AT_PUSH, -90, 75, 3.4, 0.8, upa=90), K(3.75, AT_PUSH, -90, 76, 3.3, 0.8, upa=90),
            K(4.3, AT_PUSH, -90, 76, 3.3, 0.8, upa=90)]),
         v=dict(kind='pchip', keys=[
            K(-0.3, low(BOTH, 2.0), -90, 62, 5.4, 1.0, upa=90), K(1.20, low(BOTH, 1.2), -90, 70, 4.5, 0.9, upa=90), K(1.72, low(AT_PULL, 0.55), -90, 74, 2.9, 0.8, upa=90),
            K(2.50, low(AT_PULL, 0.55), -90, 75, 2.8, 0.8, upa=90), K(2.95, low(AT_PUSH, 0.55), -90, 75, 2.8, 0.8, upa=90),
            K(3.75, low(AT_PUSH, 0.55), -90, 76, 2.7, 0.8, upa=90), K(4.3, low(AT_PUSH, 0.55), -90, 76, 2.7, 0.8, upa=90)])),
    rotor=shifted(c2_rotor), phi0=PHI0, wound=0.45, exposure=0.3,
    anchor=dict(local=1.76, word=('one', 0)), rig_kw=dict(with_table=False, fill=0.14, ramp_width=40, key_turn=26.0, bounce=0.5, env=ENV),
    labels=[dict(kind='claw', text='PULL', point='pull', bearing=LEVER['roles']['pull']),
            dict(kind='claw', text='PUSH', point='push', bearing=LEVER['roles']['push'])]))

# C3. "So whichever way the weight turns, this wheel only goes one way. Forward."
FILM.append(shot(
    'c3_oneway', 5.85,
    dict(h=[K(0.0, (3.6, 5.2, 3.0), -24, 58, 10.5, 1.4), K(2.6, (3.2, 5.6, 3.0), -6, 54, 12.5, 1.6), K(5.85, (1.6, 6.4, 2.9), 14, 50, 14.5, 1.8),
            K(6.5, (1.3, 6.5, 2.9), 17, 49, 14.8, 1.8)],
         v=[K(0.0, (4.0, 5.4, 3.0), -100, 60, 7.4, 1.4), K(2.6, (3.8, 5.6, 3.0), -92, 56, 8.6, 1.6), K(5.85, (2.6, 6.2, 2.9), -82, 52, 10.5, 1.8),
            K(6.5, (2.4, 6.3, 2.9), -80, 51, 10.8, 1.8)]),
    rotor=shifted(swing(REST, SWING, 1.6, -np.pi / 2)), phi0=PHI0, wound=0.5, exposure=0.3,
    anchor=dict(local=0.19, word=('So', 0)), rig_kw=dict(with_table=False, fill=0.35, ramp_width=60, env=ENV),
    labels=[dict(kind='forward', point='pawl_centre', start=('this', 0, 0.0), end=('Forward.', 1, 0.6))]))

# D. The spring. The rotor now swings through a smaller arc on the far side of the movement,
# clear of the barrel, as on an arm that mostly hangs. It is not centred on mid-stroke there,
# so a swing moves the pawl wheel on by less, but every swing still winds. D1 runs up from
# real time into a time-lapse; D2 is the time-lapse to full wind; D3 watches the bridle.
REST_D, SWING_D, SWING_HZ = 305.0, 47.0, 1.25


def wind_rotor(s):
    return (REST_D + SWING_D * np.sin(2 * np.pi * SWING_HZ * np.asarray(s, float))) * DEG


def _winding_rate():
    """Barrel-arbor turns gained per second of this swinging, net of the watch running."""
    lever = auto.Lever(__import__('pathlib').Path(__file__).resolve().parent.parent)
    tooth = 2 * np.pi / D.AUTO['eccentric_wheel']
    phi0 = np.round(PHI0 / tooth) * tooth
    cycles = 24
    r = lever.run(phi0 - wind_rotor(np.linspace(0, cycles / SWING_HZ, cycles * 720 + 1)))
    teeth = (r['advance'][-1] - r['advance'][8 * 720]) / LEVER['pitch'] / (cycles - 8)
    per_swing = teeth / D.AUTO['pawl_teeth'] * abs(auto.winding_chain()['ratchet'])
    return teeth, per_swing * SWING_HZ - 1.0 / (D.mainspring_design()['hours_per_barrel_turn'] * 3600.0)


TEETH_PER_SWING, WIND_RATE = _winding_rate()


def _turns(wound):
    from watch import springs
    a, turns = springs.mainspring_table(120)
    return float(np.interp(wound * a[-1], a, turns)), float(turns[-1])


D1_RATE = [(0.0, 1.0), (PRE + 0.9, 1.0), (PRE + 3.0, 90.0), (PRE + 3.4, 120.0)]
FILM.append(shot(
    'd1_coil', 3.0,
    dict(h=[K(0.0, (RED[0] + 0.3, RED[1] + 0.2, 2.7), 118, 52, 9.5, 1.3), K(1.5, (-1.2, 6.4, 2.5), 124, 58, 12.0, 1.6), K(3.0, (BAR[0] + 0.4, BAR[1], 2.0), 130, 66, 14.5, 2.2),
            K(3.4, (BAR[0] + 0.3, BAR[1], 2.0), 131, 67, 14.6, 2.2)],
         v=[K(0.0, (RED[0] + 0.2, RED[1], 2.7), 96, 54, 7.2, 1.3), K(1.5, (-1.4, 6.2, 2.5), 100, 60, 9.0, 1.6), K(3.0, (BAR[0] + 0.2, BAR[1] - 0.6, 2.0), 104, 68, 11.5, 2.2),
            K(3.4, (BAR[0] + 0.2, BAR[1] - 0.6, 2.0), 104, 69, 11.6, 2.2)]),
    rotor=wind_rotor, phi0=PHI0, rate=D1_RATE, wound=0.03, exposure=0.3, tau0=900.0,
    anchor=dict(local=0.31, word=('Swing', 0)), rig_kw=dict(with_table=False, fill=0.6, env=ENV)))

# D2: the rate is set so that the spring is full a little before the end of the nominal shot
D2_FULL, D2_START = 2.45, 0.10
_t0, _tmax = _turns(D2_START)
D2_SPEED = (_tmax - _t0) / WIND_RATE / (PRE + D2_FULL)
FILM.append(shot(
    'd2_day', 2.9,
    dict(h=[K(0.0, (BAR[0] + 0.2, BAR[1], 1.6), 100, 80, 14.2, 2.4, upa=100), K(2.9, (BAR[0], BAR[1], 1.4), 100, 84, 12.2, 2.4, upa=124),
            K(3.3, (BAR[0], BAR[1], 1.4), 100, 84, 12.0, 2.4, upa=127)],
         v=[K(0.0, (BAR[0], BAR[1] - 0.8, 1.6), 100, 80, 12.4, 2.4, upa=100), K(2.9, (BAR[0], BAR[1] - 0.8, 1.4), 100, 84, 11.4, 2.4, upa=124),
            K(3.3, (BAR[0], BAR[1] - 0.8, 1.4), 100, 84, 11.3, 2.4, upa=127)]),
    rotor=wind_rotor, phi0=PHI0, wound=D2_START, exposure=0.3, tau0=1100.0,
    rate=[(0.0, D2_SPEED), (PRE + D2_FULL - 0.1, D2_SPEED), (PRE + D2_FULL + 0.15, 12.0), (PRE + 3.4, 12.0)],
    anchor=dict(local=0.16, word=('A', 0)), rig_kw=dict(with_table=False, fill=0.5, env=ENV),
    labels=[dict(kind='reserve', point='barrel', swing_hz=SWING_HZ, speed=D2_SPEED)]))

# D3: full. The ratchet goes on turning, the spring cannot take more, and the bridle lets go:
# its end leaves one notch of the barrel wall and stops in the next. Time-lapse up to the
# slip, the slip itself slowed, then time-lapse again to the next one.
D3_SLIP, D3_SLOW = 2.05, 0.75
_notch_seconds = 1.0 / D.MAINSPRING['notches'] / WIND_RATE
_a = 8.0 * (PRE + D3_SLIP - 0.30)
D3_TAU = [(0.0, 0.0), (PRE + D3_SLIP - 0.30, _a), (PRE + D3_SLIP, _a + 0.5), (PRE + D3_SLIP + D3_SLOW, _a + 0.5 + 0.034),
          (PRE + D3_SLIP + D3_SLOW + 0.45, _a + 2.5), (PRE + 4.05, _a + 0.5 + _notch_seconds + 0.2), (PRE + 4.6, _a + 0.5 + _notch_seconds * 1.35)]
FILM.append(shot(
    'd3_slip', 4.15,
    dict(h=[K(0.0, (WALL[0] + 1.4, WALL[1] - 0.3, 1.2), WALL_DEG - 180, 80, 12.0, 1.8, upa=180), K(1.6, (WALL[0] + 0.5, WALL[1], 1.1), WALL_DEG - 180, 84, 9.4, 1.5, upa=180),
            K(4.15, (WALL[0] + 0.3, WALL[1] + 0.2, 1.1), WALL_DEG - 180, 85, 8.6, 1.4, upa=180), K(4.6, (WALL[0] + 0.3, WALL[1] + 0.2, 1.1), WALL_DEG - 180, 85, 8.5, 1.4, upa=180)],
         v=[K(0.0, (WALL[0] + 1.6, WALL[1] - 0.3, 1.2), WALL_DEG - 180, 80, 9.0, 1.8, upa=95), K(1.6, (WALL[0] + 0.9, WALL[1], 1.1), WALL_DEG - 180, 84, 7.6, 1.5, upa=95),
            K(4.15, (WALL[0] + 0.8, WALL[1] + 0.2, 1.1), WALL_DEG - 180, 85, 7.0, 1.4, upa=95), K(4.6, (WALL[0] + 0.8, WALL[1] + 0.2, 1.1), WALL_DEG - 180, 85, 7.0, 1.4, upa=95)]),
    rotor=wind_rotor, phi0=PHI0, wound=1.0, exposure=0.3, tau0=2000.0, tau_keys=[(a_, 2000.0 + b_) for a_, b_ in D3_TAU],
    slip_at=PRE + D3_SLIP, barrel_at=(PRE + D3_SLIP, WALL_DEG + 30.0 + D.MAINSPRING['bridle_turn'] * 360.0),
    anchor=dict(local=2.03, word=('slips', 0)), rig_kw=dict(with_table=False, fill=0.5, env=ENV),
    labels=[dict(kind='slip', point='bridle_end', text='SLIPS')]))

# E1. "Then that spring is let out one tick at a time,"  Low over the going train, from the
# centre wheel past the third and fourth wheels to the escapement.
PARK = 128.0                                  # the rotor rests over the barrel, clear of the train
FILM.append(shot(
    'e1_train', 2.8,
    dict(h=[K(0.0, (-1.5, -3.2, 1.5), 196, 46, 10.5, 1.8), K(1.0, (-0.9, -5.9, 0.95), 212, 49, 8.8, 1.5), K(2.0, (1.6, -7.5, 0.9), 234, 52, 7.4, 1.3),
            K(2.8, (E[0] + 1.1, E[1] + 0.8, 0.45), 250, 58, 6.0, 1.0), K(3.3, (E[0] + 1.4, E[1] + 1.0, 0.45), 254, 60, 5.8, 1.0)],
         v=[K(0.0, (-1.5, -3.4, 1.5), 200, 50, 7.4, 1.8), K(1.0, (-0.8, -6.1, 0.95), 214, 53, 6.4, 1.5), K(2.0, (1.6, -7.7, 0.9), 236, 56, 5.6, 1.3),
            K(2.8, (E[0] + 1.0, E[1] + 0.6, 0.45), 252, 62, 4.8, 1.0), K(3.3, (E[0] + 1.2, E[1] + 0.8, 0.45), 256, 64, 4.7, 1.0)]),
    rotor0=PARK * DEG, wound=0.9, exposure=0.9, tau0=40.0,
    anchor=dict(local=0.29, word=('Then', 0)), rig_kw=dict(with_table=False, fill=0.6, bounce=0.2, env=ENV), rig_at=2.2))

# E2. "eight times a second,"  The escapement from above: real time, then slowed.
PERIOD = 0.25
TICK_A = 0.0591
STONES = P - 0.95 * U
T_TICK = 82 * PERIOD + TICK_A              # an unlocking; impulse follows 2.7 ms later, the drop 7.5 ms later
FILM.append(shot(
    'e2_tick', 1.3,
    dict(h=[K(0.0, (*STONES, 0.4), -154, 70, 6.2, 0.9), K(1.3, (*STONES, 0.4), -146, 74, 5.2, 0.9), K(1.8, (*STONES, 0.4), -143, 75, 5.0, 0.9)],
         v=[K(0.0, (*STONES, 0.4), -150, 70, 4.6, 0.9), K(1.3, (*STONES, 0.4), -142, 74, 4.0, 0.9), K(1.8, (*STONES, 0.4), -139, 75, 3.9, 0.9)]),
    rotor0=PARK * DEG, wound=0.9, exposure=0.5,
    tau_keys=[(0.0, T_TICK - 0.040 - (PRE + 0.45)), (PRE + 0.45, T_TICK - 0.040), (PRE + 0.80, T_TICK - 0.004), (PRE + 1.30, T_TICK + 0.006),
              (PRE + 1.75, T_TICK + 0.013)],
    anchor=dict(local=0.16, word=('eight', 0)), rig_kw=dict(with_table=False, fill=0.25, ramp_width=70, env=ENV),
    labels=[dict(kind='speed')], post=0.45))

# E3. "and that's what moves the hands."  The seconds hand on the fourth wheel's arbor, then the watch.
SUB = (0.0, -7.6, -2.1)
FILM.append(shot(
    'e3_hands', 3.65,
    dict(h=dict(up=(0, 0, -1), keys=[K(0.0, (0.3, -6.6, -2.1), -80, -48, 17, 2.4), K(1.4, (0.2, -5.6, -2.2), -86, -54, 24, 3.0), K(3.65, (0.0, -0.6, -2.4), -96, -62, 54, 8),
                                    K(4.3, (0.0, -0.4, -2.4), -97, -63, 55, 8)]),
         v=dict(up=(0, 0, -1), keys=[K(0.0, (0.2, -6.9, -2.1), -84, -50, 11.5, 2.4), K(1.4, (0.1, -6.0, -2.2), -88, -56, 16, 3.0), K(3.65, (0.0, -1.2, -2.4), -93, -66, 45, 8),
                                    K(4.3, (0.0, -1.0, -2.4), -93, -67, 46, 8)])),
    hide=CASED, rotor0=PARK * DEG, wound=0.9, exposure=0.5, tau0=37.0 * 60 + 14.0, material_overrides={'sapphire': {'thin_film_weight': 0.0}},
    anchor=dict(local=0.0, word=("that's", 0, -0.2)), rig_kw=dict(with_table=False, s=-1.0, fill=1.0, kicker=0.0), rig_at=2.6, post=0.6, extra=[BACKDROP_DIAL]))

SHOTS = FILM
