"""Calibre NF-17A: every dimension of the movement in one place.

Self-winding, 14 lignes (32.0 mm), 17 jewels, Swiss lever escapement,
28,800 vibrations per hour (4 Hz), small seconds on the fourth wheel. The going train,
escapement and keyless works are those of the hand-wound NF-17; the automatic module
(rotor, eccentric, two-claw pawl lever, reduction, slipping bridle) is the AUTO section.

Coordinates: bridge-side view, +x right, +y up, +z toward the caseback; z = 0
is the top of the mainplate where the bridges sit. The crown is on -x (3 o'clock
seen from the dial), 12 o'clock is +y and the small seconds is at 6 o'clock (-y).
Millimetres and radians.
"""
import numpy as np

DEG = np.pi / 180

# ------------------------------------------------------------------ going train
TRAIN = dict(
    barrel=dict(teeth=84, module=0.140),                # drives the centre pinion: one turn in 7 h
    centre=dict(pinion=12, teeth=64, module=0.130),     # one turn per hour
    third=dict(pinion=8, teeth=60, module=0.110),
    fourth=dict(pinion=8, teeth=84, module=0.070),      # one turn per minute: seconds hand
    escape=dict(pinion=7, teeth=20),
)
MOTION_WORK = dict(cannon_pinion=12, minute_wheel=36, minute_pinion=10, hour_wheel=40)
WINDING = dict(ratchet=38, crown_wheel=24, module=0.200, winding_pinion=14)
BEATS_PER_HOUR = 28800


def train_ratios():
    """Turns per hour of each arbor, from the tooth counts alone."""
    t = TRAIN
    centre = 1.0
    third = centre * t['centre']['teeth'] / t['third']['pinion']
    fourth = third * t['third']['teeth'] / t['fourth']['pinion']
    escape = fourth * t['fourth']['teeth'] / t['escape']['pinion']
    barrel = centre * t['centre']['pinion'] / t['barrel']['teeth']
    return dict(barrel=barrel, centre=centre, third=third, fourth=fourth, escape=escape,
                beats_per_hour=escape * t['escape']['teeth'] * 2,
                hour_hand=centre * MOTION_WORK['cannon_pinion'] / MOTION_WORK['minute_wheel']
                * MOTION_WORK['minute_pinion'] / MOTION_WORK['hour_wheel'])


# Sense of rotation seen from the bridge side (+1 = counter-clockwise). The hands turn
# clockwise seen from the dial, so the centre and fourth arbors turn counter-clockwise here.
SENSE = dict(barrel=-1, centre=+1, third=-1, fourth=+1, escape=-1)

# ------------------------------------------------------------------ plan layout
PLATE_R = 16.0
CENTRE = np.array([0.0, 0.0])


def _pitch_r(teeth, module):
    return teeth * module / 2


def _direction(deg):
    return np.array([np.cos(deg * DEG), np.sin(deg * DEG)])


def _circle_intersection(c0, r0, c1, r1, side):
    d = np.linalg.norm(c1 - c0)
    a = (r0 ** 2 - r1 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(r0 ** 2 - a ** 2)
    u = (c1 - c0) / d
    return c0 + a * u + side * h * np.array([-u[1], u[0]])


t = TRAIN
DIST_BARREL_CENTRE = _pitch_r(t['barrel']['teeth'], t['barrel']['module']) + _pitch_r(t['centre']['pinion'], t['barrel']['module'])
DIST_CENTRE_THIRD = _pitch_r(t['centre']['teeth'], t['centre']['module']) + _pitch_r(t['third']['pinion'], t['centre']['module'])
DIST_THIRD_FOURTH = _pitch_r(t['third']['teeth'], t['third']['module']) + _pitch_r(t['fourth']['pinion'], t['third']['module'])
DIST_FOURTH_ESCAPE = _pitch_r(t['fourth']['teeth'], t['fourth']['module']) + _pitch_r(t['escape']['pinion'], t['fourth']['module'])

BARREL = DIST_BARREL_CENTRE * _direction(125.0)
FOURTH = np.array([0.0, -7.6])                               # small seconds at 6 o'clock
THIRD = _circle_intersection(CENTRE, DIST_CENTRE_THIRD, FOURTH, DIST_THIRD_FOURTH, side=-1)
ESCAPE = FOURTH + DIST_FOURTH_ESCAPE * _direction(0.0)

# escapement (see escapement.py): line of centres escape wheel -> pallets -> balance
ESCAPEMENT_AXIS_DEG = 34.0
ESCAPE_TOE_RADIUS = 2.40
ESCAPE_TEETH = 20
PALLET_SPAN_TEETH = 3.5
FORK_LENGTH = 3.20
PALLET = ESCAPE + ESCAPE_TOE_RADIUS / np.cos(PALLET_SPAN_TEETH * np.pi / ESCAPE_TEETH) * _direction(ESCAPEMENT_AXIS_DEG)
BALANCE = PALLET + FORK_LENGTH * _direction(ESCAPEMENT_AXIS_DEG)

# keyless works on the bridge side: the crown wheel sits on the stem axis (y = 0)
RATCHET_R = _pitch_r(WINDING['ratchet'], WINDING['module'])
CROWN_WHEEL_R = _pitch_r(WINDING['crown_wheel'], WINDING['module'])
CROWN_WHEEL = np.array([BARREL[0] - np.sqrt((RATCHET_R + CROWN_WHEEL_R) ** 2 - BARREL[1] ** 2), 0.0])
STEM_Z = 0.75
WINDING_PINION_X = CROWN_WHEEL[0] - CROWN_WHEEL_R

# ------------------------------------------------------------------ elevations
Z = dict(
    plate_bottom=-1.30, plate_top=0.0,
    barrel_pocket=-0.90,
    barrel=(-0.80, 1.20), barrel_teeth=(-0.70, -0.35), barrel_floor=-0.60, barrel_lid=(1.04, 1.20),
    mainspring=(-0.55, 0.97),
    centre_pinion=(-0.75, -0.25), centre_wheel=(1.45, 1.60),
    third_pinion=(1.30, 1.75), third_wheel=(0.55, 0.67),
    fourth_pinion=(0.40, 0.85), fourth_wheel=(1.00, 1.11),
    escape_pinion=(0.88, 1.25), escape_wheel=(0.30, 0.42),
    fork=(0.30, 0.46), stones=(0.22, 0.52), guard_pin=(0.14, 0.24),
    safety_roller=(0.12, 0.26), impulse_roller=(0.50, 0.62), impulse_jewel=(0.24, 0.62),
    pallet_bridge=(0.85, 1.35),
    balance_rim=(1.50, 1.85), balance_arm=(1.56, 1.76),
    hairspring=(2.05, 2.18), collet=(1.98, 2.26),
    cock=(2.40, 3.00),
    bridge_under=1.75, bridge_top=2.60, finger_under=1.95,
    deck=2.10,                         # floor of the winding-wheel recess in the barrel bridge
    winding_wheels=(2.15, 2.50),
    dial=(-1.75, -1.35),
)

# ------------------------------------------------------------------ balance and springs
BALANCE_R = 3.65
BALANCE_RIM_W = 0.42
BALANCE_ARMS = 3
BALANCE_SCREWS = 12
FREQUENCY = 4.0

HAIRSPRING = dict(turns=12.5, inner_radius=0.62, pitch=0.150, thickness=0.0245, height=0.13,
                  youngs_modulus=2.0e11)       # Nivarox-type alloy, E about 200 GPa

MAINSPRING = dict(thickness=0.098, height=1.45, barrel_inner_radius=5.35, arbor_radius=1.75,
                  bridle_thickness=0.118, bridle_turn=11 / 12, notches=6, notch_phase_deg=30.0)
# The outer end of an automatic's mainspring is not hooked to the barrel. It is welded to a
# stiffer strip (the slipping bridle, about 20 % thicker) that presses on the barrel wall and
# holds by friction in shallow notches; past full wind it slips from notch to notch.


def spring_radius():
    """Radius available to the mainspring itself: the barrel wall less the bridle."""
    return MAINSPRING['barrel_inner_radius'] - MAINSPRING['bridle_thickness']


def mainspring_design():
    """Classical barrel filling: the spring occupies half the free area of the barrel."""
    m = MAINSPRING
    R, r, e = spring_radius(), m['arbor_radius'], m['thickness']
    length = np.pi * (R ** 2 - r ** 2) / (2 * e)
    # turns of development between fully wound (all on the arbor) and run down (all on the wall)
    wound_outer = np.sqrt(r ** 2 + e * length / np.pi)
    down_inner = np.sqrt(R ** 2 - e * length / np.pi)
    turns_wound = (wound_outer - r) / e
    turns_down = (R - down_inner) / e
    development = turns_wound - turns_down
    hours_per_turn = 1.0 / train_ratios()['barrel']
    return dict(length_mm=length, turns_wound=turns_wound, turns_down=turns_down,
                development_turns=development, hours_per_barrel_turn=hours_per_turn,
                theoretical_reserve_h=development * hours_per_turn,
                usable_reserve_h=(development - 1.0) * hours_per_turn)


def report():
    r = train_ratios()
    out = {
        'turns_per_hour': r,
        'beats_per_hour': r['beats_per_hour'],
        'frequency_hz': r['beats_per_hour'] / 7200.0,
        'fourth_wheel_seconds_per_turn': 3600.0 / r['fourth'],
        'barrel_to_escape_ratio': r['escape'] / r['barrel'],
        'positions_mm': {k: [float(v[0]), float(v[1])] for k, v in dict(
            barrel=BARREL, centre=CENTRE, third=THIRD, fourth=FOURTH, escape=ESCAPE,
            pallet=PALLET, balance=BALANCE, crown_wheel=CROWN_WHEEL).items()},
        'centre_distances_mm': dict(barrel_centre=DIST_BARREL_CENTRE, centre_third=DIST_CENTRE_THIRD,
                                    third_fourth=DIST_THIRD_FOURTH, fourth_escape=DIST_FOURTH_ESCAPE),
        'mainspring': mainspring_design(),
    }
    return out


def clearances():
    """Plan clearances between parts that share a level; negative means a collision."""
    def tip(name):
        d = TRAIN[name]
        return d['teeth'] * d['module'] / 2 + 1.1 * d['module']
    dist = lambda a, b: float(np.linalg.norm(a - b))
    esc_r = 2.48
    return {
        'third wheel / barrel': dist(THIRD, BARREL) - tip('third') - tip('barrel'),
        'fourth wheel / centre wheel': dist(FOURTH, CENTRE) - tip('fourth') - tip('centre'),
        'escape wheel / third wheel': dist(ESCAPE, THIRD) - esc_r - tip('third'),
        'balance / centre wheel': dist(BALANCE, CENTRE) - BALANCE_R - tip('centre'),
        'balance / fourth wheel': dist(BALANCE, FOURTH) - BALANCE_R - tip('fourth'),
        'balance / plate edge': PLATE_R - np.linalg.norm(BALANCE) - BALANCE_R,
        'balance / escape arbor': dist(BALANCE, ESCAPE) - BALANCE_R,
        'ratchet / centre jewel': dist(BARREL, CENTRE) - RATCHET_R - 0.2,
        'reduction wheel / rotor gear': dist(REDUCTION, CENTRE) - (AUTO['reduction_wheel'] + 2) * AUTO['module_b'] / 2 - (AUTO['rotor_gear'] + 2) * AUTO['module_a'] / 2,
        'reduction wheel / eccentric wheel': dist(REDUCTION, ECCENTRIC) - (AUTO['reduction_wheel'] + 2) * AUTO['module_b'] / 2 - (AUTO['eccentric_wheel'] + 2) * AUTO['module_a'] / 2,
        'reduction wheel / ratchet screw': dist(REDUCTION, BARREL) - (AUTO['reduction_wheel'] + 2) * AUTO['module_b'] / 2 - 0.82,
        'pawl wheel / rotor hub': dist(PAWL, CENTRE) - AUTO['pawl_tip_radius'] - 1.95,
        'pawl wheel / rotor rim': ROTOR['rim_inner'] - dist(PAWL, CENTRE) - AUTO['pawl_tip_radius'],
        'lever eye / rotor hub': dist(ECCENTRIC, CENTRE) - AUTO['eccentricity'] - 1.15 - 1.95,
        'barrel / plate edge': PLATE_R - np.linalg.norm(BARREL) - tip('barrel'),
    }

# ------------------------------------------------------------------ escapement frame
ESCAPEMENT_ROT = (ESCAPEMENT_AXIS_DEG - 90.0) * DEG        # local escapement frame -> movement frame
# reference pose of the train: a tooth toe resting at the entry locking point
ESCAPE_REF = ESCAPEMENT_ROT + np.pi / 2 + PALLET_SPAN_TEETH * np.pi / ESCAPE_TEETH
BALANCE_ARM_ANGLES_DEG = (90.0, 210.0, 330.0)             # balance frame; impulse pin is at -90 deg


def escapement_geometry():
    from . import escapement
    return escapement.design(teeth=ESCAPE_TEETH, toe_radius=ESCAPE_TOE_RADIUS,
                             span_teeth=PALLET_SPAN_TEETH, fork_length=FORK_LENGTH)

# ------------------------------------------------------------------ hairspring attachment
# Angles in the movement frame, measured at the balance staff.
COLLET_ANGLE = ESCAPEMENT_ROT                 # slot of the collet at theta = 0
STUD_ANGLE = 85.0 * DEG
REGULATOR_PIN_ANGLE = 20.0 * DEG
HAIRSPRING_TURNS = 12 + ((STUD_ANGLE - COLLET_ANGLE) % (2 * np.pi)) / (2 * np.pi)
HAIRSPRING_OUTER_OFFSET = 0.20                # the last coil is set out to a circular arc
HAIRSPRING_ARC = 100.0 * DEG                  # length of that concentric arc before the stud
CLICK_CONTACT_DEG = 100.0
CLICK_PIVOT_DEG = 130.0

# ------------------------------------------------------------------ automatic winding
# Rotor on a ball bearing at the centre. A gear on the rotor's hub turns the eccentric wheel
# one for one; the eccentric carries the pawl lever, whose two claws (one pulls, one pushes)
# turn the pawl wheel the same way whichever way the rotor goes (the principle Seiko calls the
# Magic Lever). The pawl wheel's pinion drives the reduction wheel, whose pinion drives the
# ratchet wheel on the barrel arbor.
AUTO = dict(
    rotor_gear=40, eccentric_wheel=40, module_a=0.100,
    eccentricity=0.44, cam_radius=0.80,
    pawl_teeth=40, pawl_tip_radius=1.72, pawl_tooth_depth=0.16,
    pawl_pinion=12, reduction_wheel=66, module_b=0.100,
    reduction_pinion=10,                       # meshes the ratchet wheel (winding module)
    bearing_balls=7, ball_diameter=0.50, ball_pitch_radius=1.30,
)
BAR_DEG = 20.0                                 # barrel-bridge bar: carries the arbor bearing and the reduction post
REDUCTION = BARREL + (RATCHET_R + _pitch_r(AUTO['reduction_pinion'], WINDING['module'])) * _direction(BAR_DEG)
PAWL = REDUCTION + (_pitch_r(AUTO['pawl_pinion'], AUTO['module_b']) + _pitch_r(AUTO['reduction_wheel'], AUTO['module_b'])) * _direction(12.0)
ECCENTRIC = (_pitch_r(AUTO['rotor_gear'], AUTO['module_a']) + _pitch_r(AUTO['eccentric_wheel'], AUTO['module_a'])) * _direction(25.0)
# senses seen from the bridge side (+1 counter-clockwise) while winding
SENSE_AUTO = dict(ratchet=-1, reduction=+1, pawl=-1)
BARREL_WINDOW_R = 5.70                         # opening in the barrel bridge: the whole spring shows
CLICK_PIVOT_R = BARREL_WINDOW_R + 0.60

Z.update(
    auto_gear=(2.70, 2.88),                    # rotor gear, eccentric wheel, reduction wheel
    auto_lever=(2.94, 3.10),                   # pawl lever and pawl wheel
    reduction_pinion=(2.16, 2.52),
    bearing=(3.00, 3.60),
    rotor_plate=(3.62, 3.92), rotor_rim=(3.25, 4.35),
)
ROTOR = dict(rim_inner=11.9, rim_outer=15.7, plate_outer=12.45, hub_radius=3.1, half_angle_deg=78.0,
             rim_density=17.5e-3, plate_density=8.5e-3)     # g/mm^3: tungsten heavy alloy rim, brass plate


def auto_ratios():
    """Turns of each winding arbor per turn of the pawl wheel, and tooth-count checks."""
    a, w = AUTO, WINDING
    red = a['pawl_pinion'] / a['reduction_wheel']
    ratchet = red * a['reduction_pinion'] / w['ratchet']
    return dict(eccentric_per_rotor=a['rotor_gear'] / a['eccentric_wheel'], reduction_per_pawl=red,
                ratchet_per_pawl=ratchet, pawl_turns_per_arbor_turn=1 / ratchet)
