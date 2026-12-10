"""Going train: barrel, centre, third, fourth and escape arbors with their wheels."""
import numpy as np
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union

from . import design as D, gears
from .mesh import Mesh, prism, revolve, disc, fillet, TAU
from .builders import spoked_blank, wheel, pinion_leaves, arbor, DEG
from .scenegen import Part

GOLD = dict(top='gold_grain', bottom='gold_grain', wall='gold_wall', chamfer='gold_bevel', window='gold_window')


def mesh_phase(driver_pos, driver_teeth, driver_angle, driven_pos, driven_leaves, driven_sense,
               backlash_fraction=None):
    """Angle of a driven pinion (leaf 0) that meshes with a driver whose tooth 0 is at driver_angle.

    On the line of centres a driver tooth sits in a pinion space; the pinion is then turned
    back against its own rotation until its leaf rests on the driving flank.
    """
    if backlash_fraction is None:
        # half the play between a wheel tooth (half a pitch thick) and the pinion leaves
        leaf = 1.05 if driven_leaves <= 10 else 1.25
        backlash_fraction = 0.9 * (np.pi - np.pi / 2 - leaf) / TAU
    beta = np.arctan2(*(np.asarray(driven_pos) - np.asarray(driver_pos))[::-1])
    u_driver = ((driver_angle - beta) * driver_teeth / TAU) % 1.0
    u_driven = (0.5 - u_driver) % 1.0
    angle = beta + np.pi + u_driven * TAU / driven_leaves
    return angle - driven_sense * backlash_fraction * TAU / driven_leaves


def train_parts():
    t, Z = D.TRAIN, D.Z
    parts = []
    r = D.train_ratios()
    # arbor angle = offset + ratio * (escape wheel angle - reference); wheel tooth 0 at the arbor angle
    ratio = {k: D.SENSE[k] * r[k] / r['escape'] * (-D.SENSE['escape']) * -1 for k in ('barrel', 'centre', 'third', 'fourth')}
    # the expression above reduces to sense_k/sense_escape * turns_k/turns_escape
    for k in ratio:
        ratio[k] = D.SENSE[k] / D.SENSE['escape'] * r[k] / r['escape']

    # ---------------- centre arbor: pinion meshes the barrel, wheel drives the third pinion
    c = t['centre']
    m = Mesh()
    phase_c = mesh_phase(D.BARREL, t['barrel']['teeth'], 0.0, D.CENTRE, c['pinion'], D.SENSE['centre'])
    pinion_leaves(m, c['pinion'], t['barrel']['module'], *Z['centre_pinion'], phase=phase_c)
    out = gears.cycloidal_wheel(c['teeth'], c['module'], t['third']['pinion'])
    win = spoked_blank(c['teeth'] * c['module'] / 2 - 1.45 * c['module'], 0.85, 0.42, 5, 0.42, 0.3, taper=0.25)
    wheel(m, out, *Z['centre_wheel'], windows=win, finishes=GOLD)
    arbor(m, [(-2.6, -1.36, 0.28), (-1.36, -0.95, 0.42), (-0.95, -0.75, 0.30), (-0.75, -0.25, 0.42),
              (-0.25, 1.32, 0.40), (1.32, 1.45, 0.62), (1.45, 1.66, 0.36), (1.66, 2.0, 0.26), (2.0, 2.33, 0.16)])
    parts.append(Part('centre_wheel', m, (*D.CENTRE, 0), drive=('escape', ratio['centre'], 0.0)))

    # ---------------- third
    th = t['third']
    m = Mesh()
    phase = mesh_phase(D.CENTRE, c['teeth'], 0.0, D.THIRD, th['pinion'], D.SENSE['third'])
    pinion_leaves(m, th['pinion'], c['module'], *Z['third_pinion'], phase=phase)
    out = gears.cycloidal_wheel(th['teeth'], th['module'], t['fourth']['pinion'])
    win = spoked_blank(th['teeth'] * th['module'] / 2 - 1.45 * th['module'], 0.62, 0.34, 5, 0.32, 0.2, taper=0.25)
    wheel(m, out, *Z['third_wheel'], windows=win, finishes=GOLD)
    arbor(m, [(-0.42, -0.12, 0.085), (-0.12, 0.44, 0.24), (0.44, 0.55, 0.46), (0.55, 0.72, 0.28),
              (0.72, 1.30, 0.24), (1.30, 1.75, 0.30), (1.75, 1.96, 0.22), (1.96, 2.30, 0.085)])
    parts.append(Part('third_wheel', m, (*D.THIRD, 0), drive=('escape', ratio['third'], 0.0)))

    # ---------------- fourth (seconds)
    f = t['fourth']
    m = Mesh()
    phase = mesh_phase(D.THIRD, th['teeth'], 0.0, D.FOURTH, f['pinion'], D.SENSE['fourth'])
    pinion_leaves(m, f['pinion'], th['module'], *Z['fourth_pinion'], phase=phase)
    out = gears.cycloidal_wheel(f['teeth'], f['module'], t['escape']['pinion'])
    win = spoked_blank(f['teeth'] * f['module'] / 2 - 1.45 * f['module'], 0.52, 0.30, 5, 0.27, 0.2, taper=0.25)
    wheel(m, out, *Z['fourth_wheel'], windows=win, finishes=GOLD, bevel=0.025)
    arbor(m, [(-2.75, -1.40, 0.07), (-1.40, -0.10, 0.075), (-0.10, 0.40, 0.20), (0.40, 0.85, 0.27),
              (0.85, 1.00, 0.36), (1.00, 1.16, 0.24), (1.16, 1.96, 0.19), (1.96, 2.30, 0.075)])
    parts.append(Part('fourth_wheel', m, (*D.FOURTH, 0), drive=('escape', ratio['fourth'], 0.0)))
    return parts, ratio


def escape_pinion_phase(ratio):
    """Offset of the escape pinion on its arbor so that it meshes the fourth wheel at reference."""
    t = D.TRAIN
    return mesh_phase(D.FOURTH, t['fourth']['teeth'], 0.0, D.ESCAPE, t['escape']['pinion'], D.SENSE['escape'])
