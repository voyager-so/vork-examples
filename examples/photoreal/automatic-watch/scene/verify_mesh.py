"""Check that meshing teeth never overlap: sweep each wheel/pinion pair through two tooth pitches.

Prints, per pair, the largest overlap area (mm^2) and the smallest gap (mm) between the
outlines; a correct mesh has zero overlap and a small positive gap on the idle flank.
"""
import pathlib
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely import affinity

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from watch import design as D, gears
from watch.parts_train import mesh_phase

TAU = 2 * np.pi


def sweep(name, wheel, wheel_pos, wheel_teeth, pinion, pinion_pos, leaves, sense_pinion, steps=48, backlash=None):
    phase = mesh_phase(wheel_pos, wheel_teeth, 0.0, pinion_pos, leaves, sense_pinion, backlash)
    worst, gap = 0.0, 1e9
    w0, p0 = Polygon(wheel), Polygon(pinion)
    for a in np.linspace(0, 2 * TAU / wheel_teeth, steps):
        wa = -sense_pinion * a                         # wheel turns opposite to the pinion
        pa = phase + sense_pinion * a * wheel_teeth / leaves
        w = affinity.translate(affinity.rotate(w0, wa, origin=(0, 0), use_radians=True), *wheel_pos)
        p = affinity.translate(affinity.rotate(p0, pa, origin=(0, 0), use_radians=True), *pinion_pos)
        worst = max(worst, w.intersection(p).area)
        gap = min(gap, w.distance(p))
    print(f'{name:28s} max overlap {worst:.6f} mm^2   min gap {gap * 1000:6.1f} um')
    return worst


def main():
    t = D.TRAIN
    pairs = [
        ('barrel -> centre pinion', gears.cycloidal_wheel(t['barrel']['teeth'], t['barrel']['module'], t['centre']['pinion']), D.BARREL,
         t['barrel']['teeth'], gears.pinion(t['centre']['pinion'], t['barrel']['module']), D.CENTRE, t['centre']['pinion'], D.SENSE['centre']),
        ('centre wheel -> third pinion', gears.cycloidal_wheel(t['centre']['teeth'], t['centre']['module'], t['third']['pinion']), D.CENTRE,
         t['centre']['teeth'], gears.pinion(t['third']['pinion'], t['centre']['module']), D.THIRD, t['third']['pinion'], D.SENSE['third']),
        ('third wheel -> fourth pinion', gears.cycloidal_wheel(t['third']['teeth'], t['third']['module'], t['fourth']['pinion']), D.THIRD,
         t['third']['teeth'], gears.pinion(t['fourth']['pinion'], t['third']['module']), D.FOURTH, t['fourth']['pinion'], D.SENSE['fourth']),
        ('fourth wheel -> escape pinion', gears.cycloidal_wheel(t['fourth']['teeth'], t['fourth']['module'], t['escape']['pinion']), D.FOURTH,
         t['fourth']['teeth'], gears.pinion(t['escape']['pinion'], t['fourth']['module']), D.ESCAPE, t['escape']['pinion'], D.SENSE['escape']),
    ]
    bad = 0
    for p in pairs:
        bad += sweep(*p) > 1e-5
    w = D.WINDING
    bad += sweep('ratchet -> crown wheel', gears.spur_wheel(w['ratchet'], w['module']), D.BARREL, w['ratchet'],
                 gears.spur_wheel(w['crown_wheel'], w['module']), D.CROWN_WHEEL, w['crown_wheel'], +1, backlash=0.0) > 1e-5
    r = D.train_ratios()
    print('turns per hour:', {k: round(v, 6) for k, v in r.items()})
    assert abs(r['beats_per_hour'] - 28800) < 1e-9 and abs(r['fourth'] - 60) < 1e-12 and abs(r['hour_hand'] - 1 / 12) < 1e-12
    print('ratios exact: 28800 beats/h, fourth wheel 1 turn/min, hour hand 1 turn/12 h;', 'tooth overlap in', bad, 'pairs')


if __name__ == '__main__':
    main()
