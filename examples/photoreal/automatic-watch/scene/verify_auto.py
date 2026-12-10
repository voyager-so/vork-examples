"""Check the automatic winding module and write generated/auto.json.

1. Gear pairs of the winding train: tooth overlap over two pitches (must be zero).
2. The pawl lever against the pawl wheel: the lever's real outline is posed from the solved
   kinematics for two turns of the rotor in each direction, and its overlap with the wheel's
   outline is measured (must be zero apart from the claw corners touching the faces).
3. What each claw does: over which part of a turn it bears, teeth advanced, recoil.
4. The numbers behind the script: rotor turns per barrel-arbor turn, turns to full wind,
   power reserve, rotor torque against the torque winding needs.
Also draws generated/debug/lever_poses.png.
"""
import json
import pathlib
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
from watch import design as D, gears, auto, parts_auto
import verify_mesh

TAU = 2 * np.pi


def lever_outline(shape, g, P, body, bend):
    """The lever's outline in the movement frame for a solved pose (arms turned about the pin)."""
    root = D.AUTO['cam_radius'] + 0.36
    far = shape.bounds[2] + 1
    upper = Polygon([(root, 0), (far, 0), (far, 5), (root, 5)])
    lower = Polygon([(root, 0), (far, 0), (far, -5), (root, -5)])
    pieces = [shape.difference(upper).difference(lower),
              affinity.rotate(shape.intersection(upper), bend, origin=(0, 0), use_radians=True),
              affinity.rotate(shape.intersection(lower), -bend, origin=(0, 0), use_radians=True)]
    out = []
    for piece in pieces:
        piece = affinity.rotate(piece, g['base'] + body, origin=(0, 0), use_radians=True)
        out.append(affinity.translate(piece, *P))
    return out


def main():
    out = {}
    a, w = D.AUTO, D.WINDING
    print('winding train gear pairs')
    bad = 0
    bad += verify_mesh.sweep('rotor gear -> eccentric wheel', gears.involute_wheel(a['rotor_gear'], a['module_a']), D.CENTRE, a['rotor_gear'],
                             gears.involute_wheel(a['eccentric_wheel'], a['module_a']), D.ECCENTRIC, a['eccentric_wheel'], -1, backlash=0.0) > 1e-6
    bad += verify_mesh.sweep('pawl pinion -> reduction wheel', gears.involute_wheel(a['reduction_wheel'], a['module_b']), D.REDUCTION, a['reduction_wheel'],
                             gears.involute_wheel(a['pawl_pinion'], a['module_b']), D.PAWL, a['pawl_pinion'], -1, backlash=0.0) > 1e-6
    bad += verify_mesh.sweep('reduction pinion -> ratchet', gears.spur_wheel(w['ratchet'], w['module']), D.BARREL, w['ratchet'],
                             gears.spur_wheel(a['reduction_pinion'], w['module'], thickness=0.38), D.REDUCTION, a['reduction_pinion'], +1, backlash=0.0) > 1e-6
    out['gear_pairs_with_overlap'] = int(bad)

    lever = auto.Lever(ROOT)
    g = lever.g
    shape, corners, _ = parts_auto.lever_shape()
    wheel = Polygon(gears.saw_wheel(g['teeth'], g['r1'], g['r0'] and g['r1'] - g['r0'], sense=g['sense']))
    e = a['eccentricity']
    worst, poses = 0.0, []
    for name, sgn in (('rotor clockwise', +1.0), ('rotor counter-clockwise', -1.0)):
        # the eccentric wheel turns against the rotor
        phi = sgn * np.linspace(0, 3 * TAU, 3 * 720 + 1)
        r = lever.run(phi)
        for i in range(720, len(phi), 6):
            P = D.ECCENTRIC + e * np.array([np.cos(phi[i]), np.sin(phi[i])])
            pieces = lever_outline(shape, g, P, r['body'][i], r['bend'][i])
            wh = affinity.translate(affinity.rotate(wheel, r['pawl'][i], origin=(0, 0), use_radians=True), *D.PAWL)
            area = sum(p.intersection(wh).area for p in pieces)
            worst = max(worst, area)
            if sgn > 0 and (i - 720) % 90 == 0 and i < 1440:
                poses.append((pieces, wh, phi[i], r['bearing'][i]))
        teeth = r['advance'] / g['pitch']
        turn = slice(1440, 2161)
        bearing = r['bearing'][turn]
        print(f"{name}: {teeth[2160] - teeth[1440]:.3f} teeth per turn; pull claw bears {np.mean(bearing & (1 << g['roles']['pull']) > 0) * 360:.0f} deg, "
              f"push claw {np.mean(bearing & (1 << g['roles']['push']) > 0) * 360:.0f} deg of the turn")
    print(f'lever against pawl wheel: largest overlap {worst:.6f} mm^2 over both directions')
    out['lever_wheel_overlap_mm2'] = worst
    draw(poses, ROOT / 'generated' / 'debug' / 'lever_poses.png')

    s = auto.summary(ROOT)
    out.update(s)
    d = s['directions']
    print(f"teeth per rotor turn: {d['clockwise']['teeth_per_rotor_turn']:.3f} and {d['counter-clockwise']['teeth_per_rotor_turn']:.3f} "
          f"(smooth-wheel limit {s['lever']['ideal_teeth_per_turn']:.2f}); largest recoil {max(v['largest_recoil_teeth'] for v in d.values()):.2f} tooth")
    print(f"rotor turns per barrel-arbor turn {s['rotor_turns_per_arbor_turn']:.1f}; mainspring develops {s['mainspring_turns']:.2f} turns = "
          f"{s['power_reserve_h']:.1f} h; rotor turns from empty to full {s['rotor_turns_to_full']:.0f}; to replace a day's running {s['rotor_turns_per_day_of_running']:.0f}")
    p = s['rotor']
    print(f"rotor {p['mass']:.2f} g, unbalance {p['unbalance']:.1f} g mm = {p['torque_uNm']:.0f} uN m; winding against a full spring needs "
          f"{s['mean_rotor_torque_needed_uNm']:.0f} uN m on average at 50 % efficiency")
    out['wear'] = wear(lever, s)
    json.dump(out, open(ROOT / 'generated' / 'auto.json', 'w'), indent=1, default=float)
    assert bad == 0 and worst < 2e-4, 'interference in the winding module'


def wear(lever, summary):
    """How fast an arm swinging at the wearer's side winds the watch.

    The watch hangs crown-down on a 0.62 m arm that swings in the plane of the movement. The
    rotor's equation of motion is integrated under gravity and the wrist's own acceleration,
    with the mainspring's torque reflected through the winding train as its load, and the
    solved rotor angle is put through the lever to count teeth.
    """
    from watch import cine
    import shots
    chain = auto.winding_chain()
    g = lever.g
    tooth = TAU / D.AUTO['eccentric_wheel']
    phi0 = np.round(shots.PHI0 / tooth) * tooth
    run_per_hour = 1.0 / summary['hours_per_barrel_turn']
    rows = []
    print('winding from an arm swinging at the side (rotor dynamics, 40 s each):')
    for amp, hz in ((15.0, 0.9), (22.0, 0.9), (30.0, 0.95), (40.0, 1.0)):
        for torque in (2.0e-3, 4.5e-3):
            pose = cine.arm_pose(lambda s_, amp=amp, hz=hz: np.radians(amp) * np.sin(TAU * hz * np.asarray(s_)))
            fn = cine.rotor_on(pose, gravity_deg=180.0, settle=3.0, wound_torque=torque)
            t = np.arange(0, 40.0, 1 / 960.0)
            th = fn(t)
            r = lever.run(phi0 - th)
            turns_h = r['advance'][-1] / g['pitch'] / g['teeth'] * abs(chain['ratchet']) / 40.0 * 3600.0
            net = turns_h - run_per_hour
            hours = summary['mainspring_turns'] / net if net > 0.05 else float('inf')
            rows.append(dict(swing_deg=amp, hz=hz, spring_torque_Nmm=torque * 1e3, rotor_range_deg=float(np.degrees(th.max() - th.min())),
                             arbor_turns_per_hour=float(turns_h), hours_to_full=float(hours)))
            print(f'  +-{amp:.0f} deg at {hz} Hz against {torque * 1e3:.1f} N mm: rotor swings {rows[-1]["rotor_range_deg"]:.0f} deg, '
                  f'{turns_h:.2f} arbor turns an hour' + (f', full from empty in {hours:.1f} h' if np.isfinite(hours) else ', does not wind'))
    return rows


def draw(poses, path):
    from PIL import Image, ImageDraw
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(poses)
    cell, scale = 900, 105.0
    im = Image.new('RGB', (cell * 4, cell * ((n + 3) // 4)), (16, 16, 18))
    d = ImageDraw.Draw(im)
    c0 = (D.ECCENTRIC + D.PAWL) / 2
    for k, (pieces, wh, phi, flags) in enumerate(poses):
        ox, oy = (k % 4) * cell + cell / 2, (k // 4) * cell + cell / 2

        def poly(shape, fill, outline):
            for q in getattr(shape, 'geoms', [shape]):
                pts = [(ox + (x - c0[0]) * scale, oy - (y - c0[1]) * scale) for x, y in q.exterior.coords]
                d.polygon(pts, fill=fill, outline=outline)
                for ring in q.interiors:
                    d.polygon([(ox + (x - c0[0]) * scale, oy - (y - c0[1]) * scale) for x, y in ring.coords], fill=(16, 16, 18), outline=outline)
        poly(wh, (70, 74, 84), (190, 190, 200))
        for p in pieces:
            poly(p, (120, 96, 50), (240, 200, 110))
        d.text((ox - cell / 2 + 12, oy - cell / 2 + 10), f'eccentric {np.degrees(phi) % 360:5.1f} deg  bearing {flags}', fill=(230, 230, 230))
    im.save(path)
    print('wrote', path)


if __name__ == '__main__':
    main()
