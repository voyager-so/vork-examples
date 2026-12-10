"""Print and save the design of the movement: train, layout, clearances, mainspring.

Writes generated/design.json. Also sweeps every meshing pair for tooth overlap.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
from watch import design as D, escapement
import verify_mesh


def main():
    out = ROOT / 'generated'
    out.mkdir(exist_ok=True)
    report = D.report()
    report['clearances_mm'] = D.clearances()
    report['escapement'] = escapement.summary(D.escapement_geometry())
    report['train'] = D.TRAIN
    report['motion_work'] = D.MOTION_WORK
    report['winding'] = D.WINDING
    json.dump(report, open(out / 'design.json', 'w'), indent=1, default=float)
    r = report['turns_per_hour']
    print(f"beats per hour {report['beats_per_hour']:.0f}  ({report['frequency_hz']} Hz)")
    print(f"fourth wheel: one turn in {report['fourth_wheel_seconds_per_turn']:.0f} s; barrel: one turn in {1 / r['barrel']:.2f} h")
    ms = report['mainspring']
    print(f"mainspring {ms['length_mm']:.0f} mm, {ms['development_turns']:.2f} turns of development (ideal filling)")
    for k, v in report['clearances_mm'].items():
        print(f'  clearance {k:30s} {v:6.3f} mm')
    verify_mesh.main()


if __name__ == '__main__':
    main()
