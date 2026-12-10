"""Build every part of the watch and write the packed geometry.

Writes generated/film/watch.bin (vertex and index data), generated/film/parts.json (nodes,
buffers, geometry table, drives) and copies the shaders and fonts next to them, so that
generated/film/ is a self-contained scene directory.
"""
import json
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
from watch import design as D, movement, parts_power, springs
from watch.scenegen import GeometryStore

OUT = ROOT / 'generated' / 'film'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts, info = movement.build_parts()
    store = GeometryStore(OUT / 'watch.bin')
    records = []
    for part in parts:
        finishes = store.add(part.name, part.mesh, part.attributes)
        lo, hi = part.mesh.bounds()
        records.append(dict(name=part.name, pivot=[float(v) for v in part.pivot], drive=part.drive, axis=part.axis,
                            group=part.group, parent=part.parent, slide=part.slide, finishes=[str(f) for f in finishes],
                            triangles=int(part.mesh.triangle_count()),
                            bounds=[[float(v) for v in lo], [float(v) for v in hi]]))
    store.close()
    phases, lift = parts_power.click_kinematics(info['click'], 240)
    spring_mats, part_mats = movement.spring_materials(info)
    meta = dict(
        parts=records, buffers=store.buffers, geometry=store.geometry,
        spring_materials=spring_mats, part_materials=part_mats,
        click=dict(phases=phases.tolist(), lift=lift.tolist(), tail_radius=info['click']['tail_radius'],
                   pivot=[float(v) for v in info['click']['pivot']]),
        mainspring_ref=float(info['mainspring_ref']),
        hairspring=dict(length_mm=info['hairspring']['length_mm'], fit_error_mm=info['hairspring']['fit_error_mm']),
        regulator={k: [float(x) for x in v] for k, v in info['regulator'].items()},
    )
    json.dump(meta, open(OUT / 'parts.json', 'w'))
    (OUT / 'shaders').mkdir(exist_ok=True)
    for f in (ROOT / 'scene' / 'shaders').glob('*.slang'):
        shutil.copy(f, OUT / 'shaders' / f.name)
    # finish_bend.slang: the finish program with a displacement stage that flexes the pawl
    # lever's two arms. Each vertex carries (direction * arm length, fraction along the arm).
    src = (ROOT / 'scene' / 'shaders' / 'finish.slang').read_text()
    marker = 'struct Inputs {'
    assert marker in src
    src = src.replace(marker, marker + '\n    float bend = 0.0;           // opening of the arms, radians\n    Attribute<float3> bend_data;', 1)
    src += '''
float3 displace(DisplacementContext ctx, Inputs inputs) {
    float3 d = read_attribute(inputs.bend_data, ctx);
    float u = d.z;
    float shape = 0.5 * u * u * (3.0 - u);          // cantilever: the tip turns as if hinged at the pin
    return float3(d.xy * (inputs.bend * shape), 0.0);
}
'''
    (OUT / 'shaders' / 'finish_bend.slang').write_text(src)
    for f in (ROOT / 'assets' / 'hdri').glob('*'):
        shutil.copy(f, OUT / f.name)
    total = sum(r['triangles'] for r in records)
    print(f'{len(records)} parts, {total} triangles, {store.offset / 1e6:.1f} MB -> {OUT}')
    print('hairspring fit error (mm):', info['hairspring']['fit_error_mm'])


if __name__ == '__main__':
    main()
