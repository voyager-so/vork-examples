"""Combine separately authored botanical specimens into asymmetric, layered beds."""

from random import Random
from pathlib import Path
import json
from math import sin, cos, pi


def beds(p, N, q, obj):
    root = p / "objects"
    rng = Random(1719)
    variants = {}
    for species in [
        "anthurium_botany_01",
        "calathea_orbifolia_01",
        "pachira_aquatica_01",
        "shrub_02",
        "searsia_lucida",
        "periwinkle_plant",
        "shrub_04",
        "fern_02",
    ]:
        source = json.loads((root / (species + ".gltf")).read_bytes())
        variants[species] = []
        count = 4 if species == "pachira_aquatica_01" else len(source["nodes"])
        for j in range(count):
            ids = [j, j + 4] if species == "pachira_aquatica_01" else [j]
            source["scenes"][0]["nodes"] = ids
            for index in ids:
                source["nodes"][index]["translation"] = [0, 0, 0]
            name = species + str(j) + ".gltf"
            (root / name).write_text(json.dumps(source))
            variants[species].append(name)

    def plant(k, x, y, z, s):
        N.append(
            dict(
                type="asset",
                file="objects/" + rng.choice(variants[k]),
                translation=[x, y, z],
                scale=[s, s * rng.uniform(0.85, 1.16), s],
                rotation=q(rng.uniform(-pi, pi), 1),
            )
        )

    for side in [-1, 1]:
        # An irregular fringe of annuals, then large leaves, then understory.
        obj("umber", (side * 8.98, 0.084, -42), (3.66, 0.164, 111))
        for i in range(60):
            z = 8 - i * 0.885 + rng.uniform(-0.29, 0.29)
            s = rng.uniform(0.95, 1.86)
            k = rng.choice(["anthurium_botany_01", "calathea_orbifolia_01", "fern_02"])
            plant(k, side * rng.uniform(7.35, 8), 0.16, z, s)
            for _ in range(2):
                plant(
                    rng.choice(["periwinkle_plant", "shrub_04"]),
                    side * rng.uniform(7.16, 7.48),
                    0.15,
                    z + rng.uniform(-0.55, 0.55),
                    rng.uniform(1.14, 2.29),
                )
        for i in range(39):
            z = 8 - 2.6 * i + rng.uniform(-0.65, 0.65)
            x = side * rng.uniform(8.1, 9.74)
            key = rng.choice(["searsia_lucida", "shrub_02", "pachira_aquatica_01"])
            plant(key, x, 0.14, z, rng.uniform(1.38, 2.61))
        # Ferns growing into the palms at the back.
        for i in range(37):
            plant(
                "fern_02",
                side * rng.uniform(8.1, 10.4),
                0.16,
                7 - i * 1.34,
                rng.uniform(1.48, 3.1),
            )
        # Specimen trees break the gallery line. No uniform row.
        for i in range(9):
            z = rng.uniform(-89, 4)
            plant(
                "pachira_aquatica_01",
                side * rng.uniform(8.9, 9.6),
                0.17,
                z,
                rng.uniform(3.3, 5.4),
            )
    # Fern baskets inset into the pool planting.
    for i in range(13):
        a = rng.uniform(0.8, 2.2)
        obj(
            "umber",
            (2.79 * cos(a), 0.238, -19 - 2.79 * sin(a)),
            (0.45, 0.22, 0.45),
            "c",
        )
        plant(
            "fern_02", 2.79 * cos(a), 0.31, -19 - 2.79 * sin(a), rng.uniform(0.45, 0.92)
        )
    # Layer the distant courts with shrubs, paired specimen trees and blossoms.
    for side in (-1,1):
        for j in range(32):
            x=side*rng.uniform(6.1,9.7)
            z=-95-rng.uniform(0,2.8)-j*3.45
            plant(rng.choice(['pachira_aquatica_01','searsia_lucida','shrub_04']),x,0,z,rng.uniform(2,5.7))
        for j in range(11):
            x=side*rng.uniform(7.37,7.95)
            z=rng.uniform(-52,4)
            h=rng.uniform(.9,1.86)
            plant('shrub_02',x,.16,z,h)
            for _ in range(9):
                a=rng.uniform(-pi,pi)
                b=rng.uniform(.25,1.34)
                point=[x+.29*h*cos(a)*cos(b),.18+h*(.52+.32*sin(b)),z+.32*h*sin(a)*cos(b)]
                obj(rng.choice(['cream','claret','ochre']),point,[.065,.046,.064],'s')
        # Palms and broad leaves along the projection fronts.
        for j in range(5):
            z=14-(1+3*j+.62)*7.3152
            for k in range(4):
                x=side*(8.97+.23*k)
                obj('umber',(x,7.265,z+k*.32),(.38,.4,.38),'c')
                plant(rng.choice(['fern_02','calathea_orbifolia_01']),x,7.449,z+k*.32,rng.uniform(.57,1.42))
