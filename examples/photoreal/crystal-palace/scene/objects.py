import shutil, json
from math import sin, cos


def arrange(p, N, obj, q):
    d = p / "objects"
    shutil.copytree("assets/objects", d, dirs_exist_ok=True)
    fern = json.loads((d / "fern_02.gltf").read_text())
    for j in range(4):
        fern["scenes"][0]["nodes"] = [j]
        fern["nodes"][j]["translation"] = [0, 0, 0]
        (d / f"fern{j}.gltf").write_text(json.dumps(fern))

    def asset(name, x, y, z, s, angle):
        N.append(
            dict(
                type="asset",
                file=f"objects/{name}.gltf",
                translation=[x, y, z],
                rotation=q(angle, 1),
                scale=[s] * 3,
            )
        )

    for x, z, k, s in [
        (-6.05, -3.4, "marble_bust_01", 1.56),
        (6.32, -12.1, "horse_statue_01", 5.9),
        (-6.24, -17.7, "antique_ceramic_vase_01", 2.64),
    ]:
        for y, w, h in [
            (0.13, 1.09, 0.26),
            (0.72, 0.78, 0.92),
            (1.19, 0.89, 0.12),
            (1.29, 1.01, 0.08),
        ]:
            obj("stone", (x, y, z), (w, h, w))
        asset(k, x, 1.33, z, s, 1.15 if x < 0 else -1.36)
    for i in range(32):
        x = (-1) ** i * 6.52
        z = 2.5 - 1.37 * i + 0.25 * cos(i)
        if min(abs(z - v) for v in (-3.4, -12.1, -17.7)) < 1.1:
            continue
        if (5 - z) % 14.63 < 1.5 or (5 - z) % 14.63 > 13:
            continue
        s = 1.3 + 0.37 * sin(i * 42)
        asset("planter_pot_clay", x, 0, z, s, i)
        obj("umber", (x, 0.18 * s, z), (0.222 * s, 0.04, 0.222 * s), "c")
        asset("fern" + str(i % 4), x, 0.183 * s, z, s * 1.23, i * 1.3)
