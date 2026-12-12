"""Repetition set by the 24 ft casting and 72 ft projection span of the guide."""

from math import pi, cos, sin, atan2, hypot, sqrt
from random import Random
from collections import defaultdict
import numpy as np


def structure(obj, mat, G, buffers, p, B, R, H, q):
    r = Random(185407)
    F = 0.3048
    first = 23 * F
    top = 63 * F
    projection = 8 * F
    mat("putty", [0.48, 0.435, 0.34], specular_roughness=0.64)
    mat("redlead", [0.31, 0.043, 0.021], specular_roughness=0.57)
    mat("zinc", [0.173, 0.22, 0.239], base_metalness=0.53, specular_roughness=0.49)
    mat("bluepaint", [0.115, 0.262, 0.37], specular_roughness=0.46)
    mat("joint", [0.034, 0.037, 0.033], specular_roughness=0.68)
    # Parts repeated within each bay. Create triangles once per part, with independent pane finishes.
    parts = defaultdict(list)

    def sheet(material, a, b, c, d):
        parts[material].extend([a, b, c, d])

    def prism(material, a, b, c, d, offset):
        pts = np.array([a, b, c, d])
        high = pts + offset
        sheet(material, *pts)
        sheet(material, *high[::-1])
        for j in range(4):
            sheet(material, pts[j], high[j], high[j - 1], pts[j - 1])

    def box(material, x, y, z, dx, dy, dz):
        a, b = x - dx / 2, x + dx / 2
        c, d = y - dy / 2, y + dy / 2
        f = z - dz / 2
        prism(material, [a, c, f], [b, c, f], [b, d, f], [a, d, f], [0, 0, dz])

    with (p / "palace.bin").open("wb") as f:

        def emit(prefix):
            names = []
            for m, rows in parts.items():
                name = prefix + m
                pos = np.array(rows, dtype="<f4")
                index = (
                    (
                        np.arange(len(rows) // 4)[:, None] * 4
                        + np.array([0, 1, 2, 0, 2, 3])
                    )
                    .astype("<u4")
                    .ravel()
                )
                uv = np.tile(
                    [[0, 0], [1, 0], [1, 1], [0, 1]], (len(rows) // 4, 1)
                ).astype("<f4")
                for suffix, kind, values in [
                    ("p", "vec3", pos),
                    ("t", "vec2", uv),
                    ("i", "u32", index),
                ]:
                    buffers[name + suffix] = dict(
                        file="palace.bin", type=kind, offset=f.tell(), count=len(values)
                    )
                    values.tofile(f)
                G[name] = dict(
                    attributes=dict(POSITION=name + "p", TEXCOORD_0=name + "t"),
                    indices=name + "i",
                )
                names.append((m, name))
            parts.clear()
            return names

        def place(names, x, y, z, rot=None, scale=(1, 1, 1)):
            for m, g in names:
                obj(
                    m, (x, y, z), scale, g, rot, visible_shadow=not m.startswith("pane")
                )

        for i in range(8):
            transmission = [0.998, 0.995, 0.99, 0.979, 0.956, 0.921, 0.88, 0.81][i]
            mat(
                "pane" + str(i),
                [0.39, 0.375, 0.31],
                transmission_weight=transmission,
                transmission_color=[
                    0.988 - i * 0.004,
                    0.997 - i * 0.003,
                    0.998 - i * 0.005,
                ],
                specular_roughness=0.028 + i * 0.016,
                geometry_thin_walled=True,
            )

        def pane():
            return "pane" + str(
                r.choices(range(8), weights=[11, 24, 26, 22, 10, 4, 2, 1])[0]
            )

        # A gutter and its two inclined faces. The glazing area and total laid lengths
        # in the guide imply an average strip around 0.26 m by 1.31 m.
        rib = R + 0.59
        for i in range(28):
            a = i * pi / 28
            b = (i + 1) * pi / 28

            def arch(t, z, h=0):
                rad = rib + h
                return (rad * cos(t), H + rad * sin(t), z)

            for j in range(28):
                z = -B * j / 28
                z1 = -B * (j + 1) / 28
                h = 0.245 if i % 2 else 0
                h1 = 0.245 - h
                sheet(
                    pane(),
                    arch(a, z, h),
                    arch(b, z, h1),
                    arch(b, z1, h1),
                    arch(a, z1, h),
                )
                prism(
                    "putty",
                    arch(a, z, h),
                    arch(b, z, h1),
                    arch(b, z, h1 + 0.031),
                    arch(a, z, h + 0.031),
                    [0, 0, -0.021],
                )
            prism(
                "zinc" if not i % 2 else "putty",
                arch(a, 0, h - 0.05),
                arch(a, -B, h - 0.05),
                arch(a, -B, h + 0.017),
                arch(a, 0, h + 0.017),
                [-0.058 * sin(a), 0.058 * cos(a), 0],
            )
        roof = emit("vault")
        # Side wall sashes and clerestory roof slopes over both galleries.
        for i in range(28):
            z = -B * i / 28
            zz = -B * (i + 1) / 28
            x = R + B
            for j in range(6):
                y = first + 1.26 * j
                sheet(
                    pane(), (x, y, z), (x, y + 1.26, z), (x, y + 1.26, zz), (x, y, zz)
                )
            box("putty", x, first + 3.78, z, 0.049, 7.56, 0.024)
            for j in range(6):
                x1 = R + B - j * B / 6
                x2 = x1 - B / 6
                y1 = first + 7.56 + j * 0.76 + 0.24 * (j % 2)
                y2 = first + 7.56 + (j + 1) * 0.76 + 0.24 * ((j + 1) % 2)
                sheet(pane(), (x1, y1, z), (x2, y2, z), (x2, y2, zz), (x1, y1, zz))
                prism(
                    "putty",
                    (x1, y1, z),
                    (x2, y2, z),
                    (x2, y2 + 0.04, z),
                    (x1, y1 + 0.04, z),
                    (0, 0, -0.024),
                )
        for j in range(7):
            box("bluepaint", R + B, first + j * 1.26, -B / 2, 0.065, 0.058, B)
            box(
                "zinc",
                R + B - j * B / 6,
                first + 7.56 + j * 0.76 + 0.24 * (j % 2),
                -B / 2,
                0.096,
                0.102,
                B,
            )
        sides = emit("clerestory")
        for y, w in [(first, B), (top, projection)]:
            box("stone", R + w / 2, y, -B / 2, w, 0.103, B)
            for j in range(12):
                box("bluepaint", R + w / 2, y - 0.135, -j * B / 12, w, 0.17, 0.063)
            for j in range(3):
                box("iron", R + w * j / 3, y - 0.31, -B / 2, 0.09, 0.23, B)
            for dy in (0.04, 0.24, 0.86, 1.06):
                box("iron" if dy < 1 else "umber", R, y + dy, -B / 2, 0.068, 0.054, B)
            for j in range(44):
                box("putty", R, y + 0.54, -j * B / 44, 0.023, 1, 0.023)
            for j in range(8):
                box("iron", R, y + 0.56, -j * B / 8, 0.066, 1.13, 0.066)
        # Turned slats in the ventilation strip
        for j in range(9):
            y = H - j * 0.088
            prism(
                "zinc",
                (R, y, 0),
                (R, y, -B),
                (R + 0.13, y - 0.082, -B),
                (R + 0.13, y - 0.082, 0),
                [0.005, 0.008, 0],
            )
        gallery = emit("gallery")
        # Paired casting flanges, diagonal flats and circular fasteners.
        for j in range(12):
            z = -j * B / 12
            z1 = z - B / 12
            a, b = (0, 0.86) if j % 2 else (0.86, 0)
            for x in (-0.048, 0.048):
                prism(
                    "bluepaint",
                    (x, a, z),
                    (x, b, z1),
                    (x, b + 0.075, z1),
                    (x, a + 0.075, z),
                    [0.027, 0, 0],
                )
                for k in range(2):
                    box("putty", x, a + 0.044, z + k * 0.061, 0.064, 0.047, 0.042)
        for y in (0, 0.94):
            box("bluepaint", 0, y, -B / 2, 0.165, 0.068, B)
            box("iron", 0, y, -B / 2, 0.12, 0.144, B)
        truss = emit("trellis")
        for j in range(15):
            z = 14 - B * j
            place(roof, 0, 0, z)
            for side in (-1, 1):
                place(sides, 0, 0, z, scale=(side, 1, 1))
                place(gallery, 0, 0, z, scale=(side, 1, 1))
                for y in (first - 0.98, top - 0.98, H - 0.78):
                    place(truss, side * R, y, z)
                x = side * R
                obj("iron", (x, H / 2, z), (0.274, H, 0.274), "c")
                obj("bluepaint", (side * (R + B), 7.3, z), (0.198, 14.6, 0.198), "c")
                for y in (first, top, H):
                    for dy, d, w in [
                        (-0.97, 0.37, 0.076),
                        (-0.1, 0.41, 0.104),
                        (-0.21, 0.36, 0.044),
                        (0.06, 0.387, 0.12),
                    ]:
                        obj("putty", (x, y + dy, z), (d, w, d), "c")
                if j % 3 == 1:
                    xp = side * (R - projection)
                    place(truss, xp, first - 0.98, z)
                    for dz in (0, -B):
                        obj(
                            "bluepaint",
                            (xp, first / 2, z + dz),
                            (0.31, first, 0.31),
                            "c",
                        )
                        obj("iron", (xp, 0.27, z + dz), (0.47, 0.54, 0.47), "c")
                        for h in (0.58, 0.73, first - 0.94, first - 0.21, first - 0.07):
                            obj("putty", (xp, h, z + dz), (0.425, 0.074, 0.425), "c")
                        place(
                            truss,
                            x,
                            first - 0.98,
                            z + dz,
                            q(side * pi / 2, 1),
                            (1, 1, 1 / 3),
                        )
                    obj(
                        "stone",
                        ((x + xp) / 2, first, z - B / 2),
                        (projection, 0.105, B),
                    )
                    for i in range(36):
                        obj(
                            "iron",
                            (xp, first + 0.54, z - B * i / 36),
                            (0.034, 1.08, 0.034),
                        )
                    obj("umber", (xp, first + 1.08, z - B / 2), (0.085, 0.073, B))
                for y in (first, top):
                    for direction in (-1, 1):
                        obj(
                            "bluepaint",
                            (x, y - 1.46, z + 0.49 * direction),
                            (0.096, 1.53, 0.095),
                            "b",
                            q(direction * 0.71, 0),
                        )
    # Narrow helical staircase up from the lower gallery. Locations are an inference.
    for side, z in [(-1, -10), (1, -31), (-1, -69)]:
        x = side * (R + 1.37)
        obj("iron", (x, (top + first) / 2, z), (0.2, top - first, 0.2), "c")
        for j in range(72):
            t = 2 * pi * j / 22
            y = first + (top - first) * j / 72
            obj(
                "bluepaint",
                (x + 0.63 * cos(t), y, z + 0.63 * sin(t)),
                (1.22, 0.065, 0.32),
                "b",
                q(-t, 1),
            )
            obj(
                "iron",
                (x + 1.19 * cos(t), y + 0.47, z + 1.19 * sin(t)),
                (0.032, 0.98, 0.032),
                "c",
            )
            obj(
                "umber",
                (x + 1.19 * cos(t), y + 0.97, z + 1.19 * sin(t)),
                (0.055, 0.064, 0.38),
                "b",
                q(-t, 1),
            )
