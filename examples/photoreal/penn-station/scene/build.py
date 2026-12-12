from pathlib import Path
from lettering import lettering
import numpy as np, random, json
from math import *
from scipy.spatial.transform import Rotation
from collections import defaultdict

r = random.Random(1943)
import os

root = Path(os.environ.get("SCENE_DIR", "generated/flight"))
root.mkdir(parents=True, exist_ok=True)
file = (root / "hall.bin").open("wb")
images = {}
nodes = []
geo = {}
mats = {}
tracks = []
parts = defaultdict(list)


def mat(k, c, rough=0.55, **kw):
    mats[k] = dict(inputs=dict(base_color=c, specular_roughness=rough, **kw))
    return k


iron = mat("steel", [0.056, 0.049, 0.042], 0.39, base_metalness=0.52)
stone = mat("stone", [0.39, 0.31, 0.22])
brass = mat("brass", [0.41, 0.24, 0.085], 0.33, base_metalness=0.76)
glass = mat(
    "glass",
    [0.75, 0.81, 0.84],
    0.07,
    transmission_weight=1,
    geometry_thin_walled=True,
    transmission_color=[0.89, 0.925, 0.93],
)
wood = mat("oak", [0.12, 0.046, 0.018])
lamp = mat("light", [1, 0.8, 0.5], emission_luminance=1.53, emission_color=[1, 0.72, 0.38])
shades = [
    mat(
        "shade" + str(i),
        [0.93, 0.83, 0.68],
        0.28,
        emission_luminance=0.24 + i * 0.186,
        emission_color=[1, 0.76, 0.49],
    )
    for i in range(6)
]


def beam(a, b, w, m=iron, h=None):
    parts[m].append([*a, *b, w, h or w])


def box(x, y, z, w, h, d, m=iron):
    beam((x, y - h / 2, z), (x, y + h / 2, z), w, m, d)


def buf(a, t):
    rec = dict(file=file.name.split("/")[-1], type=t, count=len(a), offset=file.tell())
    np.asarray(a, "<u4" if t.startswith("u") else "<f4").tofile(file)
    return rec


rounded = defaultdict(list)


def turn(x, z, m, *rings):
    theta = np.arange(36) * tau / 36
    v = np.array(
        [
            np.stack([x + w * np.cos(theta), np.full_like(theta, y), z + d * np.sin(theta)], 1)
            for y, w, d in rings
        ]
    )
    for i in range(1, len(v)):
        rounded[m].append(np.stack([v[i - 1], v[i], np.roll(v[i], -1, 0), np.roll(v[i - 1], -1, 0)], 1))
    parts[m]


def flush(prefix):
    ids = []
    for m, rows in parts.items():
        v = np.array(rows).reshape(-1, 8)
        a = v[:, :3]
        b = v[:, 3:6]
        u = b - a

        def unit(x):
            return x / np.linalg.norm(x, axis=1)[:, None]

        d = unit(u)
        axis = np.tile([0.0, 1.0, 0.0], (len(d), 1))
        axis[abs(d[:, 1]) > 0.999] = [0, 0, 1]
        x = unit(np.cross(d, axis)) * v[:, 6:7] / 2
        y = unit(np.cross(d, x)) * v[:, 7:] / 2
        corners = np.stack(
            [p + i * x + j * y for p in [a, b] for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]], 1
        )
        q = corners[
            :, [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        ].reshape(-1, 4, 3)
        if m.startswith("glass"):
            faces = q.reshape(-1, 6, 4, 3)
            area = np.linalg.norm(
                np.cross(faces[:, :, 1] - faces[:, :, 0], faces[:, :, 2] - faces[:, :, 0]), axis=2
            )
            q = faces[np.arange(len(faces)), area.argmax(1)]
        if rounded[m]:
            q = np.concatenate([q, *rounded[m]])
        n = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
        k = prefix + m
        ids.append(k)
        geo[k] = dict(
            attributes=dict(
                POSITION=buf(q.reshape(-1, 3), "vec3"), NORMAL=buf(np.repeat(n, 4, 0), "vec3")
            ),
            indices=buf((np.arange(len(q))[:, None] * 4 + [0, 1, 2, 0, 2, 3]).flatten(), "u32"),
        )
        if not prefix.startswith(("hat", "case")):
            nodes.append(dict(type="mesh", name=k, geometry=k, materials=[m]))
        elif prefix.startswith("hat"):
            geo[prefix] = geo.pop(k)
        if m in textured:
            axis = np.argmax(abs(n), axis=1)
            u = np.where((axis == 0)[:, None], q[:, :, 2], q[:, :, 0])
            v = np.where((axis == 1)[:, None], q[:, :, 2], q[:, :, 1])
            uv = np.stack([u, v], axis=-1) / 1.91
            geo[k]["attributes"]["TEXCOORD_0"] = buf(uv.reshape(-1, 2), "vec2")
    rounded.clear()
    parts.clear()
    return ids


# Floor, stairs and balustrades
tiles = [
    mat("p" + str(i), [c, c * 0.86, c * 0.67], 0.25 + 0.024 * i)
    for i, c in enumerate(np.linspace(0.21, 0.32, 9))
]
import shutil

textured = {}


def texture(k, name, tint):
    f = name + ".jpg"
    shutil.copyfile(Path("assets") / f, root / f)
    images[name] = dict(file=f, wrap_s="repeat", wrap_t="repeat")
    textured[k] = name
    mats[k]["inputs"]["base_color"] = dict(image=name, factor=tint)


texture(wood, "wood_table_worn", [0.57, 0.41, 0.27])
texture(iron, "rusty_metal_02", [0.29, 0.31, 0.35])
texture(stone, "plastered_wall_02", [0.7, 0.61, 0.49])
for i, k in enumerate(tiles):
    a = 0.52 + i * 0.039
    texture(k, "marble_01", [a, 0.89 * a, 0.74 * a])
    if i in [1, 4, 7]:
        mats[k]["inputs"]["specular_roughness"] = 0.279
leather = []
for i in range(7):
    c = 0.24 + 0.12 * i
    key = mat("hide" + str(i), [1, 1, 1])
    texture(key, "brown_leather", [c, 0.68 * c, 0.47 * c])
    leather.append(key)
for i in range(-50, 50):
    for j in range(-80, 80):
        x, z = (i + 0.5) * 0.61, (j + 0.5) * 0.6
        if abs(abs(x) - 14.64) < 4.88 and abs((z + 6) % 12 - 6) < 1.8:
            continue
        k = r.choice(tiles)
        if i in [-16, -15, 14, 15] or (j + 1) % 20 == 0 and abs(i) > 14:
            k = tiles[0]
        box(x, -0.08, z, 0.604, 0.16, 0.594, k)
box(0, -6, 0, 65, 0.3, 100, iron)
for side in [-1, 1]:
    box(side * 30.5, -3, 0, 1, 6.5, 102, iron)
    box(0, -3, side * 50, 64, 6.5, 1, iron)
    for z in range(-36, 37, 12):
        for j in [-1, 1]:
            box(side * 14.64, -3, z + j * 1.82, 9.8, 6, 0.095, iron)
        box(side * 19.6, -3, z, 0.18, 6, 3.6, iron)
for s in [-1, 1]:
    for z in range(-36, 37, 12):
        for i in range(32):
            box(s * (9.91 + i * 0.305), -0.18 * i - 0.1, z, 0.31, 0.2, 3.6, stone)
        for t in [-1, 1]:
            for i in range(33):
                box(s * (9.76 + i * 0.305), 0.55, z + t * 1.8, 0.035, 1.1, 0.035)
            for y in [0.13, 0.92, 1.12]:
                box(s * 14.64, y, z + t * 1.8, 9.85, 0.06, 0.06, brass)
            beam((s * 9.8, 1, z + t * 1.69), (s * 19.4, -4.6, z + t * 1.69), 0.065, brass)
        box(s * 19.5, 0.52, z, 0.12, 1.04, 3.6)


# Groin vaults over a 3 by 5 grid
def rise(x):
    return 8.3 * sqrt(max(0, 1 - (x / 10.01) ** 2))


pane_rng = random.Random(9874)
glazing = [glass] + [
    mat(
        "glass" + str(i),
        [0.41, 0.47, 0.51],
        0.08 + i * 0.021,
        transmission_weight=1,
        geometry_thin_walled=True,
        transmission_color=[a, a * 1.022, a * 1.029],
    )
    for i, a in enumerate([0.616, 0.77, 0.85, 0.91, 0.94, 0.488])
]
soot = mat("soot", [0.071, 0.069, 0.062], 0.71)
for X in [-20, 0, 20]:
    for Z in [-40, -20, 0, 20, 40]:
        for swap in [0, 1]:
            for sign in [-1, 1]:

                def pt(x, z, y=0):
                    return (
                        X + (sign * z if swap else x),
                        16 + rise(x) + y,
                        Z + (x if swap else sign * z),
                    )

                for i in range(-16, 16):
                    a = i * 0.625
                    b = a + 0.625
                    c = max(abs(a), abs(b))
                    if c < 10:
                        pane = (
                            soot
                            if abs(i) > 12 or (swap and sign == -1 and X == -20)
                            else pane_rng.choice(glazing)
                        )
                        rounded[pane].append(
                            np.array([[pt(a, abs(a)), pt(b, abs(b)), pt(b, 10), pt(a, 10)]])
                        )
                        parts[pane]
                        beam(pt(a, c), pt(a, 10), 0.044, iron, 0.083)
                    for j in range(2, 11, 2):
                        if j >= c:
                            beam(pt(a, j), pt(b, j), 0.085 if j < 10 else 0.22)
                    for h in [-0.71, 0]:
                        beam(pt(a, abs(a), h), pt(b, abs(b), h), 0.15)
                    beam(pt(a, abs(a)), pt(b, abs(b), -0.71), 0.063)
                    if sign == 1:
                        beam(pt(a, 10, -0.8), pt(b, 10, -0.8), 0.18)
                        beam(pt(a, 10, -0.8), pt(b, 10), 0.067)
for X in [-30, -10, 10, 30]:
    for z in range(-50, 50):
        box(X, 15.7, z + 0.5, 0.32, 0.15, 1)
        box(X, 14.85, z + 0.5, 0.32, 0.15, 1)
        for j in [-1, 1]:
            beam((X, 15.3 + j * 0.41, z), (X, 15.3 - j * 0.41, z + 1), 0.069)

    for Z in [-50, -30, -10, 10, 30, 50]:
        for i in [-1, 1]:
            for j in [-1, 1]:
                box(X + i * 0.34, 8, Z + j * 0.34, 0.13, 16, 0.13)
                for k in range(20):
                    beam(
                        (X + i * 0.34, k * 0.8, Z + j * 0.34),
                        (X - i * 0.34, k * 0.8 + 0.8, Z + j * 0.34),
                        0.052,
                    )
                    beam(
                        (X + i * 0.34, k * 0.8, Z + j * 0.34),
                        (X + i * 0.34, k * 0.8 + 0.8, Z - j * 0.34),
                        0.052,
                    )
        # Riveted gusset plates at the X-brace connections.
        for idx in range(1, 20):
            y = 0.8 * idx
            for i in [-1, 1]:
                for j in [-1, 1]:
                    box(X + 0.34 * i, y, Z + 0.403 * j, 0.207, 0.264, 0.041)
                    box(X + 0.403 * i, y, Z + 0.34 * j, 0.041, 0.264, 0.207)
                    for h in [-0.071, 0.071]:
                        box(X + 0.34 * i, y + h, Z + 0.434 * j, 0.038, 0.038, 0.034)
                        box(X + 0.434 * i, y + h, Z + 0.34 * j, 0.034, 0.038, 0.038)
        for y, w, h in [(1, 1.1, 2), (2, 1.2, 0.14), (14, 0.94, 0.24), (15.8, 1.3, 0.4)]:
            box(X, y, Z, w, h, w)
        for y in [2.3, 4.8, 7.3, 9.8, 12.3]:
            box(X, y, Z, 0.88, 0.076, 0.88)
        for dx, dz in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            for i in range(12):

                def arc(t):
                    return X + dx * (10 - 10 * cos(t)), 8 + 7 * sin(t), Z + dz * (10 - 10 * cos(t))

                beam(arc(i * pi / 24), arc((i + 1) * pi / 24), 0.17)
                a = np.array(arc(i * pi / 24))
                b = np.array(arc((i + 1) * pi / 24))
                beam(a + [0, 0.52, 0], b + [0, 0.52, 0], 0.091)
                beam(a, b + [0, 0.52, 0], 0.046)
                beam(a + [0, 0.52, 0], b, 0.041)
for s in [-1, 1]:
    for axis in [0, 1]:

        def wall(x, y, w, h, d, m=stone, off=0):
            z = s * ((30 if axis else 50) + off)
            if axis:
                box(z, y, x, d, h, w, m)
            else:
                box(x, y, z, w, h, d, m)

        # Secondary glazing bars and the dark roofline of buildings beyond the screen.
        for u in range(-48, 50, 4):
            wall(u, 16.9, 0.19, 14, 0.32, iron)
            h = r.uniform(11.2, 13.45)
            wall(u, h / 2, 4, h, 0.4, stone, 11)
            for xx in [-1.946, -1.787, 0, 1.797]:
                wall(u + xx, h * 0.5, 0.126, h, 0.962, stone, 10.71)
            for k in range(6):
                wall(u, h - 0.195 * k, 3.988, 0.044, 0.611, iron, 10.859)
            for level in np.arange(10.8, h - 0.8, 2.85):
                for j in [-1, 1]:
                    wall(u + j * 0.86, level, 0.88, 1.68, 0.21, iron, 10.69)
                    wall(u + j * 0.86, level - 0.86, 1.14, 0.14, 0.32, stone, 10.56)
                    wall(u + j * 0.86, level, 0.061, 1.68, 0.29, stone, 10.55)
                    wall(u + j * 0.86, level, 0.95, 0.065, 0.29, stone, 10.55)
            for k in [-0.43, -0.12, 0.17, 0.32]:
                wall(u, h + k, 4, 0.127, 0.851, stone, 10.87)
            if r.random() < 0.14:
                wall(u, h + 0.47, 0.84, 1.7, 0.92, iron, 11.3)
            # Set back the actual terminal parapet behind the steel screen.
            wall(u, 10.67, 4, 0.88, 1.31, stone, 2.08)
            for m in [-1.94, -1.35, -0.77, -0.19, 0.39, 0.97, 1.55]:
                wall(u + m, 11.05, 0.17, 0.83, 0.38, iron, 2.29)
            wall(u, 11.43, 4, 0.126, 0.55, stone, 2.29)
        for x in range(-50, 50):
            wall(x, 5, 1, 10, 0.65)
            for k in range(10):
                wall(x, 0.5 + k, 0.989, 0.987, 0.08, r.choice(tiles), -0.34)
            wall(x, 17, 0.09, 14, 0.19, iron)
            for row in range(7):
                y = 11 + 2 * row
                wall(x, y, 1, 2, 0.04, pane_rng.choice(glazing), 0.2)
                wall(x, y - 0.89, 0.961, 0.069, 0.059, iron, 0.08)
                if pane_rng.random() < 0.23:
                    wall(x, y + 0.38, 0.97, 0.025, 0.054, iron, 0.06)
            if x % 5 == 0:
                wall(x, 5, 0.65, 10, 1.3)
        for y in range(10, 25, 2):
            wall(0, y, 100, 0.16, 0.24, iron)
        # A continuous cornice and intermediate joinery below the glass.
        for y, dy in [(10.52, 0.121), (10.89, 0.047), (11.68, 0.123), (12.17, 0.07)]:
            wall(0, y, 100, dy, 0.36, iron)
        for m in range(-50, 50):
            wall(m + 0.48, 11.1, 0.044, 1.94, 0.46, iron)
        for y in [1, 8, 9.8]:
            wall(0, y, 100, 0.34, 1.1)
        for y in [7.7, 8.32, 9.3, 9.54, 10.15]:
            wall(0, y, 100, 0.12, 1.32)
        for u in range(-50, 50, 5):
            for j in range(20):
                a = j * pi / 20
                wall(u + 2.5 + 2.43 * cos(a), 5.33 + 2.35 * sin(a), 0.42, 0.46, 1.15, r.choice(tiles))
            for j in range(10):
                wall(u + 0.5 * j, 9.04, 0.34, 0.38, 1.13, iron)
        for x in np.arange(-47.5, 50, 5):
            wall(x, 2.7, 3.6, 5.4, 0.1, wood, -0.36)
            for j in range(-2, 3):
                wall(x + j * 0.65, 3.8, 0.55, 2.5, 0.11, iron, -0.45)
for z in range(-36, 37, 12):
    for s in [-1, 1]:
        x = s * 7
        for i in range(7):
            box(x + i * 0.085, 0.48, z, 0.079, 0.08, 4, wood)
        for i in range(5):
            box(x, 0.6 + i * 0.09, z, 0.07, 0.08, 4, wood)
        for j in [-1.8, 0, 1.8]:
            box(x + 0.25, 0.22, z + j, 0.5, 0.44, 0.09)
        if x < 0 and z in (12, 24):
            continue
        # The later survey shows small shaded pendant lamps around the metal wheel.
        box(x, 15, z, 0.03, 18, 0.03)
        for j in range(8):
            a = j * pi / 4
            p = (x + cos(a) * 0.84, 6, z + sin(a) * 0.84)
            beam((x, 5.63, z), p, 0.036, brass)
            beam((x, 6.48, z), p, 0.015, iron)
            turn(p[0], p[2], brass, (5.85, 0.05, 0.05), (5.92, 0.092, 0.092), (5.947, 0.086, 0.086))
            rad = 0.095 if (j + z) % 2 else 0.101
            turn(
                p[0],
                p[2],
                iron,
                (6.081, 0.131, 0.131),
                (6.095, 0.13, 0.13),
                (6.139, 0.081, 0.081),
                (6.165, 0.03, 0.03),
            )
            turn(
                p[0],
                p[2],
                r.choice(shades),
                *[
                    (6.04 + rad * sin(t), rad * cos(t), rad * cos(t))
                    for t in np.linspace(-1.09, 1.56, 12)
                ],
            )
            turn(p[0], p[2], brass, (6.13, 0.04, 0.04), (6.159, 0.033, 0.033), (6.206, 0.011, 0.011))
            beam((p[0], 6.155, p[2]), (x, 6.719, z), 0.014, brass)
        turn(
            x,
            z,
            brass,
            (5.51, 0.045, 0.045),
            (5.66, 0.168, 0.168),
            (5.75, 0.17, 0.17),
            (5.83, 0.064, 0.064),
            (6.44, 0.032, 0.032),
            (6.53, 0.094, 0.094),
        )
        for j in range(32):
            beam(
                (x + 0.84 * cos(j * pi / 16), 5.922, z + 0.84 * sin(j * pi / 16)),
                (x + 0.84 * cos((j + 1) * pi / 16), 5.922, z + 0.84 * sin((j + 1) * pi / 16)),
                0.026,
                iron,
            )
# Double-sided clock with applied baton indices
dial = mat("opal", [0.86, 0.79, 0.62], emission_luminance=0.31)
from concourse import penn_clock, balcony, kiosks

white = mat("ivory", [0.85, 0.76, 0.55], 0.41)
for z in [-24, 30]:
    penn_clock(z, beam, box, turn, parts, rounded, iron, brass, dial)
balcony(beam, box, turn, mat, stone, iron, brass, wood, lamp, white, r)
kiosks(beam, box, turn, mat, stone, iron, brass, wood, lamp, white, r)
# Departure directory on posts. Destinations only, without speculative timetables.
for s in [-1, 1]:
    x = s * 7.64
    z = -12 if s == 1 else -9
    for j in [-1, 1]:
        box(x + j * 1.81, 2.09, z, 0.127, 4.18, 0.13)
        box(x + j * 1.81, 0.22, z, 0.38, 0.44, 0.38)
    box(x, 3.24, z, 3.77, 2.08, 0.18, wood)
    box(x, 3.24, z + 0.1, 3.61, 1.97, 0.051)
    if s == 1:
        # Enamel wayfinding as in the HABS concourse photographs.
        for k, word in enumerate(["DOWN STAIRS", "FOR INCOMING", "TRAINS"]):
            y = 3.71 - k * 0.613
            lettering(beam, word, (x, y, z + 0.151), (1, 0), 0.235 if k < 2 else 0.346, white)
            box(x, y - 0.126, z + 0.142, 3.53, 0.017, 0.02, brass)
    else:
        for k, word in enumerate(
            ["INFORMATION", "TICKETS", "BAGGAGE", "TAXICABS", "TELEPHONES", "WAITING ROOM"]
        ):
            y = 3.91 - k * 0.29
            lettering(beam, word, (x, y, z + 0.15), (1, 0), 0.21 if k == 0 else 0.143, white)
            box(x, y - 0.054, z + 0.142, 3.53, 0.017, 0.02, brass)
    for j in range(3):
        box(x - 1.1 + 1.1 * j, 4.39, z + 0.16, 0.47, 0.086, 0.28)
        box(x - 1.1 + 1.1 * j, 4.34, z + 0.16, 0.39, 0.026, 0.22, lamp)
# Luggage, baggage trolleys, gate posts and luminous enamel number panels
for z in range(-36, 37, 12):
    for side in [-1, 1]:
        for t in [-1, 1]:
            x = 9.74 * side
            zz = z + 1.82 * t
            box(x, 1.47, zz, 0.109, 2.94, 0.109)
            for h in [0.22, 1.12, 2.76, 2.96]:
                box(x, h, zz, 0.167, 0.056, 0.167, brass)
        box(9.74 * side, 2.9, z, 0.16, 0.42, 3.72)
        numeral = str(10 + z // 6 + int(side > 0))
        lettering(beam, "TRACK " + numeral, (side * 9.63, 2.785, z), (0, side), 0.224, white)
        for j in range(r.randint(2, 5)):
            x = side * 7.52 + r.uniform(-0.18, 0.18)
            zz = z + 2.12 + 0.45 * j
            w, h, d = r.uniform(0.41, 0.71), r.uniform(0.29, 0.51), r.uniform(0.2, 0.39)
            box(x, h / 2, zz, w, h, d, r.choice(leather))
            for k in [-1, 1]:
                box(x + k * w * 0.32, h / 2, zz, 0.028, h + 0.01, d + 0.008, wood)
                box(x + k * 0.073, h + 0.041, zz, 0.014, 0.08, 0.025, brass)
            box(x, h + 0.074, zz, 0.17, 0.025, 0.024, wood)
        if r.random() < 0.77:
            x = side * 8.4
            zz = z + 4.45
            box(x, 0.24, zz, 1.27, 0.091, 0.68, wood)
            for i in [-1, 1]:
                box(x - 0.59, 0.68, zz + i * 0.28, 0.041, 0.91, 0.041, brass)
                for j in [-1, 1]:
                    for h in range(12):

                        def rim(a):
                            return (x + j * 0.44 + 0.11 * cos(a), 0.12 + 0.11 * sin(a), zz + i * 0.32)

                        beam(rim(h * pi / 6), rim((h + 1) * pi / 6), 0.038)
            box(x - 0.59, 1.12, zz, 0.053, 0.053, 0.63, wood)
            for j in range(r.randint(2, 4)):
                box(
                    x + r.uniform(-0.11, 0.11), 0.44 + 0.31 * j, zz, 0.84, 0.307, 0.53, r.choice(leather)
                )
# Tables and lanes where the far concourse fills in the wartime photograph.
for s in [-1, 1]:
    for j in range(5):
        x = s * (1.1 + 1.83 * j)
        box(x, 0.964, -34, 1.77, 0.086, 0.92, wood)
        for k in [-1, 1]:
            box(x + k * 0.731, 0.47, -34, 0.077, 0.953, 0.789, wood)
        for k in range(6):
            box(
                x + r.uniform(-0.65, 0.65), 1.03, -34 + r.uniform(-0.29, 0.29), 0.23, 0.044, 0.252, white
            )
        for k in range(6):
            zz = -32.9 + k * 1.94
            turn(
                x,
                zz,
                brass,
                (0, 0.171, 0.171),
                (0.052, 0.18, 0.18),
                (0.126, 0.042, 0.042),
                (0.961, 0.027, 0.027),
                (0.99, 0.078, 0.078),
                (1.061, 0.023, 0.023),
            )
            if k:
                for h in range(10):

                    def rope(t):
                        return (x, 0.912 - 0.22 * sin(pi * t), zz - t * 1.94)

                    beam(rope(h / 10), rope((h + 1) / 10), 0.026, wood)
flush("hall")
for n in nodes:
    if n.get("geometry", "").startswith("hallglass"):
        n["visible_shadow"] = False
for i, c in enumerate(
    [
        [0.021, 0.018, 0.014],
        [0.07, 0.055, 0.05],
        [0.17, 0.123, 0.08],
        [0.065, 0.07, 0.08],
        [0.27, 0.21, 0.135],
        [0.107, 0.048, 0.03],
    ]
):
    mat("felt" + str(i), c, 0.84)
for i in range(8):
    w = r.uniform(0.131, 0.19)
    h = r.uniform(0.085, 0.13)
    turn(
        0,
        0,
        "felt0",
        (-0.004, 0.083, 0.1),
        (-0.002, w, w * 1.08),
        (0.009, w, w * 1.08),
        (0.013, 0.116, 0.133),
        (0.041, 0.117, 0.132),
        (0.045, 0.109, 0.128),
        (h, 0.093, 0.107),
        (h + 0.008, 0.07, 0.08),
        (h - 0.007, 0.002, 0.002),
    )
    flush("hat" + str(i))


def animate(k, field, keys):
    tracks.append(dict(path=["nodes", k, field], keys=keys))


for i in range(7):
    w = 0.132 + 0.016 * i
    h = [0.203, 0.323, 0.351, 0.22, 0.31, 0.286, 0.391][i]
    d = [0.453, 0.507, 0.657, 0.386, 0.569, 0.486, 0.621][i]
    box(0, -0.092 - h * 0.5, 0, w, h, d, leather[i])
    for ii in [-1, 1]:
        box(0.5 * w * ii, -0.114, 0, 0.008, 0.018, d + 0.01, wood)
        box(0.5 * w * ii, -0.079 - h, 0, 0.009, 0.015, d + 0.01, wood)
        if i % 3:
            box(0.5 * w * ii, -0.191, 0.091, 0.009, 0.063, 0.082, brass)
    for j in [-1, 1]:
        box(0, -0.09 - h * 0.5, d * 0.32 * j, w + 0.006, h + 0.011, 0.019, wood)
        box(0, -0.04, j * 0.073, 0.02, 0.092, 0.018, brass)
        for u in [-1, 1]:
            box(w * 0.5 * u, -0.115, j * (d * 0.5 - 0.024), 0.011, 0.048, 0.051, brass)
    box(0, 0, 0, 0.031, 0.03, 0.176, wood)
    flush("case" + str(i))
from crowd import crowd

crowd(root, buf, geo, nodes, mats, images, animate)
mats["haze"] = dict(
    program="std/height_fog",
    inputs=dict(density=0.00435, falloff=0.045, base_height=0, anisotropy=0.61, color=[0.88, 0.94, 1]),
)
nodes.extend(
    [
        dict(
            type="light",
            shape="environment",
            name="sky",
            energy=0.26,
            color=[0.65, 0.79, 1],
            medium="haze",
        ),
        dict(
            type="light",
            shape="sun",
            name="sun",
            energy=15.4,
            color=[1, 0.84, 0.68],
            angle=0.012,
            rotation=Rotation.from_euler("YX", [2.39, -0.574]).as_quat().tolist(),
        ),
    ]
)


# Accelerate out of the west aisle, descend through the central bay and
# bank across the stream of passengers before lifting toward the clock.
from scipy.interpolate import CubicSpline

flight = CubicSpline(
    [0, 4, 9, 13, 17, 20],
    # x, elevation, z, yaw, pitch, bank (radians)
    [
        [-18, 13.7, 39, -.49, -.22, .008],
        [-14, 12.6, 29, -.45, -.168, .023],
        [-4, 9.3, 13, -.216, -.076, .013],
        [4, 8.4, 3, .097, -.047, -.028],
        [11.5, 10.6, -3, .401, -.126, -.014],
        [14, 12.5, -6, .595, -.201, .001],
    ],
    bc_type=((1, [.45, -.06, -1.35, .005, .005, .002]),
             (1, [.35, .31, -.58, .033, -.012, .002])),
)


def camera(t):
    return flight(t)[:3].tolist()


def pan(t):
    return Rotation.from_euler("YXZ", flight(t)[3:]).as_quat().tolist()


mats["lens"] = dict(
    program="std/camera",
    inputs=dict(
        lens=25.8,
        sensor_width=36,
        use_dof=True,
        focus_distance=27,
        aperture_fstop=2.5,
        aperture_blades=9,
        clip_end=180,
    ),
)
nodes.append(dict(type="camera", name="cam", translation=camera(0), rotation=pan(0), material="lens"))
for field, fn in [("rotation", pan), ("translation", camera)]:
    animate("cam", field, [[t / 12, fn(t / 12)] for t in range(241)])
for field, fn in [
    ("lens", lambda t: 25.8 - 0.047 * cos(pi * t / 20)),
    ("focus_distance", lambda t: 27 + 4.5 * sin(t * 0.205)),
]:
    tracks.append(
        dict(path=["materials", "lens", "inputs", field], keys=[[t / 4, fn(t / 4)] for t in range(81)])
    )
file.close()
(root / "hall.json").write_text(
    json.dumps(
        dict(
            version=2,
            render=dict(
                resolution=[1920, 1080], duration=20, fps=24, camera="cam", motion_blur=dict(shutter=0.5)
            ),
            geometry=geo,
            images=images,
            nodes=nodes,
            materials=mats,
            animation=[dict(name="take", tracks=tracks)],
        )
    )
)
(root / "final.json").write_text(
    json.dumps(dict(version=1, base="std/path", sampling=dict(samples=192, noise_target=None)))
)
