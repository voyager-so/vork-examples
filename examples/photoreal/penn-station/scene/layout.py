from pathlib import Path
import numpy as np, random, json
from math import *
from scipy.spatial.transform import Rotation
from collections import defaultdict

r = random.Random(1943)
root = Path("generated/film")
root.mkdir(parents=True, exist_ok=True)
file = (root / "hall.bin").open("wb")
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
glass = mat("glass", [0.75, 0.81, 0.84], 0.07, transmission_weight=0.93)
wood = mat("oak", [0.12, 0.046, 0.018])
lamp = mat("light", [1, 0.8, 0.5], emission_luminance=5, emission_color=[1, 0.72, 0.38])


def beam(a, b, w, m=iron, h=None):
    parts[m].append([*a, *b, w, h or w])


def box(x, y, z, w, h, d, m=iron):
    beam((x, y - h / 2, z), (x, y + h / 2, z), w, m, d)


def buf(a, t):
    rec = dict(file=file.name.split("/")[-1], type=t, count=len(a), offset=file.tell())
    np.asarray(a, "<f4" if t == "vec3" else "<u4").tofile(file)
    return rec


rounded = defaultdict(list)


def turn(x, z, m, *rings):
    theta = np.arange(14) * tau / 14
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
        nodes.append(dict(type="mesh", name=k, geometry=k, materials=[m]))
    rounded.clear()
    parts.clear()
    return ids


# Floor, stairs and balustrades
tiles = [
    mat("p" + str(i), [c, c * 0.86, c * 0.67], 0.3 + 0.015 * i)
    for i, c in enumerate(np.linspace(0.21, 0.32, 9))
]
for i in range(-50, 50):
    for j in range(-80, 80):
        x, z = (i + 0.5) * 0.61, (j + 0.5) * 0.6
        if abs(abs(x) - 14.64) < 4.88 and abs((z + 6) % 12 - 6) < 1.8:
            continue
        box(x, -0.08, z, 0.604, 0.16, 0.594, r.choice(tiles))
box(0, -6, 0, 65, 0.3, 100, stone)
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
                        beam(pt((a + b) / 2, c), pt((a + b) / 2, 10), 0.625, glass, 0.018)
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
        for y, w, h in [(1, 1.1, 2), (2, 1.2, 0.14), (14, 0.94, 0.24), (15.8, 1.3, 0.4)]:
            box(X, y, Z, w, h, w)
        for dx, dz in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            for i in range(12):

                def arc(t):
                    return X + dx * (10 - 10 * cos(t)), 8 + 7 * sin(t), Z + dz * (10 - 10 * cos(t))

                beam(arc(i * pi / 24), arc((i + 1) * pi / 24), 0.17)
for s in [-1, 1]:
    for axis in [0, 1]:

        def wall(x, y, w, h, d, m=stone, off=0):
            z = s * ((30 if axis else 50) + off)
            if axis:
                box(z, y, x, d, h, w, m)
            else:
                box(x, y, z, w, h, d, m)

        for x in range(-50, 50):
            wall(x, 5, 1, 10, 0.65)
            for k in range(10):
                wall(x, 0.5 + k, 0.989, 0.987, 0.08, r.choice(tiles), -0.34)
            wall(x, 17, 0.09, 14, 0.19, iron)
            wall(x, 17, 1, 14, 0.04, glass, 0.2)
            if x % 5 == 0:
                wall(x, 5, 0.65, 10, 1.3)
        for y in range(10, 25, 2):
            wall(0, y, 100, 0.16, 0.24, iron)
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
        box(x, 11, z, 0.03, 10, 0.03)
        for j in range(8):
            a = j * pi / 4
            p = (x + cos(a), 6, z + sin(a))
            beam((x, 5.7, z), p, 0.045, brass)
            turn(
                p[0],
                p[2],
                lamp,
                (5.88, 0.03, 0.03),
                (5.93, 0.112, 0.112),
                (6.05, 0.128, 0.128),
                (6.15, 0.078, 0.078),
                (6.17, 0.005, 0.005),
            )
# Double-sided clock with applied baton indices
dial = mat("opal", [0.86, 0.79, 0.62], emission_luminance=0.62)
for z in [-10, 30]:
    for x in [-0.48, 0.48]:
        box(x, 15, z, 0.041, 14, 0.041)
    for i in range(96):
        a = i * tau / 96
        b = (i + 1) * tau / 96

        def point(t, r, d=0):
            return (r * sin(t), 8 + r * cos(t), z + d)

        beam(point(a, 1.49), point(b, 1.49), 0.16, iron, 0.41)
        beam(point(a, 1.37, 0.19), point(b, 1.37, 0.19), 0.055, brass)
        beam(point(a, 0.001), point(a, 1.38), 0.098, dial, 0.042)
    for i in range(60):
        a = i * tau / 60
        beam(
            point(a, 1.31, 0.12),
            point(a, 1.07 if i % 5 == 0 else 1.23, 0.12),
            0.051 if i % 5 == 0 else 0.021,
        )
    for a, L in [(0, 1.19), (-pi / 2, 0.81)]:
        beam(point(a, -0.15, 0.23), point(a, L, 0.23), 0.088)
flush("hall")
skin = mat("skin", [0.46, 0.22, 0.13])
shoe = mat("shoe", [0.028, 0.016, 0.013])
coats = [
    mat("wool" + str(i), c)
    for i, c in enumerate(
        [
            [0.04, 0.05, 0.065],
            [0.09, 0.08, 0.07],
            [0.14, 0.075, 0.043],
            [0.21, 0.16, 0.1],
            [0.14, 0.15, 0.09],
            [0.29, 0.08, 0.05],
            [0.45, 0.37, 0.29],
            [0.03, 0.034, 0.04],
        ]
    )
]


def animate(k, field, keys):
    tracks.append(dict(path=["nodes", k, field], keys=keys))


for i in range(260):
    x = r.uniform(-9.1, 9.1)
    z = r.uniform(-41, 33)
    s = r.uniform(0.91, 1.08)
    m = r.choice(coats)
    walk = i % 3 != 0
    if i % 5 == 0:
        x = r.choice([-1, 1]) * r.uniform(21, 27)
    if 6.5 < abs(x) < 8:
        x *= 0.7
    if -5.6 < x < 0.1 and z > 0:
        x += 5.9
    yaw = r.choice([0, pi]) if walk else r.random() * tau

    def pos(t):
        return [x, 0, z + speed * t * cos(yaw)]

    speed = r.uniform(0.77, 1.45) if walk else 0
    if abs(z + 20 * speed * cos(yaw)) > 46:
        yaw = (yaw + pi) % tau
    w = r.uniform(0.18, 0.24)
    turn(
        0,
        0,
        m,
        (0.74, 0.005, 0.005),
        (0.75, w, 0.15),
        (1, w * 0.88, 0.123),
        (1.31, w, 0.145),
        (1.43, w * 1.07, 0.127),
        (1.5, 0.095, 0.083),
        (1.51, 0.004, 0.004),
    )
    turn(
        0,
        0.008,
        skin,
        (1.44, 0.063, 0.064),
        (1.55, 0.063, 0.068),
        (1.56, 0.08, 0.093),
        (1.65, 0.089, 0.11),
        (1.71, 0.08, 0.097),
        (1.755, 0.025, 0.03),
    )
    turn(0, 0.106, skin, (1.595, 0.01, 0.012), (1.61, 0.017, 0.026), (1.66, 0.009, 0.006))
    turn(
        0,
        0,
        shoe,
        (1.62, 0.093, 0.074),
        (1.68, 0.097, 0.109),
        (1.73, 0.088, 0.10),
        (1.77, 0.043, 0.047),
        (1.774, 0.001, 0.001),
    )
    if i % 5:
        brim = r.uniform(0.126, 0.196)
        turn(
            0,
            0,
            m,
            (1.697, 0.084, 0.092),
            (1.699, brim, brim),
            (1.714, brim, brim),
            (1.716, 0.11, 0.121),
            (1.814, 0.094, 0.106),
            (1.817, 0.005, 0.005),
        )
        turn(0, 0, shoe, (1.72, 0.112, 0.124), (1.748, 0.11, 0.122))
    if i % 4 == 0:
        turn(0, 0, m, (0.34, 0.245, 0.194), (0.81, 0.199, 0.134))
    for j in [-1, 1]:
        beam((j * 0.092, 1.49, 0.06), (0, 1.22, 0.147), 0.037, m)
    for j in [-1, 1]:
        bend = 0.05 if i % 5 == 0 else r.uniform(-0.095, 0.24)
        elbow = (j * (w + 0.049), 1.18, -0.03)
        hand = (j * (w + 0.048), 0.94 + abs(bend) * 0.63, bend)
        beam((j * w, 1.405, 0), elbow, 0.121, m)
        beam(elbow, hand, 0.099, m)
        turn(
            hand[0],
            bend,
            skin,
            (hand[1] - 0.108, 0.025, 0.027),
            (hand[1] - 0.045, 0.042, 0.05),
            (hand[1], 0.035, 0.032),
        )
        beam((j * 0.06, 1.45, 0.12), (j * 0.005, 1.22, 0.155), 0.024, shoe)
        box(j * 0.046, 1.653, 0.106, 0.019, 0.012, 0.01, shoe)
        if i % 3 == 0:
            beam((j * 0.14, 1.16, 0.119), (j * 0.185, 1.19, 0.1), 0.019, shoe)
    for y in [1.02, 1.097, 1.174]:
        box(0.016, y, 0.144, 0.017, 0.017, 0.014, brass)
    if i % 5 == 0:
        box(0.3, 0.635, 0, 0.18, 0.39, 0.59, wood)
        box(0.3, 0.87, 0, 0.045, 0.098, 0.17, brass)
        for k in [-1, 1]:
            box(0.3, 0.635, k * 0.18, 0.187, 0.403, 0.025, shoe)

    def place(ids):
        for k in ids:
            n = nodes[-len(ids) + ids.index(k)]
            n.update(
                translation=pos(0),
                rotation=Rotation.from_euler("y", yaw).as_quat().tolist(),
                scale=[s] * 3,
            )
            if walk:
                animate(k, "translation", [[0, pos(0)], [20, pos(20)]])

    place(flush(f"body{i}_"))
    phase = r.random() * tau
    for j in [-1, 1]:
        turn(
            j * 0.099,
            0,
            m,
            (-0.78, 0.075, 0.084),
            (-0.39, 0.078, 0.095),
            (-0.19, 0.089, 0.102),
            (0, 0.093, 0.101),
        )
        turn(
            j * 0.099,
            0.05,
            shoe,
            (-0.838, 0.067, 0.132),
            (-0.79, 0.073, 0.14),
            (-0.721, 0.052, 0.087),
            (-0.72, 0.001, 0.001),
        )
        ids = flush(f"leg{i}_{j}_")
        for n, k in zip(nodes[-len(ids) :], ids):

            def hip(t):
                return [x, 0.84 * s, pos(t)[2]]

            def rot(t):
                return (
                    Rotation.from_euler(
                        "YX", [yaw, j * 0.37 * sin(5.3 * speed * t + phase) if walk else 0]
                    )
                    .as_quat()
                    .tolist()
                )

            n.update(translation=hip(0), rotation=rot(0), scale=[s] * 3)
            if walk:
                animate(k, "translation", [[0, hip(0)], [20, hip(20)]])
                animate(k, "rotation", [[t / 8, rot(t / 8)] for t in range(161)])
mats["haze"] = dict(
    program="std/height_fog",
    inputs=dict(density=0.0085, falloff=0.045, base_height=0, anisotropy=0.68, color=[1, 0.95, 0.9]),
)
nodes.extend(
    [
        dict(
            type="light",
            shape="environment",
            name="sky",
            energy=0.38,
            color=[0.65, 0.79, 1],
            medium="haze",
        ),
        dict(
            type="light",
            shape="sun",
            name="sun",
            energy=18,
            color=[1, 0.78, 0.53],
            angle=0.0093,
            rotation=Rotation.from_euler("YX", [1.86, -0.61]).as_quat().tolist(),
        ),
    ]
)


def camera(t):
    return [-4.3 + 0.19 * t, 8.1 - 1.6 * (1 - cos(t * pi / 20)) / 2, 24 - 0.86 * t]


nodes.append(
    dict(
        type="camera",
        name="cam",
        translation=camera(0),
        rotation=Rotation.from_euler("YX", [-0.23, 0.087]).as_quat().tolist(),
        material=dict(
            program="std/camera",
            inputs=dict(
                lens=24, sensor_width=36, use_dof=True, focus_distance=15, aperture_fstop=4, clip_end=180
            ),
        ),
    )
)
animate(
    "cam",
    "rotation",
    [
        [
            t / 4,
            Rotation.from_euler(
                "YX", [-0.24 + 0.08 * sin(t * pi / 160), 0.134 - 0.075 * sin(t * pi / 160)]
            )
            .as_quat()
            .tolist(),
        ]
        for t in range(81)
    ],
)
animate("cam", "translation", [[t / 4, camera(t / 4)] for t in range(81)])
file.close()
(root / "hall.json").write_text(
    json.dumps(
        dict(
            version=2,
            render=dict(
                resolution=[1920, 1080], duration=20, fps=24, camera="cam", motion_blur=dict(shutter=0.5)
            ),
            geometry=geo,
            nodes=nodes,
            materials=mats,
            animation=[dict(name="take", tracks=tracks)],
        )
    )
)
(root / "final.json").write_text(
    json.dumps(dict(version=1, base="std/path", sampling=dict(samples=24, noise_target=None)))
)
