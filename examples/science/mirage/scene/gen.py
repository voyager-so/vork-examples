"""Generate the six-second road mirage shot from prepared inputs."""

import json
import math
import random
import shutil
from pathlib import Path

import trimesh
from scipy.spatial.transform import Rotation

source_dir = Path(__file__).resolve().parent
root = source_dir.parent / "generated"
prepared = json.loads((root / "prepared.json").read_text())
car_file = prepared["car"]
front = prepared["car_front"]
bushes = prepared["bushes"]
succulents = prepared["succulents"]
rng = random.Random(4803)
nodes, geo, mats, images = [], {}, {}, {}


def material(name, color, roughness):
    mats[name] = {
        "program": "std/openpbr",
        "inputs": {"base_color": color, "specular_roughness": roughness},
    }


def mesh(name, points, indices, mat, uv=None):
    attributes = {"POSITION": {"type": "vec3", "data": points}}
    if uv is not None:
        attributes["TEXCOORD_0"] = {"type": "vec2", "data": uv}
    geo[name] = {"attributes": attributes, "indices": {"type": "u32", "data": indices}}
    nodes.append({"type": "mesh", "name": name, "geometry": name, "materials": [mat]})


def grade(z):
    # A distant rise closes the sightline before the second hot trough.
    return 0.38 * math.sin(z / 115) + 0.78 * math.exp(-(((z - 545) / 65) ** 2))


def ground(x, z):
    bank = 1 - math.exp(-(max(abs(x) - 5, 0) ** 2) / 180)
    return (
        grade(z)
        + bank
        * (
            0.67
            + 0.58 * math.sin(0.12 * x + 0.047 * z)
            + 0.42 * math.sin(0.21 * x - 0.023 * z)
        )
        - 0.045
    )


def surface(name, xs, zs, height, mat, tile):
    points = []
    for z in zs:
        for x in xs:
            points.append([x, height(x, z), -z])
    ix = []
    for row in range(len(zs) - 1):
        for col in range(len(xs) - 1):
            a = row * len(xs) + col
            ix.extend([a, a + 1, a + len(xs), a + 1, a + 1 + len(xs), a + len(xs)])
    mesh(name, points, ix, mat, [[x / tile, z / tile] for x, _, z in points])


for name in ("asphalt_04", "gravel_floor"):
    images[name] = {"file": "assets/" + name + ".jpg"}
    material(name, {"image": name}, 0.94)
images["hardpan"] = {"file": "assets/hardpan.png"}
images["sand_normal"] = {"file": "assets/sand_normal.jpg", "color_space": "Non-Color"}
material("red_sand", {"image": "hardpan"}, 0.94)
mats["red_sand"]["inputs"]["geometry_normal"] = {"image": "sand_normal"}
zs = list(range(-12, 641, 4))


# Share the outside vertex row between the packed shoulder and its sandy bank.
def track_height(x, z):
    track = abs(x) - 5.45 - 0.18 * math.sin(z / 19)
    rut = math.exp(-(((track - 0.72) / 0.14) ** 2)) + math.exp(
        -(((track + 0.72) / 0.14) ** 2)
    )
    return ground(x, z) - 0.022 * rut


for sign in [-1, 1]:
    xs = sorted(sign * (3.55 + i * 0.1) for i in range(46))
    fine_z = list(range(-12, 225)) + list(range(228, 641, 4))
    surface("shoulder" + str(sign), xs, fine_z, track_height, "gravel_floor", 2)
    xs = sorted(sign * x for x in [8.05, 9, *range(10, 103, 3), 120])
    surface("wash" + str(sign), xs, fine_z, track_height, "red_sand", 1.4)


def asphalt_height(x, z):
    # Centimetric heaves in the far pavement intermittently hide the turning rays.
    ramp = min(1, max(0, (z - 235) / 80))
    # The turning layer is only millimetres deep near the crest.
    # Taper the relief out before the contact patch beneath the car.
    crest = math.exp(-(((z - 162) / 37) ** 4))
    skin_relief = crest * (
        0.003
        + 0.008 * math.sin(z / 3.2 + 1.5 * x)
        + 0.005 * math.sin(z / 6.7 - 2.1 * x)
    )
    return (
        grade(z)
        + skin_relief
        + ramp
        * (
            0.022 * math.sin(z / 29 + 0.19 * x)
            + 0.009 * math.sin(z / 13.9 - 0.27 * x)
            + 0.016 * math.cos(z / 45 + 0.36 * x)
        )
    )


surface(
    "blacktop",
    [i * 3.7 / 8 for i in range(-8, 9)],
    zs,
    asphalt_height,
    "asphalt_04",
    3.5,
)
# The stripes share the asphalt surface. Their worn edges expose aggregate.
mats["asphalt_04"] = {"program": "road", "inputs": {"albedo": {"image": "asphalt_04"}}}


# Bring both meshes to the same scanned hardpan at the outer gravel edge.
mats["gravel_floor"] = {
    "program": "shoulder",
    "inputs": {
        "gravel": {"image": "gravel_floor"},
        "sand": {"image": "hardpan"},
        "normal": {"image": "sand_normal"},
    },
}


def yaw(a):
    return [0, math.sin(a / 2), 0, math.cos(a / 2)]


boulder = "namaqualand_boulders_01"
for i in range(126):
    size = rng.uniform(0.45, 1.75)
    x = rng.uniform(5, 42) * rng.choice([-1, 1])
    z = rng.uniform(80, 635)
    nodes.append(
        {
            "type": "asset",
            "name": "stones" + str(i),
            "file": f"assets/{boulder}/{boulder}.gltf",
            "translation": [x, ground(x, z) - 0.025, -z],
            "rotation": yaw(rng.random() * math.tau),
            "scale": [size] * 3,
        }
    )


for i in range(495):
    z = rng.uniform(65, 635)
    x = rng.uniform(5.4, 39) * rng.choice([-1, 1])
    size = rng.uniform(0.65, 2.3)
    nodes.append(
        {
            "type": "asset",
            "name": "brush" + str(i),
            "file": f"assets/rooibos/brush{i % bushes}.gltf",
            "translation": [x, ground(x, z), -z],
            "rotation": yaw(rng.random() * 6.28),
            "scale": [size] * 3,
        }
    )

# Low fleshy groundcover breaks up the open mineral soil near the shoulder.
for patch in range(80):
    bank_x = rng.choice([-1, 1]) * rng.uniform(5.7, 18)
    bank_z = rng.uniform(60, 410)
    for plant in range(rng.randint(3, 10)):
        x = bank_x + rng.uniform(-0.6, 0.6)
        z = bank_z + rng.uniform(-1.5, 1.5)
        size = rng.uniform(0.8, 1.65)
        nodes.append(
            {
                "type": "asset",
                "name": f"succulent-{patch}-{plant}",
                "file": f"assets/succulent/plant{rng.randrange(succulents)}.gltf",
                "translation": [x, ground(x, z), -z],
                "rotation": yaw(rng.random() * math.tau),
                "scale": [size] * 3,
            }
        )

# Curved, fluted stems with staggered areoles on the rib crests.
for variant in range(4):
    label = f"saguaro-{variant}"
    material(label, [0.088 + 0.012 * variant, 0.153 + 0.009 * variant, 0.071], 0.81)
    points, indices, spines, facets = [], [], [], []

    def stem(rings, direction):
        ribs = rng.randint(11, 15)
        sides = ribs * 3
        start = len(points)
        radius_bias = [rng.uniform(0.94, 1.06) for _ in range(ribs)]
        for j, (dx, h, radius) in enumerate(rings):
            for k in range(sides):
                a = math.tau * k / sides + 0.025 * math.sin(h)
                r = radius * radius_bias[k // 3] * (1 if k % 3 == 0 else 0.84)
                px = x + size * (dx * math.cos(direction) + r * math.cos(a))
                py = base + size * h
                pz = -z + size * (dx * math.sin(direction) + r * math.sin(a))
                points.append([px, py, pz])
                if j:
                    v = start + j * sides + k
                    w = start + j * sides + (k + 1) % sides
                    indices.extend([v - sides, v, w - sides, w - sides, v, w])
                if j and k % 3 == 0 and radius > 0.1:
                    prev = points[start + (j - 1) * sides + k]
                    for n in range(int((py - prev[1]) / 0.095)):
                        t = (n + 0.45) / max(1, int((py - prev[1]) / 0.095))
                        cx, cy, cz = [
                            v + (w - v) * t for v, w in zip(prev, [px, py, pz])
                        ]
                        q = len(spines)
                        spines.extend(
                            [
                                [cx - 0.006, cy, cz],
                                [cx + 0.006, cy, cz],
                                [
                                    cx + 0.028 * math.cos(a),
                                    cy + 0.019,
                                    cz + 0.028 * math.sin(a),
                                ],
                            ]
                        )
                        facets.extend([q, q + 1, q + 2])

    for specimen in range(6):
        x = (-1 if specimen % 2 else 1) * rng.uniform(6.8, 32)
        z = rng.uniform(100, 600)
        size = rng.uniform(0.48, 1.22)
        base = ground(x, z)
        angle = rng.uniform(-math.pi, math.pi)
        stem(
            [
                (0, -0.12, 0.16),
                (0.02, 1.5, 0.22),
                (0.07, 3, 0.21),
                (0.13, 3.9, 0.18),
                (0.14, 4.03, 0.13),
                (0.14, 4.09, 0.01),
            ],
            angle,
        )
        for arm in range(rng.randint(0, 3)):
            h = rng.uniform(0.9, 2.8)
            tip = h + rng.uniform(0.72, 1.7)
            stem(
                [
                    (0, h, 0.11),
                    (0.24, h + 0.045, 0.14),
                    (0.40, h + 0.16, 0.15),
                    (0.47, h + 0.34, 0.145),
                    (0.50, tip, 0.13),
                    (0.49, tip + 0.10, 0.09),
                    (0.49, tip + 0.14, 0.008),
                ],
                angle + 2.4 * arm,
            )
    mesh(label, points, indices, label)
    material(label + "-areoles", [0.38, 0.29, 0.15], 0.92)
    mesh(label + "-spines", spines, facets, label + "-areoles")

# Embed irregular stone chips in both wheel ruts and the looser outer bank.
chips = random.Random(648)
for group, color in enumerate(
    ([0.28, 0.20, 0.13], [0.43, 0.34, 0.24], [0.17, 0.13, 0.10])
):
    label = "pebbles" + str(group)
    material(label, color, 0.9)
    pts, faces = [], []
    for chip in range(1400):
        x = chips.choice([-1, 1]) * chips.uniform(3.8, 10)
        z = chips.uniform(25, 185)
        y = track_height(x, z)
        r = 0.008 + 0.064 * chips.random() ** 3
        width = r * chips.uniform(0.52, 0.94)
        height = r * chips.uniform(0.14, 0.42)
        angle = chips.uniform(0, math.tau)
        base = len(pts)
        for ring, (radius, lift) in enumerate(
            ((1.0, -0.003), (0.72, 0.68 * height), (0.25, height))
        ):
            for k in range(7):
                a = k * math.tau / 7
                dx, dz = radius * r * math.cos(a), radius * width * math.sin(a)
                pts.append(
                    [
                        x + dx * math.cos(angle) - dz * math.sin(angle),
                        y + lift,
                        -z + dx * math.sin(angle) + dz * math.cos(angle),
                    ]
                )
                if ring:
                    i = base + 7 * ring + k
                    j = base + 7 * ring + (k + 1) % 7
                    faces.extend([i - 7, i, j - 7, j - 7, i, j])
        for k in range(1, 6):
            faces.extend([base + 14, base + 15 + k, base + 14 + k])
    mesh(label, pts, faces, label)

# Measure transformed geometry, including the GLB scene hierarchy.
car = trimesh.load_scene(root / car_file)
lo, hi = car.bounds
axis = 2 if front.endswith("Z") else 0
scale = 4.4 / (hi[axis] - lo[axis])
centre = (lo + hi) * 0.5
angle = 0.12 + {"+Z": 0, "-Z": math.pi, "+X": -math.pi / 2, "-X": math.pi / 2}[front]
offset = Rotation.from_euler("y", angle).apply([centre[0], lo[1], centre[2]]) * scale
nodes.append(
    {
        "type": "asset",
        "name": "coupe",
        "file": car_file,
        "translation": ([-1.72, grade(226), -226] - offset).tolist(),
        "rotation": yaw(angle),
        "scale": [scale] * 3,
    }
)
# Keep the 430 mm lens fixed while the eye follows the grade toward the car.
camera_keys = []
for frame in range(181):
    progress = frame / 180
    distance = 153 * progress
    camera_keys.append(
        [f"{frame}/30", [-1.72 - 0.38 * progress, 1.47 + grade(distance), -distance]]
    )
pitch = -0.001
nodes.append(
    {
        "type": "camera",
        "name": "eye",
        "translation": [-1.72, 1.47, 0],
        "rotation": [math.sin(pitch / 2), 0, 0, math.cos(pitch / 2)],
        "material": {
            "program": "std/camera",
            "inputs": {"lens": 430, "clip_end": 7000},
        },
    }
)

rig = json.loads((root / "environment.json").read_text())
images.update(rig["images"])
images["pass"] = {"file": "assets/pass.exr", "color_space": "Linear Rec.709"}
rig["materials"]["nowhere_radiance"]["program"] = "plate"
rig["materials"]["nowhere_radiance"]["inputs"]["pass_image"] = {"image": "pass"}
env, sun = rig["nodes"]
alignment = Rotation.from_euler("xy", [0, math.pi])
env["rotation"] = alignment.as_quat().tolist()
# Local +Z points toward the source. Illuminate the nose and left shoulder.
sun.update(
    name="midday",
    rotation=Rotation.from_euler("YX", [32, -67], degrees=True).as_quat().tolist(),
    color=[1.0, 0.945, 0.84],
    energy=14.0,
    angle=math.radians(0.53),
)
nodes.extend([env, sun])
mats.update(rig["materials"])

shader_names = ("road", "plate", "shoulder", "heated_air")
shader_dir = root / "shaders"
shader_dir.mkdir(exist_ok=True)
for name in shader_names:
    source = source_dir / "shaders" / f"{name}.slang"
    shutil.copyfile(source, shader_dir / source.name)

scene = {
    "version": 2,
    "composition": {
        "space": "3d",
        "compositor": [
            {
                "name": "glints",
                "material": {
                    "program": "std/bloom",
                    "inputs": {
                        "stage": "prepare",
                        "original": {"channel": "color"},
                        "threshold": 2.8,
                        "divisor": 2,
                    },
                },
            },
            {
                "name": "spread",
                "material": {
                    "program": "std/bloom",
                    "inputs": {"stage": "downsample", "source": {"step": "glints"}},
                },
            },
            {
                "material": {
                    "program": "std/bloom",
                    "inputs": {
                        "source": {"step": "spread"},
                        "original": {"channel": "color"},
                        "strength": 0.055,
                    },
                }
            },
        ],
        "view": {
            "program": "std/agx",
            "inputs": {"exposure": 0.95, "look": "medium_high_contrast"},
        },
    },
    "render": {"resolution": [1920, 1080], "fps": 30, "duration": 6},
    "animation": [{"tracks": [{"path": ["nodes", "eye", "translation"], "keys": camera_keys}]}],
    "programs": {name: {"file": f"shaders/{name}.slang"} for name in shader_names},
    "propagation": {
        "program": "heated_air",
        "bounds": [[-3.7, -0.43, -780], [3.7, 3.0, 1]],
    },
    "nodes": nodes,
    "geometry": geo,
    "materials": mats,
    "images": images,
}
(root / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
print(f"Wrote {root / 'scene.json'} with {len(nodes)} nodes")
