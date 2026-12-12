import json, random as r
from math import *
from pathlib import Path

r.seed(1854)
U = r.uniform
N = []
T = []
M = {}


def mat(k, c, **kw):
    M[k] = dict(inputs=dict(base_color=c, **kw))


for k, c in dict(
    iron=[0.098, 0.18, 0.23],
    cream=[0.73, 0.63, 0.46],
    umber=[0.15, 0.052, 0.018],
    stone=[0.42, 0.37, 0.31],
    brass=[0.59, 0.32, 0.08],
    coal=[0.015, 0.012, 0.013],
    skin=[0.54, 0.28, 0.155],
    claret=[0.19, 0.019, 0.025],
    teal=[0.014, 0.09, 0.083],
    ochre=[0.41, 0.18, 0.04],
    navy=[0.02, 0.03, 0.07],
).items():
    mat(k, c)
for i in range(9):
    mat("leaf" + str(i), [0.013 + i * 0.009, 0.038 + i * 0.019, 0.009 + i * 0.003])
    mat("oak" + str(i), [0.19 + 0.012 * i, 0.115 + 0.01 * i, 0.063 + 0.007 * i])
mat("water", [0.008, 0.032, 0.024], specular_roughness=0.09)
mat(
    "crystal",
    [0.36, 0.62, 0.64],
    specular_roughness=0.06,
    transmission_weight=0.82,
    geometry_thin_walled=True,
)


def q(a, axis=2):
    v = [0] * 3
    v[axis] = sin(a / 2)
    return v + [cos(a / 2)]


def obj(m, p, s, g="b", rot=None, **kw):
    n = dict(type="mesh", geometry=g, translation=p, scale=s, materials=[m], **kw)
    if rot:
        n["rotation"] = rot
    N.append(n)
    return n


F = 0.3048
B = 24 * F
R = 36 * F
H = 68 * F


def leaf():
    return "leaf" + str(r.randrange(9))


from deck import deck
from palms import palm, stems
tree=0
for j in range(16):
    z = 14 - j * B
    for side in [-1, 1]:
        x = side * R
        obj(r.choice(["ochre", "claret", "stone"]), (x + side * 6, 4, z), (1, 8, B))
        for i in range(4):
            obj("cream", (x + side * 5, 3, z - i * B / 4), (0.46, 6, 0.46), "c")
        for i in range(1 if (j + side) % 4 else 2):
            a = side * U(7.9, 9.9)
            b = z - U(0, B)
            h = U(2.9, 6.1) * (1.73 if (j + i) % 5 == 1 else 0.92)
            palm(obj,q,a,b,h,tree)
            tree+=1
        obj("stone", (side * 7.12, 0.14, z - B / 2), (0.19, 0.28, B))
    for i in range(48):
        t = (i + 0.5) * pi / 48
        for rad in [R, R + 0.54]:
            obj(
                "iron",
                (rad * cos(t), H + rad * sin(t), z),
                (0.1, rad * pi / 48 + 0.02, 0.17),
                "b",
                q(t),
            )
        obj(
            "cream",
            ((R + 0.27) * cos(t), H + (R + 0.27) * sin(t), z),
            (0.75, 0.056, 0.06),
            "b",
            q(t + (-1) ** i * 0.66),
        )
obj("joint", (0, -0.23, -42), (34, 0.08, 125))
for i in range(190):
    obj("umber", (0, -0.12695, 16 - i * 2 * F), (32, 0.1778, 0.0635))
from routes import route

route(N, T)
M["air"] = dict(
    program="std/height_fog",
    inputs=dict(density=0.00185, falloff=0.014, anisotropy=0.46),
)
obj("air", (0, 16, -95), (92, 35, 230))
N.extend(
    [
        dict(
            name="cam",
            type="camera",
            translation=[-5.412, 1.56, 4.7],
            target=[1.56,5.346,-22.6],
            material=dict(
                program="std/camera",
                inputs=dict(
                    lens=24,
                    use_dof=True,
                    focus_distance=17,
                    aperture_fstop=2.0,
                    clip_end=320,
                ),
            ),
        ),
        dict(
            type="light",
            shape="environment",
            energy=0.73,
            rotation=q(-0.87, 0),
            material=dict(
                program="std/environment_image", inputs=dict(image=dict(image="sky"))
            ),
        ),
        dict(
            type="light",
            shape="sun",
            energy=14.2,
            angle=0.0094,
            translation=[14, 19, -13],
            target=[0, 0, 0],
            color=[1, 0.84, 0.64],
        ),
    ]
)
from optics import photograph
photograph(N,T,M)
from details import add

add(obj, mat, q, B, R, H)
G = dict(
    ripple=dict(std="torus", radius=1.64, tube=0.013, segments=96, rings=6),
    b=dict(std="box", size=[1] * 3),
    c=dict(std="cylinder", radius=0.5, height=1),
    s=dict(std="sphere", radius=0.5, segments=12, rings=8),
    k=dict(std="cone", radius=0.5, height=1),
)
p = Path("generated/shot")
p.mkdir(parents=True, exist_ok=True)
from fountain import build

build(G, obj, mat, leaf, q)
from leaves import make

buffers = make(p, G)
stems(p,G,buffers,mat)
from fountain import pool
pool(p,G,buffers,obj)
from lilies import lily
lily(p,G,buffers,obj,mat,q)
deck(p,G,buffers,obj,mat)
from visitors import clothing

clothing(G, buffers, p)
from grain import make as grain

from palace import structure

structure(obj, mat, G, buffers, p, B, R, H, q)
images = grain(p, M)
import shutil

shutil.copyfile("assets/cloudy_vondelpark.exr", p / "sky.exr")
images["sky"] = dict(file="sky.exr", wrap_t="clamp_to_edge")
from people import populate

populate(p, G, M, images, buffers, N, T, q)
from objects import arrange

arrange(p, N, obj, q)
from garden import beds

beds(p, N, q, obj)
from swifts import flock
flock(N,T,q)
(p / "scene.json").write_text(
    json.dumps(
        dict(
            version=2,
            render=dict(
                resolution=[1920, 1080],
                fps=24,
                duration=20,
                motion_blur=dict(shutter=0.5),
            ),
            geometry=G,
            images=images,
            buffers=buffers,
            nodes=N,
            materials=M,
            animation=[dict(tracks=T)],
        )
    )
)
(p / "path.json").write_text(
    json.dumps(
        dict(version=1, base="std/path", secondary=dict(bounces=24,transmission=dict(bounces=24)), sampling=dict(samples=64, noise_target=None))
    )
)
