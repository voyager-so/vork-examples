from pathlib import Path
import numpy as np
from performance import animate
from routes import heading, cast
from PIL import Image

src = Path("assets")
parents = {"Pelvis": None, "Spine1": "Pelvis", "Head": "Spine1"}
for s in ["L ", "R "]:
    parents.update(
        {
            s + "Thigh": "Pelvis",
            s + "Calf": s + "Thigh",
            s + "Foot": s + "Calf",
            s + "UpperArm": "Spine1",
            s + "Forearm": s + "UpperArm",
        }
    )


def group(k):
    if k in parents:
        return k
    if "Hand" in k or "Finger" in k:
        return k[:2] + "Forearm"
    if "Toe" in k:
        return k[:2] + "Foot"
    if k == "Spine2" or "Clavicle" in k or "Neck" in k:
        return "Spine1"
    if "Spine" in k or "Clavicle" in k or "Neck" in k:
        return "Pelvis"
    return "Head"


def import_mesh(p, G, M, images, buffers, model, f):
    text = model.read_text().splitlines()
    prefix = text[0].split()[1][:4]
    bones = {}
    remap = []
    for row in text:
        if row.startswith("bone "):
            parts = row.split()
            k = " ".join(parts[6:])
            bones[k] = np.array(parts[2:5], float)
            remap.append(list(parents).index(group(k)))
    data = np.loadtxt([row for row in text if row[0].isdigit()])

    def put(k, data, kind):
        buffers[k] = dict(
            file="actors.bin", type=kind, count=len(data), offset=f.tell()
        )
        np.asarray(data, dtype="<u4" if kind in ("uvec4", "u32") else "<f4").tofile(f)
        return k

    bind = []
    for name in parents:
        m = np.eye(4)
        m[3, :3] = -bones[name]
        bind.append(m.flatten())
    put(prefix + "bind", bind, "mat4")
    for index, part in enumerate(["body", "head"]):
        name = prefix + part
        a, ind = np.unique(data[data[:, 0] == index], axis=0, return_inverse=True)
        pos = a[:, 1:4]
        norm = a[:, 4:7]
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-9)
        if part == "body":
            # Modest extra fabric at the torso
            pos[:, 2] *= 1 + 0.13 * np.clip((pos[:, 1] - 0.85) * 6, 0, 1)
        joints = np.array(remap)[a[:, 9::2].astype(int)]
        weights = a[:, 10::2].copy()
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
        G[name] = dict(
            attributes=dict(
                POSITION=put(name + "pos", pos, "vec3"),
                NORMAL=put(name + "nor", norm, "vec3"),
                TEXCOORD_0=put(name + "uv", a[:, 7:9], "vec2"),
                JOINTS_0=put(name + "j", joints, "uvec4"),
                WEIGHTS_0=put(name + "w", weights, "vec4"),
            ),
            indices=put(name + "ind", ind.flatten(), "u32"),
        )
        im = (
            Image.open(src / (prefix + "_" + part + "_color.tga"))
            .convert("RGB")
            .resize((1024, 1024))
        )
        if index == 1:
            im.save(p / (name + ".jpg"), quality=95)
            images[name] = dict(file=name + ".jpg")
            M[name] = dict(inputs=dict(base_color=dict(image=name)))
        else:
            for color in ["coal", "navy", "teal", "claret", "umber", "ochre"]:
                k = name + color
                rgb = np.array(im.convert("L"), float) / 255
                tint = np.asarray(M[color]["inputs"]["base_color"]) ** 0.45
                Image.fromarray(
                    np.clip((0.35 + rgb[:, :, None]) * tint * 255, 0, 255).astype(
                        "uint8"
                    )
                ).save(p / (k + ".jpg"), quality=92)
                images[k] = dict(file=k + ".jpg")
                M[k] = dict(
                    inputs=dict(base_color=dict(image=k), specular_roughness=0.72)
                )
    return prefix, bones


def cycle(n):
    rows = (src / f"07_0{n}.amc").read_text().splitlines()
    a = {
        k: np.array([r.split()[1:] for r in rows if r.startswith(k + " ")], float)
        for k in [
            "root",
            "lfemur",
            "rfemur",
            "ltibia",
            "rtibia",
            "lhumerus",
            "rhumerus",
            "upperback",
            "thorax",
            "lfoot",
            "rfoot",
            "lradius",
            "rradius",
            "head",
        ]
    }
    # Match adjacent strides by minimizing angular difference over both legs.
    v = np.column_stack([a[b][:, 0] for b in ("lfemur", "rfemur", "ltibia", "rtibia")])
    _, i, d = min(
        (np.linalg.norm(v[i : i + 10] - v[i + d : i + d + 10]), i, d)
        for i in range(15, 115)
        for d in range(110, 155)
    )
    return {k: x[i : i + d] for k, x in a.items()}


def populate(p, G, M, images, buffers, N, T, q):
    with (p / "actors.bin").open("wb") as f:
        models = [
            import_mesh(p, G, M, images, buffers, k, f)
            for k in sorted(Path("generated/meshes").glob("*.mesh"))
        ]
    from tailor import clothes
    clothes(p,G,buffers,M,images,cast)
    cycles = [cycle(1), cycle(2)]
    for i, n in enumerate([n for n in N if n.get("name", "").startswith("guest")]):
        name = n["name"]
        female = i % 2
        prefix, bones = models[(0 if female else 2) + (i // 2) % 2]
        color = n["children"][0]["materials"][0]

        n["children"] = kids = []
        x, z, a, b = cast[i][:4]
        speed = np.hypot(a - x, b - z) / 20
        if speed:
            n["rotation"] = q(heading(i), 1)
        else:
            angle = heading(i)
            n["rotation"] = q(angle, 1)
            n["animation"] = [
                dict(
                    tracks=[
                        dict(
                            path=["rotation"],
                            keys=[
                                [0, q(angle, 1)],
                                [3 + i % 10, q(angle, 1)],
                                [5 + i % 10, q(angle + 0.14 + .29*np.sin(i), 1)],
                                [20, q(angle + .27*np.cos(i), 1)],
                            ],
                        )
                    ]
                )
            ]

        names = {k: name + "_" + k.replace(" ", "") for k in parents}
        nodes = {}
        c = cycles[(i // 3) % 2]
        group = dict(type="node", name=name + "_balance", children=kids)
        n["children"] = [group]
        for k, parent in parents.items():
            rest = bones[k] - (bones[parent] if parent else 0)
            node = dict(
                name=names[k], type="node", translation=rest.tolist(), children=[]
            )
            nodes[k] = node
            (nodes[parent]["children"] if parent else kids).append(node)
        rate = animate(nodes, bones, parents, c, i, speed, n["scale"][0], group)
        for part in ("body", "head"):
            kids.append(
                dict(
                    type="mesh",
                    geometry=prefix + part,
                    materials=[prefix + part + (color if part == "body" else "")],
                    skin=dict(
                        joints=list(names.values()),
                        inverse_bind_matrices=prefix + "bind",
                    ),
                )
            )

        def detail(parent, m, xyz, size, g):
            parent.append(
                dict(
                    type="mesh", geometry=g, materials=[m], translation=xyz, scale=size
                )
            )

        h = nodes["Head"]["children"]
        detail(h, "umber", [0, 0.089, -0.045], [0.215, 0.19, 0.17], "s")
        brim = 0.31 + 0.12 * (i % 5) / 5
        hat = "cream" if i % 3 == 1 else ("umber" if i % 4 == 0 else "coal")
        if female and i%6!=5:
            detail(h,hat,[0,.018,0],[1,1,1],'hood'+str(i))
            detail(h,color,[0,.057,-.125],[.135,.085,.077],'s')
        else:
            detail(h, hat, [0, 0.175, 0], [brim, 0.024, brim], "c")
            detail(
                h,
                hat,
                [0, 0.223, 0],
                [0.245, 0.103 if female else 0.14 + i % 3 * 0.034, 0.245],
                "s" if female or i % 6 == 2 else "c",
            )
            detail(
                h, color if female else "navy", [0, 0.202, 0], [0.249, 0.032, 0.249], "c"
            )
        if female:
            detail(h, "claret", [-0.117, 0.22, 0.03], [0.059, 0.062, 0.077], "s")
            detail(nodes["Spine1"]["children"], ["navy","cream","umber","coal"][i//2%4],(-bones["Spine1"]).tolist(),[1,1,1],"shawl"+str(i))
            detail(kids, "coal", [0, 1.037, 0], [0.341, 0.059, 0.286], "c")
        if female:
            detail(
                kids,
                "dress"+str(i),
                [0, 0, 0],
                [1, 1, 1],
                "dress"+str(i),
            )
            if speed:
                kids[-1].update(
                    name=name + "_hem",
                    animation=[
                        dict(
                            loop=True,
                            speed=rate,
                            tracks=[
                                dict(
                                    path=["rotation"],
                                    keys=[
                                        [j / 12, q(0.031 * np.sin(j * np.pi / 3), 2)]
                                        for j in range(13)
                                    ],
                                )
                            ],
                        )
                    ],
                )
            if i % 4 == 1 and i != 1:
                detail(kids, "umber", [0.277, 0.745, 0.157], [0.172, 0.215, 0.115], "s")
                for x in (0.235, 0.317):
                    detail(kids, "umber", [x, 0.894, 0.157], [0.012, 0.142, 0.013], "c")
        else:
            detail(kids, color, [0, 0, 0], [1.045, 1, 1.076], "jacket" + str(5 + i % 3))
            kids[-1].update(
                name=name + "_coat",
                animation=[
                    dict(
                        loop=True,
                        speed=rate,
                        tracks=[
                            dict(
                                path=["rotation"],
                                keys=[
                                    [
                                        j / 10,
                                        q(0.043 * np.sin(2 * np.pi * j / 10 + i), 1),
                                    ]
                                    for j in range(11)
                                ],
                            )
                        ],
                    )
                ],
            )
        if not female:
            detail(kids, "cream", [0, 1.48, 0], [0.154, 0.045, 0.144], "c")
            detail(kids, "navy", [0, 1.45, .092], [.092,.045,.042], "s")
