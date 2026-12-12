import numpy as np


def make(p, G):
    buffers = {}
    with (p / "foliage.bin").open("wb") as file:
        for k in range(48):
            variant = k
            rng = np.random.default_rng(200 + k)
            family=k//16
            k=k%16
            rise=(k-4)*.116
            fall=rng.uniform(.38,.82)
            spread=[.18,.29,.39][family]
            twist = rng.uniform(-0.15, 0.15)
            verts = []
            faces = []

            def ribbon(rows):
                for i, row in enumerate(rows):
                    a = len(verts)
                    verts.extend(row)
                    if i:
                        faces.extend([a - 2, a - 1, a, a, a - 1, a + 1])

            def curve(t):
                return np.array(
                    [
                        t*(1-.021*k),
                        rise*t-fall*t*t,
                        twist * np.sin(4 * t),
                    ]
                )

            ribbon(
                [
                    (curve(t) + [0, 0, -0.008], curve(t) + [0, 0, 0.008])
                    for t in np.linspace(0, 1, 24)
                ]
            )
            for side in [-1, 1]:
                for t in np.linspace(.06,.98,[46,28,34][family]):
                    if rng.random()<.084:
                        continue
                    t+=rng.uniform(-.008,.008)
                    L=spread*rng.uniform(.79,1.15)*np.sin(t*3.08)**.64
                    slope=rng.uniform(.09,.66)
                    fold=rng.uniform(.46,1.12)
                    curl=rng.uniform(-.6,.6)
                    width=[.008,.019,.013][family]*rng.uniform(.6,1.23)
                    rows=[]
                    for u in np.linspace(0,1,7):
                        a=curve(t)+[u*L*slope,L*(.22*u-fold*u*u),side*L*u]
                        w=width*(1-u**3)+.00005
                        rows.append([a+[-w,-curl*w,0],a+[w,curl*w,0]])
                    ribbon(rows)
            name = "palm" + str(variant)
            v = np.array(verts)
            idx = np.array(faces).reshape(-1, 3)
            a, b, c = v[idx].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            norm = np.zeros_like(v)
            for j in range(3):
                np.add.at(norm, idx[:, j], normal)
            norm /= np.maximum(1e-12, np.linalg.norm(norm, axis=1, keepdims=True))
            for suffix, data, typ in [
                ("v", verts, "vec3"),
                ("n", norm, "vec3"),
                ("i", faces, "u32"),
            ]:
                buffers[name + suffix] = dict(
                    type=typ, file="foliage.bin", offset=file.tell(), count=len(data)
                )
                np.array(data, dtype="<f4" if suffix != "i" else "<u4").tofile(file)
            G[name] = dict(
                attributes=dict(POSITION=name + "v", NORMAL=name + "n"),
                indices=name + "i",
            )
    return buffers
