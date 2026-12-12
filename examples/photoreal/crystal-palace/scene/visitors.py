from math import sin, cos, pi
import numpy as np
from scipy.interpolate import PchipInterpolator


def clothing(G, buffers, p):
    """Sewn lengths and gathered skirts, including surface normals for cloth folds."""
    with (p / "garments.bin").open("wb") as f:
        for k in range(8):
            skirt = k < 5
            name = ("skirt" if skirt else "jacket") + str(k)
            if skirt:
                profile = [
                    (0.044 + 0.007 * k, 0.438),
                    (0.15, 0.457),
                    (0.31, 0.43),
                    (0.57, 0.374),
                    (0.76, 0.29),
                    (0.89, 0.217),
                    (1.044, 0.151),
                ]
            else:
                profile = [
                    (0.57 + 0.05 * (k - 5), 0.224),
                    (0.84, 0.216),
                    (0.94, 0.184),
                    (1.05, 0.17),
                    (1.26, 0.205),
                    (1.35, 0.23),
                    (1.4, 0.171),
                    (1.43, 0.087),
                ]
            v = []
            ind = []
            curve = PchipInterpolator(*zip(*profile))
            count = 184
            for j, y in enumerate(np.linspace(profile[0][0], profile[-1][0], 36)):
                for i in range(count):
                    a = i * 2 * pi / count
                    folds = 14 + k * 2
                    ease = 1 - j / 35
                    ripple = 0.013 * sin(5 * a + y * 4 + k) + 0.007 * cos(9 * a + 2 * y)
                    tuck = (
                        0.022 * max(0, sin((y + ripple) * 52)) ** 4
                        if skirt and k in (1, 3) and y < 0.44
                        else 0
                    )
                    d = curve(y) * (
                        1
                        + (0.037 + 0.017 * ease) * sin(folds * a + y * 2 + sin(4 * a))
                        + 0.025 * cos(11 * a - y * 3 + k)
                        + tuck
                    )
                    v.append(
                        [
                            d * cos(a),
                            y + ease * ripple,
                            d * sin(a) * (0.95 if skirt else 0.76)
                            - (0.061 * ease if skirt else 0.021),
                        ]
                    )
                    if j:
                        n = j * count + i
                        l = j * count + (i + 1) % count
                        ind.extend([n - count, n, l, l, l - count, n - count])
            pts = np.array(v)
            idx = np.array(ind).reshape(-1, 3)
            a, b, c = pts[idx].transpose(1, 0, 2)
            normals = np.zeros_like(pts)
            for j in range(3):
                np.add.at(normals, idx[:, j], np.cross(b - a, c - a))
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            for suffix, data, typ in [
                ("v", v, "vec3"),
                ("i", ind, "u32"),
                ("n", normals, "vec3"),
            ]:
                buffers[name + suffix] = dict(
                    type=typ, file="garments.bin", offset=f.tell(), count=len(data)
                )
                np.array(data, dtype="<u4" if suffix == "i" else "<f4").tofile(f)
            G[name] = dict(
                attributes=dict(POSITION=name + "v", NORMAL=name + "n"),
                indices=name + "i",
            )
