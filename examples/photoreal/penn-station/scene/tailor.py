"""Procedural pleated wool coats weighted to the Rocketbox spine, pelvis and thighs."""

import numpy as np
from math import sin, cos, pi, tau


def coat(code, rest, style, buf, geo):
    k = code + "_coat" + str(style)
    if k in geo:
        return k
    h = rest[0, 1]
    top = rest[4, 1] - h
    width = abs(rest[6, 0])
    rows = [
        (-[0.35, 0.485, 0.22][style], width + 0.051, 0.217),
        (-0.21, width + 0.04, 0.182),
        (-0.093, width + 0.029, 0.172),
        (0.027, width + 0.006, 0.162),
        (0.133, width - 0.002, 0.15),
        (0.31, width + 0.013, 0.165),
        (top - 0.116, width + 0.028, 0.17),
        (top - 0.052, width + 0.019, 0.156),
        (top - 0.012, width * 0.66, 0.129),
        (top + 0.018, 0.096, 0.101),
    ]
    n = 48
    points = []
    norm = []
    idx = []
    weights = []
    indices = []
    for j, (y, w, d) in enumerate(rows):
        for i in range(n):
            theta = tau * i / (n - 1)
            front = 1 - abs(theta / pi - 1)
            gap = 0.025 + max(0, -y) * 0.5 + max(0, y - 0.31) * 0.69
            a = theta + gap * (1 - theta / pi)
            fold = (
                0.012 * cos(11 * a + style) + 0.005 * sin(21 * a - y) + 0.006 * sin(a * 7 + 0.1)
            ) * min(1, max(0.19, 0.32 - y * 1.7))
            pos = [(w + fold) * sin(a), h + y + 0.008 * sin(a * 7 + style), 0.01 + (d + fold) * cos(a)]
            points.append(pos)
            norm.append([sin(a), 0.12, cos(a)])
            if y <= 0.03:
                influence = min(0.87, max(0, -y * 2.95))
                left = 0.5 + 0.5 * np.tanh(4 * sin(a))
                idx.append([0, 9, 15, 0])
                weights.append([1 - influence, left * influence, (1 - left) * influence, 0])
            else:
                t = np.clip((y - 0.13) / 0.16, 0, 2)
                s = int(t)
                idx.append([1 + s, min(3, 2 + s), 0, 0])
                weights.append([1 - t + s, t - s, 0, 0])
            if i and j:
                m = j * n + i
                indices.extend([m - n - 1, m - n, m, m - n - 1, m, m - 1])
    P = np.array(points).reshape(-1, n, 3)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)).reshape(-1, 3)
    N /= np.maximum(np.linalg.norm(N, axis=1)[:, None], 0.0001)
    geo[k] = dict(
        attributes=dict(
            POSITION=buf(P.reshape(-1, 3), "vec3"),
            NORMAL=buf(N, "vec3"),
            JOINTS_0=buf(idx, "uvec4"),
            WEIGHTS_0=buf(weights, "vec4"),
        ),
        indices=buf(indices, "u32"),
    )
    return k
