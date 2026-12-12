"""Retarget cyclic angles about Rocketbox pivots, then ground the lower sole."""

import numpy as np
from scipy.spatial.transform import Rotation
from math import sin, cos, pi
from gestures import pose


def animate(nodes, bones, parents, clip, i, speed, scale, group):
    n = len(clip["root"])
    moving = speed > 0
    female = i % 2
    pace = speed / (1.27 * scale) if moving else 0.17 + 0.014 * (i % 5)
    phase = i * 31
    keys = {k: [] for k in nodes}
    sway = []
    # Pitch axis is X. The local character faces +Z. Shoulder adduction
    # rotates in Z first, and arm swing is applied after the rest correction.
    for tick in list(range(0, n, 4)) + [n]:
        j = (tick + phase) % n
        u = j * 2 * pi / n
        time = tick / 120
        lean = sin(u) * 0.55 + sin(2 * u) * 0.15
        contact = []
        world = {}
        roll = clip["root"][j, 5] * 0.37 if moving else lean * 1.55
        pelvis = clip["root"][j, 4] * 0.73 if moving else lean * 6
        pelvisPitch = 2.8 + 1.35 * cos(2 * u) if moving else 2.6 * sin(u)
        for k, parent in parents.items():
            side = k[:1].lower()
            sign = 1 if side == "l" else -1
            x = y = z = 0
            if k == "Pelvis":
                x, y, z = pelvisPitch, pelvis, roll
            elif k == "Spine1":
                x = clip["upperback"][j, 0] * 0.36 if moving else 1.9 * sin(u)
                y = (
                    -1.71 * pelvis + clip["thorax"][j, 1] * 0.68
                    if moving
                    else 7 * cos(u + i)
                )
                z = -0.92 * roll
            elif k == "Head":
                x = 4 * (1 + sin(u + i)) + (7 if i % 4 == 1 else 0)
                y = clip["head"][j, 1] + (7 if moving else 29) * sin(u + i * 0.4)
                z = -roll * 0.4 + 2 * cos(u)
            elif "Thigh" in k:
                x = (
                    0.83 * clip[side + "femur"][j, 0] - pelvisPitch + 1
                    if moving
                    else -pelvisPitch + sign * (5 + 2 * sin(i + u))
                )
                z = -roll * 0.9 - sign * 1.7
            elif "Calf" in k:
                x = (
                    0.82 * clip[side + "tibia"][j, 0]
                    if moving
                    else (1 + sign * sin(i)) * 3
                )
            elif "Foot" in k:
                x = (
                    -0.78 * (clip[side + "femur"][j, 0] + clip[side + "tibia"][j, 0])
                    + 0.24 * clip[side + "foot"][j, 0]
                    if moving
                    else -sign * (5 + 2 * sin(i + u))
                )
            if "Arm" in k or "Forearm" in k:
                swing=np.deg2rad(clip[side+"humerus"][j,0]+27)
                rotation=pose(bones,side,i,u,moving,swing)[int("Forearm" in k)]
            else:
                rotation = Rotation.from_euler("zxy", [z, x, y], degrees=True)
            keys[k].append([time, rotation.as_quat().tolist()])
            if parent:
                base, ori = world[parent]
                pos = base + ori.apply(bones[k] - bones[parent])
                ori = ori * rotation
            else:
                pos = bones[k]
                ori = rotation
            world[k] = (pos, ori)
            if k.endswith("Foot"):
                samples = pos + ori.apply(
                    [[0, -bones[k][1] + 0.009, 0.145], [0, -bones[k][1], -0.054]]
                )
                contact.extend(samples[:, 1])
        root = clip["root"]
        side_shift = (
            0.045 * (root[j, 0] - root[:, 0].mean()) if moving else 0.019 * sin(u)
        )
        sway.append([time, [float(side_shift), float(0.001 - min(contact)), 0]])
    for k, node in nodes.items():
        node["rotation"] = keys[k][0][1]
        node["animation"] = [
            dict(loop=True, speed=pace, tracks=[dict(path=["rotation"], keys=keys[k])])
        ]
    group.update(
        translation=sway[0][1],
        animation=[
            dict(loop=True, speed=pace, tracks=[dict(path=["translation"], keys=sway)])
        ],
    )
    return pace
