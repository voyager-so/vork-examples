"""Retarget CMU's ZYX BVH joint streams in Y-up coordinates."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks
from functools import lru_cache
from pathlib import Path

parents = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 0, 9, 10, 3, 12, 13, 0, 15, 16]


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def align(a, b):
    a, b = unit(a), unit(b)
    cross = np.cross(a, b)
    return R.from_quat(np.column_stack([cross, 1 + (a * b).sum(-1)]))


@lru_cache(None)
def motion(name):
    text = Path("assets", name + ".bvh").read_text()
    head, data = text.split("MOTION")
    frames = np.loadtxt(data.strip().splitlines()[2:])[1:]
    stack = []
    bones = []
    offset = {}
    par = {}
    for line in head.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] in ["ROOT", "JOINT", "End"]:
            key = w[1]
            par[key] = stack[-1] if stack else None
            if key != "Site":
                bones.append(key)
        if w[0] == "{":
            stack.append(key)
        if w[0] == "}":
            stack.pop()
        if w[0] == "OFFSET":
            offset[stack[-1]] = np.array(w[1:], float)
        if w[0] == "CHANNELS":
            assert w[-3:] == ["Zrotation", "Yrotation", "Xrotation"]
    p = {}
    rot = {}
    for j, k in enumerate(bones):
        local = R.from_euler("ZYX", frames[:, 3 + 3 * j : 6 + 3 * j], degrees=True)
        if not j:
            p[k] = frames[:, :3]
            rot[k] = local
        else:
            b = par[k]
            p[k] = p[b] + rot[b].apply(offset[k])
            rot[k] = rot[b] * local
    iswalk = int(name.split("_")[0]) < 10 or name in [
        "37_01",
        "81_04",
        "82_11",
        "82_13",
        "93_07",
        "103_07",
        "104_19",
    ]
    if iswalk:
        direction = p["Hips"][-8] - p["Hips"][12]
        correction = R.from_euler("y", -np.arctan2(direction[0], direction[2]))
        for k in bones:
            p[k] = correction.apply(p[k])
            rot[k] = correction * rot[k]
    if not iswalk:
        front = rot["Hips"][0].apply([0, 0, 1])
        correction = R.from_euler("y", -np.arctan2(front[0], front[2]))
        for k in bones:
            p[k] = correction.apply(p[k])
            rot[k] = correction * rot[k]
    stride = p["LeftFoot"][:, 2] - p["RightFoot"][:, 2]
    if iswalk:
        peaks = find_peaks(stride, distance=85, prominence=5)[0]
        if len(peaks) < 2:
            peaks = find_peaks(-stride, distance=85, prominence=5)[0]
        assert len(peaks) > 1, (name, peaks)
        centers = (peaks[:-1] + peaks[1:]) / 2
        pick = np.argmin(abs(centers - len(frames) * 0.51))
        a, b = peaks[pick : pick + 2]
    else:
        a, b = 2, len(frames) - 2
    if name in ["13_04", "13_05", "14_30"]:
        a, b = {"13_04": (420, 880), "13_05": (420, 1150), "14_30": (1500, 2420)}[name]
        front = p["LeftLeg"][a] - p["LeftUpLeg"][a] + p["RightLeg"][a] - p["RightUpLeg"][a]
        correction = R.from_euler("y", -np.arctan2(front[0], front[2]))
        for k in bones:
            p[k] = correction.apply(p[k])
            rot[k] = correction * rot[k]
    return p, rot, a, b, iswalk


def retarget(rest, name, phase, tempo, seconds=20):
    p, r, a, b, walk = motion(name)
    count = seconds * 18 + 1
    times = np.linspace(0, seconds, count)
    clock = phase * (b - a) + times * 120 * tempo
    sample = (clock % (b - a) if walk else (b - a) - abs(clock % (2 * (b - a)) - (b - a))) + a
    if name.startswith("91_"):
        sample = np.clip(times * 120 * tempo + phase * 200 - 214, a, b)
    idx = sample.astype(int)

    def pos(k):
        return p[k][idx]

    length = np.linalg.norm(rest[9] - rest[10]) + np.linalg.norm(rest[10] - rest[11])
    factor = length / (
        np.linalg.norm(p["LeftLeg"][0] - p["LeftUpLeg"][0])
        + np.linalg.norm(p["LeftLeg"][0] - p["LeftFoot"][0])
    )
    D = (p["Hips"][b, 2] - p["Hips"][a, 2]) * factor
    speed = D * 120 * tempo / (b - a) if walk else 0
    roots = (pos("Hips") - p["Hips"][a]) * factor
    if walk:
        roots[:, 2] -= D * (sample - a) / (b - a)
        roots[:, 0] -= (p["Hips"][b, 0] - p["Hips"][a, 0]) * factor * (sample - a) / (b - a)
    glob = [r[k][idx] for k in ["Hips", "LowerBack", "Spine", "Spine1", "Neck", "Head"]]
    for side, j in [("Left", 6), ("Right", 12)]:
        for u, v, h in [("Arm", "ForeArm", j), ("ForeArm", "Hand", j + 1)]:
            delta = pos(side + v) - pos(side + u)
            if name in ["18_08", "19_08", "40_10", "137_28", "77_02"]:
                # Keep broad captured conversational gestures within a traveler's space.
                weight = np.clip((delta[:, 1] / np.linalg.norm(delta, axis=1) + 1) * 0.63, 0, 0.78)
                relaxed = np.array(
                    [0.135 if side == "Left" else -0.135, -1, 0.02 if u == "Arm" else 0.52]
                )
                if u == "ForeArm":
                    weight *= 0.66
                delta = unit(delta) * (1 - weight[:, None]) + weight[:, None] * unit(relaxed)
            glob.append(align(rest[h + 1] - rest[h], delta))
        glob.append(glob[-1])
        for u, v, h in [("UpLeg", "Leg", j + 3), ("Leg", "Foot", j + 4), ("Foot", "ToeBase", j + 5)]:
            delta = pos(side + v) - pos(side + u)
            glob.append(
                align(rest[h + 1] - rest[h] if u != "Foot" else np.array([0, -0.09, 0.145]), delta)
            )
    local = []
    positions = []
    for i, parent in enumerate(parents):
        q = (glob[parent].inv() * glob[i] if i else glob[i]).as_quat()
        q[1:] *= np.cumprod(np.where((q[:-1] * q[1:]).sum(1) < 0, -1, 1))[:, None]
        local.append(q)
        positions.append(
            roots + rest[0] if i == 0 else positions[parent] + glob[parent].apply(rest[i] - rest[parent])
        )
    floor = np.minimum(positions[11][:, 1], positions[17][:, 1])
    roots[:, 1] += 0.099 - floor
    if name in ["13_04", "13_05", "14_30"]:
        roots[:, 1] = 0.601 - rest[0, 1]
        roots[:, [0, 2]] *= 0.22
    if walk:
        # Close drift at cycle boundaries by blending samples bracketing each wrap.
        from scipy.ndimage import gaussian_filter1d

        for j, q in enumerate(local):
            local[j] = unit(gaussian_filter1d(q, 0.56, axis=0))
        roots = gaussian_filter1d(roots, 0.57, axis=0)
    return times, roots + rest[0], local, speed


if __name__ == "__main__":
    rest = np.load("generated/cast/Business_Male_01.npz")["rest"]
    for f in sorted(Path("assets").glob("*.bvh")):
        t, p, q, v = retarget(rest, f.stem, 0.4, 1)
        print(f.stem, round(v, 2), p.min(0).round(2), p.max(0).round(2))
