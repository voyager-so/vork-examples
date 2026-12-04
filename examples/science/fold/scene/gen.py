"""Write generated/scene.json: the set (set.py), the folding sheet as rigid panels, and the camera.

Each crease-pattern facet is one mesh node whose translation and rotation are keyed every frame from binary buffers
(generated/paper.bin). The panels share one washi material; UV (0..1) spans the whole sheet so fibres run across
creases. The Slang programs and the downloaded textures are copied beside the scene, so generated/ renders on its own.

  python scene/gen.py [--fps 24] [--no-set]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from choreo import DURATION, FPS, UNIT  # noqa: E402
from shot import Shot, camera  # noqa: E402
import set as setmod  # noqa: E402

ROOT = HERE.parent
ASSETS = ROOT / "assets"
SCENE_DIR = ROOT / "generated"
TEXTURES = ["ninomaru_teien_4k.hdr", "oak_veneer_01_diff_4k.jpg", "oak_veneer_01_nor_gl_4k.jpg",
            "oak_veneer_01_rough_4k.jpg"]
PAPER_BACK = [0.62, 0.09, 0.05]  # dyed-through washi: the back is a paler vermilion


class Bin:
    def __init__(self, scene, path, name):
        self.scene, self.path, self.name = scene, path, name
        self.chunks, self.size = [], 0

    def add(self, key, typ, arr):
        comps = {"f32": 1, "u32": 1, "vec2": 2, "vec3": 3, "vec4": 4}[typ]
        dt = np.uint32 if typ == "u32" else np.float32
        data = np.ascontiguousarray(np.asarray(arr), dtype=dt).tobytes()
        self.scene.setdefault("buffers", {})[key] = {"type": typ, "file": self.name, "offset": self.size,
                                                     "count": len(data) // (4 * comps)}
        self.chunks.append(data)
        self.size += len(data)
        return key

    def write(self):
        self.path.write_bytes(b"".join(self.chunks))


SEAL = 0.0005  # metres each panel reaches past its crease edges, so stacked neighbours overlap and light can't leak


def sealed(poly):
    """Push every crease edge of a convex facet outward by SEAL; edges on the sheet's border stay put."""
    n = len(poly)
    on_border = lambda p: abs(abs(p[0]) + abs(p[1]) - 1.0) < 1e-7
    lines = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([d[1], -d[0]])  # outward for CCW
        off = 0.0 if (on_border(a) and on_border(b) and abs(abs(d[0]) - abs(d[1])) < 1e-6) else SEAL / UNIT
        lines.append((a + nrm * off, d))
    out = []
    for i in range(n):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            out.append(p2)
            continue
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        q = p1 + d1 * t
        # cap the mitre on sharp corners
        if np.linalg.norm(q - poly[i]) > 4 * SEAL / UNIT:
            q = poly[i] + (q - poly[i]) * (4 * SEAL / UNIT) / np.linalg.norm(q - poly[i])
        out.append(q)
    return np.array(out)


def facet_geometry(poly):
    """Fan-triangulated convex facet in metres (paper coords * UNIT), normal +z, UV over the whole sheet."""
    poly = sealed(poly)
    P = np.c_[poly * UNIT, np.zeros(len(poly))]
    uv = np.c_[(poly[:, 0] + poly[:, 1] + 1) / 2, (poly[:, 0] - poly[:, 1] + 1) / 2]
    idx = []
    for t in range(1, len(poly) - 1):
        idx += [0, t, t + 1]
    return {
        "attributes": {
            "POSITION": {"type": "vec3", "data": np.round(P, 7).tolist()},
            "NORMAL": {"type": "vec3", "data": [[0.0, 0.0, 1.0]] * len(poly)},
            "TEXCOORD_0": {"type": "vec2", "data": np.round(uv, 7).tolist()},
        },
        "indices": {"type": "u32", "data": idx},
    }


def fix_quat_signs(q):
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def copy_inputs(with_set):
    """Programs and textures go beside the scene, which refers to them by relative path."""
    (SCENE_DIR / "programs").mkdir(parents=True, exist_ok=True)
    for src in sorted((HERE / "programs").glob("*.slang")):
        shutil.copyfile(src, SCENE_DIR / "programs" / src.name)
    if not with_set:
        return
    (SCENE_DIR / "textures").mkdir(exist_ok=True)
    for name in TEXTURES:
        src, dst = ASSETS / "textures" / name, SCENE_DIR / "textures" / name
        if not src.is_file():
            sys.exit(f"missing {src}: run python tools/fetch_assets.py on this example first")
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--no-set", action="store_true")
    args = ap.parse_args()
    copy_inputs(not args.no_set)

    from choreo import quat_from_matrix

    shot = Shot()
    facets = shot.c.m.facets
    n = int(round(DURATION * args.fps))
    times = np.arange(n + 1) / args.fps
    trans = np.zeros((len(facets), n + 1, 3))
    rots = np.zeros((len(facets), n + 1, 4))
    eyes = np.zeros((n + 1, 3))
    tgts = np.zeros((n + 1, 3))
    for j, t in enumerate(times):
        for i, (r, tr) in enumerate(shot.panels(float(t))):
            trans[i, j] = tr
            rots[i, j] = quat_from_matrix(r)
        eyes[j], tgts[j] = camera(shot, float(t))
    # smooth the camera target a little (the model's bbox centre jumps when panels fold)
    k = int(args.fps * 0.5)
    ker = np.hanning(2 * k + 1)
    ker /= ker.sum()
    pad = np.pad(tgts, ((k, k), (0, 0)), mode="edge")
    tgts = np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(3)], axis=1)

    scene = {"version": 2, "nodes": [], "materials": {}, "programs": {}}
    facts = {}
    if not args.no_set:
        facts = setmod.add_set(scene, SCENE_DIR)
    else:
        scene["nodes"].append({"type": "mesh", "name": "desk", "geometry": {"std": "box", "size": [1.6, 0.03, 0.84]},
                               "translation": [0, -0.015, 0], "materials": [{"inputs": {"base_color": [0.4, 0.25, 0.12]}}]})
        scene["nodes"].append({"type": "light", "name": "sun", "shape": "sun", "energy": 6.0, "angle": 0.01,
                               "translation": [-2, 2, -6], "target": [0, 0, 0]})
    scene["programs"].setdefault("paper", {"file": "programs/paper.slang"})
    scene["materials"]["paper"] = setmod.paper_material(back=PAPER_BACK)

    B = Bin(scene, SCENE_DIR / "paper.bin", "paper.bin")
    B.add("key_times", "f32", times)
    tracks = []
    children = []
    for i, f in enumerate(facets):
        name = f"panel{i:03d}"
        children.append({"type": "mesh", "name": name, "geometry": facet_geometry(f.poly), "materials": ["paper"],
                         "translation": np.round(trans[i, 0], 6).tolist(), "rotation": np.round(rots[i, 0], 7).tolist()})
        B.add(f"{name}_t", "vec3", trans[i])
        B.add(f"{name}_r", "vec4", fix_quat_signs(rots[i]))
        tracks.append({"path": ["nodes", name, "translation"], "keys": {"times": "key_times", "values": f"{name}_t"}})
        tracks.append({"path": ["nodes", name, "rotation"], "keys": {"times": "key_times", "values": f"{name}_r"}})
    scene["nodes"].append({"type": "node", "name": "paper", "children": children})

    # camera: point target keyed in world space
    B.add("cam_t", "vec3", eyes)
    B.add("cam_aim", "vec3", tgts)
    scene["materials"]["lens"] = {"program": "std/camera", "inputs": {
        "lens": 40.0, "clip_start": 0.01, "use_dof": True, "aperture_fstop": 5.6,
        "focus_distance": float(np.linalg.norm(eyes[0] - tgts[0]))}}
    scene["nodes"].append({"type": "camera", "name": "cam", "translation": np.round(eyes[0], 6).tolist(),
                           "target": np.round(tgts[0], 6).tolist(), "material": "lens"})
    tracks.append({"path": ["nodes", "cam", "translation"], "keys": {"times": "key_times", "values": "cam_t"}})
    tracks.append({"path": ["nodes", "cam", "target"], "keys": {"times": "key_times", "values": "cam_aim"}})
    focus = np.linalg.norm(eyes - tgts, axis=1)
    # in flight the smoothed aim lags the crane: focus on the crane's own depth along the view axis
    from shot import TAKEOFF
    for j, t in enumerate(times):
        w = min(1.0, max(0.0, (t - (TAKEOFF + 0.1)) / 0.25))
        if w > 0:
            fwd = (tgts[j] - eyes[j]) / np.linalg.norm(tgts[j] - eyes[j])
            depth = float(np.dot(shot.crane_center(float(t)) - eyes[j], fwd))
            focus[j] = focus[j] * (1 - w) + depth * w
    B.add("cam_focus", "f32", focus)
    # stop down for the flight: the crane flies along the view axis and is ~12 cm deep
    fstop = np.array([5.6 + (16.0 - 5.6) * min(1.0, max(0.0, (t - (TAKEOFF + 0.1)) / 0.4)) for t in times])
    B.add("cam_fstop", "f32", fstop)
    tracks.append({"path": ["materials", "lens", "inputs", "aperture_fstop"],
                   "keys": {"times": "key_times", "values": "cam_fstop"}})
    tracks.append({"path": ["materials", "lens", "inputs", "focus_distance"],
                   "keys": {"times": "key_times", "values": "cam_focus"}})
    B.write()

    scene["animation"] = [{"name": "fold", "tracks": tracks}]
    scene["render"] = {"camera": "cam", "resolution": [1920, 1080], "fps": args.fps, "duration": DURATION,
                       "motion_blur": {"shutter": 0.5},
                       # an unused AOV turns adaptive sampling off, so paper grain and dust hold still frame to frame
                       "aovs": [{"name": "fullbudget", "type": "value"}]}
    out = SCENE_DIR / "scene.json"
    out.write_text(json.dumps(scene, separators=(",", ":")))
    print(f"wrote {out}: {len(facets)} panels, {n + 1} keys, set facts: {sorted(facts)}")


if __name__ == "__main__":
    main()
