"""Scanned CC0 rocks (Poly Haven glTF) as instancing prototypes: each stone is recentred on
its footprint, set on y=0 and scaled so its longest horizontal side is one metre."""
import json
import shutil
import struct

import numpy as np

from common import ASSETS, FILM

# model slug -> (mesh name filter or None, roughness source, base tint, role)
SETS = {
    "namaqualand_stones_01": ("pebble", (0.30, 0.29, 0.30)),
    "rock_09": ("pebble", (0.55, 0.55, 0.58)),
    "rock_07": ("cobble", (0.50, 0.50, 0.52)),
    "moon_rock_01": ("cobble", (0.34, 0.34, 0.36)),
    "rock_moss_set_02": ("boulder", (0.62, 0.62, 0.60)),
    "boulder_01": ("boulder", (0.33, 0.31, 0.31)),
    "namaqualand_boulder_03": ("boulder", (0.28, 0.27, 0.28)),
}
_COMP = {5126: (np.float32, 4), 5123: (np.uint16, 2), 5125: (np.uint32, 4), 5121: (np.uint8, 1)}
_NUM = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _accessor(j, blob, index):
    a = j["accessors"][index]
    v = j["bufferViews"][a["bufferView"]]
    dt, size = _COMP[a["componentType"]]
    n = _NUM[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride", 0)
    if stride and stride != size * n:
        raw = np.frombuffer(blob, np.uint8, count=stride * a["count"], offset=off).reshape(a["count"], stride)[:, :size * n]
        arr = np.frombuffer(raw.tobytes(), dt).reshape(a["count"], n)
    else:
        arr = np.frombuffer(blob, dt, count=a["count"] * n, offset=off).reshape(a["count"], n)
    return arr


def load(pack):
    """Packs every stone and returns {"prototypes": [...], "materials": {...}, "images": {...}}."""
    protos, materials, images = [], {}, {}
    (FILM / "tex").mkdir(parents=True, exist_ok=True)
    for slug, (role, tint) in SETS.items():
        d = ASSETS / "models" / slug
        g = next(d.glob("*.gltf"))
        j = json.load(open(g))
        blob = open(d / j["buffers"][0]["uri"], "rb").read()
        tex = {}
        for im in j["images"]:
            name = im["uri"].split("/")[-1]
            dst = FILM / "tex" / name
            if not dst.exists():
                shutil.copy(d / im["uri"], dst)
            key = "nor" if "_nor_" in name else "diff" if "_diff_" in name else "arm" if "_arm_" in name else "rough"
            tex[key] = name
        images[f"{slug}_c"] = {"file": f"tex/{tex['diff']}", "color_space": "sRGB"}
        images[f"{slug}_n"] = {"file": f"tex/{tex['nor']}", "color_space": "Non-Color"}
        rk = "arm" if "arm" in tex else "rough"
        images[f"{slug}_r"] = {"file": f"tex/{tex[rk]}", "color_space": "Non-Color"}
        materials[f"rock_{slug}"] = {"inputs": {
            "base_color": {"image": f"{slug}_c", "factor": list(tint)},
            "geometry_normal": {"image": f"{slug}_n"},
            "specular_roughness": {"image": f"{slug}_r", "channel": "g" if rk == "arm" else "r", "factor": 0.8},
            "coat_weight": 0.55, "coat_roughness": 0.12, "coat_ior": 1.33}}
        seen = set()
        for node in j["nodes"]:
            if "mesh" not in node:
                continue
            nm = node.get("name", "")
            if "LOD" in nm and not nm.endswith("LOD0") and slug != "moon_rock_01":
                continue
            if slug == "moon_rock_01" and not nm.endswith("LOD1"):
                continue
            mi = node["mesh"]
            if mi in seen:
                continue
            seen.add(mi)
            prim = j["meshes"][mi]["primitives"][0]
            p = _accessor(j, blob, prim["attributes"]["POSITION"]).astype(np.float64)
            n = _accessor(j, blob, prim["attributes"]["NORMAL"]).astype(np.float32)
            uv = _accessor(j, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
            idx = _accessor(j, blob, prim["indices"]).astype(np.uint32).reshape(-1)
            lo, hi = p.min(0), p.max(0)
            size = max(hi[0] - lo[0], hi[2] - lo[2])
            p = (p - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) / size
            gname = f"rock_{slug}_{len(seen)}"
            protos.append({"geometry": gname, "record": pack.mesh(p, idx, normal=n, uv=uv), "material": f"rock_{slug}", "role": role,
                           "height": float((hi[1] - lo[1]) / size), "triangles": int(len(idx) // 3)})
    return {"prototypes": protos, "materials": materials, "images": images}
