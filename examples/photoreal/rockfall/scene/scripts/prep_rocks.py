#!/usr/bin/env python3
"""Prepare CC0 Poly Haven scanned rocks and textures for vork 0.9.0.

- Hardlinks needed textures and HDRIs from ../assets/polyhaven/
  into work/tex/ (zero extra disk space).
- Extracts watertight photogrammetry rock meshes from GLTFs, shifts each to its
  exact volumetric center of mass (tetrahedron integration), normalizes its max
  dimension to 1.0 m (saving original aspect & volume), writes compact little-endian
  binary buffers for POSITION, NORMAL, TEXCOORD_0, and u32 INDICES, and computes
  a 44-vertex extreme convex hull in local normalized coordinates.
"""
import json
import os
from collections import Counter
from pathlib import Path
import numpy as np

ASSETS_PH = Path(__file__).resolve().parents[2] / "assets" / "polyhaven"
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
ROCK_DIR = WORK / "rock_lib"
TEX_DIR = WORK / "tex"

COMP_DT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def hardlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.stat().st_ino == dst.stat().st_ino:
            return
        dst.unlink()
    os.link(src, dst)


def read_accessor(g, bin_data, idx):
    acc = g["accessors"][idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dt = COMP_DT[acc["componentType"]]
    ncomp = TYPE_N[acc["type"]]
    count = acc["count"]
    stride = bv.get("byteStride")
    item_sz = np.dtype(dt).itemsize * ncomp
    if not stride or stride == item_sz:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=off).reshape(count, ncomp)
    else:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=count * stride, offset=off).reshape(count, stride)
        arr = np.frombuffer(raw[:, :item_sz].tobytes(), dtype=dt).reshape(count, ncomp)
    return arr[:, 0].copy() if ncomp == 1 else arr.copy()


def volumetric_com_and_volume(pos: np.ndarray, idx: np.ndarray):
    """Exact signed volume and center of mass via signed tetrahedra."""
    v0 = pos[idx[:, 0]].astype(np.float64)
    v1 = pos[idx[:, 1]].astype(np.float64)
    v2 = pos[idx[:, 2]].astype(np.float64)
    v_tet = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    total_vol = float(np.sum(v_tet))
    if abs(total_vol) < 1e-12:
        return pos.mean(axis=0), abs(total_vol)
    com = np.sum(v_tet[:, None] * (v0 + v1 + v2) * 0.25, axis=0) / total_vol
    return com, total_vol


def fibonacci_sphere(n=400):
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)], axis=1)


def compute_hull_vertices(pos: np.ndarray, max_verts=44):
    """Select up to max_verts well-spaced extreme vertices on the 3D convex hull."""
    dirs = fibonacci_sphere(600)
    # Include axis-aligned and diagonal directions to preserve flat faces cleanly
    extras = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if x == 0 and y == 0 and z == 0:
                    continue
                v = np.array([x, y, z], dtype=np.float64)
                extras.append(v / np.linalg.norm(v))
    dirs = np.vstack([dirs, np.array(extras)])
    dots = pos.astype(np.float64) @ dirs.T  # (V, D)
    best_idx = np.unique(np.argmax(dots, axis=0))
    cand = pos[best_idx].astype(np.float64)

    # Deduplicate near-coincident extreme points
    ext = float(np.max(cand.max(0) - cand.min(0)))
    q = np.round(cand / max(ext * 1e-3, 1e-6)).astype(np.int64)
    _, uniq_i = np.unique(q, axis=0, return_index=True)
    cand = cand[np.sort(uniq_i)]

    if len(cand) <= max_verts:
        return cand

    # Farthest-point sampling seeded by the extremal diameter pair
    # Pick vertex farthest from origin, then farthest from that
    i0 = int(np.argmax(np.sum(cand ** 2, axis=1)))
    chosen = [i0]
    min_d2 = np.sum((cand - cand[i0]) ** 2, axis=1)
    while len(chosen) < max_verts:
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] <= 1e-10:
            break
        chosen.append(nxt)
        d2 = np.sum((cand - cand[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return cand[chosen]


def check_closed(pos: np.ndarray, idx: np.ndarray):
    ext = float(np.max(pos.max(0) - pos.min(0)))
    q = np.round(pos / max(ext * 1e-4, 1e-7)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    widx = inv[idx]
    edges = Counter()
    for a, b, c in widx:
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            edges[(min(u, v), max(u, v))] += 1
    return sum(1 for c in edges.values() if c == 1)


def main():
    ROCK_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # Selected watertight scanned rock models (model_id, mesh_indices_to_extract)
    # Note: moon_rock_01 has LODs in m[0..3], so we take m[0] only.
    # rock_moss_set_01 m[3] and rock_moss_set_02 m[2] have tiny holes, so skip them for clean closed tumbling!
    rock_specs = [
        ("boulder_01", [0]),
        ("rock_07", [0]),
        ("rock_09", [0]),
        ("stone_01", [0]),
        ("rock_moss_set_01", [0, 1, 2, 4, 5]),
        ("rock_moss_set_02", [0, 1, 3, 4, 5, 6]),
        ("moon_rock_01", [0]),
        ("moon_rock_02", [0]),
        ("moon_rock_03", [0]),
        ("moon_rock_04", [0]),
    ]

    catalog = {}
    tex_registry = {}

    for model_id, mesh_indices in rock_specs:
        d = ASSETS_PH / model_id
        gltfs = list(d.glob("*.gltf"))
        if not gltfs:
            print(f"SKIP missing {model_id}")
            continue
        g = json.loads(gltfs[0].read_text())
        bin_data = (d / g["buffers"][0]["uri"]).read_bytes()

        # Hardlink textures for this rock model
        mat0 = g["materials"][0]
        pbr = mat0.get("pbrMetallicRoughness", {})
        img_map = {}
        for role, tex_ref in [
            ("diff", pbr.get("baseColorTexture")),
            ("mr", pbr.get("metallicRoughnessTexture")),
            ("nor", mat0.get("normalTexture")),
        ]:
            if tex_ref is None:
                continue
            tex_obj = g["textures"][tex_ref["index"]]
            img_obj = g["images"][tex_obj["source"]]
            src = d / img_obj["uri"]
            dst_name = f"{model_id}_{role}{src.suffix}"
            dst = TEX_DIR / dst_name
            hardlink(src, dst)
            img_map[role] = f"work/tex/{dst_name}"
        tex_registry[model_id] = img_map

        for mi in mesh_indices:
            if mi >= len(g["meshes"]):
                continue
            m = g["meshes"][mi]
            p = m["primitives"][0]
            pos = read_accessor(g, bin_data, p["attributes"]["POSITION"]).astype(np.float32)
            nor = read_accessor(g, bin_data, p["attributes"]["NORMAL"]).astype(np.float32)
            uv = read_accessor(g, bin_data, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
            idx = read_accessor(g, bin_data, p["indices"]).astype(np.uint32).reshape(-1, 3)

            bnd = check_closed(pos, idx)
            com, vol = volumetric_com_and_volume(pos, idx)
            if vol < 0:
                idx = idx[:, [0, 2, 1]]
                nor = -nor
                vol = -vol

            # Shift to exact center of mass & normalize so max bbox extent = 1.0 m
            pos_c = (pos.astype(np.float64) - com[None, :])
            dims = pos_c.max(0) - pos_c.min(0)
            max_ext = float(np.max(dims))
            pos_n = (pos_c / max_ext).astype(np.float32)
            vol_n = float(vol / (max_ext ** 3))
            dims_n = (dims / max_ext).tolist()
            bmin_n = pos_n.min(0).tolist()
            bmax_n = pos_n.max(0).tolist()

            # Normalize normals cleanly
            nlen = np.linalg.norm(nor, axis=1, keepdims=True)
            nor = np.where(nlen > 1e-6, nor / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float32)

            hull = compute_hull_vertices(pos_n, max_verts=44)

            rock_key = f"{model_id}" if len(mesh_indices) == 1 else f"{model_id}_p{mi}"
            out_bin = ROCK_DIR / f"{rock_key}.bin"

            # Pack POSITION, NORMAL, TEXCOORD_0, INDICES into one 4-byte-aligned binary file
            pos_bytes = pos_n.astype("<f4").tobytes()
            nor_bytes = nor.astype("<f4").tobytes()
            uv_bytes = uv.astype("<f4").tobytes()
            idx_bytes = idx.reshape(-1).astype("<u4").tobytes()

            off_pos = 0
            off_nor = len(pos_bytes)
            off_uv = off_nor + len(nor_bytes)
            off_idx = off_uv + len(uv_bytes)
            out_bin.write_bytes(pos_bytes + nor_bytes + uv_bytes + idx_bytes)

            catalog[rock_key] = {
                "model_id": model_id,
                "mesh_index": mi,
                "bin": f"work/rock_lib/{rock_key}.bin",
                "vcount": int(len(pos_n)),
                "icount": int(idx.size),
                "off_pos": off_pos,
                "off_nor": off_nor,
                "off_uv": off_uv,
                "off_idx": off_idx,
                "vol_unit": vol_n,
                "dims_unit": [round(x, 5) for x in dims_n],
                "bmin_unit": [round(x, 5) for x in bmin_n],
                "bmax_unit": [round(x, 5) for x in bmax_n],
                "bnd_edges": int(bnd),
                "hull_unit": [[round(float(x), 5) for x in v] for v in hull],
                "textures": img_map,
                "is_arm": ("arm" in Path(img_map.get("mr", "")).name or model_id in ("boulder_01", "rock_07", "rock_09", "stone_01", "moon_rock_01", "moon_rock_02", "moon_rock_03", "moon_rock_04")),
            }
            print(f"OK {rock_key:22s} verts={len(pos_n):6d} tris={len(idx):6d} bnd={bnd:2d} vol_u={vol_n:.4f} hull={len(hull)} dims={[round(x,2) for x in dims_n]}")

    # Also hardlink rock_face_01 GLTF + bin + textures into work/assets/rock_face_01/ for static cliff dressing
    rf_src = ASSETS_PH / "rock_face_01"
    if rf_src.exists():
        for p in rf_src.rglob("*"):
            if p.is_file():
                rel = p.relative_to(rf_src)
                hardlink(p, WORK / "assets" / "rock_face_01" / rel)
        print("OK hardlinked rock_face_01 static cliff asset")

    # Hardlink HDRIs and terrain/prop PBR textures
    extra_tex_dirs = {
        "pizzo_pernice": ASSETS_PH / "pizzo_pernice",
        "alps_field": ASSETS_PH / "alps_field",
        "aerial_rocks_02": ASSETS_PH / "aerial_rocks_02",
        "snow_02": ASSETS_PH / "snow_02",
        "cliff_side": ASSETS_PH / "cliff_side",
        "weathered_brown_planks": ASSETS_PH / "weathered_brown_planks",
        "asphalt_05": ASSETS_PH / "asphalt_05",
        "concrete_wall_003": ASSETS_PH / "concrete_wall_003",
        "rust_coarse_01": ASSETS_PH / "rust_coarse_01",
    }
    env_assets = {}
    for key, src_dir in extra_tex_dirs.items():
        if not src_dir.exists():
            print(f"WARN missing {src_dir}")
            continue
        files_out = {}
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                dst = TEX_DIR / f"{key}_{p.name}"
                hardlink(p, dst)
                lname = p.name.lower()
                if lname.endswith(".hdr"):
                    files_out["hdr"] = f"work/tex/{dst.name}"
                elif "diff" in lname:
                    files_out["diff"] = f"work/tex/{dst.name}"
                elif "nor" in lname:
                    files_out["nor"] = f"work/tex/{dst.name}"
                elif "rough" in lname:
                    files_out["rough"] = f"work/tex/{dst.name}"
                else:
                    files_out[p.stem] = f"work/tex/{dst.name}"
        env_assets[key] = files_out
        print(f"OK linked {key}: {list(files_out.keys())}")

    meta = {"rocks": catalog, "env_assets": env_assets}
    (ROCK_DIR / "catalog.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(catalog)} rock prototypes to {ROCK_DIR / 'catalog.json'}")


if __name__ == "__main__":
    main()
