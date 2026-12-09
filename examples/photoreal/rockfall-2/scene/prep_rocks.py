#!/usr/bin/env python3
"""Prepare CC0 scanned rock library from generated/assets/ for vork 0.9.0 rigid & scatter use.

- Extracts watertight photogrammetry rock meshes across 16 CC0 Poly Haven rock models,
  shifts each to exact volumetric COM, normalizes max extent to 1.0 m, writes compact
  little-endian binary buffers (POSITION, NORMAL, TEXCOORD_0, u32 INDICES), and computes
  a 44-vertex convex hull (strictly under vork's 48-vertex limit).
- Also records exact local bounding boxes of static prop glTFs (conifers, shrubs, utility
  poles, cliff faces) so downstream placement scripts plant them with millimetre accuracy.

Usage (from project root):
  python3 scene/prep_rocks.py
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np

ASSETS_DIR = Path("generated/assets")
OUT_DIR = Path("generated/rock_lib")

COMP_DT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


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
    v0 = pos[idx[:, 0]].astype(np.float64)
    v1 = pos[idx[:, 1]].astype(np.float64)
    v2 = pos[idx[:, 2]].astype(np.float64)
    v_tet = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    total_vol = float(np.sum(v_tet))
    if abs(total_vol) < 1e-12:
        return pos.mean(axis=0), abs(total_vol)
    com = np.sum(v_tet[:, None] * (v0 + v1 + v2) * 0.25, axis=0) / total_vol
    return com, total_vol


def fibonacci_sphere(n=500):
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)], axis=1)


def compute_hull_vertices(pos: np.ndarray, max_verts=44):
    dirs = fibonacci_sphere(600)
    extras = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if x == 0 and y == 0 and z == 0:
                    continue
                v = np.array([x, y, z], dtype=np.float64)
                extras.append(v / np.linalg.norm(v))
    dirs = np.vstack([dirs, np.array(extras)])
    dots = pos.astype(np.float64) @ dirs.T
    best_idx = np.unique(np.argmax(dots, axis=0))
    cand = pos[best_idx].astype(np.float64)

    ext = float(np.max(cand.max(0) - cand.min(0)))
    q = np.round(cand / max(ext * 1e-3, 1e-6)).astype(np.int64)
    _, uniq_i = np.unique(q, axis=0, return_index=True)
    cand = cand[np.sort(uniq_i)]

    if len(cand) <= max_verts:
        return cand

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


def find_gltf_textures(model_dir: Path):
    tex_dir = model_dir / "textures"
    if not tex_dir.is_dir():
        tex_dir = model_dir
    out = {}
    is_arm = False
    for p in sorted(tex_dir.iterdir()):
        if not p.is_file():
            continue
        ln = p.name.lower()
        if "diff" in ln and "diff" not in out:
            out["diff"] = str(p)
        elif "nor_gl" in ln and "nor" not in out:
            out["nor"] = str(p)
        elif "_arm_" in ln and "mr" not in out:
            out["mr"] = str(p)
            is_arm = True
        elif "rough" in ln and "mr" not in out:
            out["mr"] = str(p)
    return out, is_arm


def inspect_gltf_bounds(gltf_path: Path):
    g = json.loads(gltf_path.read_text())
    bin_path = gltf_path.parent / g["buffers"][0]["uri"]
    bin_data = bin_path.read_bytes()
    mins, maxs = [], []
    nodes_info = []
    for mi, mesh in enumerate(g.get("meshes", [])):
        m_mins, m_maxs = [], []
        for prim in mesh.get("primitives", []):
            pos = read_accessor(g, bin_data, prim["attributes"]["POSITION"])
            m_mins.append(pos.min(axis=0))
            m_maxs.append(pos.max(axis=0))
        if m_mins:
            lo = np.min(m_mins, axis=0)
            hi = np.max(m_maxs, axis=0)
            mins.append(lo)
            maxs.append(hi)
            nodes_info.append({
                "mesh_idx": mi,
                "name": mesh.get("name", f"mesh_{mi}"),
                "min": [round(float(x), 4) for x in lo],
                "max": [round(float(x), 4) for x in hi],
                "size": [round(float(x), 4) for x in (hi - lo)],
            })
    overall_lo = np.min(mins, axis=0) if mins else np.zeros(3)
    overall_hi = np.max(maxs, axis=0) if maxs else np.zeros(3)
    return {
        "file": str(gltf_path),
        "min": [round(float(x), 4) for x in overall_lo],
        "max": [round(float(x), 4) for x in overall_hi],
        "size": [round(float(x), 4) for x in (overall_hi - overall_lo)],
        "meshes": nodes_info,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # All 16 scanned CC0 rock models (dropping smooth stone_01!)
    rock_models = [
        "boulder_01",
        "rock_07",
        "rock_09",
        "rock_moss_set_01",
        "rock_moss_set_02",
        "moon_rock_01",
        "moon_rock_02",
        "moon_rock_03",
        "moon_rock_04",
        "moon_rock_05",
        "moon_rock_06",
        "namaqualand_boulder_02",
        "namaqualand_boulder_03",
        "namaqualand_boulder_05",
        "coast_rocks_01",
        "coast_rocks_02",
    ]

    catalog = {}
    for mid in rock_models:
        mdir = ASSETS_DIR / mid
        gltfs = sorted(mdir.glob("*.gltf"))
        if not gltfs:
            print(f"WARN missing gltf for {mid}")
            continue
        gltf_p = gltfs[0]
        g = json.loads(gltf_p.read_text())
        bin_data = (gltf_p.parent / g["buffers"][0]["uri"]).read_bytes()
        tmap, is_arm = find_gltf_textures(mdir)
        if not all(k in tmap for k in ("diff", "nor", "mr")):
            print(f"WARN incomplete textures for {mid}: {tmap}")
            continue

        meshes = g.get("meshes", [])
        # Skip LOD duplicates (models whose mesh names include LOD1/LOD2/LOD3)
        selected = []
        for mi, mesh in enumerate(meshes):
            mname = mesh.get("name", "").lower()
            if any(tag in mname for tag in ("lod1", "lod2", "lod3", "lod4", "_low")):
                continue
            selected.append(mi)
        if not selected:
            selected = [0]

        kept = 0
        for mi in selected:
            mesh = meshes[mi]
            if not mesh.get("primitives"):
                continue
            prim = mesh["primitives"][0]
            if "POSITION" not in prim["attributes"] or "TEXCOORD_0" not in prim["attributes"] or "indices" not in prim:
                continue
            pos = read_accessor(g, bin_data, prim["attributes"]["POSITION"]).astype(np.float64)
            nor = read_accessor(g, bin_data, prim["attributes"]["NORMAL"]).astype(np.float64) if "NORMAL" in prim["attributes"] else None
            uv = read_accessor(g, bin_data, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
            idx = read_accessor(g, bin_data, prim["indices"]).astype(np.uint32).reshape(-1, 3)
            if len(idx) < 40:
                continue

            # Check closedness (allow tiny open bottom <= 12 edges ONLY on non-physics? No — keep rigid rocks strictly watertight!)
            bnd = check_closed(pos, idx)
            if bnd > 0:
                print(f"  skip {mid}[{mi}] ({mesh.get('name','')}) bnd_edges={bnd}")
                continue

            com, vol = volumetric_com_and_volume(pos, idx)
            if vol < 0:
                idx = idx[:, [0, 2, 1]]
                vol = -vol
            pos = pos - com[None, :]
            ext = float(np.max(pos.max(0) - pos.min(0)))
            if ext < 1e-6:
                continue
            pos = (pos / ext).astype(np.float32)
            vol_unit = float(vol / (ext ** 3))

            if nor is None:
                # Compute smooth vertex normals
                nor = np.zeros_like(pos, dtype=np.float64)
                e1 = pos[idx[:, 1]] - pos[idx[:, 0]]
                e2 = pos[idx[:, 2]] - pos[idx[:, 0]]
                fn = np.cross(e1, e2)
                for k in range(3):
                    np.add.at(nor, idx[:, k], fn)
            nlen = np.linalg.norm(nor, axis=1, keepdims=True)
            nor = np.where(nlen > 1e-6, nor / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0])).astype(np.float32)

            hull = compute_hull_vertices(pos, max_verts=24)
            key = mid if len(selected) == 1 else f"{mid}_p{mi}"
            bin_out = OUT_DIR / f"{key}.bin"
            pb = pos.astype("<f4").tobytes()
            nb = nor.astype("<f4").tobytes()
            ub = uv.astype("<f4").tobytes()
            ib = idx.reshape(-1).astype("<u4").tobytes()
            bin_out.write_bytes(pb + nb + ub + ib)

            bbox = pos.max(0) - pos.min(0)
            catalog[key] = {
                "model_id": mid,
                "bin": str(bin_out),
                "vcount": len(pos),
                "icount": int(idx.size),
                "off_pos": 0,
                "off_nor": len(pb),
                "off_uv": len(pb) + len(nb),
                "off_idx": len(pb) + len(nb) + len(ub),
                "vol_unit": round(vol_unit, 6),
                "bbox_unit": [round(float(x), 4) for x in bbox],
                "hull_unit": [[round(float(x), 5) for x in pt] for pt in hull],
                "textures": tmap,
                "is_arm": is_arm,
            }
            kept += 1
            print(f"OK rock {key:28s} tris={len(idx):6d} vol={vol_unit:.4f} hull={len(hull)} bbox={[round(float(x),2) for x in bbox]}")
        if kept == 0:
            print(f"NOTE {mid}: 0 watertight meshes (will use as static outcrop if needed)")

    # Record environment texture & HDRI paths
    env_assets = {}
    for tid in [
        "rock_face_03", "cliff_side", "aerial_rocks_02", "brown_mud_rocks_01",
        "aerial_grass_rock", "snow_02", "asphalt_02", "asphalt_05", "gravel_road",
        "concrete_wall_003", "weathered_brown_planks", "rust_coarse_01",
        "pizzo_pernice", "drakensberg_solitary_mountain", "kiara_7_late-afternoon",
    ]:
        tdir = ASSETS_DIR / tid
        if not tdir.is_dir():
            continue
        entry = {}
        for p in sorted(tdir.iterdir()):
            if not p.is_file():
                continue
            ln = p.name.lower()
            if ln.endswith(".hdr") or ln.endswith(".exr"):
                entry["hdr"] = str(p)
            elif "diff" in ln:
                entry["diff"] = str(p)
            elif "nor_gl" in ln:
                entry["nor"] = str(p)
            elif "rough" in ln:
                entry["rough"] = str(p)
            elif "_arm_" in ln:
                entry["arm"] = str(p)
        env_assets[tid] = entry

    # Inspect static glTF asset bounds (trees, shrubs, power poles, cliff faces)
    static_models = {}
    for smid in [
        "fir_sapling", "pine_sapling_small", "shrub_01", "shrub_02",
        "modular_electricity_poles", "rock_face_01", "rock_face_02",
        "mountainside", "coastal_cliff_01",
    ]:
        sdir = ASSETS_DIR / smid
        gltfs = sorted(sdir.glob("*.gltf")) if sdir.is_dir() else []
        if gltfs:
            static_models[smid] = inspect_gltf_bounds(gltfs[0])
            b = static_models[smid]
            print(f"OK static {smid:26s} size={b['size']} min_y={b['min'][1]:.3f} meshes={len(b['meshes'])}")

    (OUT_DIR / "catalog.json").write_text(json.dumps({
        "rocks": catalog,
        "env_assets": env_assets,
        "static_models": static_models,
    }, indent=2) + "\n")
    print(f"Wrote {OUT_DIR/'catalog.json'}: {len(catalog)} watertight rock variants, {len(env_assets)} env assets, {len(static_models)} static models")


if __name__ == "__main__":
    main()
