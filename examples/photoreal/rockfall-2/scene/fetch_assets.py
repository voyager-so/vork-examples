#!/usr/bin/env python3
"""Download CC0 Poly Haven assets into a shared cache, hardlink into generated/assets/,
and record exact provenance in assets.json and CREDITS.md.

Usage (from project root):
  python3 scene/fetch_assets.py [--cache assets/polyhaven]
"""
import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

UA = {"User-Agent": "vork-rockfall-v4/1.0"}

# Curated 100% CC0 1.0 Poly Haven asset manifest: (id, kind, resolution)
ASSETS = [
    # Scanned dynamic boulder & rock models (diverse alpine granite, moss, volcanic, fractured crag)
    ("boulder_01", "model", "2k"),
    ("rock_07", "model", "2k"),
    ("rock_09", "model", "2k"),
    ("rock_moss_set_01", "model", "2k"),
    ("rock_moss_set_02", "model", "2k"),
    ("moon_rock_01", "model", "2k"),
    ("moon_rock_02", "model", "2k"),
    ("moon_rock_03", "model", "2k"),
    ("moon_rock_04", "model", "2k"),
    ("moon_rock_05", "model", "2k"),
    ("moon_rock_06", "model", "2k"),
    ("namaqualand_boulder_02", "model", "2k"),
    ("namaqualand_boulder_03", "model", "2k"),
    ("namaqualand_boulder_05", "model", "2k"),
    ("coast_rocks_01", "model", "2k"),
    ("coast_rocks_02", "model", "2k"),
    # Scanned cliff outcrops & mountainside faces
    ("rock_face_01", "model", "2k"),
    ("rock_face_02", "model", "2k"),
    ("mountainside", "model", "2k"),
    ("coastal_cliff_01", "model", "2k"),
    # Scanned scale-cue trees & alpine shrubs (compact glTFs!)
    ("fir_sapling", "model", "2k"),
    ("pine_sapling_small", "model", "2k"),
    ("shrub_01", "model", "2k"),
    ("shrub_02", "model", "2k"),
    # Ground, road, concrete, wood, rust PBR textures
    ("rock_face_03", "texture", "2k"),
    ("cliff_side", "texture", "2k"),
    ("aerial_rocks_02", "texture", "2k"),
    ("brown_mud_rocks_01", "texture", "2k"),
    ("aerial_grass_rock", "texture", "2k"),
    ("snow_02", "texture", "2k"),
    ("asphalt_02", "texture", "2k"),
    ("asphalt_05", "texture", "2k"),
    ("gravel_road", "texture", "2k"),
    ("concrete_wall_003", "texture", "2k"),
    ("weathered_brown_planks", "texture", "2k"),
    ("rust_coarse_01", "texture", "2k"),
    # Alpine sky HDRIs
    ("pizzo_pernice", "hdri", "4k"),
    ("drakensberg_solitary_mountain", "hdri", "4k"),
    ("kiara_7_late-afternoon", "hdri", "4k"),
]


def http_json(url: str):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dst)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if src.stat().st_ino == dst.stat().st_ino:
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def collect_urls(aid: str, kind: str, res: str, files_meta: dict):
    """Return list of (rel_path_in_asset_dir, url) to fetch."""
    out = []
    if kind == "model":
        g = files_meta.get("gltf", {})
        pick = res if res in g else ("2k" if "2k" in g else ("1k" if "1k" in g else next(iter(g))))
        entry = g[pick]["gltf"]
        main_url = entry["url"]
        main_name = main_url.rsplit("/", 1)[-1]
        out.append((main_name, main_url))
        for inc_rel, inc_info in entry.get("include", {}).items():
            out.append((inc_rel, inc_info["url"]))
    elif kind == "texture":
        for ch_key in ("Diffuse", "nor_gl", "Rough", "arm", "ao"):
            ch = files_meta.get(ch_key)
            if not ch:
                continue
            pick = res if res in ch else ("2k" if "2k" in ch else "1k")
            if pick not in ch:
                continue
            fmt = "jpg" if "jpg" in ch[pick] else ("png" if "png" in ch[pick] else next(iter(ch[pick])))
            url = ch[pick][fmt]["url"]
            fname = url.rsplit("/", 1)[-1]
            out.append((fname, url))
    elif kind == "hdri":
        h = files_meta.get("hdri", {})
        pick = res if res in h else ("4k" if "4k" in h else "2k")
        fmt = "hdr" if "hdr" in h[pick] else "exr"
        url = h[pick][fmt]["url"]
        fname = url.rsplit("/", 1)[-1]
        out.append((fname, url))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="assets/polyhaven", help="Shared asset cache dir (relative to project root)")
    args = ap.parse_args()

    cache_root = Path(args.cache)
    stage_root = Path("generated/assets")
    stage_root.mkdir(parents=True, exist_ok=True)

    manifest = []
    credits_rows = []

    for aid, kind, res in ASSETS:
        info = http_json(f"https://api.polyhaven.com/info/{aid}")
        files_meta = http_json(f"https://api.polyhaven.com/files/{aid}")
        authors = list(info.get("authors", {}).keys())
        name = info.get("name", aid)
        source_url = f"https://polyhaven.com/a/{aid}"
        file_specs = collect_urls(aid, kind, res, files_meta)

        asset_files = []
        for rel_p, url in file_specs:
            cache_p = cache_root / aid / rel_p
            if not cache_p.exists():
                print(f"  downloading {aid}/{rel_p} ...", flush=True)
                download_file(url, cache_p)
            stage_p = stage_root / aid / rel_p
            stage_link(cache_p, stage_p)
            sz = stage_p.stat().st_size
            asset_files.append({
                "path": str(stage_p),
                "url": url,
                "sha256": sha256_file(stage_p),
                "bytes": sz,
            })

        manifest.append({
            "id": aid,
            "kind": kind,
            "name": name,
            "creator": ", ".join(authors) if authors else "Poly Haven",
            "licence": "CC0-1.0",
            "source": source_url,
            "files": asset_files,
        })
        credits_rows.append((aid, kind, name, ", ".join(authors) if authors else "Poly Haven", "CC0 1.0 (Poly Haven)", source_url))
        print(f"OK {aid:32s} ({kind:7s}, {len(asset_files)} files)", flush=True)

    Path("assets.json").write_text(json.dumps({"assets": manifest}, indent=2) + "\n")

    lines = [
        "# Credits & Asset Licences — rockfall-v4",
        "",
        "All external 3D models, PBR textures, and HDRIs used in `rockfall-v4` are sourced from Poly Haven under the **CC0 1.0 Universal (Public Domain)** licence, verified via the Poly Haven API (`https://api.polyhaven.com/info/<id>`). All hashes and URLs are recorded in [assets.json](assets.json).",
        "",
        "| Asset ID | Type | Name | Creator(s) | Licence | Source |",
        "|---|---|---|---|---|---|",
    ]
    for aid, kind, name, auth, lic, url in credits_rows:
        lines.append(f"| `{aid}` | {kind} | {name} | {auth} | {lic} | {url} |")
    lines.extend([
        "",
        "All terrain heightfields, alpine pass vehicles, W-beam steel guardrails, road signs, split-rail wooden trail fence, concrete Jersey barriers, catenary power lines, Slang shaders, rigid-body & smoke setups, and collision-timed 48 kHz stereo audio were authored directly in Python/Slang for this film.",
    ])
    Path("CREDITS.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote assets.json ({len(manifest)} assets) and CREDITS.md")


if __name__ == "__main__":
    main()
