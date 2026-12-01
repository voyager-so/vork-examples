#!/usr/bin/env python3
"""Prepare the sky maps and copy the Slang programs next to the generated scenes."""

import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "generated"


def main():
    sky_dir = GENERATED / "env"
    sky_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "scene/shaders", GENERATED / "shaders", dirs_exist_ok=True)

    manifest = json.loads((ROOT / "example.json").read_text())
    for asset in manifest["assets"]:
        if not asset["file"].endswith(".hdr"):
            continue
        source = ROOT / "assets" / asset["file"]
        sky = sky_dir / source.name
        shutil.copyfile(source, sky)
        name = sky.stem.removesuffix("_8k")
        settings = {"file": f"env/{sky.name}", "output": f"env/{name}_w.exr"}
        result = subprocess.run(
            ["vork", "std", "environment", json.dumps(settings)],
            cwd=GENERATED,
            check=True,
            capture_output=True,
            text=True,
        )
        fragment = json.loads(result.stdout)
        # Each scene supplies the asset paths, orientation and sky energy.
        (sky_dir / f"{name}_frag.json").write_text(json.dumps({"nodes": fragment["nodes"]}) + "\n")
        print(f"Prepared {sky.name}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr or str(error))
