"""Prepare texture maps, scan variants, the coupé and the sky lighting."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oi
from PIL import Image
from scipy.ndimage import median_filter

# The distributed glTF references a JPEG for its blended foliage cards.
# Restore the scan's separate coverage map and place individual specimens.
def scan_variants(folder, source, diffuse, alpha, stem):
    scan = json.loads((folder / source).read_text())
    leaves = Image.open(folder / diffuse).convert("RGBA")
    leaves.putalpha(Image.open(folder / alpha).convert("L"))
    leaves.save(folder / "foliage.png")
    for image in scan["images"]:
        if "alpha" in image["name"]:
            image.update(uri="foliage.png", mimeType="image/png")
    for mat in scan["materials"]:
        if mat.get("alphaMode") == "BLEND":
            mat.update(alphaMode="MASK", alphaCutoff=0.42)
    for variant, node in enumerate(scan["nodes"]):
        scan["scenes"][0]["nodes"] = [variant]
        node["translation"] = [0, 0, 0]
        (folder / f"{stem}{variant}.gltf").write_text(json.dumps(scan))
    return len(scan["nodes"])



def main():
    example = Path(__file__).resolve().parents[1]
    source = example / "assets"
    root = example / "generated"
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # Keep the entire render input beside scene.json, including glTF sidecars.
    for name in ("asphalt_04.jpg", "gravel_floor.jpg", "sand_normal.jpg", "nowhere_road.hdr"):
        shutil.copyfile(source / name, assets / name)
    for name in ("namaqualand_boulders_01", "rooibos", "succulent"):
        shutil.copytree(source / name, assets / name, dirs_exist_ok=True)

    car_file = "assets/mmc-finished.glb"
    subprocess.run(
        [sys.executable, str(example / "scene/finish_car.py"),
         str(source / "mmc-sport-coupe.glb"), str(root / car_file)],
        check=True,
    )
    (root / "prepared.json").write_text(json.dumps({
        "car": car_file,
        "car_front": "+Z",
        "bushes": scan_variants(
            assets / "rooibos", "bush.gltf",
            "textures/wild_rooibos_bush_diff_1k.jpg", "alpha.png", "brush",
        ),
        "succulents": scan_variants(
            assets / "succulent", "source.gltf",
            "textures/cheiridopsis_succulent_diff_1k.jpg", "alpha.png", "plant",
        ),
    }))

    environment = subprocess.check_output(
        ["vork", "std", "environment", json.dumps({
            "file": "assets/nowhere_road.hdr",
            "output": "assets/nowhere-weight.exr",
            "name": "nowhere",
        })],
        cwd=root,
    )
    (root / "environment.json").write_bytes(environment)

    # Remap the scan's grain to sun-bleached mineral colours in linear light.
    scan = Image.open(source / "red_sand.jpg").convert("RGB")
    tone = scan.convert("L")
    channels = [
        tone.point(
            [
                round(255 * (albedo * (0.63 + 1.12 * (v / 255) ** 2.2)) ** (1 / 2.2))
                for v in range(256)
            ]
        )
        for albedo in (0.40, 0.255, 0.13)
    ]
    Image.blend(Image.merge("RGB", channels), scan, 0.38).save(assets / "hardpan.png")

    # Keep the long lens's field of view at the source panorama's highest resolution.
    # The Nowhere Road sphere supplies the sky and lighting around this ridge.
    plate = oi.ImageBuf(str(source / "goegap_16k.hdr"))
    roi = oi.ROI(3584, 8704, 3072, 5120, 0, 1, 0, 3)
    detail = oi.ImageBufAlgo.cut(plate, roi)
    # Follow the first sky-to-rock edge in each column. A per-pixel blue key
    # would punch holes in the shadowed gullies and erase the distant ridge.
    rgb = detail.get_pixels(oi.FLOAT)
    green = rgb[:, :, 1]
    top = 6 + np.argmax(green[6:] < 0.76 * green[:-6], axis=0)
    top = median_filter(top, size=5)
    mask = np.clip(top[None, :] - np.arange(rgb.shape[0])[:, None] + 0.5, 0, 1)
    rgba = np.dstack((rgb, mask)).astype(np.float32)
    cutout = oi.ImageBuf(rgba)
    cutout.specmod().attribute("oiio:UnassociatedAlpha", 1)
    if not cutout.write(str(assets / "pass.exr"), oi.HALF):
        raise RuntimeError(cutout.geterror())

    print(f"Prepared {assets}")


if __name__ == "__main__":
    main()
