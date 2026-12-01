# Heist

[![A masked crew unloads an armoured truck on a wet street at dusk](media/poster.jpg)](media/heist.jpg)

[Open the full 1920 × 1080 still](media/heist.jpg)

Four characters unload crates of memory modules from an armoured truck. In the foreground, loose circuit boards catch the headlights. Pastel storefronts, palm crowns and neon signs frame the street.

## Render the still

Install vork and set up Python using the [getting started guide](../../../docs/getting-started.md). The example downloads about 257 MB of meshes and textures. The two font downloads are build-time tools for lettering. The generator bakes the signs into meshes. [Anton licence](https://github.com/google/fonts/blob/main/ofl/anton/OFL.txt) · [Fraunces licence](https://github.com/google/fonts/blob/main/ofl/fraunces/OFL.txt)

Fetch the inputs and run the preview from the repository root.

```sh
python -m pip install numpy pillow OpenEXR
example=examples/photoreal/heist
python tools/fetch_assets.py "$example"
cd "$example"
mkdir -p assets/fonts
curl -fL 'https://raw.githubusercontent.com/google/fonts/e0a8124cf36bb7c32ca68e5d46d6acdbc3df866a/ofl/anton/Anton-Regular.ttf' -o assets/fonts/Anton-Regular.ttf
curl -fL 'https://raw.githubusercontent.com/google/fonts/4024282d9b0cffcdb8e3024560862746178d741f/ofl/fraunces/Fraunces%5BSOFT%2CWONK%2Copsz%2Cwght%5D.ttf' -o assets/fonts/Fraunces-VF.ttf
python scene/prep.py
python scene/gen.py
mkdir -p renders
vork render generated/scene.json --profile std/path --set samples=8 --set resolution=960x540 --out renders/preview.png
```

Use 512 samples for the full-size still.

```sh
vork render generated/scene.json --profile std/path --set samples=512 --out renders/heist.png
```

Preparation produces texture maps and copies the glTFs, their sidecars and the sky into `generated/`. Generation adds geometry buffers, the neon lettering and the Slang sources. You can move `generated/` to another machine and render it directly.

## How it is built

- **Crew.** [crew.py](scene/crew.py) defines the four poses. [mh.py](scene/mh.py) fits the clothes to the shaped bodies, applies skeletal transforms and writes triangle meshes. The carry pose supplies wrist positions that locate the crate.
- **Truck and cargo.** [gen.py](scene/gen.py) repaints the imported body and builds the open door, lit racks, crates and circuit boards. Each board shares geometry for the notched PCB, chips and contacts. [livery.py](scene/livery.py) draws the side decal. [paint.py](scene/paint.py) adds scratches, dirt and roughness variation.
- **Street.** The generator builds façades from repeating trim, windows and awnings. The wet asphalt combines darkened colour, reduced roughness and a broad puddle mask. Seeded geometry varies the palm trunks beneath the imported crowns.
- **Camera and light.** A 35 mm lens at f/5.6 focuses on the foreground character. The sunset HDR provides the background and fill. Headlights illuminate the crew, a cool area light rims them at the open door, and the storefronts add pink and cyan spill.
- **Finish.** The bloom graph spreads bright signage. The [grade shader](scene/shaders/grade.slang) adds depth-based haze, chromatic fringing, vignette and grain before the AgX view. The gallery JPEG comes from the rendered PNG without a separate colour grade.

Change the framing with `CAM_POS` and `CAM_TGT` in `gen.py`, or edit a pose in `crew.py`, then rerun generation. Rerun preparation before generation when you edit the textures.

## Render settings and times

| Render | Hardware and settings | Measured time |
| --- | --- | --- |
| Gallery still | Apple M5 Max, Metal · 1920 × 1080, std/path, 512 samples, GPU denoising | 70.96 s total, 69.29 s in the frame loop |
| Fresh-clone check | NVIDIA L4, Vulkan, driver 620.70.06 · two 960 × 540 frames, std/path, 8 samples | 74.55 s with an empty cache, including 68.02 s to install the scene. The two-frame loop took 0.84 s. |

The gallery still survives with its render settings and timing. The packaged recipe rebuilds the wardrobe and stucco maps from their source images. Those maps differ from the prepared maps used for the gallery still.

The fresh clone built the scene with Python 3.12.3, NumPy 2.5.5, Pillow 13.0.0 and OpenEXR 3.5.5. Both frames rendered with zero invalid pixels.

```sh
vork render generated/scene.json --profile std/path --set samples=8 --set resolution=960x540 --frame-start 0 --frame-end 1 --out renders/check
```

See the [asset credits](CREDITS.md) and the [download manifest](example.json).
