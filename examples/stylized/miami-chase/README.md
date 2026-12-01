# Miami chase

[![A pixel-art convertible races toward the Miami skyline at dusk](media/poster.png)](media/clip.mp4)

[Watch the chase · 11 seconds · H.264 · 13.9 MB](media/clip.mp4)

| Past the palms · frame 24 | On the causeway · frame 72 | Approaching traffic · frame 192 | Across the water · frame 240 |
| --- | --- | --- | --- |
| ![A convertible under palms on the causeway](media/frame-024.png) | ![A palm shadow falls across the road](media/frame-072.png) | ![The convertible closes in on another car](media/frame-192.png) | ![The low sun reflects across the water](media/frame-240.png) |

A low rear three-quarter camera follows a convertible along a neon-lit Miami causeway at dusk. The continuous shot uses a fixed palette and dithered fades. Python and Slang generate all the artwork. The video is silent.

## Render the shot

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root. The manifest has no downloads.

```sh
python -m pip install numpy pillow
example=examples/stylized/miami-chase
python tools/fetch_assets.py "$example"
cd "$example"
python scene/genpixel.py
python scene/gencar.py
python scene/genscene.py
mkdir -p renders
```

The generators write the sprite atlases, shader sources and render-ready scene to `generated/`. Render a still at three seconds or the full sequence.

```sh
vork render generated/scene.json --profile std/final --at 3 --out renders/chase.png
vork render generated/scene.json --profile std/final --out renders/chase.mp4
```

The gallery clip uses the renderer's direct MP4 output in sRGB. Its colours come from the palette and shaders.

## How it is built

| Source | Role |
| --- | --- |
| [world.py](scene/world.py) | Places palms, lamps and traffic. The road's centre follows a sine curve. The camera follows its tangent at 22 m/s, about 80 km/h, from 1.5 m above the road. |
| [genpixel.py](scene/genpixel.py) | Draws the dusk sky, skyline and its water reflection. Draws sprites at each size step so nearby palms and lights keep crisp silhouettes. Sprites step by one pixel through 40 px, then by about 5% through 340 px and 10% after that. |
| [gencar.py](scene/gencar.py) | Projects flat faces to draw the original convertible. Three sprites cycle at 12 wheel frames per second. Step keys move the car in whole art pixels. |
| [scene.json](scene/scene.json) and [genscene.py](scene/genscene.py) | Set up the car canvas and two compositor passes. The generator adds animation, the current road constants and sprite lookup tables. |
| [world.slang](scene/shaders/world.slang) | Projects the road and lane studs row by row, intersects rays with the parapet, and draws palm shadows, lamp pools and the water reflection. It picks and depth-tests sprite frames, then overlays the car and adds ordered dithering for the fades. |
| [up.slang](scene/shaders/up.slang) | Point-samples the 384 × 216 result into 5 × 5 blocks. |

Edit the curve, traffic or camera constants in `world.py` or change the colours in [palette.py](scene/palette.py). Rerun all three scripts before rendering. When editing a compositor pass, rerun `genscene.py` to rebuild its render input.

## Render settings and times

| Setting | Gallery clip |
| --- | --- |
| Renderer | vork 0.6.3 |
| Dimensions and rate | 384 × 216 art grid, 1920 × 1080 output at 24 fps |
| Frame range | 0–263, 11 seconds |
| Profile and hardware | std/final, NVIDIA L4, Vulkan |
| Encoding | H.264 via NVENC, sRGB, silent |
| Timing | 6.08 s total, including 4.22 s to install the scene and 1.01 s in the frame loop, about 3.82 ms/frame |
| Fades | 0.8 s in, 0.9 s out |

### Fresh-clone check

A fresh clone rebuilt the scene with Python 3.12.3, NumPy 2.5.4 and Pillow 13.0.0. Frames 72 and 73 were rendered on an NVIDIA L4 with driver 620.70.06 and an empty pipeline cache.

```sh
vork render generated/scene.json --profile std/final --set samples=1 --frame-start 72 --frame-end 73 --out renders/check
```

The command took 6.10 seconds, including 5.44 seconds to install the scene and 0.32 seconds in the frame loop. The sample override is part of the check command. Canvas antialiasing and the pixel-art compositor use their own sampling. Frame 72 matched the gallery PNG byte for byte.

See the [manifest](example.json) and [credits](CREDITS.md).
