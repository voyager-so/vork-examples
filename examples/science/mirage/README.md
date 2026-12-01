# Mirage

[![A red coupé appears twice above a shimmering desert road](media/poster.jpg)](media/clip.mp4)

[Watch the road mirage · 6 seconds · H.264 · 7.3 MB](media/clip.mp4)

| Midway · frame 89 | Close approach · frame 179 |
| --- | --- |
| ![The inverted bumper breaks into a thin red sliver](media/frame-089.jpg) | ![The tyres meet their shadows on dry asphalt](media/frame-179.jpg) |

A low camera advances toward a parked coupé on a hot desert road. At first, light from the car and the sky bends through the air just above the pavement, forming an inverted second image. The lower image recedes as the camera approaches.

## Render the shot

Install vork and activate a Python 3.10 or newer environment as described in [getting started](../../../docs/getting-started.md). Run the commands below from the repository root. Allow about 500 MB for the source files, including the coupé model, and additional space for the generated scene and renders.

```sh
python -m pip install numpy pillow scipy trimesh OpenImageIO
example=examples/science/mirage
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
python scene/gen.py
mkdir -p renders
vork render generated/scene.json --profile std/path --at 0 \
  --set resolution=960x540 --set samples=8 --set seed=4803 --set denoise=true \
  --out renders/mirage.png
```

Preparation restores foliage opacity, remaps the sand, finishes the car and prepares the sky and ridge. Generation writes `generated/scene.json` and its dependencies. With vork 0.6.3, prepare the scene on the render machine because the environment tool writes absolute paths. The still is written to `renders/mirage.png`.

Render the full sequence to numbered PNGs, then run the encoder to add the caption and HUD. Encoding needs FFmpeg with drawtext, zscale and libx264, plus DejaVu Sans and DejaVu Sans Mono available through fontconfig. The encode converts sRGB to limited-range BT.709. The grade comes from the scene's view transform.

```sh
vork render generated/scene.json --profile std/path --frame-start 0 --frame-end 179 \
  --set samples=96 --set seed=4803 --set denoise=true --out renders/frames
python scene/encode.py renders/frames renders/mirage.mp4
```

## How it is built

**Air.** The [heated-air shader](scene/shaders/heated_air.slang) models a 305 K background above a 25 K pavement skin with a 5 mm decay scale and a 7 K plume with a nominal 10 cm scale. The refractive-index departure from uniform air is multiplied by 1.8 for this shot. Wind changes the height of the plume and breaks up the lower image. The integrator uses the spatial gradient of the refractive index to turn each ray. It traces chords from 3.5 cm to 4 m through the ordinary scene geometry, with shorter steps near the pavement. The heated field tapers past the car.

**Camera and road.** The [generator](scene/gen.py) places the car 226 m from the starting eye. The 430 mm lens moves 153 m in six seconds, about 1.47 m above the road grade. Centimetre-scale heaves near the crest interrupt grazing rays. Procedural lane paint and tyre wear follow the asphalt, while the shoulders blend into scanned sand. The paint has a vermilion clearcoat. Partial window coverage and sand-coloured seats make the interior legible through the transmissive glazing.

**Sky and finish.** The [environment shader](scene/shaders/plate.slang) uses a cropped Goegap ridge with a 10% warm haze tint and a reframed Nowhere Road sky. Secondary rays use the solar mask and 36% of the capped sky radiance. A separate 0.53° sun at 67° elevation lights the car at energy 14. A three-step bloom lifts values above 2.8 scene-linear units at 5.5% strength. The AgX medium-high-contrast view adds +0.95 EV.

Change the camera keys in `scene/gen.py` to alter the approach. Edit `scene/shaders/heated_air.slang` to change the temperature field. Rerun the generator after either edit. For a straight-ray comparison, remove the `propagation` field from the generated JSON and render the same frame again.

## Render settings and times

The sequence uses std/path, adaptive sampling, GPU denoising and seed 4803 on NVIDIA L4 with Vulkan. The driver version was unrecorded. The gallery stills are frames 0, 89 and 179 extracted from the original clip.

| Render | Settings | Frame loop | Time including setup and output |
| --- | --- | --- | --- |
| Preview | 960 × 540, 4 samples | 0.143 s/frame | 0.407 s/frame, 73.29 s total |
| Gallery | 1920 × 1080, 96 samples | 9.022 s/frame | 9.759 s/frame, 1,756.57 s total |

### Fresh-clone check

A fresh clone verified all 24 source files and rebuilt the scene. An NVIDIA L4 with Vulkan and driver 620.70.06 rendered frames 0 and 179 at 960 × 540 with an eight-sample cap and GPU denoising. The two commands took 101.72 seconds including setup and output. Both PNGs reported zero invalid pixels and no warnings.

| Frame | Pipeline cache | Command time | Frame loop |
| --- | --- | --- | --- |
| 0 | Empty | 90.72 s | 0.313 s |
| 179 | Reused | 11.00 s | 0.389 s |

See [asset credits and modifications](CREDITS.md) and the [render and asset manifest](example.json).
