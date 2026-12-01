# Macro moss

[![Dew on a moss shoot at sunrise](media/poster.jpg)](media/clip.mp4)

[Watch the glide · 14 seconds · H.264 · 7.6 MB](media/clip.mp4)

| Capsule forest · frame 110 | Acorn cap · frame 168 | The leaf wall · frame 216 | Wet leaf · frame 300 |
| --- | --- | --- | --- |
| ![Sunlight through moss capsules](media/frame-110.jpg) | ![Acorn cap at the edge of the moss](media/frame-168.jpg) | ![Low sun behind the curled leaf](media/frame-216.jpg) | ![Dew across the leaf surface](media/frame-300.jpg) |

A beetle-height camera glides past dew, a pebble and an acorn cap. It rises over the curled edge of a wet leaf and looks back out across the moss in morning light.

## Render the shot

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Fetch the 939 MB of original assets from the repository root.

```sh
python -m pip install numpy pillow
example=examples/photoreal/macro-moss
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
python scene/gen.py
mkdir -p renders
vork render generated/scene.json --profile std/path --at 4.6 --set resolution=480x270 --set samples=4 --out renders/capsules.png
```

Preparation converts the scans, separates foliage atlas regions and builds the sky and moss colour ramps. Generation writes the render scene, mesh and instance buffers, and copies the fog shader into `generated/`. The preview lands at the end of the first focus pull.

To render all 336 frames at 1080p and encode the original delivery settings, run the following inside the example. AgX, bloom, vignette, slight colour fringing and grain are applied in the scene. The FFmpeg encode has no colour grade. The gallery video is a 720p share copy made from that encode.

```sh
vork render generated/scene.json --profile std/path --set samples=128 --frame-start 0 --frame-end 335 --out renders/frames
ffmpeg -framerate 24 -start_number 0 -i renders/frames/%06d.png \
  -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -movflags +faststart renders/macro-moss.mp4
```

## How it is built

| Time | Camera action |
| --- | --- |
| 0–3.1 s | Creep toward a dew drop with focus at 2.2 cm. |
| 3.1–4.6 s | Pull focus to the moss capsules 8.8 cm away. |
| 4.6–8.2 s | Glide through the capsule forest past a pebble and an acorn cap. |
| 8.2–11.8 s | Approach the leaf, rise up its curled edge and crest it. |
| 11.8–14 s | Drift over the drops on the leaf and pull focus out to the moss. |

**Camera.** The 24 mm lens uses a seven-bladed aperture and animates from f/3.2 to f/4. The path is sampled at 96 Hz with a small handheld drift. The generator lays out the shot in metres and writes it at ten scene units per metre so the macro focus distances fit the standard camera's focal-length constraint.

**Moss and dew.** About 136,000 moss shoots use eighteen meshes, each with a stem and 48–70 spiral leaves. The scatter keeps the nearest shoots just below the lens. About 1,900 spore stalks use fourteen variants, placed in clusters. Shoot tips, capsules, stalks and the leaf carry about 34,000 instances of a transmissive droplet with an index of refraction of 1.333.

**Leaf and floor.** The 14 cm leaf is cut from the Leaf Set 011 atlas. Its near edge curls into an 11 mm wall. A thin translucent material with a clear coat gives it a wet finish. The floor mixes procedural shoots with a Moss 003 texture underlay, alpha-cut litter and grass, and scaled scans.

**Light and mist.** The Misty Pines dome is warmed and blurred to a 24 × 12 light map before it is upsampled. The dome has energy 0.18. A warm sun of energy 10 sits 8.5° above the horizon and 25° left of the shot. Taller grass breaks the light into shafts. In the [fog shader](scene/shaders/fog.slang), scattering starts at about 0.18 per scene unit at the ground and falls by a factor of *e* every 1.7 cm at the authored scale. The anisotropy is 0.8.

Edit the camera keys in [gen.py](scene/gen.py) to change the route, focus or aperture. Edit the scatter in the same file to move the moss or props. Rerun generation after edits. Rerun [prep.py](scene/prep.py) first if the source assets or their conversion change.

## Render settings and times

The gallery sequence used std/path, up to 128 samples per pixel, GPU denoising and a 0.25-frame shutter at 1920 × 1080 and 24 fps.

| Render | GPU and settings | Measured time |
| --- | --- | --- |
| Final, all 336 frames | NVIDIA L4, Vulkan, driver 620.70.06 · 1080p, 128 samples | 11.41 s/frame mean across 19 concurrent batches. Batch means ranged from 8.80 to 22.55 s/frame, including scene installation. About 64 GPU-minutes total. |
| Earlier key stills, initial mist | NVIDIA L4, driver 620.70.06 · 1080p, 128 samples | 17–19 s/frame after shader preparation. The first frame took 368 s. |
| Earlier key stills, revised lighting | NVIDIA L4, driver 620.70.06 · 1080p, 128 samples | 11–14 s/frame after shader preparation. The five-still run took 432 s including staging and compilation. |
| Earlier motion preview, frames 96–119 | NVIDIA L4, driver 620.70.06 · 1080p, 128 samples | 242 s for 24 frames, or 10.1 s/frame. |
| Earlier framing previews | Apple M5 Max, Metal · 480×270 to 960×540, 8–24 samples | 3–7 s/frame. |

### Fresh-clone check

A fresh clone verified all 43 downloads and rebuilt the full scene.
an NVIDIA L4 with driver 620.70.06 rendered frames 110–111 at 960 × 540 and 8 samples per pixel.

```sh
vork render generated/scene.json --profile std/path --set samples=8 --set resolution=960x540 --frame-start 110 --frame-end 111 --out renders/check
```

The command took 254.28 s with an empty pipeline cache. Scene installation took 245.99 s and the frame loop took 1.37 s. Both frames had zero invalid pixels and the render reported no warnings.

See the [asset credits](CREDITS.md) and [scene settings and downloads](example.json).
