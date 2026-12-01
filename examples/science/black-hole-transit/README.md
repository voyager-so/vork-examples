# Black-hole transit

[![A bright accretion disk surrounds a black shadow inside a golden Einstein ring](media/poster.jpg)](media/clip.mp4)

[Watch the transit · 10 seconds · 1080p · H.264 · 8.6 MB](media/clip.mp4)

| Approach · frame 60 | Alignment · frame 120 | Departure · frame 216 |
| --- | --- | --- |
| ![The planet splits into two lensed crescents](media/frame-060.jpg) | ![The planet wraps around the accretion disk as an Einstein ring](media/frame-120.jpg) | ![The accretion disk crosses the Milky Way with Saturn to its right](media/frame-216.jpg) |

A camera moves sideways past a black hole in front of a ringed planet. The planet and rings split into arcs, wrap around the hole at five seconds, and unwind as the camera turns toward the Milky Way.

## Render the shot

Use vork and Python 3.10 or newer. See the [installation guide](../../../docs/getting-started.md). From the repository root, run:

```sh
example=examples/science/black-hole-transit
python3 tools/fetch_assets.py "$example"
cd "$example"
python3 scene/prep.py
python3 scene/gen.py
mkdir -p renders
vork render generated/scene.json --profile std/path --at 5 --set samples=8 --out renders/alignment.png
```

The 129 MB download includes seven Poly Haven rock scans and Solar System Scope's Saturn, ring, Milky Way and four fictional moon textures. Preparation selects the highest-detail rock meshes and stages the render inputs in `generated/`. The gallery uses the full render settings below.

For a faster preview, regenerate at 960 × 540 with `python3 scene/gen.py --resolution 960 540`. This resizes the bloom pyramid with the image. Rerun `python3 scene/gen.py` for 1080p.

```sh
vork render generated/scene.json --profile std/path --set samples=64 --frame-start 0 --frame-end 239 --out renders/frames
ffmpeg -framerate 24 -start_number 0 -i renders/frames/%06d.png \
  -an -c:v libx264 -threads 6 -preset slow -b:v 7M -pix_fmt yuv420p \
  -pass 1 -passlogfile renders/transit-pass -f null /dev/null
ffmpeg -framerate 24 -start_number 0 -i renders/frames/%06d.png \
  -an -c:v libx264 -threads 6 -preset slow -b:v 7M -pix_fmt yuv420p \
  -pass 2 -passlogfile renders/transit-pass -movflags +faststart renders/transit.mp4
```

## How it is built

- [Propagation](scene/shaders/propagation.slang) integrates the Schwarzschild optical metric in short ray segments. The field tapers to flat space from 70 to 150 gravitational radii. Ordinary sun lighting supplies the planet, moon and ring shadows. The scale of the shot is artistic.
- The [accretion disk](scene/shaders/disk.slang) is a thin annulus spanning 6–13 gravitational radii. It shares the planet rings' 24° tilt and −13° roll. Orbital motion shears the bright filaments. The Doppler-shifted blackbody sets hue, and the authored brightness keeps the receding side orange. Set `DISK['grade']` to `0` to use the physical radiance.
- [The generator](scene/gen.py) animates a 32 mm camera, five moons and 70 rock instances. Edit `camera()` and `aim()` to change the timing or framing. The environment shader looks up the sky along each escaping ray, and a bloom pass softens the disk highlights before the AgX view.

## Render settings and times

| Render | GPU and settings | Measured time |
| --- | --- | --- |
| Gallery, frames 0–239 | NVIDIA L4, Vulkan, driver 620.70.06 · 1920 × 1080, 24 fps, std/path, up to 64 samples, GPU denoising, 0.5-frame shutter | 15.27 s/frame across two 120-frame batches (14.49–16.05 s/frame) |

Timings include scene installation and PNG output for each batch. All grading happened during rendering.

### Earlier fresh-clone check

A clean checkout fetched and verified all 42 inputs and rebuilt the scene. The command below rendered frames 119 and 120 at 1080p on an NVIDIA L4 with driver 620.70.06.

```sh
vork render generated/scene.json --profile std/path --set samples=8 --frame-start 119 --frame-end 120 --out renders/check
```

The command took 74.71 s with an empty pipeline cache, including 66.89 s for scene install and 1.74 s for the two-frame loop. The render reported zero warnings and zero invalid pixels.

See the [asset credits](CREDITS.md) and [download list and render settings](example.json).
