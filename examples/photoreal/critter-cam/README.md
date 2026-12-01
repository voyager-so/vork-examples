# Critter cam

[![The camera looks up a sunlit oak from a few centimetres above the bark](media/poster.jpg)](media/clip.mp4)

[Watch the tree climb · 18 seconds · H.264 · 8.3 MB](media/clip.mp4)

| Floor run · frame 41 | Looking back · frame 260 | On the limb · frame 360 |
| --- | --- | --- |
| ![Low sun over mushrooms and fallen leaves](media/frame-041.jpg) | ![A sideways glance down the trunk](media/frame-260.jpg) | ![The oak limb leads into the forest canopy](media/frame-360.jpg) |

The camera runs across wet autumn leaves at squirrel height, stops by the mushrooms, then climbs an oak and looks down from a limb. One continuous take moves from millimetre-scale dew to a view across the forest. Version 1 ended on a fallen log after 11 seconds. This example is version 2, the tree climb.

## Render the shot

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). The commands below fetch the original assets and build the scene from the repository root.

```sh
python -m pip install numpy pillow
example=examples/photoreal/critter-cam
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
python scene/gen.py
mkdir -p renders
```

Preparation writes the texture maps, scan meshes and sky dome. Generation writes `generated/scene.json`, mesh and instance buffers, and copies the two shaders alongside them. A four-sample frame shows the camera position during the first scramble.

```sh
vork render generated/scene.json --profile std/path --at 8.25 --set resolution=480x270 --set samples=4 --out renders/climb.png
```

For the full 18 seconds, render frames 0 through 431, then use FFmpeg to apply the gallery grade and make a movie. The PNGs are the ungraded render output.

```sh
vork render generated/scene.json --profile std/path --set samples=128 --frame-start 0 --frame-end 431 --out renders/frames
ffmpeg -framerate 24 -start_number 0 -i renders/frames/%06d.png \
  -vf 'eq=gamma=1.15:contrast=1.04:saturation=1.03' \
  -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -movflags +faststart renders/tree-climb.mp4
```

## How it is built

| Time | Camera action |
| --- | --- |
| 0–6.0 s | Bound across the floor with short stops and head turns. Pass the mushrooms and dip toward the moss. |
| 6.0–6.95 s | Dash to the oak and look up. |
| 6.95–11.95 s | Scramble around the trunk into the sun. Cling sideways from 9.45–10.8 s and glance back down. |
| 11.95–13.7 s | Crest the limb and walk out along it. |
| 14–18 s | Sit above the mist, then look over the side. |

**Camera.** [world.py](scene/world.py) defines the floor and its stopping points. [gen.py](scene/gen.py) eases between stops, adds gait and head motion, then samples a pose every 1/96 second. On the climb the lens rides 6–8 cm off the smooth trunk radius and follows the top of the limb. The [equidistant fisheye](scene/shaders/fisheye.slang) covers 150° horizontally. Animated rotation rates model a rolling shutter with a 0.6-frame readout. The motion blur exposure is 0.15 frame.

**Bark and forest.** [trees.py](scene/trees.py) bakes the oak height map into a 4 mm grid with about 1.94 million vertices. Bark relief reaches about 1.6 cm in either direction. The 5.2 m limb starts 6.7 m above the ground. Fourteen seeded tree designs fill roughly 140 positions with different heights, thicknesses and leans. Their branches, twigs and alpha-cut leaves break the low sun into shafts.

**Floor.** A 1.2 cm grid carries the forest-floor height map along the run. The surrounding ground uses a 0.4 m grid and a darker copy of the same leaf texture. [prep.py](scene/prep.py) separates individual leaves and grass stalks using the connected regions of their opacity maps. The generator curls and instances these cards, adds a clear coat to some near-camera leaves and puts dew beads on the litter. More litter, roots, moss, ferns, trunks and stones fill the ground seen from the limb. [glbx.py](scene/glbx.py) bakes scan transforms and extracts their mesh buffers and textures.

**Light and finish.** The sky uses Autumn Forest 04 with the sun capped and the horizon softened. A separate sun uses the measured HDR colour, angular size and irradiance, placed 19° above the horizon and 14° to the right. The [fog shader](scene/shaders/fog.slang) reduces scattering with height inside a 150 × 32 × 150 m box. The compositor adds bloom, colour fringing, vignette and grain. The final encode lifts the denser forest with the grade shown above.

To change the route, edit the floor stops in `world.py` or the climb in `gen.py`. To change the bark or branch, edit `trees.py`. Rerun the generator after either edit. Rerun preparation first if you change the source textures or their conversion.

## Render settings and times

The gallery sequence used std/path, 128 samples per pixel, OIDN denoising and a 1920 × 1080 output at 24 fps. The scene contains about 624,000 instances and 15.5 million unique triangles.

| Render | GPU and settings | Measured time |
| --- | --- | --- |
| Final, all 432 frames | NVIDIA L4, Vulkan, driver 620.70.06 · 1080p, 128 samples | 80 s/frame mean. Means across 18-frame batches ranged from 67–92 s. About 9.6 GPU-hours rendering. |
| Floor run and early climb | Same final settings | 87–92 s/frame by batch. |
| Limb and look down | Same final settings | 67–80 s/frame by batch. |
| Whole sequence, 24 parallel batches | 24 L4s, 18 frames each | 1,204–1,654 s rendering per batch plus about 8 min transfer each. About 60 min elapsed for the sequence. |
| Climb stills at 8.25, 9.9, 14.8 and 17.3 s, earlier forest layout | Apple M5 Max, Metal · 1080p, 128 samples | 75–90 s/frame. One render including compilation took 146 s. |
| High views after the forest edit | Apple M5 Max · 1080p, 64 samples | 57–62 s/frame. |

### Fresh-clone check

A fresh clone downloaded all 133 originals and rebuilt the full scene using Python 3.12.3, NumPy 2.5.4 and Pillow 13.0.0. Two adjacent frames were rendered with an NVIDIA L4 and driver 620.70.06.

```sh
vork render generated/scene.json --profile std/path --set samples=8 --set resolution=960x540 --frame-start 198 --frame-end 199 --out renders/check
```

With an empty pipeline cache the command took 292.90 seconds, including 281.73 seconds to install the scene and prepare shaders. The frame loop took 1.98 seconds for the pair. Both PNGs had zero invalid pixels and the render reported no warnings.

See [asset credits and modifications](CREDITS.md) and the [machine-readable settings and download list](example.json).
