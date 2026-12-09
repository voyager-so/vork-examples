# Rockfall 2

[![Scanned boulders breaking through the split-rail fence on the alpine slope, frame 86](media/poster.jpg)](media/clip.mp4)

[Watch the film · 11.58 seconds · with sound · H.264, 1920 × 1080 · 8.6 MB](media/clip.mp4)

Five tripod shots follow 502 rocks down an alpine couloir. A 150 mm lens catches the split-rail fence breaking in golden dust. From below the power lines, a second camera picks up the boulders and spinning timbers. The next looks straight down the highway as the rocks throw four concrete barriers over the edge. Across the gorge, the last camera holds on 290 rocks settled on the tarmac.

| The couloir · frame 26 | The fence breaks · frame 86 | Boulders over the chute · frame 108 |
| --- | --- | --- |
| ![The granite chute](media/frame-026.jpg) | ![Impact at the trail fence](media/frame-086.jpg) | ![The chute behind the power lines](media/frame-108.jpg) |

| Impact on the highway · frame 162 | Across the gorge · frame 252 |
| --- | --- |
| ![Dust and rocks on the road](media/frame-162.jpg) | ![The boulder-covered pass](media/frame-252.jpg) |

Frame labels use the simulation clock. The film starts at frame 10. The gallery shows the five 192-sample stills.

## Build the scene

Use vork 0.9.1 or newer on Linux with an NVIDIA GPU, Python 3, NumPy, Pillow and FFmpeg. Start at the repository root in a Python environment. The repository fetcher verifies all 185 files against the pinned sizes and SHA-256 hashes. The film's fetch script then stages its selection from that cache into `generated/assets/`. It also writes its own credits, so the last command in this block restores the gallery credits in a fresh clone.

```sh
python3 -m pip install numpy Pillow
python3 tools/fetch_assets.py examples/photoreal/rockfall-2
cp tools/rigid_take.py examples/photoreal/rockfall-2/scene/
cd examples/photoreal/rockfall-2
python3 scene/fetch_assets.py
git restore -- CREDITS.md
```

The rigid publish uses `--ticks` for tick-resolved motion analysis. To reproduce the original film with vork 0.9.0, omit that flag. That version records every solver tick by default.

Run the remaining commands from this example's directory, in order.

```sh
# Bake the 65 × 65 collider, 257 × 257 cliff-carved slope and distant ridges.
python3 scene/build_terrain.py
# Prepare watertight rock meshes and 24-vertex convex collision hulls.
python3 scene/prep_rocks.py
# Build the road, W-beam guardrail, barriers, poles, cables and fence.
python3 scene/build_props.py
# Assemble the 533-body producer with a solid road deck and velocity damper.
python3 scene/build_rigid.py
# Simulate the fall and write the take plus its generation identifier.
bash scene/publish_rigid.sh
# Read motion, collision impulses and fast-bouncer trails from the take.
python3 scene/extract_motion.py
# Turn 624 impacts and 150 trails into smoke pulses, then simulate the dust.
python3 scene/build_dust.py
bash scene/publish_dust.sh
# Bind both takes, embed the scree, place the trees and cut the five cameras.
python3 scene/build_play.py --dust-ext 0.026
```

The rigid wrapper runs `vork take publish --ticks generated/rigid_live.json --output /tmp/rockfall_v4.vtake`, records the reply and copies the take into `generated/takes/`. The rocks, fence, barriers and cairn advance in steps of 1/240 s. The third cut reuses the second cut's rigid and dust takes. Reproducing the motion exactly requires the same GPU model and vork build used to publish the rigid take, an NVIDIA L40S with vork 0.9.0. On another GPU, including an L4, the fall can differ, changing which impacts the cameras see and which impulses drive the dust and sound.

## Render the film

```sh
# Render one still per shot at 192 samples.
bash scene/render_stills.sh 26 86 108 162 252

# Render the three inclusive motion ranges into one directory.
mkdir -p renders/frames
vork render generated/play.json --profile scene/profiles/motion.json --frame-start 10 --frame-end 102 --out renders/frames
vork render generated/play.json --profile scene/profiles/motion.json --frame-start 103 --frame-end 195 --out renders/frames
vork render generated/play.json --profile scene/profiles/motion.json --frame-start 196 --frame-end 287 --out renders/frames

# Synthesize the stereo soundtrack from 2,600 impacts, then align it to frame 10.
python3 scene/build_audio.py
python3 scene/encode_film.py --start-frame 10
```

The encoder writes `motion.mp4` and a four-frames-per-second contact sheet. The stereo mix runs at 48 kHz. All mesh tables, scatter translations, solver buffers and takes are built locally.

## Render settings and times

| Step | Recorded work on NVIDIA L40S, vork 0.9.0 | Time |
| --- | --- | ---: |
| Rigid publish | 533 moving bodies, 245.2 MB take | 303.7 s |
| Dust publish | 80 × 32 × 40 grid, 294 ticks, 1.41 GB take | 8.2 s |
| Five stills | 1920 × 1080, 192 samples | 489.5 s |
| Motion frames 10–102 | 1920 × 1080, 64 fixed samples, adaptive sampling off | 1,318.3 s |
| Motion frames 103–195 | Same settings | 1,520.7 s |
| Motion frames 196–287 | Same settings | 1,374.3 s |

The three parallel render jobs used 4,213.3 s in total, averaging 15.16 s per frame over 278 frames at 24 fps. The saved render job metadata identifies NVIDIA driver 620.70.06.

## Credits

Poly Haven supplied the scanned models, PBR textures and HDRIs under CC0. The manifest lists every source file and the credits name the artists. [Asset manifest](example.json) · [Artist credits](CREDITS.md) · [Poly Haven asset licence](https://polyhaven.com/license)

The earlier film is a sibling example. [Rockfall](../rockfall/)
