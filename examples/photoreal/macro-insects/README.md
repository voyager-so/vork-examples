# Macro insects

[![A honey bee with golden fur and pollen on a pink coneflower](media/poster.jpg)](media/clip.mp4)

[Watch the macro sequence · 12 seconds · H.264 · 12.3 MB](media/clip.mp4)

| Jumping spider | Honey bee | Ground beetle |
| --- | --- | --- |
| ![Jumping spider at eye level on a wet leaf](media/spider.jpg) | ![Honey bee on the spiny head of a coneflower](media/bee.jpg) | ![Metallic green ground beetle on a leaf among dew drops](media/beetle.jpg) |

A 100 mm macro lens moves through three miniature sets. Focus travels from the jumping spider's front legs to its eyes, holds on the bee's head as the camera arcs around it, then moves from a dew drop to the ground beetle.

## Render the shots

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Fetch the assets from the repository root. The declared files total about 278 MB.

Two-frame previews of all three shots were verified on vork 0.6.3.

```sh
python -m pip install numpy pillow
example=examples/photoreal/macro-insects
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
python scene/gen.py spider clip=1 frames=104 lenses=0
python scene/gen.py bee clip=1 frames=104 yaw=110
python scene/gen.py beetle clip=1 frames=104
mkdir -p renders
```

Preparation extracts the models, cuts leaves from opacity atlases and blurs the HDR sky. Generation writes three scene files, their geometry and the Slang shaders under `generated/`. Preview the spider near the end of the focus pull.

```sh
vork render generated/spider.json --profile std/path --at 2.7083333333 --set resolution=480x270 --set samples=8 --out renders/spider.png
```

Render each shot at 24 fps, then join them with two half-second dissolves. The AgX view, bloom, vignette, chromatic fringe and grain are applied in the scene. FFmpeg handles the dissolves and encoding.

```sh
for shot in spider bee beetle; do
  vork render "generated/$shot.json" --profile std/path --set samples=512 \
    --frame-start 0 --frame-end 103 --out "renders/$shot"
done
ffmpeg -framerate 24 -i renders/spider/%06d.png \
  -framerate 24 -i renders/bee/%06d.png \
  -framerate 24 -i renders/beetle/%06d.png \
  -filter_complex '[0:v]format=yuv444p,settb=AVTB[a];[1:v]format=yuv444p,settb=AVTB[b];[2:v]format=yuv444p,settb=AVTB[c];[a][b]xfade=duration=0.5:offset=3.833333[ab];[ab][c]xfade=duration=0.5:offset=7.666666,format=yuv420p[v]' \
  -map '[v]' -r 24 -c:v libx264 -preset slow -crf 15 -movflags +faststart renders/macro-insects.mp4
```

## How it is built

| Shot | Field width and aperture | Camera and subject |
| --- | --- | --- |
| Jumping spider | 20.5 to 13.8 mm, f/11 | Push in and bring the eyes into focus from 1.3 to 2.7 s. The spider turns 11° and rocks with the leaf. |
| Honey bee | 33 mm, f/11 | Arc from 30° to −4° at a fixed distance from the head. Backlight catches 140,000 hair curves and about 9,000 pollen grains. The coneflower has 520 bracts and 16 petals. An opacity mask trims the mesh's original wings, and procedural wing veins and thin film catch the light. |
| Ground beetle | 40 to 31 mm, f/8 | Push along the leaf and rack from the dew to the head from 1.1 to 2.6 s. A per-vertex mask blends the metallic thin-film shell into the reddish legs. |

The generator models a 36 mm sensor and nine aperture blades. It converts the field width at the subject into a camera distance and adjusts the requested f-number for magnification. To meet vork 0.6.3’s calibration rule, it scales the emitted focal length, sensor width and f-number together. The framing, focus distances and aperture radius stay the same. Edit the camera and focus keys in [gen.py](scene/gen.py) to move the focus plane. The blurred Forest Grove sky provides soft fill while a directional sun lights the leaf edges and dew.

## Gallery render settings

The original took one render call per frame on an NVIDIA L4, driver 620.70.06, with a warm shader cache. The first shader preparation took 165–207 seconds per shot.

| Shot | Shot frames | Resolution and samples | L4 seconds per frame, median (range) |
| --- | --- | --- | --- |
| Jumping spider | 0–103 | 1920×1080, up to 512 | 67.4 (64.8–69.7) |
| Honey bee | 0–103 | 1920×1080, up to 512 | 68.9 (15.9–94.4) |
| Ground beetle | 0–103 | 1920×1080, up to 512 | 10.9 (9.7–22.9) |

All shots use `std/path` and OIDN. The rendered shots total 312 frames. The two 12-frame overlaps leave 288 frames in the clip.

The three gallery stills are separate exposures rendered at 1920×1080 on the same GPU model and driver.

| Still | Field width and aperture | Samples, adaptive limit | L4 render time |
| --- | --- | --- | --- |
| Jumping spider | 14 mm, f/11 | 2048 | 268.9 s |
| Honey bee | 26 mm, f/11 | 512 | 121.9 s |
| Ground beetle | 34 mm, f/8 | 2048 | 97.8 s |

The gallery shows the original Tripo bee. The downloadable scene uses a separate Tripo honey bee model with longer antennae and darker stripes. Its fur, pollen and surrounding foliage also differ.

The [manifest](example.json) records the fresh-clone render of spider frame 65 and bee frame 50 at 960×540 and 16 samples on an L4.

See [credits](CREDITS.md) for the jumping spider by iRahulRajput, Carabus by DiNArDa and the other assets.
