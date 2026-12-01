# Workshop sunbeam

[![A shaft of sunlight cuts across a dusty attic workshop](media/poster.jpg)](media/clip.mp4)

[Watch the workshop shot · 14 seconds · H.264 · 6.9 MB](media/clip.mp4)

| Through the window · frame 72 | By the shelves · frame 120 | Over the bench · frame 216 | On the watch · frame 335 |
| --- | --- | --- | --- |
| ![Sunlight cuts diagonally from the gable window](media/frame-072.jpg) | ![The beam lights the shelves on its way to the bench](media/frame-120.jpg) | ![The camera looks into the beam above the bench](media/frame-216.jpg) | ![The open pocket watch catches the sunlight](media/frame-335.jpg) |

[Workshop bench · frame 240](media/frame-240.jpg)

A low sun shines past a leafy branch and through a small attic window into a woodworking shop. The camera follows the dust through the beam and ends on an open pocket watch beside a half-carved wren. The generator clears the leaves from the centre of the beam, which keeps its edge clean, and the clip and stills show that layout.

## Render the shot

Install vork and set up Python as described in [getting started](../../../docs/getting-started.md). From the repository root, fetch the original assets and build the render input.

```sh
python -m pip install numpy pillow
example=examples/photoreal/workshop-sunbeam
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
python scene/gen.py
mkdir -p renders
```

Preparation copies the props, measures their bounds for placement and resizes texture maps. Generation builds the attic, branch, dust and camera, then writes the scene and shader files to `generated/`. Render a quick look three seconds into the shot.

```sh
vork render generated/scene.json --profile std/path --at 3 --set resolution=960x540 --set samples=8 --out renders/beam.png
```

Render all 336 frames and encode them with FFmpeg. Exposure, bloom, vignette and grain are in the scene's compositor. The encode applies no additional grade.

```sh
vork render generated/scene.json --profile std/path --set samples=1024 --frame-start 0 --frame-end 335 --out renders/frames
ffmpeg -framerate 24 -start_number 0 -i renders/frames/%06d.png \
  -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -movflags +faststart renders/workshop-sunbeam.mp4
```

## How it is built

| Time | Camera action |
| --- | --- |
| 0–6 s | Start high and wide, then move along the beam towards the bench. |
| 6–10.5 s | Look into the beam as the window and bench slip past the edges of the frame. |
| 10.5–14 s | Settle on the watch and carving, with the watch face in focus. |

- **The workshop.** [gen.py](scene/gen.py) builds a 5 × 8 m attic with 1.6 m knee walls and a 4 m ridge. The four-pane window measures 0.62 × 0.74 m and sits in a 22 cm reveal. The frames and mullions cast the window shadows. The workbench is procedural. 34 Poly Haven props and a generated wren carving furnish the room. The pocket watch uses a smooth thin-glass override for the crystal so direct light reaches the dial.
- **The beam.** A 126 W/m² sun sits 20.6° above the horizon and aims through the window towards the bench. The branch sways outside. The generator leaves 386 of its original 472 alpha-cut cards, clearing a 25 cm radius along the sun's axis. The leaf cards use curved meshes and UV rectangles from [two opacity atlases](scene/leaves.json). A hidden warm rectangle fills the room through light linking.
- **The dust.** [fog.slang](scene/shaders/fog.slang) gives the room a drifting volume with scattering around 0.022 m⁻¹. [beamdust.slang](scene/shaders/beamdust.slang) adds a second volume aligned to the sun. Its scattering is about 0.05 m⁻¹ at the axis and falls to zero within 75 cm. About 48,000 instanced motes, 0.3–2.2 mm across, drift in groups and catch the sun. Four curled ribbon meshes give the roughly 680 wood shavings their shape.
- **The finish.** The camera moves from 35 to 42 mm at f/4 and pulls focus from the beam to the watch. The exposure falls by 1.7 stops from 5–13 s, then overlaps with a further 1.2-stop drop from 11–13.5 s to retain the numerals on the dial.

Edit `TARGET` and the sun setup in `gen.py` to move the lit patch. Edit `cam_at` and the focus track to change the camera move. Rerun `scene/gen.py` after either edit. Rerun preparation if you change the downloaded assets or their conversion.

## Render settings and times

The gallery clip and stills used std/path, a 1,024-sample adaptive cap, OIDN, a 0.5-frame shutter and 1920 × 1080 at 24 fps. Wide frames took 418–595 s each and close frames 56–200 s, about 30 GPU-hours on NVIDIA L4s with Vulkan and driver 620.70.06. The shared clip is a 1280 × 720 copy.

| Frames | View | Measured seconds per frame |
| --- | --- | --- |
| 0–146 | Wide and medium, with the whole beam and room haze | 447–496 |
| 147–188 | Beam above the bench | About 500–720 |
| 189–209 | Looking into the beam | 312 |
| 210–251 | Bench with a smaller patch of haze above it | 109–117 |
| 252–335 | Bench and watch in the sun patch | 76–80 |

Times are batch averages and include scene installation and shader preparation. The close-up is faster because less lit haze fills the frame.

### Fresh-clone check

A fresh clone fetched all 218 files and rebuilt the scene. Two frames at 960 × 540 and 8 samples ran on an NVIDIA L4 with Vulkan, driver 620.70.06.

```sh
vork render generated/scene.json --profile std/path --set resolution=960x540 --set samples=8 --frame-start 72 --frame-end 73 --out renders/check
```

The command took 300.16 seconds, including 286.54 seconds for scene installation and 4.83 seconds for the two-frame loop. Both frames had zero invalid pixels and the render reported no warnings.

See [asset credits and modifications](CREDITS.md) and the [render settings and download manifest](example.json).
