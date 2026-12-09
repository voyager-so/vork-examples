# Rube Goldberg Kitchen

[![A sunlit farmhouse kitchen counter: a bread board has toppled onto a stoneware crock and knocked a striped watermelon off it, with fallen cookbooks, a baguette and a baking sheet along the tiled wall behind](media/poster.jpg)](media/clip.mp4)

[Watch the film · 16.4 seconds · with sound · H.264, 1920 × 1080 · 6.9 MB](media/clip.mp4)

| The cookbooks · frame 46 | Round the corner · frame 110 | Up the steps · frame 247 |
| --- | --- | --- |
| ![A row of cookbooks standing on a wooden counter under a window, the first four fallen against each other like dominoes](media/frame-046.jpg) | ![Fallen cookbooks along the counter and three oranges crossing a tilted baking sheet in the corner of the tiled wall](media/frame-110.jpg) | ![A watermelon at rest on terracotta tiles beside knocked-over packets, and boards toppling up a pale green step stool toward a table](media/frame-247.jpg) |

| The pour · frame 296 | Breakfast · frame 378 |
| --- | --- |
| ![Seen from above a table: a marble rolling pin crossing wooden rails and pushing cereal puffs over the end of a trough into a bowl](media/frame-296.jpg) | ![The bowl full of cereal, the rolling pin parked against its stop, a few stray puffs in an enamel tray, morning sun across the table](media/frame-378.jpg) |

The poster is frame 181. All six pictures are frames of the film.

A farmhouse kitchen at about eight in the morning, low sun through the east window, and breakfast made the long way
round. Nothing is animated except the camera. The motion is one simulation of 259 rigid bodies, every handoff is a
contact, and the film is one continuous walking shot of 393 frames.

| Seconds | What happens | Where |
| --- | --- | --- |
| 0.2 | An apple rolls down a propped chopping board into the bread-bin tray | North counter, west end |
| 1.2 to 3.4 | 17 cookbooks go over as dominoes under the window | North counter |
| 3.5 to 5.7 | The last book swats three oranges down a plank; they turn the corner on a tilted baking sheet | North-east corner |
| 5.7 to 7.1 | Matchbox, butter, paperback, cookbook, chopping board, bread board, each bigger than the last | East counter |
| 7.2 to 9.4 | The bread board knocks a watermelon off its crock; it drops to the counter, to a stool, to the tiles, and rolls | Cut corner, stool, floor |
| 9.5 to 11.2 | Tea box, crackers, cereal box, enamel tray, then three boards toppling up a step stool | Floor to table height |
| 11.2 to 12.8 | The top board shoves a 2 kg marble rolling pin onto a ramp; it sweeps the cereal over the end of its trough | Table |
| 12.8 to 16.4 | 183 of 223 puffs are in the bowl and 23 in the catch tray; slow push in and hold | Table |

The bodies are simulated with `sim/rigid` at 1/480 s for 18 seconds and written once as a take by
`vork take publish`. The camera, the sound and every frame are read from that take. The take is 363 MB and is not
distributed: [you simulate it](#run-it), which took the film 148 seconds on an NVIDIA L4.

These are the scripts that made the film, as they were run, with three lines changed so they find the assets inside
this folder instead of on the machine they were written on. No generated data is stored here. The label art
(`tex/*.png`) is drawn by `labels.py`, the mesh buffers (`geo/*.bin`) are written by `film.py`, and two things were
made by commands rather than by a script file: the sky lighting weight `env/meadow.exr` and the sound
`audio/kitchen.wav`. Both commands are in [Run it](#run-it).

## How it is built

In the order the scripts were run.

| Source | Role |
| --- | --- |
| [tools/fetch_ph.py](scene/tools/fetch_ph.py) | What the film used to download from Poly Haven. Here `tools/fetch_assets.py` at the repository root fetches the same files, pinned by size and SHA-256, so you do not need to run it. |
| [labels.py](scene/labels.py) | Draws the seven book covers and spines and the cereal, cracker, tea, match, butter, flour, tin and bread-bin art with PIL into `tex/`. It sets type in macOS system fonts from `/System/Library/Fonts/Supplemental/`. |
| [kit.py](scene/kit.py), [phys.py](scene/phys.py) | The machine in room coordinates: every moving body with its mass, friction and bounce, and every fixed collider. `phys.py` holds the chain's geometry: the board the apple rolls down, the book spacing, the plank and baking sheet, the crock, the stool, the step stool, the trough and the bowl. |
| [build.py](scene/build.py) | The same machine with flat stand-in colours, used for the test takes. The film's scene takes `hull_cyl` from it: the rolling pin's collider as two 24-point rings offset by half a step, because the solver reduces a hull to 48 vertices and a 24-sided prism will not roll on a gentle slope. |
| [meshkit.py](scene/meshkit.py), [tools/gltf_info.py](scene/tools/gltf_info.py) | Bevelled boxes with per-face materials, coloured spheres and a glTF reader. Writes mesh buffers to `geo/` and hard-links fetched assets into `scene/assets/`. |
| [looks.py](scene/looks.py) | The room and the dressing: walls, windows, cabinets, range cooker, floor, the scanned props, the look of each body, the striped watermelon as vertex colours on a 320 × 160 sphere, and the light. |
| [film.py](scene/film.py), [roll_drag.slang](scene/roll_drag.slang) | Assembles the full scene and runs `vork sim rigid` on it. `roll_drag` is a force program: a horizontal drag on the cereal, on the apple after 2.6 s and on the melon after 10.4 s, because the solver has no rolling resistance and spilled puffs would otherwise roll for ever. |
| [simjob.sh](scene/simjob.sh), [play.py](scene/play.py), [previs.json](scene/previs.json) | `vork take publish`, then a playback scene bound to the take. Given camera names it also draws check frames at 6 fps with the previs profile. |
| [read_take.py](scene/read_take.py), [report.py](scene/report.py), [sheet.py](scene/sheet.py) | Read each body's position, velocity and rotation per tick from the take's index; print when each piece of the chain first moves, whether it ended toppled and where the cereal ended; tile frames into a contact sheet. |
| [digest.py](scene/digest.py) | A fingerprint of a take: SHA-1 over every body's recorded positions. The film's is `6802ce23b3eba852b578a530da37cc8d0179f1ca`. |
| [camera.py](scene/camera.py), [finalize.py](scene/finalize.py) | The walk, built from the take. The look point is the smoothed position of whichever piece is live, led by 0.3 s; the operator's feet follow floor marks tied to chain events. `finalize.py` removes the solver, binds the pieces to the take, adds the camera and writes `play.json` and `camera-metrics.json`. |
| [foley.py](scene/foley.py) | The sound, synthesised from the take: each jump in a body's velocity is a hit, voiced per prop by a small modal synth; rolling fruit and the pin get a rumble that follows their speed; pan and level follow the camera. |
| [renderjob.sh](scene/renderjob.sh), [delivery.json](scene/delivery.json), [look_profile.json](scene/look_profile.json) | One render job: publish the take again on this machine, stop unless its digest matches the pinned one, point `play.json` at the new generation, render a frame range to a near-lossless chunk, or a list of stills. |
| [finish.py](scene/finish.py) | Joins the chunks, adds a light vignette and fine grain, lays the sound, checks frame count and size, and makes the 4 fps contact sheet and the stills. |

Things vork 0.9.0 does not do, and what the sources do instead:

- Bodies must be convex (box, sphere, hull), so a box cannot hold cereal and a bowl cannot be tipped. The cereal lies
  in a fixed trough and a rolling pin sweeps it into a fixed bowl.
- There is no cylinder collider and hulls are reduced to 48 vertices; see `hull_cyl` above.
- `sim/rigid` has no constraints, so there are no hinges, strings or pendulums in the chain.
- Publishing the same scene again on the same GPU model gives the same motion but a new generation string, which is
  why `renderjob.sh` rewrites it in `play.json`.

## Run it

Install vork 0.9.1 or newer and activate a Python environment as described in
[getting started](../../../docs/getting-started.md). Run from the repository root. `film.py` calls vork at
`~/.local/bin/vork`, where the installer puts it; the shell scripts call `vork`, `python3` and `ffmpeg` (with
libx264) from your `PATH`. `labels.py` needs the macOS fonts named above, so run that step on a Mac and carry `tex/`
with you if you simulate and render elsewhere, as the film did. `renderjob.sh` writes scratch files to `/tmp`.

```sh
python -m pip install numpy pillow
example=examples/photoreal/rube-goldberg-kitchen
python tools/fetch_assets.py "$example"
cp tools/rigid_take.py "$example"/scene/
cd "$example/scene"

python3 labels.py
python3 -c "from meshkit import link; print(link('polyhaven/meadow_2/meadow_2_4k.hdr'))"
mkdir -p env
vork std environment '{"file":"assets/polyhaven/meadow_2/meadow_2_4k.hdr","output":"env/meadow.exr"}' > env/meadow.reply.json

python3 film.py final3.json
./simjob.sh final3
python3 digest.py final3 final3.digest.json
python3 finalize.py final3

mkdir -p audio
python3 - <<'EOF'
from camera import design
from foley import mix
from phys import Machine
cam = design('final3'); m = Machine()
mix('final3', cam, duration=round(cam['metrics']['duration_s'] * 24) / 24, out='audio/kitchen.wav', bowl=m.marks['bowl'])
EOF

./renderjob.sh final3 delivery.json renders/final2 0 65
./renderjob.sh final3 delivery.json renders/final2 66 131
./renderjob.sh final3 delivery.json renders/final2 132 197
./renderjob.sh final3 delivery.json renders/final2 198 263
./renderjob.sh final3 delivery.json renders/final2 264 329
./renderjob.sh final3 delivery.json renders/final2 330 392
./renderjob.sh final3 look_profile.json renders/stills2 46 110 181 247 296 378 single
python3 finish.py
```

The rigid publish uses `--ticks` for tick-resolved motion analysis. To reproduce the original film with vork 0.9.0, omit that flag. That version records every solver tick by default.

The fetch is 199 files, 170.7 MB, all from Poly Haven: nine texture sets, one 4k HDRI and thirty scanned models (see
the [credits](CREDITS.md)). Everything the scripts write stays under `scene/` and is ignored by git: `assets/`,
`tex/`, `env/`, `geo/`, `final3.*`, `play.json`, `camera-metrics.json`, `audio/`, `renders/`, `stills/`,
`motion.mp4` and `contact-sheet.jpg`.

**`./simjob.sh final3` is the simulation.** `vork take publish` steps 259 bodies through 18 seconds at 1/480 s
(8,640 ticks). On an NVIDIA L4 it took 148 seconds with no degraded time and wrote a 362,978,265-byte take,
`final3.vtake`. vork reproduces a rigid simulation exactly on one device and build, so an NVIDIA L4 on vork 0.9.0
reproduces the film's motion exactly: each of the film's fourteen render jobs published the scene again in its own
container and got the first take's digest. Run `digest.py` after your publish and compare it with the value in the table above. Other
GPUs give a different collapse. The camera and the sound are built from whatever take you publish, but the floor
marks in `camera.py` are tied to the chain's events, and the chain was only run on an L4.

Each `renderjob.sh` call publishes the take again before it renders and deletes it when it is done. The film ran
its seven jobs on seven machines at once, and simulating again for about 130 seconds on each was more practical
than uploading a 363 MB take to each. On one machine that is 130 seconds of repeated work per call, and the take is
gone afterwards, so mix the sound first, as above. The film's `final3.json` was built twice: once before the take,
and again after the watermelon's stripes were added for the second version, which changes the look and not the
bodies. Built from these sources it already has the stripes.

`looks.py` seeds each orange's speckle with Python's `hash()` of its name, which changes from one Python process to
the next, so the three oranges' vertex colours differ slightly on every build unless you set `PYTHONHASHSEED`. Their
colliders are spheres and do not change.

Checked for this example on macOS without a GPU: `tools/fetch_assets.py` downloaded and verified all 199 files, and
`python3 film.py --static look.json` (the scene with the bodies at their start poses, no solver) built from this
folder is equal as JSON to the one built from the film's own folder, with every mesh buffer identical except the
three oranges. Nothing was simulated or rendered again; the numbers below are the film's.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork 0.9.0 |
| Dimensions and rate | 1920 × 1080 at 24 fps, 393 frames, 16.4 s |
| Render | std/path, 128 samples with adaptive sampling off, denoised, motion blur over a quarter of a frame (a 90-degree shutter), a 26 mm lens at f/4 with focus pulled to the live piece, AgX view at exposure 3.6 |
| Camera, measured at 120 Hz | Pan peak 14.5° a second, tilt peak 12.6°, pan acceleration 18.3° a second squared, tilt 13.8°, walking speed peak 0.67 m/s and mean 0.29, total pan 122°, roll 0, height 1.19 to 1.40 m |
| Simulation | 259 bodies, step 1/480 s, 18 s; `vork take publish` took 148 s on an NVIDIA L4, 0 s degraded, and 129 to 133 s each time a render job published it again; take 363 MB |
| Hardware | NVIDIA L4, driver 620.70.06, on Modal with 8 cores and 32 GiB |
| Time per frame | 13.4 to 14.6 s at 128 samples, as each chunk's render time over its frames (884 to 962 s per 66 frames); a cold container spent 26 to 32 s installing the scene first |
| Whole delivery | Six chunk jobs and one stills job, 115.6 L4 minutes of command time |
| Stills | 384 samples at 1920 × 1080; the first version's six took 476 s in one job |
| On the laptop | `vork sim rigid` 0.2 to 0.4 s, the sound mix 7 s, the final encode 17 s |
| Encoding | Chunks as H.264 CRF 6 4:4:4; the master as H.264 CRF 15 with AAC 192 kb/s, with `vignette=PI/16` and `noise=alls=4:allf=t+u` added in the encode (50.2 MB); the gallery clip is the film's 6.9 MB share copy of it |

The film is the second version. The first was rendered from the same take with a 180-degree shutter and a camera
that stood further back; its scripts differ from these in `camera.py`, the melon and one chair in `looks.py`, the shutter
in `film.py` and the paths in `finish.py`. Known weak points of this version: the step stool and the trough are plain
boxes, 17 puffs end loose on the table, rolling fruit uses sphere colliders (the apple's is slightly smaller than
its mesh), and the sound is synthesised rather than recorded.

## Credits

Textures, HDRI and models are from [Poly Haven](https://polyhaven.com), CC0. The book covers, packets and tins are
drawn by `labels.py`, the room, cabinets, range, step stool, trough, bowl and machine parts are procedural meshes
from `meshkit.py` and `looks.py`, and the sound is synthesised by `foley.py` with no samples. No font files are
stored here. See the [manifest](example.json) and the [credits](CREDITS.md).
