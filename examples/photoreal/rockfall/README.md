# Rockfall

[![Boulders pouring down a mountainside through a wooden trail fence, splintered rails and posts in the air, dust behind them](media/poster.jpg)](media/clip.mp4)

[Watch the film · 10.25 seconds · with sound · H.264, 1920 × 1080 · 9.8 MB](media/clip.mp4)

| Across the valley · frame 38 | The tilt down · frame 58 | The fence goes · frame 104 |
| --- | --- | --- |
| ![A steep grey couloir under a snowy col and a strip of blue sky, dark crags on the left, boulders strewn and bouncing down it](media/frame-038.jpg) | ![The same slope lower down, the leading boulders above a wooden split-rail fence at the bottom of the frame](media/frame-058.jpg) | ![Motion-blurred boulders hitting a wooden fence on the slope, a rail spinning out toward the camera](media/frame-104.jpg) |

| Low beside the chute · frame 143 | The road · frame 173 | Settled · frame 234 |
| --- | --- | --- |
| ![Boulders and broken timber streaking past a low camera on bare rock](media/frame-143.jpg) | ![Boulders in the air over a mountain road, red and white concrete barriers knocked askew on the right](media/frame-173.jpg) | ![Boulders at rest on the tarmac in front of a yellow falling-rocks sign and a rock cutting, thin dust in the air](media/frame-234.jpg) |

A rockfall comes down a steep alpine couloir, goes through a hiker's cairn and a wooden split-rail trail fence, passes
a low tripod beside the chute, crosses a mountain road through a line of concrete Jersey barriers, and comes to rest on
the tarmac under a falling-rocks sign while the dust thins and settles. Four locked or panning tripod shots: a 54 mm
view from across the valley, a 48 mm view of the fence, a 34 mm low angle and a 56 mm view along the road.

There are 184 rigid bodies: 153 rocks from 18 kg to 3,226 kg, six cairn stones, 21 fence posts, rails and saddles, and
four 1,950 kg barriers. The rocks are 19 watertight meshes cut from ten scanned Poly Haven models, each colliding as a
44-vertex convex hull against a 50,833-triangle terrain mesh. The ground the camera sees is a second, finer terrain
(247,444 triangles) with 14 scanned cliff outcrops and 2,596 scattered scanned rocks that do not move. The dust is not
a fluid simulation: it is a volume shader whose puffs are placed at the hardest impacts read out of the take.

The files in `scene/` are the scripts, shaders and profiles the film was made with, in the order they were run. Only
the lines that pointed at the machine they were written on were changed, so that they run from a clone: the absolute
project path in eight scripts became the `scene/` folder, and the shared Poly Haven folder became `assets/polyhaven/`
(see [What was changed](#what-was-changed)).

## Build the scene

Install vork 0.9.1 or newer and activate a Python environment as described in
[getting started](../../../docs/getting-started.md). The scripts call vork at `~/.local/bin/vork`, where that guide
installs it. Run these commands from the repository root.

```sh
python -m pip install numpy
example=examples/photoreal/rockfall
python tools/fetch_assets.py "$example"
cp tools/rigid_take.py "$example"/scene/scripts/
cd "$example/scene"

python scripts/prep_rocks.py
python scripts/build_terrain.py
cp shaders/alpine_terrain_v1.slang shaders/alpine_terrain.slang
python scripts/build_scene.py

mkdir -p takes
vork take publish --ticks scene_live.json --output takes/rockfall_v2.vtake > takes/publish_v2.json
python scripts/make_play.py scene_live.json takes/publish_v2.json takes/rockfall_v2.vtake play.json work/rigid_result.json
python scripts/extract_impacts.py takes/rockfall_v2.vtake work/body_manifest.json work/impacts_v2.json
python scripts/update_play_cameras.py
python scripts/attach_procedural_dust.py

git checkout -- shaders/alpine_terrain.slang
python scripts/upgrade_v2_terrain.py
python scripts/build_play_v2.py
python scripts/build_play_v3.py
python scripts/build_audio.py work/impacts_v2.json play.json audio/rockfall_mix.wav
```

The rigid publish uses `--ticks` for tick-resolved motion analysis. To reproduce the original film with vork 0.9.0, omit that flag. That version records every solver tick by default.

The fetch is 91 files from Poly Haven, 190 MB: ten rock models and two cliff models as glTF with their 2k maps, eight
2k texture sets and one 4k HDRI (see the [credits](CREDITS.md)). Everything the scripts write (`work/`, `takes/`,
`audio/`, `play.json`, `scene_live.json`, the solver's buffer file) lands in `scene/` and is ignored by git. All
binary tables the scene reads (rock and prop meshes, scatter masks, terrain surfaces) are written by these scripts;
none is stored in the repository.

`vork take publish` is the rigid simulation: 20 seconds at a step of 1/480 s, 9,600 ticks, of which the film plays the
first 10.25 seconds. On an NVIDIA L4 (driver 620.70.06) with vork 0.9.0 it took about 345 s and wrote a 355 MB take
(355,193,551 bytes). vork reproduces a rigid simulation exactly on one device and build (`vork help sim/rigid`): on an
NVIDIA L4 with vork 0.9.0 the motion matches the film's exactly; on another GPU the rocks fall differently. The four
cameras, their cuts and the road dust were aimed and timed by hand at the L4's motion, so on another GPU they will
frame a different rockfall.

The two `alpine_terrain` lines are there because the terrain shader was rewritten in place for the second version of
the ground. `scene_live.json`, the scene that is simulated, binds the inputs of the earlier shader, and vork refuses to
install it with the later one, so the earlier shader is put in place for the simulation and the first version of the
playback scene, and the final one is restored before `upgrade_v2_terrain.py`. The shader does not affect the motion.

## Render the film

The film is 246 frames at 24 fps, rendered as eight ranges on eight machines and joined.

```sh
mkdir -p renders/chunks_v3
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 0 --frame-end 30 --out renders/chunks_v3/chunk_0.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 31 --frame-end 61 --out renders/chunks_v3/chunk_1.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 62 --frame-end 92 --out renders/chunks_v3/chunk_2.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 93 --frame-end 123 --out renders/chunks_v3/chunk_3.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 124 --frame-end 154 --out renders/chunks_v3/chunk_4.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 155 --frame-end 185 --out renders/chunks_v3/chunk_5.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 186 --frame-end 215 --out renders/chunks_v3/chunk_6.mp4
vork render play.json --profile profiles/path_motion.json --no-audio --frame-start 216 --frame-end 245 --out renders/chunks_v3/chunk_7.mp4

for i in 0 1 2 3 4 5 6 7; do echo "file 'renders/chunks_v3/chunk_$i.mp4'"; done > chunks.txt
ffmpeg -f concat -safe 0 -i chunks.txt -i audio/rockfall_mix.wav -c:v copy -c:a aac -b:a 192k -shortest renders/rockfall.mp4
```

For one frame, `vork render play.json --profile profiles/path_still.json --at 4.60 --no-audio --out renders/still.png`
renders the fence shot at 128 samples; `profiles/path_preview.json` is the 16-sample profile used for look checks.

No script joined the film. Its chunks were joined with a chunk tool outside this folder and the sound was added with
`ffmpeg -c:v copy -c:a aac`; the `ffmpeg` line above is a stand-in, and run on the film's eight chunks it gives the
same picture stream as the film's master. The soundtrack in the film was synthesised two minutes before the last
adjustment to the first camera, from a slightly different position; `build_audio.py` on the final `play.json`
places and delays the first shot's sounds from the final position, so its file is not the film's sample for sample.

## The scripts, in the order they were run

| Step | Source | What it does |
| ---: | --- | --- |
| 1 | [prep_rocks.py](scene/scripts/prep_rocks.py) | Reads ten scanned rock models, takes 19 closed meshes from them, moves each to its centre of mass by summing signed tetrahedra, scales it to 1 m, and picks a 44-vertex convex hull by farthest-point sampling of the extreme vertices. Writes the meshes as binary tables and a catalogue, and hard-links the textures and the HDRI into `work/tex/`. It prints one `WARN missing` line for an HDRI, `alps_field`, that the film does not use and the manifest does not fetch. |
| 2 | [build_terrain.py](scene/scripts/build_terrain.py) | Shapes the mountainside as a 101 × 101 height field with one continuous chute at about 32° running down to the road, and a distant ridge, and bakes both with `vork geo terrain` (erosion, strata, cliffs). This mesh is the collider. |
| 3 | [build_scene.py](scene/scripts/build_scene.py) with [terrain_query.py](scene/scripts/terrain_query.py) | Lays out everything: the road deck and Jersey barrier profiles as extruded prisms, the fence with level footings so nothing overlaps at the start, the cairn, the rocks with masses from their volume at 2,650 kg/m³, the sun, the HDRI sky and height fog. Each body is set on the ground by an exact ray query of the terrain mesh. Runs `vork geo scatter` and `vork sim rigid`, and writes `scene_live.json`, the scene that is simulated. |
| 4 | `vork take publish` | Simulates the 184 bodies and writes the take that every frame and the sound are read from. |
| 5 | [make_play.py](scene/scripts/make_play.py) | Makes the playback scene `play.json`: removes the solver and binds each of the 38 pieces nodes to the take and its generation. |
| 6 | [extract_impacts.py](scene/scripts/extract_impacts.py) | Reads every body's position and velocity out of the take's index at 120 Hz and turns the velocity jumps into 3,856 timed impacts with a position, an impulse and the kind of body, plus the kinetic energy at each frame. |
| 7 | [update_play_cameras.py](scene/scripts/update_play_cameras.py) | The first version's four cameras, lenses, f-stops and cuts on one `render.camera` track, with a check of each camera's turn rate and acceleration. The later steps start from the scene it leaves. |
| 8 | [attach_procedural_dust.py](scene/scripts/attach_procedural_dust.py) | Adds the dust carrier, a box whose medium program is generated from the 16 hardest impacts. The later steps regenerate the program and keep the box. |
| 9 | [upgrade_v2_terrain.py](scene/scripts/upgrade_v2_terrain.py) | Builds the finer ground for the picture only: the collider's surface with ridged noise added away from the chute, baked again with `vork geo terrain` at 247,444 triangles, so the bodies still rest on what they collided with. Links one more cliff model and three more texture sets. |
| 10 | [build_play_v2.py](scene/scripts/build_play_v2.py) | Swaps in the fine terrain and the five-material shader, places 14 cliff outcrops, scatters 711 boulders on the flanks and 1,885 stones on the slope with `vork geo scatter` under masks that keep the camera positions clear, and cuts the film to 10.25 s. |
| 11 | [build_play_v3.py](scene/scripts/build_play_v3.py) | The final cut: the opening moved back across the valley on a 54 mm lens, tilting down to the fence before the cut at frame 66, and the dust program written again with smaller, shorter-lived puffs on the road that sink and drift away from the camera. |
| 12 | [build_audio.py](scene/scripts/build_audio.py) | Synthesises the 48 kHz stereo sound in NumPy from the impacts: a voice per kind of body, scaled by impulse, panned and attenuated from whichever camera is live, with a wind bed and a roar that follows the kinetic energy. |

| Shader | Role |
| --- | --- |
| [alpine_terrain.slang](scene/shaders/alpine_terrain.slang) | Five scanned ground materials (bedrock, scree, mud and rocks, grass and rock, snow) projected triplanar and blended by slope, height and the terrain's baked attributes. Each cell of a grid gets its own rotation, offset and scale so no texture repeats visibly. |
| [alpine_terrain_v1.slang](scene/shaders/alpine_terrain_v1.slang) | The terrain shader before that rewrite, needed to install `scene_live.json`. It is the copy stored at 07:34, seven minutes after the take was published, recovered from the project's version history; it is not used in the film's frames. |
| [alpine_dust_plumes.slang](scene/shaders/alpine_dust_plumes.slang) | The dust, as written by `build_play_v3.py`: 24 puffs with no loops, each at an impact's place and time, and a thin veil over the road that peaks after the barriers are hit and then sinks. vork refuses a medium program whose loop count it can't prove finite, so the puffs are written out one call each. |
| [alpine_road.slang](scene/shaders/alpine_road.slang), [concrete_barrier.slang](scene/shaders/concrete_barrier.slang), [warning_sign.slang](scene/shaders/warning_sign.slang) | Dark tarmac with painted lines, red and white painted concrete, and the yellow diamond sign with its pictogram drawn in the shader. |
| [film_finish.slang](scene/shaders/film_finish.slang) | Vignette and grain as the last compositor step. |

## What was changed

Twelve lines in the scripts differ from the ones that made the film. In `attach_procedural_dust.py`,
`build_play_v2.py`, `build_play_v3.py`, `build_scene.py`, `build_terrain.py`, `prep_rocks.py`,
`update_play_cameras.py` and `upgrade_v2_terrain.py`, `ROOT` was an absolute path to the project and is now
`Path(__file__).resolve().parents[1]`. In `prep_rocks.py` and `upgrade_v2_terrain.py`, `ASSETS_PH` was an absolute
path to a shared download folder and is now `assets/polyhaven` in this example; two comment lines in `prep_rocks.py`
that named that folder were changed to match. The shaders and profiles are unchanged.

Run in this folder against the film's take, these scripts write a `play.json` that is the film's scene byte for byte,
and `scene_live.json`, the dust shader and the impacts match the film's as well (the impacts file but for the path of
the take recorded in it). That check did not simulate or render anything.

Left out: a `sim/smoke` dust experiment that was abandoned (its take was 1.3 GB and the path tracer stalled on it), a
take inspection script, and the scripts' logs and reports.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork 0.9.0 |
| Dimensions and rate | 1920 × 1080 at 24 fps, 246 frames, 10.25 s |
| Render | std/path, 64 samples with adaptive sampling off, seed 0, denoised on the GPU, motion blur over half a frame centred on the frame, lenses at f/2.8 to f/5.6, AgX view with the medium high contrast look |
| Simulation | 184 bodies against a 50,833-triangle terrain, step 1/480 s, 20 s; `vork take publish` took about 345 s on an NVIDIA L4, driver 620.70.06 (the job, with 12 small diagnostic frames, took 430.2 s) |
| Render hardware | NVIDIA L40S, driver 620.70.06 |
| Time per frame | 15.05 s as the mean over the film: 3,701.1 s for eight jobs of 30 or 31 frames, each job's mean between 12.24 s and 19.51 s, scene load and job start included |
| Stills | Five separate stills at 128 samples took 38.3 to 40.1 s cold and about 34 to 36 s warm; the frames on this page are from the film, at 64 samples |
| Encoding | The master is H.264 with AAC, 18.3 MB; the gallery clip is a two-pass re-encode at 7.5 Mb/s with AAC 160 kb/s, 9.8 MB |

The models, textures and HDRI are CC0, from Poly Haven. See the [manifest](example.json) and the
[credits](CREDITS.md).
