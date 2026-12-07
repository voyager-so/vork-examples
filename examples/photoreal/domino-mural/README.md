# Domino Mural

[![Seen from high above a concrete hall floor: a field of standing ivory dominoes with a V-shaped wave falling through it, the fallen tiles showing a sunrise over mountains and a lake](media/poster.jpg)](media/clip.mp4)

[Watch the film · 18.5 seconds · with sound · H.264, 1920 × 1080 · 11.7 MB](media/clip.mp4)

| The spiral · frame 30 | The staircase · frame 96 | The wall · frame 126 |
| --- | --- | --- |
| ![A spiral of orange dominoes falling from its centre outward on a concrete floor, coloured lanes beyond it](media/frame-030.jpg) | ![Rows of coloured dominoes falling beside an oak staircase that one lane climbs to a bridge](media/frame-096.jpg) | ![A wall of stacked red, blue and yellow dominoes coming down beside the oak bridge](media/frame-126.jpg) |

| The field, standing · frame 168 | The wave · frame 252 | The mural · frame 420 |
| --- | --- | --- |
| ![A large rectangle of standing dominoes seen from above, all plain ivory, crossed by window light](media/frame-168.jpg) | ![A V of fallen tiles opening through the ivory field, showing a red sky, a sun and its reflection](media/frame-252.jpg) | ![Seen from straight above, every tile fallen: a sunrise over snowy peaks mirrored in a lake](media/frame-420.jpg) |

One push sets off 12,847 dominoes in a sunlit brick hall. A spiral of 64 unwinds into four coloured lanes; one lane
climbs a 15-step oak staircase onto a bridge; bridge and floor lane hit a five-storey wall of 154 stacked dominoes
together and bring it down; a chevron bar of 160 then starts all 128 columns of a 128 × 94 field. The field stands
plain ivory, because each of its 12,032 dominoes is painted on one face only and that face is turned away from the
camera. As the wave runs through it the tiles land painted side up and a sunrise over mountains and a lake appears.
The last tile lands at 16.35 s and the film holds on the finished mural from straight above. Five shots, cut at
frames 72, 108, 162 and 348.

Every domino is a rigid body, 24 × 48 × 8 mm and 12 g, simulated with `sim/rigid` at 1/240 s for 17.2 seconds. The
motion was written once as a take by `vork take publish` on an NVIDIA L4 and every frame was rendered from that file.
The take is 3.69 GB and is not distributed: [you simulate it](#run-it), which took the film 649 seconds.

## What is here

The sources are the film's own. The Python files, the two render profiles and `analyze_take.py` are byte-for-byte
copies of the files that made it. The agent that made the film ran the remaining steps as inline shell commands rather
than from files; those commands were recovered from its session record and are saved, in the order they were run, in
[scene/steps/](scene/steps/). In them, only the lines that pointed at the machines the film was made on were changed:
the job wrapper that sent a command to a cloud GPU became a plain `(cd DIR; …)`, the cloud volume `/cache/big-domino`
became `scene/cache/big-domino`, and the shared texture folder became `../assets`. Lookdev probes, pilots for
abandoned layouts and the first version's renders are left out.

| Order | Step | What it does |
| ---: | --- | --- |
| 1 | [01_link_assets.sh](scene/steps/01_link_assets.sh) | Hard-links the fetched Poly Haven files into `scene_assets/` under the short names the scene uses (`tex/floor_diff.jpg`, `props/wall_clock/…`). |
| 2 | [02_build_sim.sh](scene/steps/02_build_sim.sh) | Calls `build_course()` for the layout, lifts every body 0.02 mm off the floor, writes the group index (`course_meta.json`) and the per-domino colour table (`tile_colors.bin`), and runs `vork sim rigid` to get the simulation scene `work/sim_full/sim_live.json`. |
| 3 | [03_publish_take.sh](scene/steps/03_publish_take.sh) | `vork take publish`: simulates the 4,128 ticks and writes the take, copies it to `cache/big-domino/`, then runs `analyze_take.py` on it. |
| 4 | [04_stage_render.sh](scene/steps/04_stage_render.sh) | Hard-links assets, profiles and the colour table into `render_stage/`, the folder each render job was given. |
| 5 | [05_audio.sh](scene/steps/05_audio.sh) | `synth_audio.py`: the 18.5 s soundtrack from the fall times. |
| 6 | [06_build_play.sh](scene/steps/06_build_play.sh) | Writes the final colour table `tile_colors_v2.bin` (the mural turned top to bottom for the camera side used in the film) and calls `assemble_play_scene()` with the film's cuts, length and exposure to write `render_stage/play.json`; then `vork check`. |
| 7 | [07_render_stills.sh](scene/steps/07_render_stills.sh) | Five stills at 96 samples (1.4, 3.8, 5.1, 11.5 and 17.0 s). Not part of the film. |
| 8 | [08_render_film.sh](scene/steps/08_render_film.sh) | The 444 frames in eight ranges at 64 samples. The film ran the eight lines as eight jobs at once. |
| 9 | [09_encode.sh](scene/steps/09_encode.sh) | Checks all 444 frames exist, joins them with the sound (H.264 CRF 17, AAC 256 kb/s) into `motion.mp4`, compares frames across each cut and writes two contact sheets at 4 fps. |

| Source | Role |
| --- | --- |
| [build_course.py](scene/scripts/build_course.py) | The layout in metres: spiral, splitter, four lanes, staircase and bridge, the wall, the starburst and its two wings, the chevron bar and the mural field, each domino with its mass, friction and colour, and a check that refuses overlapping boxes. Its own `__main__` is a 6-row test of the approach, not the film's run. |
| [generate_artwork.py](scene/scripts/generate_artwork.py) | Paints the 128 × 94 picture, one colour per domino. |
| [analyze_take.py](scene/work/sim_full/analyze_take.py) | Reads the take's index and position columns, records when each domino first moves and its top speed, counts what fell per group and per mural column, and writes `take_report.json` and `fall_events.npz`. |
| [synth_audio.py](scene/scripts/synth_audio.py) | One click per fall from `fall_events.npz`, voiced by group (a hollower knock on the staircase), panned by position, with a hall reverb; 48 kHz stereo. |
| [build_hall.py](scene/scripts/build_hall.py) | The hall: brick walls, concrete piers, steel trusses, skylights, east windows, the gallery, props, the sky and the sun. Holds the four Slang programs as strings: `domino_surf`, `hall_floor`, `tiled_wall` and `film_finish` (vignette and grain). |
| [build_play_scene.py](scene/scripts/build_play_scene.py) | Takes the simulation scene, removes the solver, binds the pieces node to the take, adds the hall, the five cameras and the cut track, and writes the scene the film was rendered from. Also writes `init_unit_rot.bin`, a table of unit quaternions the scene check wants as the placeholder rotation. |
| [check_cameras.py](scene/scripts/check_cameras.py) | Top speed, turn rate, turn acceleration and roll of each camera from its keys. The fastest turn in the film is 8.4° a second. |
| [film_path.json](scene/profiles/film_path.json), [lookdev_path.json](scene/profiles/lookdev_path.json) | std/path with adaptive sampling off at 64 samples (film) and 24 (previews). |

`domino_surf` gets each domino's colour from a `vec4` table bound as a material buffer and indexed by
`ctx.instance_index`. vork 0.9.0 passes `vork check` but fails at render if an extra instance attribute is added to a
pieces node that plays a take, so the colours are not an instance attribute. The program paints only where
`ctx.rest_position` lies on the flat inside of the −Z face; the edges, bevels and the +Z face stay ivory. The fourth
component marks the approach dominoes, which are coloured all over.

No binary tables are stored here. `tile_colors.bin`, `tile_colors_v2.bin`, `init_unit_rot.bin` and `fall_events.npz`
are written by steps 2, 6, 6 and 3.

## Run it

Install vork 0.9.0 or newer and activate a Python environment as described in
[getting started](../../../docs/getting-started.md). Run from the repository root. The steps call `vork`, `python3`
and `ffmpeg` (with libx264) and use `ln`, so they need a Unix shell; step 3 times itself with GNU `date`.

```sh
python -m pip install numpy pillow
example=examples/photoreal/domino-mural
python tools/fetch_assets.py "$example"
cd "$example/scene"
bash steps/01_link_assets.sh
bash steps/02_build_sim.sh
bash steps/03_publish_take.sh
bash steps/04_stage_render.sh
bash steps/05_audio.sh
bash steps/06_build_play.sh
bash steps/08_render_film.sh
bash steps/09_encode.sh
```

The fetch is 42 files, 57.6 MB, all from Poly Haven (see the [credits](CREDITS.md)).
Everything the steps write (`scene_assets/`, `work/`, `render_stage/`, `cache/`, `motion.mp4`) stays under `scene/`
and is ignored by git.

**Step 3 is the simulation.** `vork take publish` on 12,847 bodies took 649.37 s on an NVIDIA L4 with no degraded
time and wrote a 3,693,258,571-byte take; the step first writes it to `/tmp`, so allow 7.4 GB. vork reproduces a rigid
simulation exactly on one device and build, so an NVIDIA L4 on vork 0.9.0 reproduces the film's motion exactly. Other
GPUs give a different collapse: on Apple Silicon the same scene's wall began to fall at 5.60 s instead of 4.40 s. The
cuts in `06_build_play.sh` and the hold at the end are timed to the L4 motion, so on another GPU read
`work/sim_full/take_report.json` and move the cuts. The sound follows whatever take you publish. Each publish writes
a new generation string to `take_gen.json`, which step 6 reads.

To render one frame instead of the film, after step 6:

```sh
cd render_stage
vork render play.json --at 11.5 --out renders/wave.png --profile profiles/film_path.json
```

The scene was rebuilt from this folder on macOS without a GPU: steps 1, 2, 4 and the Python part of 6 gave a
`sim_live.json`, solver buffer file, `course_meta.json`, both colour tables and `init_unit_rot.bin` identical byte
for byte to the film's, and a `play.json` equal to the film's as JSON (the order of the keys under `buffers` changes
from run to run). Steps 3, 5, 7, 8 and 9 were not run again for this example; frames 413 to 443 hold the take's last
sample and `vork render` warns `take_sample_held` there.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork 0.9.0 |
| Dimensions and rate | 1920 × 1080 at 24 fps, 444 frames, 18.5 s |
| Render | std/path, 64 samples with adaptive sampling off, denoised, indirect clamp 10, motion blur over half a frame, lenses of 30 to 42 mm at f/3.5 to f/8, AgX view with the medium high contrast look at exposure −0.35; vignette and grain are in the scene, not the encode |
| Simulation | 12,847 bodies, step 1/240 s with sleeping on, 17.2 s, 4,128 ticks; `vork take publish` took 649.37 s on an NVIDIA L4, 0 s degraded; take 3.693 GB |
| Hardware | NVIDIA L4, driver 620.70.06 |
| Time per frame | 6.94 s over the 444 frames (3,080.7 s in eight jobs of 52 to 56 frames, each job's mean 6.70 to 7.22 s, scene and take loading included) |
| Stills | 96 samples at 1920 × 1080: 13.8 to 14.3 s each |
| Encoding | H.264 CRF 17 with AAC 256 kb/s for the master (39.3 MB); the gallery clip is an 11.7 MB re-encode at 1920 × 1080 with sound |

The textures, the sky and the four prop models are CC0 from Poly Haven. See the [manifest](example.json) and the
[credits](CREDITS.md).
