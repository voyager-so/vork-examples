# Abbey Demolition

[![A stone abbey tower, torn into panels of masonry, falling across the rubble of its nave in a meadow below a wooded hill, dust rising from the ground](media/poster.jpg)](media/clip.mp4)

[Watch the film · 10.9 seconds · with sound · H.264, 1920 × 1080 · 10.3 MB](media/clip.mp4)

| Before · frame 30 | Inside the nave · frame 96 | The nave goes · frame 138 |
| --- | --- | --- |
| ![A ruined stone abbey seen across a field on a long lens: a nave of five bays with pointed windows, a square tower at the right, a broken gable at the left](media/frame-030.jpg) | ![Looking up the nave from the floor of the roofless west bay: sunlit window openings on both sides, the far walls starting to splay](media/frame-096.jpg) | ![The nave walls and vault sagging in a wave toward the tower, which leans to the right](media/frame-138.jpg) |

| The tower tears · frame 186 | Impact · frame 204 | The gable · frame 246 |
| --- | --- | --- |
| ![The tower broken into flat panels of stone in mid-fall over the rubble, dust rising around it](media/frame-186.jpg) | ![Panels and loose stones of the tower landing on the heap, thin dust across the frame](media/frame-204.jpg) | ![From a three-quarter angle: the west gable with its window still standing over a field of rubble, dust lifting behind it](media/frame-246.jpg) |

A ruined abbey is brought down by a timed demolition. The building is a nave of five bays under a pointed barrel
vault, with buttresses and tracery windows, a 25 m tower at the east end and a broken gable at the west, made of
10,066 individual rigid stones. At 1.5 s the felling cut is shot out of the tower's base and the tower starts to lean.
Charges then walk west down the nave piers every 0.6 s (2.1, 2.7, 3.3 and 3.9 s): each bay's piers are kicked out, its
walls splay and its vault sags and tears. The tower topples across the fallen nave, its top landing at about 7.0 s,
and the dust goes up. The west gable is left standing. Four setups, all locked-off tripods, cuts only: a 105 mm lens
150 m away across the field, a 20 mm lens 1.3 m above the floor of the roofless west bay, the long lens again, and a
35 mm three-quarter view.

This folder holds the code that made the film, as it was run, with only the lines that pointed at our render setup
changed (see [what was changed](#what-was-changed)). It holds no simulation data: the rigid take is 2.2 GB and the
dust take about 2 GB, and both are produced by the commands below.

vork reproduces a rigid simulation exactly on one device and build, and different devices may give different results
(`vork help sim/rigid`). The film's motion was published once with `vork take publish` on an NVIDIA L4 with vork
0.9.0, and every frame was rendered from that take. Publishing on an L4 with vork 0.9.0 reproduces the film's motion
exactly; another GPU gives a different collapse, still driven by the same charges.

## The scripts, in the order they were run

All of these are in [scene/](scene/) and are run from there.

| Step | Script | What it does |
| ---: | --- | --- |
| 1 | [build.py](scene/build.py) | Lays the abbey stone by stone (walls, piers, buttresses, vault voussoirs, tower, gable, mullions), writes the per-stone `release`, `kick`, `home` and per-tick `lean` buffers for the force hook, and runs `vork sim rigid` to get the simulation scene `full3/live.json`. Reads [hold.slang](scene/hold.slang), [stone_stub.slang](scene/stone_stub.slang) and [field.slang](scene/field.slang). [overlaps.py](scene/overlaps.py) lists every overlapping pair of bodies in the request; vork prints only the first five. |
| 2 | [modal_take.sh](scene/modal_take.sh) | `vork take publish --ticks full3/live.json`: simulates the 2,760 ticks and writes the rigid take. Then [take_extract.py](scene/take_extract.py) reads the take and writes `full3/motion.npz` (positions at 48 Hz and every impact), [make_play.py](scene/make_play.py) writes the playback scenes, and a 640 × 360 preview is rendered for each camera named. |
| 3 | [weather.py](scene/weather.py) | Works out each stone's place in the wall and which of its faces are exposed, and writes `full3/weather.npz` for the stone shader. |
| 4 | [dust.py](scene/dust.py) | Bins the take's impacts into timed pulses and runs `vork sim smoke` to get the dust simulation scene `full3/dust/producer.json`. The pulses drive [dust.slang](scene/dust.slang). |
| 5 | [t_v2.sh](scene/t_v2.sh) | Publishes the dust take with [modal_dust.sh](scene/modal_dust.sh), rebuilds the playback scenes with dust (`make_play.py . --dust`, which applies [look.py](scene/look.py)), and renders nine 960 × 540 test frames at 32 samples. |
| 6 | [render_shots.py](scene/render_shots.py) | Renders the cut in [shots_render.json](scene/shots_render.json) in chunks of frames, each chunk through [modal_frames.sh](scene/modal_frames.sh) with [path_final.json](scene/path_final.json). Skips frames that already exist. |
| 7 | [t_stills.sh](scene/t_stills.sh) | Five stills at 256 samples with [path_still.json](scene/path_still.json). |
| 8 | [mk_edit.py](scene/mk_edit.py), [sound.py](scene/sound.py) | The edit list for the sound (camera position per shot from [shots.json](scene/shots.json) and `look.py`), then the soundtrack, synthesised in NumPy from the impacts in `motion.npz`. |
| 9 | [assemble.py](scene/assemble.py) | Joins the frames in cut order with the sound into `motion.mp4`. |
| 10 | [camera_check.py](scene/camera_check.py) | Prints each shot's pan and tilt rate, angular acceleration, translation and roll. |

In the film's history step 3 came after step 2: `weather.py` was written after the take was published. The
`make_play.py` in this folder is the final one, which reads `weather.npz`, so run `weather.py` before
`modal_take.sh` as below. It reads only what `build.py` wrote.

The shaders: [hold.slang](scene/hold.slang) is the rigid force hook (mortar and charges);
[stone.slang](scene/stone.slang) is the weathered stone, [field.slang](scene/field.slang) the meadow,
[haze.slang](scene/haze.slang) the air in the nave, [dustfx.slang](scene/dustfx.slang) the dust medium and
[finish.slang](scene/finish.slang) vignette and grain.

## Run it

Install vork 0.9.1 or newer and activate a Python environment as described in
[getting started](../../../docs/getting-started.md). The shell scripts use GNU `date` and `stat`, so run them on
Linux. `python3`, `vork` and FFmpeg with libx264 must be on your `PATH`. Start at the repository root.

```sh
python -m pip install numpy
example=examples/photoreal/abbey-demolition
python tools/fetch_assets.py "$example"
cp tools/rigid_take.py "$example"/scene/
cd "$example"
mkdir -p generated
ln -s ../assets/tex scene/tex
ln -s ../assets/lilienstein_16k.hdr generated/lilienstein_16k.hdr
cd scene

python build.py --out full3 --duration 11.5
python weather.py full3
bash modal_take.sh full3 abbey3 wide three low up
python dust.py full3 11.5
bash t_v2.sh
python render_shots.py full3 abbey3 shots_render.json --chunk 8 --parallel 1
bash t_stills.sh
python mk_edit.py shots.json edit.json
python sound.py full3 edit.json sound.wav
python assemble.py full3 shots.json sound.wav motion.mp4
python camera_check.py full3/play.json shots.json
```

The rigid publish uses `--ticks` for tick-resolved motion analysis. To reproduce the original film with vork 0.9.0, omit that flag. That version records every solver tick by default.

The fetch is 468 MB from Poly Haven: five 2k texture maps and the 4k sky (47 MB) and the 16k sky the film's frames
were lit with (421 MB); see the [credits](CREDITS.md). `look.py` uses the 16k sky when
`generated/lilienstein_16k.hdr` exists and the 4k one otherwise.

**The rigid simulation** is `modal_take.sh`, which runs
`vork take publish --ticks live.json --output /tmp/abbey3.vtake` and copies the take to `generated/abbey3.vtake`. On an NVIDIA
L4 it took 1,521 s (25.4 min) and wrote 2,175,208,580 bytes, 285 MB of it the take's JSON index, with 0 s degraded.
The whole step with the motion summary and four previews took 1,888 s. Every render process reads that index again.

The dust take is published by `t_v2.sh` to `generated/abbey3_dust.vtake`: a `sim/smoke` box of 104 × 40 × 48 cells of
0.75 m, 276 ticks at 1/24 s. The film's dust takes published in 14 to 39 s.

The film's frames were rendered on 14 machines at once, each in its own copy of this folder. `modal_frames.sh` links
the takes into `full3/` and removes the links when it finishes, so in one folder render one chunk at a time
(`--parallel 1`), or give each machine its own copy with `generated/` filled. Frames land in
`full3/renders/<shot>/NNNNNN.png`, numbered by simulation frame at 24 fps. `motion.npz`, the playback scenes and all
other work files are written under `scene/full3/`.

### What was changed

The film's renders ran on rented GPUs through a wrapper, with the takes on a mounted volume at `/cache/big-cathedral/`.
Eight lines differ from the files that made the film:

- `render_shots.py` line 34 runs `bash modal_frames.sh …` directly instead of through the wrapper. Its `--gpu` and
  `--exclude` options no longer do anything.
- `modal_take.sh` lines 8 and 17, `modal_dust.sh` lines 5 and 13, `modal_frames.sh` lines 6, 7 and 9 and `look.py`
  line 32 use the example's `generated/` folder, as a relative path, where they used `/cache/big-cathedral/`.

Comments and usage lines that mention the wrapper or Modal are as they were. The scripts have not been run end to end
from this folder. Checked without a GPU, against the film's own files: `build.py` writes the same bodies, buffers and
force hook as the film's solver request (the one difference is the text of the meadow shader, which was edited after
the take and is replaced by `look.py` in the playback scene); `weather.py`, `dust.py`, `mk_edit.py` and `sound.py`,
given the film's `motion.npz`, write the same stone table, dust pulses, dust scene, edit list and soundtrack, byte for
byte.

## How the collapse works

vork 0.9.0 has rigid bodies and contacts but no joints or cohesion, so the mortar is a force, written in
[hold.slang](scene/hold.slang) and driven by buffers that `build.py` authors:

- **Standing masonry does not move.** Every stone has a release time. Until then the force hook cancels gravity on
  it, so the walls are still and asleep before they are touched.
- **A charge is a velocity kick** on the stones of a pier. The masonry above is released 0.22 to 0.30 s later, so the
  kicked stones can leave; kicked stones under a loaded wall jam.
- **The tower is one mass until its mortar fails.** A dry-stacked hollow tower with its base cut unzips wall by wall
  instead of toppling. Here the tower's lean about the hinge of the cut is integrated in Python from its real mass
  distribution (939 t, centre of mass 1.41 m outside the hinge), and each of its 4,147 guided stones is tied to its
  place in that rotating frame by a capped spring that fades out between 32° and 52° of lean. After that they are
  free stones with the velocity of a falling tower. This part is an authored mortar model, not rigid-body simulation
  of the first seconds of the lean; everything else is the solver.

The dust is a second simulation driven by the first: the take's 369,147 velocity jumps are binned into timed pulses
that feed a `sim/smoke` box, with air drag toward a 3 m/s breeze to the east and a slight lift. The stone has no UVs:
scanned colour, roughness and normal maps are projected along each stone's axes, and per-instance buffers give each
stone its place in the wall and a bitmask of exposed faces, so stains, damp, lichen and rain streaks run across the
joints while bedded faces come up paler when the wall breaks. The sound is synthesised from the same impact list,
placed per shot with distance delay.

Things vork 0.9.0 refused or left undocumented along the way:

- The rigid force hook accepts authored per-body buffers. This is undocumented and is what the film is built on.
- Adding an instance column to a take-playback node is refused at render with "device or encoder failure … take
  column count differs"; the per-stone weather goes in as material inputs.
- Smoke callbacks can't take `inputs` in the builder options, and the `Cell` fields they can read, `velocity` among
  them, are undocumented.
- The initial-overlap warning prints five pairs and "N more"; `overlaps.py` lists the rest.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork 0.9.0 |
| Dimensions and rate | 1920 × 1080 at 24 fps, 262 frames, 10.9 s; 250 frames rendered, the first twelve shown twice as the opening hold |
| Render | std/path, 48 samples with adaptive sampling off, denoised (OIDN), motion blur over half a frame, lenses of 105, 20 and 35 mm at f/8, AgX view; vignette and grain are in the scene, not the encode |
| Simulation | 10,066 bodies in 90 shared shapes, step 1/240 s, 11.5 s, 2,760 ticks; `vork take publish` took 1,521 s on an NVIDIA L4 and wrote 2,175,208,580 bytes; 0 s degraded, 82.5% uncertified advances |
| Hardware | NVIDIA L4, driver 620.70.06, Vulkan |
| Time per frame | Measured on the first cut (339 frames, same settings and rigid take, thicker dust), including each chunk's start-up of 50 to 60 s per 8 frames: 12 to 15 s on the long lens, 25 s three-quarter in dust, 34 to 37 s in the interiors. A warm long-lens frame took about 11.5 s |
| Final batch | 250 frames in 32 chunks on 14 machines: 21 minutes of wall time, no failures |
| Stills | Five at 256 samples: 110.1, 304.1, 109.7, 113.0 and 111.1 s |
| GPU time | 5,059 L4 seconds for the final frames, stills and one dust test; 22,854 s (6.35 hours) for the whole project, pilots and three full takes included |
| Encoding | H.264 CRF 15 with AAC 256 kb/s for the master (16.0 MB); the gallery clip is a two-pass re-encode at 7.0 Mb/s with AAC 160 kb/s |

The textures and skies are CC0, from Poly Haven. Everything else was made for the film: the abbey, the shaders, the
demolition schedule, the dust source and the soundtrack, which uses no recordings. See the [manifest](example.json)
and the [credits](CREDITS.md).
