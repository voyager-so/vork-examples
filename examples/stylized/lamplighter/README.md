# Lamplighter

[![Pip, a small tin robot with a lantern for an eye, with a moth resting on its glass](media/poster.jpg)](media/clip.mp4)

[Watch the film · 30 seconds · H.264 with sound · 11.7 MB](media/clip.mp4)

| Arrival in the drizzle · frame 30 | The mouse · frame 97 | A drop on the glass · frame 306 |
| --- | --- | --- |
| ![Pip hops through fog and rain toward the foot of the gas lamp](media/frame-030.jpg) | ![A furry mouse at cobble level, Pip out of focus behind it](media/frame-097.jpg) | ![Raindrops on Pip's glass eye over the flame](media/frame-306.jpg) |

| The sit · frame 620 | The cone · frame 672 |
| --- | --- |
| ![Pip sits on the ladder bar beside the lit lantern](media/frame-620.jpg) | ![The lamp's cone of light falls through fog and rain onto the alley](media/frame-672.jpg) |

Dusk, drizzle, a foggy cobbled alley. Pip, a round tin robot whose one eye is a little flame, wants to light a gas lamp ten times his height. He hops, stacks crates, telescopes every limb, and falls. A moth drawn to his flame shows him the way up the drainpipe; his flame leaps across as an ember, the lamp catches, and its cone of light pours down through the rain.

Everything is made in code: the alley (about 9,000 cobbles and 45,000 bricks), Pip, the moth, a mouse with about 260,000 hair curves, every texture, the dusk sky, the rain and the score. There are no downloads; the lettering uses DejaVu fonts bundled in `scene/fonts`.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root.

```sh
python -m pip install numpy pillow
example=examples/stylized/lamplighter
cd "$example"
python scene/film.py
mkdir -p renders
vork render generated/shot_s9.json --profile std/path --at 1.75 --set resolution=960x540 --set samples=16 --out renders/preview.png
vork render generated/shot_s9.json --profile std/path --at 1.75 --set samples=128 --set seed=7 --out renders/cone.png
```

`film.py` takes about 1.5 minutes on a laptop CPU and writes 144 MB to `generated/`: one scene per shot (`shot_s1.json` to `shot_s9.json`), the shared set and characters (`set.bin`, `parts.bin`), the rain for each shot, textures, shaders and a geometry audit (`audit.txt`). `python scene/film.py s5 s9` rebuilds only those shots. `--at` is seconds into the shot, so 1.75 is frame 42 of the last shot, the gallery's frame 672.

A 1080p still at 128 samples takes about 10 to 40 seconds on an NVIDIA L4, depending on the shot. The first render on a machine also prepares shaders and takes longer.

Checked on vork 0.7.0: six frames at the gallery settings (1920 × 1080, 128 samples, seed 7) on an NVIDIA L4 with driver 620.70.06 match the film except for the poster lettering, which now uses the bundled fonts. Each `vork render` took 102 to 170 s: 81 to 141 s of scene and shader preparation, then 13 to 31 s for the frame. Frames 30 and 672 above and the stills of shots s2, s3 and s6a in the [manifest](example.json) come from these renders. The film and the other stills come from an earlier render whose posters used other fonts.

## Render the film

The film is twelve shots, 714 frames at 24 fps. Render each shot to its own folder of numbered PNGs, make the sound, then join them.

```sh
for s in s1 s1b s2 s3 s4 s5r s5 s6a s6b s7 s8 s9; do
  vork render generated/shot_$s.json --profile std/path --set samples=128 --set seed=7 --out renders/frames/$s
done
python scene/sound.py generated/mix.wav
python scene/encode.py renders/frames generated/mix.wav renders/lamplighter.mp4
```

The full film took about 4 GPU-hours on one NVIDIA L4 (14,475 s of `vork render` time for 714 frames). Shots can go to different machines: each one needs only `generated/`. For a quick look at the motion, add `--set resolution=960x540 --set samples=16`.

`sound.py` synthesises the score and effects in NumPy in a couple of seconds: a music-box theme in D minor, plucks for the hops, the drizzle, the mouse's patter, the fat drop on the glass, and the theme in D major when the lamp catches. The encoder needs FFmpeg with libx264. It adds a 0.5 s fade in and a 0.9 s fade out; there is no grade.

## How it is built

| Source | Role |
| --- | --- |
| [film.py](scene/film.py), [scene.py](scene/scene.py) | Assemble each shot: baked animation tracks at 96 samples per second for every part, the camera with focus on Pip's eye, lights, fog drift and the lamp's ignition. |
| [shots.py](scene/shots.py), [shots2.py](scene/shots2.py) | The acting, shot by shot: hops with landing squash, the crate wobble and fall, the moth's flight and perch, the pipe climb, the plop onto the bar, and the shot list in story order (`ALL`). |
| [anim.py](scene/anim.py) | Easing, springs, two-bone IK with telescoping stretch, and Pip's rig: rigid parts with per-sample transforms, no skinning. |
| [robot.py](scene/robot.py), [moth.py](scene/moth.py), [mouse.py](scene/mouse.py) | Pip, the moth and the mouse, with the mouse's groomed fur and whiskers as curves. |
| [setpiece.py](scene/setpiece.py), [dressing.py](scene/dressing.py) | The alley: instanced cobbles and bricks, windows, doors, the cast-iron gas lamp, the drainpipe, crates, puddles, posters, laundry and weeds. |
| [rain.py](scene/rain.py) | Instanced rain streaks, drops that hit Pip and splash, beads on his tin and glass, puddle rings and drips. |
| [textures.py](scene/textures.py), [noise.py](scene/noise.py), [mesh.py](scene/mesh.py) | Generated textures and the dusk sky, noise, and the mesh toolkit. |
| [fonts](scene/fonts) | DejaVu fonts for the posters, the shop sign and the faded wall advert, bundled with their [licence](scene/fonts/LICENSE). |
| [fog.slang](scene/shaders/fog.slang), [surf.slang](scene/shaders/surf.slang) | The alley fog, with denser mist round the lamp, and the one authored surface for stone, brick and wood. |
| [audit.py](scene/audit.py) | Checks feet, hands and bodies against the set every quarter frame: no penetration, no sliding feet. |

Change the acting in `shots.py` and `shots2.py`, the set in `setpiece.py`, or the light in `film.py`, then rerun `film.py`. Edit `ALL` in `shots2.py` and `SHOTS` in `sound.py` and `encode.py` together if you add, cut or retime a shot.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork; the film was rendered before 0.7.0, and vork 0.7.0 renders the same picture |
| Dimensions and rate | 1920 × 1080 at 24 fps, 714 frames, 29.75 s |
| Profile | std/path, up to 128 samples (adaptive), seed 7, OIDN denoising |
| Camera | depth of field, motion blur over half a frame |
| Hardware | NVIDIA L4, driver 620.70.06 |
| Time per frame | 10 to 36 s depending on the shot, mean 20 s, including scene install and shader preparation |
| Total | 14,475 s of `vork render`, about 4 GPU-hours |
| Encoding | H.264, 0.5 s fade in and 0.9 s fade out, AAC sound; the gallery clip is a 3 Mb/s re-encode of the CRF 14 master |

Per-shot times are in the [manifest](example.json). See the [credits](CREDITS.md).
