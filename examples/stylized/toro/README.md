# Toro: A Place on the River

[![Toro, a small paper lantern with stick legs, rides a bare raft on a night river, smiling](media/poster.jpg)](media/clip.mp4)

[Watch the film · 26 seconds · H.264 with sound · 11.0 MB](media/clip.mp4)

| The river · frame 62 | They come · frame 108 | The stones · frame 186 |
| --- | --- | --- |
| ![A wide night river under a low moon, Toro small on a stone at the bank, festival lights far off](media/frame-062.jpg) | ![Toro close, laughing, as out-of-focus floating lanterns drift past in front of him](media/frame-108.jpg) | ![Toro on the last stepping stone with the procession of floating lanterns behind him](media/frame-186.jpg) |

| Out of stones · frame 258 | Gone · frame 374 | Among them · frame 594 |
| --- | --- | --- |
| ![Toro on the edge of the last stone, wide-eyed, as the lanterns slide past out of reach](media/frame-258.jpg) | ![Toro dim and sagging with his eyes shut while the lanterns shrink downstream](media/frame-374.jpg) | ![The opening's view turned gold: the river full of lanterns, Toro riding among them](media/frame-594.jpg) |

Night on a cold river. Toro, a paper lantern with stick legs, stands alone on a stone at the bank. Floating lanterns drift down from a festival upstream, and he wants to be among them. He hops out along the stepping stones, runs out of stones, and watches them pass just out of reach. Then a bare raft with no lantern knocks against his stone. He hops aboard, his flame flares, and the current carries him off among the others.

Everything is made in code: Toro (washi paper lit from inside by a real candle, a face kit of ink decals with seven eye shapes and five mouths), the water's wave shader, stepping stones with 565,000 curves of moss, 1,200 reed blades, the festival, about 110 floating lanterns, each with its own light, the river mist and the score. There are no downloads and no text.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root.

```sh
python -m pip install numpy pillow
example=examples/stylized/toro
cd "$example"
python scene/shots.py
mkdir -p renders
vork render generated/shot_s2.json --profile std/path --at 1.0 --set resolution=960x540 --set samples=16 --out renders/preview.png
vork render generated/shot_s2.json --profile std/path --at 1.0 --set samples=128 --set seed=7 --out renders/close.png
```

`shots.py` takes about a minute on a laptop CPU and writes 175 MB to `generated/`: one scene per shot (`shot_s1.json` to `shot_s7.json`), the shared set and character (`set.bin`, `toro.bin`), textures, the water and mist shaders, and a geometry audit per shot (`audit_s*.txt`). `python scene/shots.py s2 s6` rebuilds only those shots. `--at` is seconds into the shot, so 1.0 is frame 24 of shot s2, the gallery's frame 108.

A 1080p frame at 128 samples takes about 10 to 20 seconds on an NVIDIA L4, depending on the shot. Each `vork render` command first installs the scene and prepares shaders, which adds a minute or two; the first render on a machine takes longer.

Checked on vork 0.7.0: frame 62 (the wide opening) and frame 108 (the close) at the gallery settings (1920 × 1080, 128 samples, seed 7) on an NVIDIA L4 with driver 620.70.06 match the film's frames to within sampling noise (mean difference 0.1 and 0.5 levels of 255, no warnings, no invalid pixels). Each `vork render` took about 34 s: 8 to 19 s of scene and shader preparation, then 13 to 23 s for the frame. Those two frames above come from these renders; the film and the other stills come from an earlier render.

## Render the film

The film is seven shots, 624 frames at 24 fps. Render each shot to its own folder of numbered PNGs, make the sound, then join them.

```sh
for s in s1 s2 s3 s4 s5 s6 s7; do
  vork render generated/shot_$s.json --profile std/path --set samples=128 --set seed=7 --out renders/frames/$s
done
python scene/sound.py generated/mix.wav
python scene/encode.py renders/frames generated/mix.wav renders/toro.mp4
```

The 624 frames took about 2.4 hours of `vork render` time on one NVIDIA L4 (8,622 s, 13.8 s a frame on average). The whole film, with previews, tests and two re-rendered passages, took about 6 L4-hours. Shots can go to different machines: each one needs only `generated/`. For a quick look at the motion, add `--set resolution=960x540 --set samples=32`.

`sound.py` synthesises the score and effects in NumPy in a few seconds: four plucked notes in a cold scale that come back in a warm one when Toro lands on the raft, a breathy flute, a pad, bells for the lanterns, the river, crickets, his wooden feet, the raft's two knocks, the splash and the flame's flare. All cues come from the shots' own timings. The encoder needs FFmpeg with libx264. It adds a 0.6 s fade in and a 1.1 s fade out; there is no grade.

## How it is built

| Source | Role |
| --- | --- |
| [shots.py](scene/shots.py) | The seven shots: where Toro stands and hops, his acting channels, the raft's drift and dips, cameras with focus on Toro, light rigs, lanterns, reed sway, ripples and splash drops. `SHOTS` holds story order and frame counts. |
| [act.py](scene/act.py) | The acting engine: feet planted on a stone or in the raft's frame, ballistic hops with anticipation, stretch and squash, and keyed channels (twist, bow, lean, rise, sag, glow, glance, eyes, mouth). Blinks get in-betweens automatically. |
| [toro.py](scene/toro.py) | Toro: the paper body pinched at twelve ribs, the candle and flame, telescoping legs, the ink face decals, and the rig that bakes poses into tracks at 96 samples a second, with the handle and flame on springs. |
| [setpiece.py](scene/setpiece.py) | The river: the water shader (twelve travelling waves, splash rings, ripple sources), stepping stones with moss curves, the bank's pebbles and reeds, the far bank's festival, and the floating lanterns with five painted papers. |
| [film.py](scene/film.py) | Shared pieces: the two kits, the lantern procession and its drift on the waves, fireflies, the moon and its halo, the night sky and light rigs. |
| [audit.py](scene/audit.py) | Checks every sample of every shot: feet on stone or raft with no gap or slide, clearance in the air, leg length inside the telescope, the raft against the stones. |
| [common.py](scene/common.py), [mesh.py](scene/mesh.py), [noise.py](scene/noise.py) | Scene writing, the mesh toolkit, and the noise behind the textures. |
| [sound.py](scene/sound.py), [encode.py](scene/encode.py) | The score and effects, and the final join. |

Change the acting or cameras in `shots.py`, the river in `setpiece.py`, or Toro in `toro.py`, then rerun `shots.py`; the audit lines tell you if a foot leaves its stone. Edit `SHOTS` in `shots.py`, `OFF` in `sound.py` and `SHOTS` in `encode.py` together if you add, cut or retime a shot.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork; the film was rendered on a development build, and vork 0.7.0 renders the same picture |
| Dimensions and rate | 1920 × 1080 at 24 fps, 624 frames, 26.0 s |
| Profile | std/path, up to 128 samples (adaptive), seed 7, OIDN denoising |
| Camera | depth of field (f/2 to f/5.6, focus following Toro), motion blur over half a frame |
| Look | AgX `punchy`, exposure 0, set in each scene |
| Hardware | NVIDIA L4, driver 620.70.06 |
| Time per frame | 10 to 19 s depending on the shot, mean 13.8 s, including scene install and shader preparation |
| Total | 8,622 s of `vork render`, about 2.4 GPU-hours |
| Encoding | H.264, 0.6 s fade in and 1.1 s fade out, AAC sound; the gallery clip is a 3.2 Mb/s re-encode |

Per-shot times are in the [manifest](example.json). See the [credits](CREDITS.md).
