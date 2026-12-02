# How does a wind-up toy keep time?

[![The escapement in slow motion: a brass escape wheel caught by the anchor's red pallets, with the labels ESCAPE WHEEL, ANCHOR and PALLET pinned to the parts](media/poster.jpg)](media/clip.mp4)

[Watch the film · 88 seconds · narrated · H.264 with sound, 1280 × 720 · 11.1 MB](media/clip.mp4)

| Clank · frame 108 | Let's look inside · frame 305 | The mainspring · frame 444 |
| --- | --- | --- |
| ![Clank, a red tin wind-up robot, stands on a desk with a label naming him](media/frame-0108.jpg) | ![Clank's back panel swung open on warm brass gears](media/frame-0305.jpg) | ![A glowing blue coil of steel inside the barrel, labelled MAINSPRING, with the caption Clank's battery](media/frame-0444.jpg) |

| A few frantic turns · frame 564 | The gear train · frame 811 | A tiny shove · frame 1332 |
| --- | --- | --- |
| ![The barrel spinning free with red spin arrows and the caption a few frantic turns](media/frame-0564.jpg) | ![The gear train with arrows from SLOW, STRONG at the barrel to FAST, GENTLE at the last wheel](media/frame-0811.jpg) | ![Close on a pallet as an escaping tooth pushes it, labelled A TINY SHOVE](media/frame-1332.jpg) |

| 1656 · frame 1644 | Eight a second · frame 1860 | By stopping · frame 2004 |
| --- | --- | --- |
| ![The pendulum swinging beside a card: 1656, Christiaan Huygens; clocks become accurate to about 15 seconds a day](media/frame-1644.jpg) | ![The whole movement beside a counter card: 8 a second, 691,200 stops a day](media/frame-1860.jpg) | ![Clank waving on the desk beside the words A clock keeps time by stopping](media/frame-2004.jpg) |

A narrated science explainer. Clank, a tin wind-up robot, ticks across a desk, then opens his own back panel and the camera flies in among the brass. The mainspring stores the energy and would spend it in a few frantic turns; the gear train turns a slow, strong pull into a quick, gentle spin; and the escapement, an anchor rocking over an escape wheel, lets it out one tooth at a time. A pendulum makes the rocking steady, a wristwatch does it eight times a second, and the payoff: a clock keeps time by stopping.

Every picture frame is a vork render, in two passes. A 3D path-traced pass renders each shot to frames; a vork 2D canvas then paints those frames under the labels, leader lines, arrows, cards and fades. The labels are pinned to the moving parts through screen positions the generator writes for every frame. The escapement is solved, not posed: the anchor's swing is driven, and the escape wheel turns only as far as the pallets let it, so the locks, the slide along each impulse face and the drops all come out of the geometry and no tooth passes through a pallet. Those drops are also the sound's tick times. Clank, the movement, the room, every texture, the score and the effects are made in code; the narration is a generated voice.

## The prompt

This is the request an agent was given, merged from its two rounds and shortened. Paste it into a coding agent that can run vork.

> Make a 60 to 90 second narrated science explainer in vork, in the style of Kurzgesagt but with a Pixar-style character: **How does a wind-up toy keep time?** Clank, a tin wind-up robot, walks across a desk, then opens his own back panel, and the camera flies in among brass gears. Build three ideas step by step and end on a payoff: the mainspring stores energy, the gear train spreads it out and speeds it up, and the escapement (an anchor rocking over an escape wheel) lets it out one tooth at a time. The surprise is that a clock keeps time by stopping.
>
> Style: round, rigid characters that act through pose and a simple face (eyes with lids), rigid brass and tin parts, abstract things as small glowing or toy-like objects, warm practical light. Calm camera moves and matte or glowing materials, so nothing shimmers. Pin every contact in code: no sliding feet, nothing passing through anything.
>
> 1. Write the voice-over script with timings, accurate and genuinely interesting. Check every fact and cite a source for each claim.
> 2. Storyboard eight to twelve boards as quick low-resolution vork renders, each with the line it covers and what moves. Then render three or four full-quality 1920 × 1080 stills of the look, at least one with labels over the 3D.
> 3. I'll record the narration and give you a WAV with a JSON of each line's start and end. Time the picture to it: cut in the pauses, and land every action on its phrase.
> 4. Make an animatic first: the whole film at 640 × 360 with low samples, timed to the narration, with the voice muxed in. Check every beat lands, every label is readable, and nothing slides or intersects, before rendering anything at full quality.
> 5. The film: 1920 × 1080, 24 fps, the narration's length. Every picture frame must be a vork render; no AI images or video. Draw the labels, arrows, cards and captions in vork's 2D layer over the 3D frames, and pin each label to the part it names so it follows it. Solve the escapement rather than posing it: drive the anchor and let the escape wheel turn only as far as the pallets allow, with real locks, impulse and drops. Turn adaptive sampling off for the final frames so glow and haze don't crawl. Render the shots in parallel chunks.
> 6. Sound: synthesise a light score and effects in NumPy, the music about 18 dB under the voice, the effects on the picture's own events (footfalls, the door, the winding ratchet, every tick the escapement makes).
> 7. Watch the finished film end to end and on a contact sheet at one frame a second before you call it done.

The voice was ElevenLabs Multilingual v2, voice "Brian", stability 0.55 and similarity 0.75, one call per line through fal; the spoken lines and their times are in [scene/vo/vo_windup.json](scene/vo/vo_windup.json).

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root. The 2D pass's frame is the 3D frame with the labels painted on, so render the 3D frame first.

```sh
python -m pip install numpy scipy pillow
example=examples/science/wind-up-toy
cd "$example"
python scene/shots.py s06
vork render generated/f_s06.json --profile std/path --set samples=256 --frame-start 251 --frame-end 251 --out generated/frames_s06/
python scene/overlay.py frames s06
mkdir -p renders
vork render generated/o_s06.json --frame-start 251 --frame-end 251 --out renders/s06/
```

`renders/s06/000251.png` is the poster: frame 251 of the escapement shot, frame 1138 of the film. `shots.py` writes one 3D scene per shot to `generated/` (`f_s01.json` to `f_s10.json`, each with its buffer, the per-frame label anchors `f_s*.anchors.json`, textures and two small shaders); `python scene/shots.py` with no names builds all ten, which took 35 minutes on one CPU core of a cloud VM and writes 145 MB. `overlay.py frames` writes the 2D canvases `o_s*.json`, which read the 3D frames from `generated/frames_<shot>/` and the bundled Inter fonts.

A 1080p 3D frame at 256 samples takes 20 to 40 seconds on an NVIDIA L4; the 2D pass takes well under a second a frame, on a GPU or on the CPU. For a quick look, add `--set resolution=640x360 --set samples=16` to the 3D render and the same resolution to `overlay.py` (`python scene/overlay.py frames 640x360`).

Checked on vork 0.7.0: frames 126 of s03, 251 of s06 and 140 of s10, both passes at the film's settings (1920 × 1080, 256 samples, adaptive sampling off) on an NVIDIA L4 with driver 620.70.06, match the film's frames to within sampling noise (mean difference 0.3 to 0.4 levels of 255, no warnings, no invalid pixels). The 3D scenes `shots.py` writes are byte for byte the ones the film was rendered from. Each 3D frame took 42 to 55 s including 1 to 9 s of scene and shader preparation; each 2D frame took under a second.

## Render the film

The film is ten shots, 2,122 frames at 24 fps (88.4 s, the narration's length). Render each shot's 3D frames, paint the labels over them, make the sound, then join them.

```sh
python scene/shots.py
for s in s01 s02 s03 s04 s05 s06 s07 s08 s09 s10; do
  vork render generated/f_$s.json --profile std/path --set samples=256 --out generated/frames_$s/
done
python scene/overlay.py frames
for s in s01 s02 s03 s04 s05 s06 s07 s08 s09 s10; do
  vork render generated/o_$s.json --out renders/film/$s/
done
python scene/sound.py
python scene/encode.py renders/film generated/mix.wav renders/windup.mp4
```

The 3D frames took about 20 GPU-hours on NVIDIA L4s (34 s a frame on average, 22 to 38 s depending on the shot), rendered as 40 chunks of about 50 frames in parallel. Shots and frame ranges can go to different machines: add `--frame-start` and `--frame-end`, and each one needs only `generated/`. The 2D pass for the whole film takes a few minutes.

`sound.py` decodes the narration with FFmpeg and synthesises the score and effects in NumPy and SciPy: D major at 72 beats a minute, the escapement's own tick-tock, on celesta, marimba, a soft pad and a round bass. It thins under dense narration and drops out for "Tick. Tock." The effects sit on the picture's events: Clank's footfalls, the door's creak and clack, the winding ratchet, the runaway barrel's whirr and stop, and every drop the solved escapement makes. The music is about 18 dB under the voice and the mix about −18 dBFS, with a limiter at −1 dBFS. The encoder needs FFmpeg with libx264; the fades and captions are already in the frames, so it adds no fade and no grade.

## How it is built

| Source | Role |
| --- | --- |
| [shots.py](scene/shots.py) | The ten shots, each its own 3D scene timed to the narration (`SHOTS` holds story order and frame ranges): cameras, Clank's walk and acting, the door, the winding, the runaway barrel, the slow-motion clock, and the per-frame screen positions the labels pin to. |
| [escape.py](scene/escape.py) | The escapement solver: the anchor's swing is driven, and the escape wheel, always pushed one way, turns as far as a 2D polygon test of teeth against pallets allows, sub-stepped, with recoil. Its drops are the ticks. |
| [movement.py](scene/movement.py) | The clock movement in millimetres: barrel and mainspring (which morphs between wound and run down as a true spiral), the wheels and pinions, the escape wheel, the anchor and the pendulum on a brass plate. |
| [overlay.py](scene/overlay.py) | The 2D layer: one canvas per shot over its frame sequence, with callouts pinned to parts, leader lines and arrows that draw on, cards, the counter, captions and fades. |
| [clank.py](scene/clank.py), [rig.py](scene/rig.py), [peep.py](scene/peep.py), [explainer.py](scene/explainer.py) | Clank, his walk rig and face, the key, and the open-panel baking the inside shots reuse. |
| [common.py](scene/common.py), [canvas.py](scene/canvas.py), [mesh.py](scene/mesh.py), [textures.py](scene/textures.py), [noise.py](scene/noise.py) | Scene writing, the painted-tin surface program and room haze, the mesh toolkit, and generated textures. |
| [sound.py](scene/sound.py), [encode.py](scene/encode.py) | The score, effects and mix, and the final join. |
| [walkaudit.py](scene/walkaudit.py) | Checks Clank's baked walk: how far a planted sole slides and how deep a sole corner dips into the table. |

Change the acting, cameras or timing in `shots.py`, the mechanism in `movement.py` and `escape.py`, or the labels in `overlay.py`, then rerun `shots.py` and `overlay.py`. If you retime a shot, change `SHOTS` in `shots.py` and the shot list in `encode.py` together; the labels and sound follow `SHOTS`.

The film simplifies a little: the winding arbor turns in place while the coil tightens, the gear train runs free without an anchor in the runaway shot (the anchor rises into place in the next), and the movement is drawn as a clock with a short pendulum, while many real wind-up toys use a simpler rocking or fan governor. Huygens' first pendulum clocks used a verge escapement; the film shows an anchor.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork; the film was rendered on a development build, and vork 0.7.0 renders the same picture |
| Dimensions and rate | 1920 × 1080 at 24 fps, 2,122 frames, 88.4 s |
| 3D pass | std/path, 256 samples with adaptive sampling off (each scene declares an unused AOV), OIDN denoising, motion blur over half a frame |
| 2D pass | a vork canvas per shot over the 3D frames: labels, arrows, cards and fades in Inter |
| Hardware | NVIDIA L4, driver 620.70.06 |
| Time per frame | 22 to 38 s of GPU time depending on the shot, mean 34 s |
| Total | about 20 GPU-hours of `vork render` for the 3D frames |
| Encoding | H.264 CRF 17 with AAC 192 kb/s for the master; the gallery clip is a 1280 × 720 two-pass re-encode at 0.9 Mb/s with AAC 96 kb/s |

Per-shot times are in the [manifest](example.json). See the [credits](CREDITS.md).
