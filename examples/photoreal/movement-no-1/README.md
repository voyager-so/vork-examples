# Movement No. 1

[![A cylinder music-box movement hanging apart in studio light over a dark desk, with hairline callouts naming the pinned cylinder, mainspring, gear train, tuned steel comb and air-brake governor](media/poster.jpg)](media/clip.mp4)

[Watch the film · 26.5 seconds · with sound · H.264, 1280 × 720 · 10.2 MB](media/clip.mp4)

| Over the comb · frame 22 | On the desk · frame 125 | Lift-off · frame 180 |
| --- | --- | --- |
| ![Close over the comb: steel pins on a turned-brass cylinder lifting the tuned teeth, blued screws in the foreground](media/frame-0022.jpg) | ![The bare movement on a lacquered walnut desk in a warm lamp pool, with tweezers, a screwdriver, a pot and an espresso cup soft behind](media/frame-0125.jpg) | ![The movement risen off the desk, screws backing out as the lamp dims](media/frame-0180.jpg) |

| Exploded view · frame 276 | Back to the desk · frame 396 | The cadence · frame 600 |
| --- | --- | --- |
| ![The parts hanging apart in studio light, each labelled](media/frame-0276.jpg) | ![The reassembled movement coming down to the desk as the room light returns](media/frame-0396.jpg) | ![Close over the comb again as the last chord rings](media/frame-0600.jpg) |

A cylinder music box plays on a walnut desk under a warm lamp. Steel pins on a brass cylinder lift the teeth of a tuned steel comb and let them go, and each release is a note. When the phrase lands, the movement rises off the desk and comes apart in mid-air in the order a watchmaker would take it apart. Meanwhile the lamp and window light hand over to a studio key and rims, and the room falls away to a dark, neutral ground. The parts hang, labelled, while the camera circles. Then everything goes back together, the room light returns, the bedplate settles on the desk with a soft wooden tock, and the box plays its last phrase into the cadence as the spring runs down.

Every note is a real pin. The tune, an original 16-bar waltz, sets each pin's angle on the cylinder. The comb's teeth lift only where the cylinder's actual pose puts a pin under them, and the sound plays a pluck at each release the geometry produces. The gears are cut by rolling the mating pinion through the blank, so every pair meshes. A voxel audit checks the explode and reassembly for collisions over the whole shot. It is one continuous shot with no dissolve: the change from room to studio is a set of animated light energies and a lens that follows the parts. Everything is made in code: the mechanism and its watchmaking finishes (perlage, Côtes de Genève, turned brass, heat-blued steel), the walnut grain, the props, the labels and the sound. The labels are a vork 2D canvas painted over the rendered 3D frames.

## The prompt

This is the request an agent was given, merged from its two rounds and shortened. Paste it into a coding agent that can run vork.

> Make a short film in vork in an exploded-view style. A real mechanical object (I'd pick a cylinder music box) comes apart in mid-air into its parts, hangs there, then goes back together and runs. Brushed and polished metal, studio product lighting, and small labels in vork's 2D layer, each pinned to the part it names. The mechanism must be correct: gears that mesh really mesh, every note the box plays comes from a real pin lifting a real tooth, and nothing passes through anything during the explode and reassembly. Check that in code.
>
> Make it feel real first: the box sits on a real-looking wooden desk in a pool of warm light from a desk lamp out of frame, with a few everyday things soft and out of focus behind it. As it lifts and comes apart, let the room fall away to a flat, neutral ground and the studio light come up on the parts. Do it with light and focus in one continuous shot, not a dissolve. On reassembly the room comes back and the box settles on the desk to play its cadence.
>
> Aim for something beautiful and its own: a limited palette, a clear focal point, calm camera moves, and detail where the eye lands (machining finishes, wood grain, small imperfections). Make every asset in code; no AI-generated images or video.
>
> 1. Iterate on full-quality 1920 × 1080 stills of the look and judge them as a viewer would before rendering any motion.
> 2. The film: 1920 × 1080, 24 fps, about 15 to 30 seconds, with adaptive sampling off so glossy metal doesn't crawl. Render the 3D in parallel chunks, then paint the labels over the frames.
> 3. Sound: synthesise it in NumPy from the picture's own events. Give every note a real release so nothing clicks as it fades, and put it in a small warm room with a light convolution reverb, a study rather than a hall.
> 4. Watch the finished film end to end and on a contact sheet at four frames a second before you call it done.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root.

```sh
python -m pip install numpy scipy pillow shapely mapbox-earcut
example=examples/photoreal/movement-no-1
cd "$example"
python scene/woodtex.py
python scene/finishes.py
python scene/build_shot.py
mkdir -p renders
vork render generated/film.json --profile std/path --set samples=384 --frame-start 125 --frame-end 125 --out renders/still/
```

`renders/still/000125.png` is the movement on the desk, frame 125 of the film. `woodtex.py` writes the walnut colour, normal and coat-roughness tiles, and `finishes.py` writes the perlage, Côtes de Genève and turned-brass maps, all to `generated/tex/`. `build_shot.py` writes the whole 26.5-second shot to `generated/film.json` and its 23 MB buffer, plus `film.events.json`, the pluck times the sound uses. The three steps take about three minutes on a cloud VM's CPU. For a quick look, add `--set resolution=640x360 --set samples=16`.

The labels are a second pass: a vork canvas that paints the 3D frames and draws the callouts over them. To render the poster, render 3D frame 276 into `generated/frames/`, write the canvas, and render that frame of it:

```sh
vork render generated/film.json --profile std/path --set samples=384 --frame-start 276 --frame-end 276 --out generated/frames/
python scene/overlay.py
vork render generated/labels.json --frame-start 276 --frame-end 276 --out renders/film/
```

A 1080p 3D frame at 384 samples takes 22 to 30 seconds on an NVIDIA L4. The 2D pass takes under two seconds a frame, even on the CPU.

Checked on vork 0.7.0: frames 22, 125, 276 and 620 at the film's settings (1920 × 1080, 384 samples, adaptive sampling off), rendered on an NVIDIA L4 with driver 620.70.06, match the film's frames to within sampling noise. The mean difference is 0.4 to 0.7 levels of 255, the differences sit only on the edges of moving and shiny parts, and there were no warnings and no invalid pixels. Each frame took 24 to 32 s, after about two minutes of one-time shader preparation on a fresh machine. The scene `build_shot.py` writes is byte for byte the one the film was rendered from. 0.7.0's label pass matches the film's to a mean difference of 0.000.

## Render the film

The film is one shot, 636 frames at 24 fps (26.5 s). Render the 3D frames, paint the labels over them, make the sound, then join them.

```sh
vork render generated/film.json --profile std/path --set samples=384 --out generated/frames/
python scene/overlay.py
vork render generated/labels.json --out renders/film/
python scene/sound.py
python scene/encode.py
```

`encode.py` writes `renders/movement-no-1.mp4`. The film's 3D frames took about 4.6 GPU-hours on NVIDIA L4s (25.8 s a frame on average: 21 s while the parts hang in the dark, 30 s in the depth of field of the close-ups), rendered as 16 chunks of up to 40 frames in parallel. To split the work, add `--frame-start` and `--frame-end`; each machine needs only `generated/`. The 2D pass and the sound take a few minutes on the CPU.

`sound.py` synthesises the sound in NumPy and SciPy from `film.events.json`. Each pluck is a clamped steel bar with partials at the cantilever ratios, and bass teeth ring longer. Each note is damped when its pin comes round to lift the same tooth again, or fades naturally, so nothing ends on a cut. Under the notes are a low governor whirr while the train runs, screw ticks and brass tinks as parts leave and land, the wooden tock, and a quiet room tone that dims with the lamp. It all goes through a convolution reverb modelled on a small furnished study. The mix is about −16 dBFS with peaks held below −1 dBFS. `encode.py` needs FFmpeg with libx264 and adds only the film's fade in and fade out; there is no grade.

## How it is built

| Source | Role |
| --- | --- |
| [movement.py](scene/movement.py), [gears.py](scene/gears.py), [geo.py](scene/geo.py) | The movement in millimetres: bedplate, cheeks, pinned cylinder and great wheel, 18-tooth comb cut to pitch, spring barrel with a blued mainspring, click and ratchet, gear train and air-brake governor, screws and jewels. The gear teeth are generated by rolling the mating pinion through the blank. |
| [score.py](scene/score.py), [animate.py](scene/animate.py) | The waltz and its pins; the timeline: playing, the stop, the lift, the explode in a watchmaker's order, the hang, reassembly, the settle and the run-down; tooth lifts from each pin's real pose against the comb. |
| [camera.py](scene/camera.py) | The camera path, with focus and f-stop that follow the parts. |
| [scene.py](scene/scene.py), [desk.py](scene/desk.py), [build_shot.py](scene/build_shot.py) | Materials, the study (desk, plaster wall, echeveria in a terracotta pot, espresso cup, notebook and pen, tweezers, screwdriver), the room and studio lights with their energy tracks, and the scene writer. |
| [woodtex.py](scene/woodtex.py), [finishes.py](scene/finishes.py) | Seamless procedural tiles: flat-sawn walnut with growth rings, pores and a scratched lacquer coat; perlage, Côtes de Genève and lathe-turned brass as normal and roughness maps. |
| [overlay.py](scene/overlay.py) | The 2D layer: the title and five callouts, their leader lines redrawn every frame from the projected part to the text. |
| [sound.py](scene/sound.py), [encode.py](scene/encode.py) | The sound from the picture's events, and the final join. |
| [collide.py](scene/collide.py) | The collision audit: voxelises all 39 parts and checks every pair, and the desk, through the whole shot. `python scene/collide.py 0.0104166667` checks 96 times a second; the film passes with no contact. |
| [mesh.py](scene/mesh.py) | The NumPy mesh toolkit and buffer writer, shared with [wind-up toy](../../science/wind-up-toy/). |

Change the tune in `score.py`: the pins, the plucks and the sound all follow it. Change the timing in `animate.py`, the camera in `camera.py`, the room in `desk.py`, or the callouts in `overlay.py`, then rerun `build_shot.py` and `overlay.py`. Rerun `collide.py` after changing the explode.

The movement simplifies a real one a little. The comb sits on three pillars, the train posts are one-sided, there is no click spring, the pin itself damps the tooth it is about to lift, and each tooth lifts about 1 mm, more than in a real box, so that the pluck reads on screen. While the parts hang, the cylinder, now free of the train, turns forward by a whole number of great-wheel teeth so that it meshes again. The tune therefore resumes at bar 13 and ends on its strongest cadence.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork; the film was rendered on a development build, and vork 0.7.0 renders the same picture |
| Dimensions and rate | 1920 × 1080 at 24 fps, 636 frames, 26.5 s |
| 3D pass | std/path, 384 samples with adaptive sampling off (the scene declares an unused AOV), OIDN denoising, motion blur over half a frame |
| 2D pass | a vork canvas over the 3D frames: title and callouts in Inter |
| Hardware | NVIDIA L4, driver 620.70.06 |
| Time per frame | 21 to 30 s of GPU time depending on the part of the shot, mean 25.8 s |
| Total | about 4.6 GPU-hours of `vork render` for the 3D frames |
| Encoding | H.264 CRF 16 with AAC 192 kb/s for the master, with a 0.4 s fade in and a 1.1 s fade out; the gallery clip is a 1280 × 720 two-pass re-encode at 2.9 Mb/s with AAC 160 kb/s |

Per-chunk times are in the [manifest](example.json). See the [credits](CREDITS.md).
