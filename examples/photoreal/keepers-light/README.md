# The Keeper's Light

[![A lighthouse beam cuts through rain and fog to hold a small fishing boat in a night gale, the swell rising dark in the foreground](media/poster.jpg)](media/clip.mp4)

[Watch the shot · 16 seconds · with sound · H.264, 1280 × 720 · 10.4 MB](media/clip.mp4)

| Lost · frame 22 | The beam passes over · frame 54 | Lightning · frame 144 |
| --- | --- | --- |
| ![The lighthouse far off on its rock, a wave bursting against it, and the fishing boat wallowing in the swell with its masthead lamp lit](media/frame-0022.jpg) | ![The beam sweeps straight over the camera and the fog, rain and mist low over the water flare white](media/frame-0054.jpg) | ![A lightning bolt beside the boat lights the whole sea, rough to the horizon, with foam torn into lace on the crests](media/frame-0144.jpg) |

| Found · frame 238 | Homeward · frame 300 | Along the beam · frame 350 |
| --- | --- | --- |
| ![The beam holds the boat; its lit wheelhouse windows throw a broken column of glitter toward the camera](media/frame-0238.jpg) | ![The boat turns under the beam, a dark crest rising between it and the camera](media/frame-0300.jpg) | ![The boat makes way along the beam toward the harbour, its mast and rigging against the lit fog](media/frame-0350.jpg) |

A lighthouse stands on a black rock far off in a night gale. In front of us a small fishing boat is lost in the swell, its masthead lamp and wheelhouse windows the only warm things in the frame. The beam sweeps over us through the rain; lightning shows for a moment the whole sea and how small the boat is; then the beam comes round, slows, finds the boat and holds it, and the boat turns for the harbour and makes way along the light. One continuous shot, from a camera riding the deck of a larger vessel.

Everything is made in code. The sea is 20 Gerstner waves displacing a 2.7-million-triangle grid that is dense under the camera and coarse at the horizon, and 40 more waves in the surface shader. What keeps it from looking like glass is how the shader filters them: each wave fades out by the pixel footprint measured along its own direction, and the slope it loses becomes anisotropic roughness, so near water breaks into columns of sparks and far water turns satin. Foam remembers where the sea broke over the last three seconds and ages from churned sheets into lace and bubbles that drift downwind. Where the beam or the lightning is behind a thin crest, the shader traces back toward the light and lets a little green light through the water. A low spindrift mist follows the swell, and the beam is two spot lights turning in height fog.

The boat is modelled from scratch: a lofted planked hull in scanned weathered paint with a red bottom, rust weeping from the scuppers and green growth at the waterline; a framed wheelhouse with real glass over a lit console; a mast with stays, a derrick and a masthead lamp; stern gallows, a winch with trawl wire, tyres hung as fenders, a lifebuoy, a net heap and fish boxes. It heaves, pitches and rolls on a plane fitted to the same wave function the sea uses, so it never floats through a wave. The rain, the spray bursting on the rock, the bow slams and the spindrift are all functions of time, and so is the sound: storm, rain, the boat's bell, thunder arriving after the flash from the bolt's distance, the keeper's horn when the beam holds and the engine catching as the boat turns for home.

## The prompt

This is the request an agent was given, merged from its two rounds and shortened. Paste it into a coding agent that can run vork.

> Make a 16-second photoreal night shot in vork: **The Keeper's Light**. A lighthouse stands on a black rock far off in a night gale as huge waves roll in and burst against it. Its beam sweeps through rain and sea spray, lighting the crests as it passes. A small fishing boat is struggling in the swell, lost. A lightning flash lights the whole sea for a moment and shows how small the boat is. Then the beam comes round, finds the boat and holds it, and the boat turns toward the harbour. One shot with a beginning, a turn and an end.
>
> 1. **The sea.** A deep-ocean surface: a Gerstner or FFT wave spectrum as a displacement program on a big grid, with foam from the wave Jacobian. It must not look glassy: where waves are too small for a pixel, turn the slope variance you filter out into roughness (LEAN or Toksvig style, anisotropic if you can) so distant water reads rough and broken up. Add light transmitted through thin crests, strongest when the beam or the lightning is behind them; foam with streaks, lace and bubbles that age, break up and drift, not clean white patches; and a low spindrift mist just above the surface. Spray and spindrift are particles computed as functions of time. Measure the ocean's cost early.
> 2. **Light and weather.** A volumetric beam through rain and fog from a rotating light in the lantern; lightning as a brief bright light with a branching bolt; wet rock. Render the beam and media at low resolution first.
> 3. **The boat.** Look for a detailed CC0 fishing-boat model first (check each licence yourself; nothing NC, ND or SA). If none is good enough, model one: planks or strakes, gunwale, rub rails, a wheelhouse with framed windows and a lit interior, a mast with rigging and lights, tyres as fenders, buoys, nets, a winch, and rust streaks and worn paint from scanned CC0 textures. It rides the swell: heave, pitch and roll sampled from the same wave function as the sea.
> 4. **Make it read as filmed.** The camera rides the swell like a camera on a bigger boat's deck, within human limits: compute its angular velocity and acceleration over the shot, keep pans and tilts well under 20° a second with smooth starts and stops, and translation at walking pace or slower. Real-world scale, scanned textures with wear and colour variation, bevelled edges, practical motivated light and a 180-degree shutter.
> 5. **Delivery.** 1920 × 1080 at 24 fps, std/path with adaptive sampling off so glints and glow don't crawl. Synthesise the sound in NumPy on the picture's events: storm and rain, waves bursting on the rock, the boat's bell and bow slams, thunder delayed by the bolt's distance, the lighthouse horn when the beam holds, the engine as the boat turns for home. Watch the finished shot end to end and on a contact sheet before you call it done.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root.

```sh
python -m pip install numpy scipy
example=examples/photoreal/keepers-light
python tools/fetch_assets.py "$example"
cd "$example"
python scene/build.py
mkdir -p renders
vork render generated/scene.json --profile generated/profiles/delivery.json --frame-start 240 --frame-end 240 --out renders/
```

`renders/000240.png` is the poster. `build.py` writes `generated/scene.json`, its buffers (about 100 MB, mostly the sea grid and the rain) and the generated wave table, and copies the shader programs, the two render profiles and the fetched textures and props beside it, so `generated/` renders on its own. It takes about half a minute on one CPU core. The scanned textures and props (36 MB) come from Poly Haven and ambientCG; see the [credits](CREDITS.md).

Checked on vork 0.8.0: frames 22, 144, 238 and 300 at the shot's settings (1920 × 1080, 96 samples, adaptive sampling off, OIDN) on an NVIDIA L4 with driver 620.70.06 match the film's frames to within sampling noise (mean difference 1.5 to 2.3 levels of 255, in rain streaks, glints and the lamp glows; no warnings, no invalid pixels). The scene and buffers `build.py` writes are byte for byte the ones the film was rendered from (two shader comments differ, and the delivery profile is written in vork 0.8.0's profile format). The first frame on a fresh machine took 252 s, 178 s of it preparing the scene and compiling shaders; after that each frame took 62 to 69 s, about 4 s of it scene preparation.

For a quick look, add `--set resolution=960x540 --set samples=16`. `generated/profiles/still.json` is the same profile at 256 samples, for stills.

## Render the shot

The shot is 384 frames at 24 fps.

```sh
vork render generated/scene.json --profile generated/profiles/delivery.json --out renders/frames/
python scene/sound.py
python scene/encode.py renders/frames renders/keepers-light.mp4
```

Frame ranges can go to different machines: add `--frame-start` and `--frame-end` to each render, and pass all the frame folders to `encode.py`. Each machine needs only `generated/`. The gallery shot was rendered as eight chunks of 48 frames in parallel. `sound.py` writes `generated/mix.wav` with NumPy and SciPy in a few seconds. The encoder needs FFmpeg with libx264 and adds no grade or fade.

## How it is built

| Source | Role |
| --- | --- |
| [story.py](scene/story.py) | The clock: every beat as a function of time. The beam's sweep and its eased hold on the boat, the flash, the boat's heading, speed and pose on the sea, and the damped follow that gives the hull and the camera their inertia. |
| [waves.py](scene/waves.py) | The wave set, shared by everything: it writes the table the shaders read and is the Python twin of the displaced surface, giving the boat its pose and the spray its burst times. |
| [build.py](scene/build.py) | The scene: the log-polar sea grid, the rock and lighthouse, fog, mist, the beams and lantern, rain ribbons, rock spray, bow spray, spindrift, the branching bolt, the harbour lights, and the camera, which rides the mean of the sea over a 28 m deck and drifts slowly toward the boat; then every animation track. |
| [boat.py](scene/boat.py), [boatscene.py](scene/boatscene.py) | The lofted planked hull with UVs in metres, and the rest of the boat as parts: bulwarks, deck, rails, the framed wheelhouse with glass and a lit interior, mast and rigging, gallows, winch, tyres, lifebuoy, net heap and fish boxes. |
| [programs/waves.slang](scene/programs/waves.slang), [programs/ocean.slang](scene/programs/ocean.slang) | The displaced sea and its surface: per-wave footprint filtering into anisotropic roughness, foam memory, lace, bubbles and wind streaks, and the light traced through crests. |
| [programs/hull.slang](scene/programs/hull.slang), [programs/worn.slang](scene/programs/worn.slang) | The hull's paint, bottom, boot top, rust weeping and growth over the scanned textures, and a triplanar worn-paint program for the fittings. |
| [programs/mist.slang](scene/programs/mist.slang), [rain.slang](scene/programs/rain.slang), [spray.slang](scene/programs/spray.slang), [spindrift.slang](scene/programs/spindrift.slang) | The spindrift mist that follows the swell, rain blown on the gale, and the spray and spindrift particles. |
| [programs/rock.slang](scene/programs/rock.slang), [tower.slang](scene/programs/tower.slang), [sky.slang](scene/programs/sky.slang), [common.slang](scene/programs/common.slang) | Wet rock, the painted tower, the storm sky and shared noise. |
| [sound.py](scene/sound.py), [encode.py](scene/encode.py) | The sound, on the same clock, and the final join. |
| [camcheck.py](scene/camcheck.py) | `python scene/camcheck.py generated/scene.json` prints the camera's pan and tilt rates, speed and acceleration over the shot. |

Change the beats in `story.py`, the sea in `waves.py` (the shaders and the boat follow it), the boat in `boatscene.py`, or the look in the programs, then rerun `build.py` and `sound.py`.

## Render settings and times

| Setting | Gallery shot |
| --- | --- |
| Renderer | vork; the shot was rendered on a development build, and vork 0.8.0 renders the same picture (see above) |
| Dimensions and rate | 1920 × 1080 at 24 fps, 384 frames, 16 s |
| Render | std/path, 96 samples with adaptive sampling off, OIDN denoising, motion blur over half a frame, AgX view |
| Hardware | NVIDIA L4, driver 620.70.06, for most frames; one chunk on an NVIDIA L40S and some frames on A10s, with no visible seam |
| Time per frame | 75 to 79 s on an L4 with the development build (mean 77.5 s over 258 frames); 54 to 61 s of frame time on vork 0.8.0 in the check above |
| Encoding | H.264 CRF 15 with AAC 192 kb/s for the master; the gallery clip is a 1280 × 720 two-pass re-encode at 5 Mb/s with AAC 160 kb/s |

See the [manifest](example.json) and the [credits](CREDITS.md).
