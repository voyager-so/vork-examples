# City Block

[![A model city block at night: a tower crane toppling onto a grey office building beside a heap of red bricks, lit windows, a cyan neon sign and an emerald one reflected in a wet street](media/poster.jpg)](media/clip.mp4)

[Watch the film · 11.5 seconds · with sound · H.264, 1920 × 1080 · 9.9 MB](media/clip.mp4)

| The ball · frame 40 | Impact · frame 73 | The crane goes · frame 100 |
| --- | --- | --- |
| ![An iron ball at the top of a steel ramp above a wet street, a red brick building with a magenta sign and a tower crane beyond it](media/frame-040.jpg) | ![The ball inside the red brick building, its bricks and window blocks bursting apart, upper windows already dark](media/frame-073.jpg) | ![A heap of red bricks on the left, the crane's mast leaning out of it toward a grey building with a cyan sign](media/frame-100.jpg) |

| Building 2 goes over · frame 165 | The last one leans · frame 221 | Settled · frame 262 |
| --- | --- | --- |
| ![The grey building broken into leaning slabs of brick against the cream building next to it, the crane jib under it](media/frame-165.jpg) | ![Seen from down the street, the last building leaning over its green sign with its lantern dark, rubble behind it](media/frame-221.jpg) | ![A long heap of bricks across the pavement, one window still lit in it, street lamps in the foreground](media/frame-262.jpg) |

A tabletop model of a city block at night, knocked down in one chain reaction. An iron ball rolls off a steel ramp
into a red brick building; the building falls against a tower crane; the crane tips onto a grey office building, which
goes over into its cream neighbour, which pushes a slate-blue corner building with a lit lantern on its roof. That last
one leans, holds, and then falls across the kerb. Windows and neon signs go dark as the blocks they are painted on are
knocked out of place. Three shots: a low slider, a locked-off camera and a slow pull back down the street.

The block is 1,533 rigid bodies: four courses of bricks per storey, floor slabs split in two, lintels, cornices, fire
escapes, water tanks, awnings, four neon signs, three parked cars, hydrants, bins and barricades, each at most a few
centimetres long. It is simulated at real gravity for 3.3 seconds and played back at 0.28 of real speed, the way a
model is filmed at about 86 frames a second and shown at 24, so pieces fall with their real acceleration and the film
runs 11.5 seconds.

The motion is a recorded take. vork reproduces a rigid simulation exactly on one device and build, and different
devices may give different results (`vork help sim/rigid`), so the film's motion is stored as the file
`vork take publish` wrote on an NVIDIA L4 and every frame is rendered from that file. The example fetches it. You can
also [simulate your own](#simulate-your-own-take).

## The prompt

This is the request an agent was given, merged from its three rounds and shortened. Paste it into a coding agent that
can run vork 0.9.0 or newer.

> Make a 10 to 30 second film in vork of a miniature city block being demolished at night. Several tabletop-scale buildings made of stacked blocks and bricks are knocked down one after another in a chain reaction (a rolling ball, a falling crane), into a wet street that reflects the street lamps and the lit windows. Lit windows go out as the buildings fall. Shoot it like a real model-miniature film: a low, close camera, practical light, a little haze. Give it a setup, a turn and a payoff. The physics is the star: weight, momentum, things that nearly don't fall and then do.
>
> 1. **The model.** Build the buildings from many small rigid bodies, not a few big blocks: bricks, floor slabs and columns at model scale, 1,500 bodies or more, so that floors pancake and facades peel. Measure how long the simulation takes before you settle on a count. Add what says "real model": cornices, fire escapes, rooftop water tanks, signs, awnings, parked toy cars and street furniture that get hit. Bodies that rest on each other must not overlap at the start.
> 2. **The physics.** Use `sim/rigid` with a step of 1/480 s at real gravity, and retime the take to about 0.3 to 0.5 of real speed for the slow motion. Don't weaken gravity: it makes things hang. A building that hesitates must hesitate because it is balanced. Rigid simulation differs between GPU models, so publish the motion once as a take on one GPU (`vork take publish`) and render every frame from the take.
> 3. **Colour.** Not one orange street light. Blue moonlight and sky fill against warm lamps, a few coloured neon signs, buildings in different materials (red brick, grey concrete, cream stucco), and all of it reflected in the wet street. The background is a soft, out-of-focus city, not dots that read as stars. Scanned CC0 textures for the main materials; check each licence yourself.
> 4. **The camera.** Each shot is locked off, a slow slider or dolly, or restrained handheld; cut between angles like real coverage. Compute the camera's angular velocity and acceleration over each shot and keep pans and tilts well under 20° a second with smooth starts and stops. A real f-stop, slight vignetting, fine grain, and a 180-degree shutter.
> 5. **Delivery.** 1920 × 1080 at 24 fps, std/path with adaptive sampling off so glow and reflections don't crawl. End on the last building's impact and a short settle. Nothing rigid-looking may stand untouched inside a collapse. Synthesise the sound in NumPy from the collisions in the take. Contact-sheet the film at 4 fps and watch it end to end before you call it done.

## Render a still

Install vork 0.9.0 or newer and activate a Python environment as described in
[getting started](../../../docs/getting-started.md). Run these commands from the repository root. `build.py` calls
`vork sim rigid` and `vork check`, so vork must be on your `PATH`.

```sh
python -m pip install numpy
example=examples/stylized/city-block
python tools/fetch_assets.py "$example"
cd "$example"
python scene/build.py
mkdir -p renders
vork render generated/scene.json --profile generated/profiles/delivery.json --frame-start 130 --frame-end 130 --out renders/
```

`renders/000130.png` is the poster. The fetch is 315 MB: fifteen 2k texture maps from Poly Haven (44 MB; see the
[credits](CREDITS.md)) and the recorded take (270,445,498 bytes, of which 105 MB is the take's JSON index). `build.py`
takes a few seconds and writes `generated/`: `scene.json` (the film), `live.json` (the same block as a simulation),
the solver's buffers, and copies of the shaders, the render profile, the textures and the take, so `generated/`
renders on its own. For a quick look, add `--set resolution=960x540 --set samples=16`.

Checked on vork 0.9.0 from a fresh clone: the textures were downloaded, the take was copied into `assets/` and
verified by the fetcher, and `build.py` and the render ran on Linux on an NVIDIA L4 with driver 620.70.06.
`build.py` writes the same `scene.json` and `live.json` byte for byte on macOS and Linux, and `scene.json` is the
scene the film was rendered from apart from three file names. At the film's settings (1920 × 1080, 96 samples,
adaptive sampling off, denoised), frame 221 matches the film's frame bit for bit. Frames 40, 112 and 150 differ from
the film's by a mean of 0.74, 0.72 and 0.67 levels of 255 (0.1 to 0.3% of pixels by more than 8 levels): the film's
frames 0 to 182 were rendered while one more streetlamp stood on the north pavement at x = +1.02, out of frame in
those two shots. It was not a rigid body and stood untouched in the last building's fall, so it was removed and frames
183 to 275 rendered again; the sources build the block without it. No warnings and no invalid pixels. The first frame
took 42 s, 18 s of it preparing the scene with shaders already cached; after that each frame took 26 to 30 s, 20.5 to
24.2 s of it rendering.

## Render the film

The film is 276 frames at 24 fps: frames 0 to 93 from the slider, 94 to 182 locked off, 183 to 275 pulling back.

```sh
vork render generated/scene.json --profile generated/profiles/delivery.json --frame-start 0 --frame-end 91 --out renders/a/
vork render generated/scene.json --profile generated/profiles/delivery.json --frame-start 92 --frame-end 183 --out renders/b/
vork render generated/scene.json --profile generated/profiles/delivery.json --frame-start 184 --frame-end 275 --out renders/c/
python scene/sound.py
python scene/encode.py renders/a renders/b renders/c renders/city-block.mp4
```

The three ranges can go to three machines; each needs only `generated/`. Because the motion is read from the take, a
chunk that starts late costs the same as one that starts at frame 0. `sound.py` reads the collisions out of the take
and writes `generated/mix.wav` in a few seconds. The encoder needs FFmpeg with libx264 and adds no grade or fade; run
on the film's frames with the same FFmpeg build it reproduces the film's master file byte for byte.

## Simulate your own take

```sh
vork take publish generated/live.json --output renders/take.vtake > renders/take.json
python scene/build.py --take renders/take.vtake --published renders/take.json
```

`take publish` simulates the 1,585 ticks and writes a 270 MB take. `build.py` then binds the scene to your take instead
of the recorded one. In the check above, a fresh
`take publish` on an L4 took 483 s and reproduced the recorded take's 165 MB of motion data byte for byte; only the
generation string differed. On another GPU model expect different motion. The window and neon shaders follow the
bodies, and so does the sound, but the three coloured bounce lights under the neon signs are keyed in
[look.py](scene/look.py) to the moments the signs break in the recorded take; move those keys if your signs break at
other times.

## How it is built

| Source | Role |
| --- | --- |
| [block.py](scene/block.py) | The set in metres at tabletop size: the street, pavements, ramp, lamps and background skyline, and every rigid body with its mass and friction. `build_detailed_building` lays a building brick by brick; the crane's jib is balanced on its mast by three counterweight slabs. Every body starts 0.25 mm clear of its neighbours, and a check refuses a layout in which two boxes overlap. |
| [build.py](scene/build.py) | Runs `vork sim rigid` on the layout to get the simulation scene, gives each window and neon material the rest positions of its bodies, removes the solver and binds the 93 pieces nodes to the take at 0.28 of real speed (`"time": {"speed": 0.28}`), and copies everything the render reads into `generated/`. |
| [look.py](scene/look.py) | Final colours and luminances, moonlight, sky fill and street lamps, the fog box, the skyline pushed back out of focus, bloom, the AgX view, and the three cameras with their cuts on one `render.camera` track. |
| [facade_block.slang](scene/shaders/facade_block.slang), [neon_sign.slang](scene/shaders/neon_sign.slang) | Windows and neon that go out when their block moves. Each compares the instance's `TRANSLATION` from the take with its rest position from a buffer, and its tilt, flickers once the block has moved a few millimetres and is dark for good by about 19 mm, or when it tips. They do not read time, so they work under a retimed node clock. |
| [wet_street.slang](scene/shaders/wet_street.slang) | Scanned asphalt with procedural puddles, gutter pooling, a worn centre line and crosswalks, and a water coat whose roughness drops to mirror in the puddles. |
| [masonry_metal.slang](scene/shaders/masonry_metal.slang) | One program for brick, concrete, stucco, steel and iron: scanned maps projected along each box's axes with a tint, and a per-instance shift in brightness, hue and texture offset so neighbouring bricks differ. |
| [bg_skyline.slang](scene/shaders/bg_skyline.slang), [film_finish.slang](scene/shaders/film_finish.slang) | The distant city as soft bands of lit floors, and vignette and grain as the last compositor step. |
| [sound.py](scene/sound.py), [encode.py](scene/encode.py) | The sound, read from the take: each jump in a body's velocity that gravity doesn't explain is an impact, voiced by what the body is and panned by where it is. Then the final join. |
| [camcheck.py](scene/camcheck.py) | `python scene/camcheck.py generated/scene.json` prints each camera's top speed, turn rate and turn acceleration from its keys. The fastest turn in the film is 3.3° a second. |

Change the buildings, masses or the ball in `block.py` and simulate a new take; change light, colour, lenses and cuts in
`look.py` and render from the same take. Things vork 0.9.0 refused along the way, and what the sources do instead:

- A surface program can't read the instance attribute `POSITION` on a pieces node ("exists on both geometry and
  instances"); the shaders read `TRANSLATION`.
- A program that reads time is refused under a node clock (`time.speed`); the flicker is hashed from how far the block
  has moved.
- Height fog as the world's medium is refused for the last shot's near-horizontal rays; the fog is the material of a
  closed box around the set.
- Materials on pieces nodes can't be changed after `vork sim rigid`; each window geometry has its own material from the
  start.

## Render settings and times

| Setting | Gallery film |
| --- | --- |
| Renderer | vork 0.9.0 |
| Dimensions and rate | 1920 × 1080 at 24 fps, 276 frames, 11.5 s |
| Render | std/path, 96 samples with adaptive sampling off, seed 42, denoised, motion blur over half a frame, lenses at f/2.0 to f/2.2, AgX view; bloom, vignette and grain are in the scene, not the encode |
| Simulation | 1,533 bodies and 4 static colliders, step 1/480 s, gravity 9.81 m/s², 3.3 s; `vork take publish` took 501 s on an NVIDIA L4 (483 s in the check) |
| Hardware | NVIDIA L4, driver 620.70.06, Vulkan |
| Time per frame | 18.9 to 23.5 s as the mean of each batch of 31 to 35 frames, 21.4 s over 267 frames, plus about 5 s to load the scene and take per batch |
| Encoding | H.264 CRF 16 with AAC 192 kb/s for the master (12.7 MB); the gallery clip is a two-pass re-encode at 6.6 Mb/s with AAC 160 kb/s |

The recorded take was written by vork 0.9.0's `vork take publish` on an NVIDIA L4 from this block's simulation
scene, when the scene still held the streetlamp mentioned above; the lamp was static scenery, and the scene without it
simulates to the same motion data. The take is this project's own data, shared under the repository's licence. The textures are CC0. See the
[manifest](example.json) and the [credits](CREDITS.md).
