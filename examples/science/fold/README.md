# Fold

[![A red paper crane stands on a sunlit oak desk, its long shadow falling across the grain, an open window and a garden behind](media/poster.jpg)](media/clip.mp4)

[Watch the film · 20 seconds · with sound · H.264 1280 × 720 · 10.0 MB](media/clip.mp4)

| Breathing · frame 53 | The squash fold · frame 137 | The petal fold · frame 228 |
| --- | --- | --- |
| ![Half of a square of red washi lifts off the oak desk along its first crease](media/frame-0053.jpg) | ![The folded paper turns in the window light as a flap squashes open](media/frame-0137.jpg) | ![The bird base half-formed in the air, one petal flap swinging up](media/frame-0228.jpg) |

| Standing up · frame 330 | Out of the window · frame 442 |
| --- | --- |
| ![The crane, its neck and tail folded, stands upright with its wings still raised](media/frame-0330.jpg) | ![The crane flies through the open casement into a garden](media/frame-0442.jpg) |

Morning sun falls through an open casement across an oak desk, and a square of red washi lies in the light. It breathes twice, half the sheet lifting along its first crease and settling back. Then it rises into the light and folds itself into a crane, one crease at a time: in half, in half again, two squash folds, two petal folds, the four narrowing folds, inside reverse folds for the tail and the neck, a reverse fold for the head, and the wings come down. It turns over in the air between steps, the way hands turn a model over. The crane lands, flaps once, and flies out of the window into the garden.

Nothing here is a morph. The folding is real origami, computed. A small flat-fold engine holds the sheet as convex facets, each with its place in the folded plane and its layer in the stack; every fold splits facets along a line and reflects one side, and after every fold the engine checks that the paper hasn't torn, so an impossible fold fails at once. The traditional crane comes out as eleven flat states, and its 72-facet crease pattern falls out of the sequence. Between those states the paper moves as rigid panels hinged at the creases: a solver finds fold angles for every crease that keep each closed loop of panels together, so the squash flap lifts, opens and flattens and the petal flap swings up while its sides tuck in, just as paper does in the hand.

[![The crane's eleven flat-folded states drawn by crane.py, from the flat sheet with its 72-facet crease pattern to the finished crane](media/crane-states.png)](media/crane-states.png)

In vork each facet is one mesh node whose position and rotation are keyed every frame from a binary buffer, so the 72 panels fold with correct motion blur. The washi is one thin-walled subsurface program with long fibres and cloudy formation that glow when the low sun is behind the sheet, and a paler back so the crane's wings show two sides of one dyed sheet. Dust motes drift through the beam and glint only inside it. The sound is synthesised from the same clock as the folding: a rustle sized to each move, a crease snap at the end of every fold, a soft bowl tone when the crane is complete, its wingbeats, and garden birds that open up as it reaches the window.

## The prompt

This is the request an agent was given, shortened. Paste it into a coding agent that can run vork.

> Make a 20-second film with sound in vork: **Fold**. On a sunlit wooden desk, a square of red washi paper lifts at one corner as if it were breathing, then folds itself step by step into a crane, with real crease-pattern folding (valley and mountain folds, squash folds, petal folds, the reverse folds for the neck and tail), not a morph between two shapes. At the end the crane flaps once, lifts off and flies out of the open window into the morning.
>
> The folding geometry is the hard and interesting part, so build it properly: compute the folds in code and drive rigid panels rotating about their crease lines in the right order. If a full crane is too hard, choose a simpler model and say why. Give the paper fibres and translucency so sunlight glows through it, keep the creases crisp, light the room with soft morning sun and dust motes in the beam, and let the camera circle the folding paper. Story and motion matter as much as the picture: a shot with a beginning, a turn and an end beats a pretty orbit.
>
> 1. Learn vork from `vork help`. Check every scene on the CPU with `vork check --profile std/path --shaders` before rendering on a GPU. Iterate on small, low-sample looks, and judge on full-quality stills.
> 2. Use only CC0 or credited CC BY assets. Every picture frame must be a vork render.
> 3. Render four or five full-quality 1920 × 1080 stills, then the shot at 1920 × 1080 and 24 fps, with adaptive sampling off so the paper grain and the dust don't crawl from frame to frame.
> 4. Synthesise the sound in NumPy, paper creases and rustles timed from the same clock that drives the folding, and mix it to the picture.
> 5. Contact-sheet the film at 4 fps and watch it end to end before you call it done.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run these commands from the repository root.

```sh
python -m pip install numpy scipy pillow
example=examples/science/fold
python tools/fetch_assets.py "$example"
cd "$example"
python scene/gen.py
mkdir -p renders
vork render generated/scene.json --profile std/path --at 9.5 --set samples=128 --out renders/petal.png
```

`renders/petal.png` is frame 228, the petal fold. The fetch downloads 71 MB from Poly Haven: the garden HDRI and the oak veneer maps. `gen.py` writes `generated/scene.json` with its two buffers and copies the Slang programs and textures beside it, so `generated/` renders on its own. The first run solves the four squash and petal folds, about two minutes on one CPU core, and keeps the solutions in `generated/cache/`; later runs take well under a minute. For a quick look, add `--set resolution=960x540 --set samples=16`.

The first render prepares the scene's shaders, two or three minutes on a fresh machine; later renders start in seconds.

Checked on vork 0.8.0: frames 137, 228 and 442 at the film's settings on an NVIDIA L4 match the film's frames to within sampling noise, with no warnings and no invalid pixels. The scene `gen.py` writes is the one the film was rendered from, plus the unused AOV that turns adaptive sampling off. The numbers are in the [manifest](example.json).

## Render the film

```sh
vork render generated/scene.json --profile std/path --set samples=128 --out renders/frames/
python scene/sound.py
python scene/encode.py renders/frames generated/mix.wav renders/fold.mp4
```

The 480 frames take a little over two hours on one NVIDIA L4: the folding frames take longest, the flight frames about half as long. Add `--frame-start` and `--frame-end` to split the shot into chunks for several machines; each chunk needs only `generated/`. `sound.py` writes the 20-second mix in a few seconds, and `encode.py` joins it to the frames with FFmpeg and libx264, with no fade and no grade.

## How it is built

| Source | Role |
| --- | --- |
| [flatfold.py](scene/flatfold.py) | The flat-fold engine: convex facets with a 2D isometry and a layer height each; split, reflect, and a no-tearing check after every operation. |
| [crane.py](scene/crane.py) | The traditional crane as eleven flat-folded states. `python scene/crane.py states.png` draws every state ([draw.py](scene/draw.py)). |
| [kinematics.py](scene/kinematics.py) | Rigid-panel kinematics: a fold angle per crease, forward kinematics over a spanning tree of facets, loop closure for the other creases, solved with an analytic Jacobian. |
| [choreo.py](scene/choreo.py) | The one clock: when each fold happens (`STEPS`), the breaths, the wings, and every panel's pose at any time. |
| [shot.py](scene/shot.py) | Where the paper is in the room (on the desk, rising, turning between steps, standing up, landing, flying out) and the camera that circles it and then follows the crane to the sill. |
| [set.py](scene/set.py), [programs/](scene/programs) | The room, desk, window, props, dust and lights, and the Slang programs for the washi, oak, plaster, the turned garden sky and the dust. |
| [gen.py](scene/gen.py) | Writes the scene: one mesh node per facet keyed every frame, the camera with keyed focus and aperture, and the set. |
| [sound.py](scene/sound.py), [encode.py](scene/encode.py) | The NumPy foley and mix, and the final join. |

Change the fold timing in `STEPS` in `choreo.py`, the paper's colour and fibres in `paper_material` in `set.py` (and `PAPER_BACK` in `gen.py`), or the camera in `camera()` in `shot.py`, then rerun `gen.py` and `sound.py`. Changing the crease sequence in `crane.py` invalidates the cached solutions; delete `generated/cache/` to solve again. Each panel reaches half a millimetre past its creases and the layers sit a fifth of a millimetre apart, so light can't leak through the hinges.

The film simplifies a little. A real inside reverse fold of a closed, many-layered flap needs the paper to bend, which rigid panels can't do, so the tail, neck and head swing round as one piece about their crease and slide inside on their layer offsets. Every flat state is exact; only the path of those three folds is simplified. The breaths and the wings are rigid rotations too.

## Render settings

| Setting | Film |
| --- | --- |
| Renderer | vork; the film was rendered on a development build, and vork 0.8.0 renders the same picture |
| Dimensions and rate | 1920 × 1080 at 24 fps, 480 frames, 20 s |
| Sampling | std/path, 128 samples with adaptive sampling off (the scene declares an unused AOV), OIDN denoising, motion blur over half a frame |
| Camera | 40 mm; f/5.6 while folding, stopping down to f/16 as the crane flies so the whole bird stays sharp |
| Encoding | H.264 CRF 16 with AAC 192 kb/s for the master; the gallery clip is a 1280 × 720 two-pass encode at 3.9 Mb/s with AAC 160 kb/s |

Measured times and the 0.8.0 check are in the [manifest](example.json). See the [credits](CREDITS.md).
