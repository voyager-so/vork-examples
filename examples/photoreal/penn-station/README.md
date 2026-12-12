# Penn Station

![Penn Station](media/poster.jpg)

[Watch the 20-second flight with sound](media/film-share.mp4) (9.80 MB, 1080p, 24 fps)

[0.5 s](media/0012.jpg) · [3.5 s](media/0084.jpg) · [6.5 s](media/0156.jpg) · [12.5 s](media/0300.jpg) · [16.5 s](media/0396.jpg)

At nine in the morning, the camera slips between two iron columns above the queues, crosses the platform stairs and climbs toward the suspended clock. The brake hiss and footsteps are synthesized.

This is the departure concourse of McKim, Mead & White’s original Pennsylvania Station in New York. The adjoining monumental waiting room is outside the shot. The station opened in 1910 and demolition began in 1963. We imagined a morning on 12 October 1943. A floor plan supports a walking surface of about 61 × 96 m. Later Historic American Buildings Survey photographs show the roof ribs, clock face and stair gates. They cannot establish the wartime signage, glass treatment or colours. The model regularizes the bays and estimates the stair widths and track drop.

The 683 passengers include moving groups, queues and figures on the galleries. The importer keeps skin weights from Microsoft Rocketbox and merges small joints. The animation code transfers CMU motion from BVH files to those rigs, then varies pace, phase and height. Hats, coats, bags and changes in fabric colour help distinguish passengers.

The people work at a distance. Close views reveal repeated faces, stiff shoulders and looping gestures. Blind reviewers could still distinguish the renders from real footage. No archival picture or comparison footage appears in the scene.

See the [dimensions and uncertainties](research/DIMENSIONS.md), [archive catalogue](refs/SOURCES.md), [asset manifest](assets.json) and [credits and licences](CREDITS.md).

## Build and check one frame

Run these commands from this example directory with vork 0.9.2 on PATH, uv, Bash, curl and FFmpeg with libx264. FBX import and grading use a separate Python 3.11 environment with Blender’s bpy module and OpenCV.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -r requirements.txt
python3 ../../../tools/fetch_assets.py .
mkdir -p generated renders
uv venv --python 3.11 generated/rig
uv pip install --python generated/rig/bin/python bpy==4.3.0 'numpy<2' scipy pillow opencv-python-headless==4.11.0.86
generated/rig/bin/python scene/avatars.py
python3 scene/build.py
vork render generated/flight/hall.json --profile generated/flight/final.json --at 9 --set resolution=384x216 --set samples=4 --out renders/check.png
```

The public 0.9.2 package rendered frame 216 at four samples in 35.609 seconds on an NVIDIA L4 with driver 620.70.06, including preparation. This was a compatibility check. The gallery uses the full-quality production render from a development build.

## Change the shot

In [scene/build.py](scene/build.py), change the second coordinate of the nine-second flight key from 9.3 to 11 to lift the camera by 1.7 m there. In [scene/crowd.py](scene/crowd.py), reduce the 150 iterations of the route loop to thin the moving crowd. This also changes later random choices. Rerun `python3 scene/build.py` and the check command with a fresh output filename. The complete render input lives in `generated/flight/`.

## Render and finish

Use a fresh frame directory. The render command below is also available as `bash tools/render.sh`.

```sh
python3 scene/sound.py
vork render generated/flight/hall.json --profile generated/flight/final.json --frame-start 0 --frame-end 479 --png-depth 16 --out renders/frames
generated/rig/bin/python tools/encode.py
```

The 480 numbered 16-bit PNGs use std/path at 1920 × 1080, 192 fixed samples and a half-frame shutter. Six batches of 80 frames on NVIDIA L40S cards took 3,029–3,302 seconds each, averaging 39.78 seconds per frame including command startup. Production used Vulkan and driver 620.70.06.

The encoder writes `renders/film.mp4` and `renders/film-share.mp4`. The grade adds slight lens distortion, highlight flare, a warmer colour balance, edge shading and grain. Six graded PNGs also land in `renders/stills/`. The poster and five stills above come from the graded master.

## Optional archive research

These scripts save reference material locally under `refs/` and `generated/`. Archive availability varies. The optional NYPL lookup in `tools/nypl.sh` returned HTTP 404 for the image during research. The film builds without these downloads.

```sh
mkdir -p refs generated
python3 tools/references.py
python3 tools/habs.py
bash tools/plan.sh
python3 tools/war.py
```
