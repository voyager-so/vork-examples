# Crystal Palace

![Crystal Palace](media/poster.jpg)

[Watch the 20-second flight with sound](media/film-share.mp4) (9.69 MB, 1080p, 24 fps)

[0.5 s](media/0012.jpg) · [6.5 s](media/0156.jpg) · [8.5 s](media/0204.jpg) · [12.5 s](media/0300.jpg) · [18.5 s](media/0444.jpg)

The camera drops toward Osler’s glass fountain, banks left across the spray and rises above the visitors. It travels about 80 m under the nave roof. The stereo track blends synthesized splashes, board resonance, voices and steps as the camera passes the pool.

This is the Crystal Palace rebuilt at Sydenham after the Great Exhibition in Hyde Park. The imagined visit is at 3 pm on 18 July 1854, a month after the reopening. Fire destroyed the palace in 1936. The 1854 guide gives a nave 72 feet wide, a crown 104 feet high and girders at 24-foot intervals. The model follows those dimensions and suggests the south transept in the distance. The guide and a later catalogue leave the fountain’s exact location uncertain. Its height follows the recorded 27 feet. The pool width, plant mix, costume colours and sunlight are interpretations.

Of the 68 visitors, 52 walk. A small C importer uses ufbx to simplify four Microsoft Rocketbox rigs. Two CMU walks supply leg and torso motion. Individual paths, speeds and offsets keep people out of step. Arm poses, hats and procedural clothing vary the silhouettes. The jets use 3,124 looping drops.

The people work at a distance. Close views reveal repeated faces, stiff shoulders and looping gestures. Blind reviewers could still distinguish the renders from real footage. No archival picture or comparison footage appears in the scene.

See the [dimensions and uncertainties](research/DIMENSIONS.md), [archive catalogue](refs/SOURCES.md), [asset manifest](assets.json) and [credits and licences](CREDITS.md).

## Build and check one frame

Run these commands from this example directory with vork 0.9.2 on PATH, uv, Bash, curl and FFmpeg with libx264. The rig importer needs GCC. The optional guide extraction uses pdftotext from Poppler.

CMU’s HTTPS certificate chain failed validation on the test host. The following commands preload its three public motion files over HTTP. The repository fetcher checks their exact sizes and SHA-256 hashes against the manifest before use. Skip the preload if HTTPS works on your machine.

```sh
mkdir -p assets
for file in 07.asf 07_01.amc 07_02.amc; do
  curl -fsS "http://mocap.cs.cmu.edu/subjects/07/$file" -o "assets/$file" || exit 1
done
```

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -r requirements.txt
python3 ../../../tools/fetch_assets.py .
mkdir -p generated renders
bash tools/rig.sh
python3 scene/build.py
vork render generated/shot/scene.json --profile generated/shot/path.json --at 9 --set resolution=384x216 --set samples=4 --out renders/check.png
```

The public 0.9.2 package rendered frame 216 at four samples in 57.162 seconds on an NVIDIA L4 with driver 620.70.06, including preparation. The renderer reported that the participating medium disables photon caustics, so it used ordinary path tracing for refractive caustics. This was a compatibility check. The gallery uses the full-quality production render from a development build.

## Change the shot

In [scene/optics.py](scene/optics.py), raise the third value of the five-second mark from 3.35 to 4.35 for a metre more clearance above the fountain approach. In [scene/routes.py](scene/routes.py), edit the first four values of a cast row to move its start and end on the floor. Check for intersections with the pool and other visitors. Rerun `python3 scene/build.py` and the check command with a fresh output filename. The complete render input lives in `generated/shot/`.

## Render and finish

Use a fresh frame directory. The render command below is also available as `bash tools/render.sh`.

```sh
bash tools/mix.sh
vork render generated/shot/scene.json --profile generated/shot/path.json --frame-start 0 --frame-end 479 --png-depth 16 --out renders/frames
python3 tools/finish.py
```

The 480 numbered 16-bit PNGs use std/path at 1920 × 1080, 64 fixed samples and a half-frame shutter. Four 80-frame batches on NVIDIA L40S cards used 8,397 seconds in the render loops. Two more on L4 cards used 5,913 seconds. That averages 29.81 seconds per frame across the mixed hardware, excluding startup and transfers. The profile allows 24 transmission bounces. Production used Vulkan and driver 620.70.06.

The encoder writes `renders/film.mp4` and `renders/film-share.mp4`. [The grade](tools/grade.txt) adds highlight glow, adjusts contrast and saturation and adds grain. The audio mix follows the camera, so rerun the mix after changing the flight. The poster and five stills above come from the graded master.

## Optional archive research

These scripts save reference material locally under `refs/` and `generated/`. Archive availability varies. The film builds without these downloads.

```sh
mkdir -p refs generated
bash tools/refs.sh
python3 tools/photos.py
python3 tools/delamotte.py
python3 tools/osler.py
```
