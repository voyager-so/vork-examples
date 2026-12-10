# Automatic Watch

[![Play the vertical film](media/poster.jpg)](media/film-vertical-share.mp4)

[Vertical film · 9.84 MB](media/film-vertical-share.mp4) · [Landscape film · 9.85 MB](media/film-share.mp4)

A wrist swings, a weighted rotor turns, and two claws take turns advancing the same wheel. Twelve macro shots follow the energy from the rotor to the mainspring and back out through the escapement to the hands. The 42.6-second film has separate portrait and landscape camera paths, both at 24 fps. [Gravity](media/02_h_gravity.jpg) · [Winding train](media/04_h_lever_train.jpg) · [Claws](media/05_h_pull_claw_captioned.jpg) · [One-way rotation](media/06_v_one_way_captioned.jpg) · [Dial](media/08_v_dial.jpg)

## Inside Calibre NF-17A

The original 32 mm movement has a 3.4 g rotor. Its 40-tooth gear drives a 40-tooth wheel with a pin 0.44 mm off centre. The pin moves a forked lever through a 0.88 mm stroke. One sprung claw pulls and the other pushes. The C contact solver seats the loaded 40-tooth pawl wheel against whichever claw holds it. Two turns in each direction give six teeth of net advance per rotor revolution. The wheel settles back at the end of a stroke, by up to 0.67 tooth during continuous turning.

The reduction pairs have 12:66 and 10:38 teeth. About 139 rotor revolutions turn the barrel arbor once. The 84-tooth barrel drives a 12-leaf pinion and rotates once in seven hours. The spring model develops 7.21 turns, giving **50.5 hours of calculated reserve**. At full wind a slipping bridle moves to the next of six notches. The slip threshold is the modelled full-wind state and its duration is assumed to be 30 ms. The simulated escapement releases eight beats per second.

Full wind takes about 1,005 rotor turns. In the walking model, a 0.62 m arm swinging 30 degrees either side winds it in 1.8 hours. At 15 degrees the rotor stalls under the higher simulated spring load. The narration assumes a day with sustained motion. The reserve is a design calculation for a fictional movement. The gear sweep checks tooth overlap, the automatic check compares the actual claw and wheel outlines, and the tick check compares simulated impact timing with a recording.

## Build and render

Use Python 3, a C compiler named `cc`, FFmpeg with libx264, and vork on a supported GPU. From the repository root, run:

```sh
cd examples/photoreal/automatic-watch
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python ../../../tools/fetch_assets.py .
python scene/01_design.py
python scene/02_simulate.py
python scene/verify_tick.py
python scene/verify_auto.py
python scene/03_geometry.py
python scene/04_shots.py
vork setup
mkdir -p renders
(cd generated/film && vork render c2_hooks_v.json --profile profile.json --at 1 --out ../../renders/claws.png)
sh scene/08_render.sh
python scene/06_sound.py
python scene/07_edit.py --format v --out renders/vertical.mp4 --share renders/vertical-share.mp4
python scene/07_edit.py --format h --out renders/landscape.mp4 --share renders/landscape-share.mp4
```

The generators write geometry, Slang programs, profiles and 24 shot scenes under `generated/film/`. The shell script writes numbered PNGs under `renders/final/<shot>_<v or h>/`. To render just the claw shot, use `sh scene/08_render.sh c2_hooks_v`. The mix lands in `generated/audio/mix_brian.wav`. The encode adds captions, projected labels and endpoint fades. There is no additional colour grade. The share encodes use Lanczos scaling to 720p and H.264 with AAC stereo.

Change the winding geometry in `scene/watch/auto.py`, the wrist motion in `scene/watch/cine.py`, the shot cameras in `scene/shots.py` and the machining finishes in `scene/shaders/finish.slang`. Regenerate from the affected step. Voice: ElevenLabs, voice Brian, generated through fal.ai. [Re-cut another take](VOICE.md) · [Asset credits](CREDITS.md)

## Measured render times

The gallery originals used a vork development build from after the 0.9.2 release, at 1080×1920 and 1920×1080, 96 fixed path samples, OIDN and a 180-degree shutter. The 2,432 source frames include edit handles. The kept frames used 183 GPU-minutes on NVIDIA L4 and 64 on L40S. On L4 with driver 620.70.06, the horizontal claw close-up averaged 7.5 seconds per frame across 105 frames. The closing landscape dial averaged 13.8 seconds across 108 frames. The opening vertical shot took 2.3 seconds per frame on L40S.

**Public release check.** The scene renders on vork 0.9.2. The public Linux package rendered the opening wrist shot in portrait and the two-claw close-up in landscape on one NVIDIA L4 (Vulkan, driver 620.70.06). Frame 24 of each shot was checked at 320×320 and one sample. Render wall times were 79.70 and 14.54 seconds, including preparation. Both images showed the expected parts and reported zero invalid pixels. The gallery clips above use the original full-quality renders.
