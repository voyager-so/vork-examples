# Learning to walk

[![A translucent runner and the hip-torque caption](media/poster.png)](media/clip.mp4)

[Watch the film · 33.4 seconds · H.264 · 3.3 MB](media/clip.mp4)

| First fall · frame 17 | Stock sprint · frame 793 |
| --- | --- |
| ![The untrained walker falls on the belt](media/frame-017.png) | ![The stock body sprints with the speed gauge visible](media/frame-793.png) |

A capsule humanoid trains to run in MuJoCo. The film cuts from falls to sprints, then shows two policies trained with stronger hip motors. The 1.5× run carries the caption and the 3× run closes the edit. The skeleton and translucent skin follow the saved physics poses.

## Render a shot

Use Python 3.12 or newer and vork. The full edit also needs FFmpeg. See the [getting started guide](../../../docs/getting-started.md). From the repository root, run the following.

```sh
example=examples/science/learning-to-walk
python -m pip install -r "$example/scene/requirements.txt"
python tools/fetch_assets.py "$example"
cd "$example"
python scene/fit_anatomy.py
python scene/gen.py --shot 19
mkdir -p renders
vork render generated/shot-19-world.json --profile std/path --set samples=8 \
  --frame-start 0 --frame-end 1 --out generated/plates/shot-19
vork render generated/shot-19.json --frame-start 0 --frame-end 1 --out renders/check
```

The first pass writes the motion-blurred world to PNG. The canvas reads that sequence and adds the speed gauge, reward curve and caption. Its lettering is baked to paths during generation. The two composite frames land in `renders/check/`. For the caption, render the complete shot. The caption starts one second into shot 19.

To rebuild the entire edit at the gallery settings, generate all shots. The picture uses the renderer's world view and canvas colours directly. FFmpeg joins the shot encodes without a separate grade.

```sh
python scene/gen.py
mkdir -p renders
while IFS= read -r shot; do
  vork render "generated/$shot-world.json" --profile std/path --set samples=32 \
    --out "generated/plates/$shot" || exit
  vork render "generated/$shot.json" --out "renders/$shot.mp4" || exit
done < generated/shots.txt
sed "s/.*/file '&.mp4'/" generated/shots.txt > renders/shots.ffconcat
ffmpeg -f concat -safe 0 -i renders/shots.ffconcat -c copy renders/learning-to-walk.mp4
```

## How it is built

- [The shot plan](scene/film.json) selects the rollouts and sets the start, cut length and caption. Falls cut 0.45 s after contact. Running takes cut on a footstrike. Six cuts include one extra picture to preserve the original edit's timing.
- [The anatomy fit](scene/fit_anatomy.py) maps the scan landmarks to 16 simulated segments. The skeleton has 622,758 triangles and the skin has 109,183. Most bones follow one joint, and vertebrae near the waist blend between neighbouring joints. The skin is weighted in the scanned pose and blended once into the animated pose.
- [The scene generator](scene/make_scene.py) writes translation and quaternion tracks from the physics samples. It shifts the body by the painted belt's travel so the camera can stay fixed. The belt follows the pelvis speed smoothed by a Gaussian with a 0.45 s standard deviation and keeps moving after a fall. The speed readout uses forward pelvis speed over the simulated ground, smoothed separately.
- An area key and two blue rims link to the figure. An overhead area light makes the pool and contact shadow. The [shell shader](scene/shaders/shell.slang) uses continuous transmittance with higher opacity toward the silhouette.

Edit the shot plan to change the cuts and caption. Edit the camera, lights or belt in `make_scene.py` and run the generator again. The anatomy fit needs to run again after changes to the model or mesh fitting.

## Simulation settings

Training used Brax PPO on MuJoCo MJX, with four 64-unit policy layers, a 40 Hz control rate, 3,072 environments, 1,000-control-step episodes and learning rate 0.0003. The reward combines forward speed, a living bonus, and penalties for motor effort and arm deviation. Evaluation returns and saved rollout poses are inputs to the generator. The recorded CPU replays use deterministic mean actions, whole-body floor contact and massless spheres under the skin for falls.

| Body | Last snapshot shown | Physics step | CG solver iterations | Forward-speed reward weight |
| --- | ---: | ---: | ---: | ---: |
| Stock | 294,543,360 | 5 ms | 20 | 2.5 |
| Hip torque ×1.5 | 119,070,720 | 5 ms | 20 | 5.0 |
| Hip torque ×3 | 70,533,120 | 2.5 ms | 20 | 5.0 |

The caption describes a comparison in simulation. With 100 solver iterations the 1.5× policy held 10.7–10.8 m/s and the 3× policy held 12.5–12.8 m/s in the recorded checks. The simulation omits air resistance. The gauge marks Bolt's 10.44 m/s average and a published 12.32 m/s peak in his 9.58 s world-record run. [Race analysis](https://doi.org/10.3390/bioengineering10111254)

## Picture settings and times

| Pass | Gallery settings | Archived timing |
| --- | --- | --- |
| World | 640 × 360 at 30 fps, std/path, 32 samples, seed 0, GPU denoising, 0.4-frame shutter | NVIDIA L4, Vulkan. 459.7 s for 1,002 frames across 20 shots, about 0.459 s/frame. Shot means span 0.435–0.484 s/frame. |
| Readout | 640 × 360 at 30 fps, std/final canvas, H.264 | Per-shot canvas times were unrecorded. |

The gallery uses the original 20-shot edit. The renderer commit for that encode is unrecorded.

### Fresh-clone check

A fresh clone verified all 29 downloads and rendered frames 0–1 of shot 19 at 8 samples on an NVIDIA L4, Vulkan driver 620.70.06. The two commands took 58.29 s combined. The world pass took 57.42 s with an empty pipeline cache, including 56.28 s to prepare the scene and 0.24 s in its frame loop. The canvas took 0.87 s. Both passes reported zero warnings. The world frames had zero invalid pixels.

## Sources

- BodyParts3D supplies the scan. The publisher confirms CC BY 4.0 also applies to OBJ files with an older licence notice. [Credits](CREDITS.md) · [Publisher's notice](https://dbarchive.biosciencedbc.jp/update_histories/180)
- The saved poses and reward curves are original data from this experiment. The fit uses the MuJoCo 3.3.2 MJX humanoid XML, a software fixture by Google DeepMind under Apache 2.0. [Exact XML](https://raw.githubusercontent.com/google-deepmind/mujoco/3.3.2/mjx/mujoco/mjx/test_data/humanoid/humanoid.xml) · [Licence](https://github.com/google-deepmind/mujoco/blob/3.3.2/LICENSE)
- JetBrains Mono v2.304 supplies the outline source, under the SIL Open Font License 1.1. [Regular](https://raw.githubusercontent.com/JetBrains/JetBrainsMono/v2.304/fonts/ttf/JetBrainsMono-Regular.ttf) · [Medium](https://raw.githubusercontent.com/JetBrains/JetBrainsMono/v2.304/fonts/ttf/JetBrainsMono-Medium.ttf) · [Licence](https://raw.githubusercontent.com/JetBrains/JetBrainsMono/v2.304/OFL.txt)
