# Fable characters

[![Five characters on the same studio stage, shown in a row](media/poster.png)](media/clip.mp4)

[Watch the five loops](media/clip.mp4) · 15 seconds · 2.8 MB

[Human](media/human.png) · [Tripod alien](media/alien.png) · [Dragon](media/dragon.png) · [Robot](media/robot.png) · [Creature with a cape](media/beast.png)

Five three-second character loops share a geometry and rigging kit. All geometry is procedural, and every surface uses `std/openpbr`. The video and original stills use the default AgX view. The video has no encode grade.

## Run it

Install vork and Python 3.10 or newer. In an active Python environment, run the following from the repository root. The fetch step reads an empty manifest because the generator builds every asset.

```sh
python -m pip install numpy
example=examples/stylized/fable-characters
python tools/fetch_assets.py "$example"
cd "$example"
python scene/gen.py
mkdir -p renders
vork render generated/dragon.json --profile std/final --at 1.5 --out renders/dragon.png
```

Use the scene name and still time from the table to render another character. To make the video, render the five loops in order and join them with FFmpeg.

```sh
: > renders/clips.txt
for character in human alien dragon robot beast; do
  vork render "generated/$character.json" --profile std/final --set samples=8 --set denoise=true --out "renders/$character.mp4"
  printf "file '%s.mp4'\n" "$character" >> renders/clips.txt
done
ffmpeg -f concat -i renders/clips.txt -map 0:v:0 -c:v libx264 -preset slow -crf 19 -movflags +faststart renders/fable.mp4
```

See [render settings](../../../docs/rendering.md) for output options.

## How it’s built

[The shared kit](scene/kit.py) builds swept tubes, chamfered boxes and grid surfaces. It combines geometry into one skinned mesh per material, with up to four joint influences per vertex. The rig writes local translations, rotations and scales at 30 fps. The key at three seconds closes each loop. Rest-pose joint transforms provide the inverse bind matrices. Vertex colours feed base colour, subsurface colour or emission directly.

| Scene | Joints | Still time | What to edit |
| --- | ---: | ---: | --- |
| [Human](scene/char1.py) · `generated/human.json` | 34 | 0.30 s | The walking cycle uses two-bone leg IK, heel-to-toe rolls, a bouncing bag and a five-joint scarf. |
| [Tripod alien](scene/char2.py) · `generated/alien.json` | 136 | 0.70 s | The core and torso counter-rotate above the three feet. Change the tentacle waves or the skinned translucent veil. |
| [Dragon](scene/char3.py) · `generated/dragon.json` | 88 | 1.50 s | Wing membranes share weights across the finger joints. A hinged jaw opens over 26 emissive fire puffs. |
| [Robot](scene/char4.py) · `generated/robot.json` | 32 | 1.45 s | Plates follow rigid joints. A ballistic hop drives the backflip, and the thruster meshes scale with thrust. |
| [Creature with a cape](scene/char5.py) · `generated/beast.json` | 136 | 2.00 s | The planted staff anchors one hand through IK. A 7 × 10 joint grid moves the cape in travelling waves. The staff banner and loincloth use smaller grids. |

Change a character’s `pose` function to edit its movement. [The scene generator](scene/gen.py) sets the camera, two sun lights and a uniform environment for all five scenes. Run it again after editing either file.

## Render settings

| Render | Resolution | Rate | Profile | Hardware and time |
| --- | --- | --- | --- | --- |
| Video, five 90-frame loops | 960 × 540 | 30 fps | `std/final`, 8 samples, GPU OIDN | NVIDIA L4, Vulkan, driver 620.70.06. 64.72 s across five render commands with warm shader caches. |
| Original stills | 960 × 540 per character | 30 fps scene clock | `std/final` | NVIDIA L4. The archive records the capture commands and profile, with no per-frame timings or explicit sample override. |

The lineup and individual portraits preserve the first row of the original contact sheet.

### Fresh-clone check

A fresh clone built all five scenes in 4.58 seconds with Python 3.12.3 and NumPy 2.5.4. Dragon frames 45–46 took 77.23 seconds including scene and pipeline preparation on an NVIDIA L4 with Vulkan and driver 620.70.06. The frame loop took 0.161 seconds. Both frames had zero invalid pixels and the renderer reported no warnings.

```sh
vork render generated/dragon.json --profile std/final --set samples=4 --set denoise=true --frame-start 45 --frame-end 46 --out renders/check
```

[Asset credits](CREDITS.md) · [Scene manifest](example.json)
