# Rendering

Run these commands inside a prepared Critter cam example. Use the same scene and camera profile for a preview and a final so the lens and fog are present in both.

```sh
mkdir -p renders
vork render generated/scene.json --profile std/path --at 8.25 --set resolution=480x270 --set samples=4 --out renders/preview.png
vork render generated/scene.json --profile std/path --at 8.25 --set samples=128 --out renders/final.png
```

`--at` takes seconds. At 24 fps, 8.25 seconds is frame 198. The scene defines its final dimensions and rate. More samples reduce noise. Fewer pixels and samples give a quicker look at framing and movement. Use the final sample count to judge the bark, the thin leaf edges and the light through the mist.

A directory output keeps the original frame numbers. This command renders two adjacent frames.

```sh
vork render generated/scene.json --profile std/path --frame-start 198 --frame-end 199 --set samples=4 --out renders/pair
```

Open `renders/pair/000198.png` and `000199.png`. PNG frames carry the scene's view transform. The example README gives the FFmpeg command for the additional grade used in its gallery video. Use separate output directories for different settings.

## Reading a timing

The Critter cam final averaged 80 seconds per frame at 1080p and 128 samples on an NVIDIA L4. Averages for 18-frame batches ranged from 67 to 92 seconds. A first look also pays for shader preparation and loading the scene. When comparing two runs, record the vork version, GPU, driver, resolution, samples, frames, cache state and elapsed time. Separate staging and encoding from rendering. See the [shot timings](../examples/photoreal/critter-cam/README.md#render-settings-and-times).

## On a cloud GPU

Use a machine with a supported GPU, a working driver and space for the example. Install vork, run `vork setup` and check that it sees the hardware adapter. Clone your fork on the worker, fetch the inputs and generate the scene there. If the generated scene uses relative paths, you can also copy its complete `generated/` directory to move the scene file, shaders, mesh buffers and textures together.

Start with one low-sample frame. For a sequence, give each worker a distinct inclusive range using the same scene, renderer build and settings. Collect the numbered PNGs into one directory, check for missing frame numbers, then encode in frame order. The [Critter cam commands](../examples/photoreal/critter-cam/README.md#render-the-shot) include the frame rate and colour grade.
