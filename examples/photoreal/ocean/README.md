# Ocean

| [Dawn mist · 4.5 s · 4.6 MB](media/ocean_dawn.mp4) | [Golden swell · 4 s · 7.3 MB](media/ocean_golden.mp4) | [Sunset skim · 3.5 s · 3.4 MB](media/ocean_skim.mp4) |
| --- | --- | --- |
| [![A rowing boat on calm water in dawn mist](media/dawn_f0060.jpg)](media/ocean_dawn.mp4) | [![A fishing boat riding a swell in golden light](media/poster.jpg)](media/ocean_golden.mp4) | [![Low sunset light across the water with a sailboat ahead](media/skim_f0070.jpg)](media/ocean_skim.mp4) |

Three shots share a Tessendorf FFT sea. The camera moves past a rowing boat in mist, pushes toward a fishing boat riding a swell, then skims toward a sailboat at sunset. The clips are separate H.264 encodes at 1080p with no fades or encode grade. The stills are frames 60, 48 and 70 of the respective shots.

## Render two frames

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run from the repository root.

```sh
python -m pip install numpy pillow
example=examples/photoreal/ocean
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
mkdir -p renders
```

The download is 219 MB. Preparation copies the three sky maps and both shaders into `generated/` and runs `vork std environment` to make the lighting weights and sun parameters. Bake and render two adjacent frames at 960 × 540.

```sh
shot=golden
for frame in 0 1; do
  time_seconds=$(python -c "print($frame / 24)")
  python scene/gen.py "$shot" --t "$time_seconds" --res 960x540 || exit
  vork render "generated/scene_$shot.json" --profile std/path --set samples=8 --set seed=7 \
    --out "renders/$shot-$frame.png" || exit
done
```

Choose `dawn` or `skim` to preview the other shots. The sea mesh is rebuilt on the CPU for every frame. Each bake overwrites that shot's scene and mesh, so render it before baking the next frame. The prepared and baked files travel together under `generated/`.

To rebuild the full fishing boat shot, use the original resolution and sample budget. FFmpeg makes the video from the PNGs. For dawn, use `shot=dawn` and `last=107`. For skim, use `shot=skim` and `last=83`.

```sh
shot=golden
last=95
mkdir -p "renders/$shot"
for frame in $(seq 0 "$last"); do
  time_seconds=$(python -c "print($frame / 24)")
  python scene/gen.py "$shot" --t "$time_seconds" || exit
  vork render "generated/scene_$shot.json" --profile std/path --set samples=128 --set seed=7 \
    --out "renders/$shot/f$(printf '%04d' "$frame").png" || exit
done
ffmpeg -framerate 24 -i "renders/$shot/f%04d.png" -c:v libx264 -preset slow -crf 21 \
  -pix_fmt yuv420p -movflags +faststart "renders/ocean_$shot.mp4"
```

## How it is built

**Waves.** [ocean.py](scene/ocean.py) evolves four seeded 512 × 512 FFT cascades with tile widths of 900, 150, 24 and 4.1 m. Each covers its own band of wavelengths. The JONSWAP wind spectrum adds to a narrow swell. Advance the shot time to advance the wave phases and move the camera.

**Surface and foam.** [gen.py](scene/gen.py) bakes height and sideways displacement onto a camera-projected grid. Near the camera it adds rows so the geometry resolves grazing crests. Farther away it accounts for Earth curvature out to 20 km. The finest cascade becomes a tiling normal map with 8 mm texels. Unresolved slope variance broadens highlights. The horizontal displacement Jacobian detects folding waves. Their foam drifts downwind at 0.9 m/s over about eight seconds, raising roughness and lowering transmission where it accumulates.

**Water and light.** The water surface has an IOR of 1.333. A closed, coarser mesh follows the waves just inside it and carries the [absorbing and scattering water](scene/shaders/water.slang). Each coarse sample uses the minimum nearby surface height and sits 8 cm lower, keeping the volume under the crests. Golden and skim pair a pure-sky HDRI with a separate sun narrowed to about 0.7°. Dawn uses diffuse sky and a [mist volume](scene/shaders/fog.slang) 900 m across and 40 m high.

**Boats.** The generator fits a plane to the waves under each hull and averages three fits over ±0.3 s for heave, pitch and roll. It carves water out from under the keel, darkens and coats a wet band at the waterline, and adds contact foam and ripple rings where enabled. The sail has a translucent cloth material.

Change wind, swell, camera or boat values in `SHOTS` in [gen.py](scene/gen.py), then bake again. Edit the shaders or change the HDRIs before rerunning preparation.

## Render settings and times

The source clips were rendered at 1920 × 1080, 24 fps, std/path, up to 128 samples, seed 7, OIDN and AgX Medium High Contrast. Times are per-frame medians on NVIDIA L4 with Vulkan and driver 620.70.06. Scene install includes shader preparation and can take longer on the first frame.

| Shot | Camera and sea | Frames | CPU bake | Scene install | GPU frame |
| --- | --- | --- | --- | --- | --- |
| Dawn mist | 40 mm at 1.15 m, 0.22 m/s right and 0.12 m/s forward. Wind 1.6 m/s, swell 0.35 m at 13 s. | 108 | 17 s | 8.5 s | 208 s (199–234 s) |
| Golden swell | 55 mm at 1.75 m, 0.45 m/s forward. Wind 7 m/s, swell 1.6 m at 10.5 s. | 96 | 58 s | 9.8 s | 128 s (117–134 s) |
| Sunset skim | 24 mm at 0.9 m, 1.6 m/s forward. Wind 7 m/s, spectrum scaled by 0.5, swell 0.8 m at 9 s. | 84 | 42 s | 7.1 s | 20.4 s (18–25 s) |

The original dawn clip used direct subsampling for the coarse water mesh. This generator uses the same minimum-height method on all three shots.

### Fresh-clone check

A fresh clone fetched all six assets and baked Golden swell frames 0 and 1. Both frames rendered at 960 × 540, 8 samples and OIDN on an NVIDIA L4 with Vulkan, driver 620.70.06. The render commands took 250.42 s and 204.38 s. Scene installation and shader preparation accounted for 246.63 s and 202.09 s. The frames themselves took 1.14 s and 1.15 s. Both had zero invalid pixels and no render warnings.

See the [asset credits](CREDITS.md) and [manifest](example.json).
