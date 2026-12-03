# Sakura storm

[![A storm of pink petals drifts through cherry trees in the evening sun](media/poster.jpg)](media/clip.mp4)

[Watch Sakura storm · 16 seconds · 720p H.264 · 9.2 MB](media/clip.mp4)

| Opening valley · frame 60 | Banking toward the grove · frame 130 | Into the petals · frame 262 | Among the trees · frame 335 |
| --- | --- | --- | --- |
| ![A broad valley under a painted sky](media/frame-060.jpg) | ![Petal ribbons cross a wooded hillside](media/frame-130.jpg) | ![The camera descends over a dense cherry canopy](media/frame-262.jpg) | ![Petals pass close to the camera in the grove](media/frame-335.jpg) |

A camera skims down a ridge, banks toward the sun and descends into streams of petals. Flat cel tones, inked silhouettes and film grain give the valley the look of 1990s animation. This is the second cut, with faster streams and a clear view of the grove at the end.

## Render the shot

Install vork 0.8.0 and activate a Python environment using the [getting started guide](../../../docs/getting-started.md). Run these commands from the repository root. The eleven CC0 downloads total 281 MB.

```sh
python -m pip install numpy scipy pillow 'OpenEXR>=3.3'
example=examples/stylized/sakura-storm
python tools/fetch_assets.py "$example"
cd "$example"
python scene/prep.py
python scene/gen.py
mkdir -p renders
```

Preparation converts the tree, flower and grass scans. Generation meshes the terrain and writes `generated/scene.json`, its binary buffers, and a copy of the Slang programs. Try a four-sample still at the entrance to the grove.

```sh
vork render generated/scene.json --profile scene/cel.profile.json --at 12.5 \
  --set resolution=960x540 --set samples=4 --set denoise=false --out renders/grove.png
```

Render all 384 frames to PNGs for the full shot. The compositor applies the whole finish. The example clip is a downsized encode of the original sequence, with no extra colour grade.

```sh
vork render generated/scene.json --profile scene/cel.profile.json --set samples=8 \
  --set denoise=false --frame-start 0 --frame-end 383 --out renders/frames
ffmpeg -framerate 24 -start_number 0 -i renders/frames/%06d.png \
  -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -movflags +faststart renders/sakura-storm.mp4
```

## How it is built

| Part | How |
| --- | --- |
| Camera | [The generator](scene/gen.py) interpolates camera height and aim over the height map. The lens is 24 mm. |
| Terrain and trees | Four height maps make the valley and distant ranges. About 18,900 trees reuse a scanned trunk and limbs at three levels of detail. Each tree's crowns use either cherry-coloured or green cards cut from a flower scan. |
| Petal flight | [The compute program](scene/shaders/petals_sim.slang) places 450,870 petals from time and seed, so any frame can be rendered independently. Of those, 390,500 follow 35 curves whose centres whip sideways. Ribbons travel about 22–32 m/s before individual speed variation. Near-camera petals drift slower and distant streams keep a minimum apparent width. |
| Grass and tree motion | [A compute program](scene/shaders/grass_wind.slang) leans 260,000 grass tufts as the wind passes. The 26 nearest cherry trees bend and flutter using time-dependent displacement. |
| Cel tones and shadows | [Terrain](scene/shaders/terrain.slang) and [bark](scene/shaders/bark.slang) use the direct-light result to select discrete tones. Blossom cards shade from their baked clump normals. [Petals](scene/shaders/petal.slang) and [grass](scene/shaders/grass.slang) test for shadows from their surface programs. |
| Sky and finish | [The sky program](scene/shaders/sky.slang) paints banded colour and clouds. [Ink and haze](scene/shaders/comp_ink.slang) use depth, normals and object IDs. The later passes add shafts, bloom, halation, gate weave, vignette and grain. |

Edit `KEYS` in `scene/gen.py` to change the flight, or edit the `add_flow` calls to change the petal ribbons, whirls and gusts. Run the generator again after an edit. Rerun preparation when you change the scans or their conversion.

## Render settings and times

The cel profile keeps the surface programs’ colours, cutouts and shadow rays with denoising off. The shaders paint their lighting directly, so the profile disables mesh-emitter lighting.

The original gallery sequence drew about 239 million instanced triangles per frame. The table records the original render with the earlier textured `std/previs` profile.

| Gallery render | Setting or measurement |
| --- | --- |
| Output | 1920 × 1080, 24 fps, 384 frames, 8 samples per pixel |
| GPU | NVIDIA L4, Vulkan, driver 595.91.07 |
| Setup | 28.9 s |
| Frame loop | 158.1 s, 0.41 s/frame |
| Total | 187.0 s to PNGs |
| Peak GPU memory | 13,566 MiB |

### Fresh-clone check

On a fresh clone, repeat the fetch, preparation and generation steps above, then render two frames at 1080p with four samples per pixel.

```sh
vork render generated/scene.json --profile scene/cel.profile.json --set samples=4 \
  --set denoise=false --frame-start 300 --frame-end 301 --out renders/check
```

A fresh clone verified all eleven assets and regenerated the scene with Python 3.12.3. An NVIDIA L4 with Vulkan driver 620.70.06 rendered the pair in 104.12 s, including 96.30 s of scene installation. Both frames had zero invalid pixels and the renderer raised zero warnings.

See the [asset credits](CREDITS.md) and [machine-readable render settings and downloads](example.json).
