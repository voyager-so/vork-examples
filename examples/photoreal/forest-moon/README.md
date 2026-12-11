# Forest Moon

![Forest Moon](media/poster.jpg)

[Watch the 60-second film](media/film-share.mp4) (9.86 MB, 1080p). The camera follows a hot stream through a misty forest of translucent stalks, then climbs over travertine pools toward a ringed giant.

## The world's logic

- **The moon.** A fifth of Earth's gravity, air about four times as dense and saturated with water.
  It is tidally locked to its giant, which therefore never moves in the sky; tidal flexing keeps the
  crust hot.
- **The giant** stands 3.5 of its own radii away and spans 33 degrees. It is a warm water-cloud
  giant: white water-ice cloud in the zones, clear air over deep vapour in the belts (blue from
  Rayleigh scattering, teal from methane), a dark oval storm with a bright rim. It is too warm to keep
  ice rings; what it has is rock dust herded into narrow ringlets. The moon's orbit is inclined six
  degrees to the ring plane, and from this close the near side of the rings sweeps across half the
  sky. The sun stands 94 degrees from the giant, so the giant is at half phase, its night side lost in
  the daylight sky the way the Moon's is; the ringlets draw their shadows on the globe and the globe
  cuts its shadow out of the rings. All of it is computed in the sky program from the same sun
  direction the scene's sun light uses, then dimmed and veiled by the moon's haze and high cloud.
- **The light.** A small far sun 33 degrees up, through haze; the sky's glow; the giant's reflected
  light (it is part of the environment, so it lights the ground like any other part of the sky).
- **The stalks.** With little weight to carry and slow heavy air, a hollow jointed tube can stand
  forty metres on a trunk half a metre through. Light is dim and low, so the plant spends nothing on a
  crown: its fluted wall is the collector (thick ribs carry load and plumbing, thin translucent
  membrane between them lets light into the hollow core), and up its top half it carries parasols,
  whorls of ribs webbed into one thin sheet metres across, each a shallow funnel that drains mist-drip
  to the stem. There is no soil, only lava, so it holds on with a kelp-like holdfast of arching
  fingers. Parasols tear along their ribs, brown from the rim and hang shut against the stem; old
  stalks fold and fall; young ones come up as sheathed spears. Stalks are clonal and stand in clumps.
- **The ground.** Pahoehoe lava, wet and black, under moss, shed sheaths, rotted membrane, fibre and
  fallen stalks in every stage of collapse, with cup and bracket growths on the dead ones. Rain stands
  in puddles. Hot pools and their runoff channels are ringed with sinter and thermophile mats
  (hottest water bare and pale, then sulphur yellow, orange, rust, olive), and the stalks near them
  are dead where they stand.
- **The terraces.** Two hundred metres up the slope north of the forest, hot carbonate water wells
  out and has built a travertine fan back down to the forest's edge: rimstone dams and level pools
  whose spacing is uneven, sheets of fluted flowstone, dry grey lobes where the water has moved away.
- **The air.** The forest floor is the lowest ground for kilometres, so the mist pools there and
  thins within a few metres of height; a thin haze fills the rest. Steam stands over the hot water.

## How it is made

| | |
| --- | --- |
| Sky and giant | `scene/shaders/sky.slang`: an environment program. Slab scattering for the sky, an analytic oblate globe and ring plane for the giant. |
| Ground | `scene/terrain.py`: height, water level and surface masks as one function of (x, z), meshed by `scene/01_terrain.py` at seven spacings from 2.5 cm under the camera to 24 m at the horizon. The basalt relief is displaced from CC0 scans; `scene/shaders/ground.slang` blends scanned textures by the masks, and repeats the generator's own noise bit for bit so cracks in the colour sit in the cracks of the mesh. |
| Terraces | In `terrain.py`: a dam is a level line of (fan height + lobes of every size), the levels are unevenly spaced by a monotone warp, faces are bulged and fluted, pools are flat by construction. The fan sits on the rock wherever it would stand higher. |
| Stalks | `scene/02_flora.py`: each variant is grown from a seed (nodes, radius by height, parasol size by crown position, sag by span, tears by age) and meshed at three levels of detail. 26 variants, 81,940 instances. |
| Placement | `scene/03_scatter.py`: clonal clumps, competition for ground, avoidance of heat, water and mineral crust, death along the fan's margin; fallen stalks laid along the real ground and over each other; moss tufts, litter, cups, brackets and stones by the masks of the surface they sit on. 381,764 instances. |
| Plants' look | `scene/shaders/stalk.slang`: thin-walled subsurface shading, so hollow stems and membranes glow against the light. |
| Water | `scene/shaders/water.slang`: thin index-1.33 sheets; the bed's shader does the colour of depth. |
| Air | World `std/height_fog` in two layers (path traced). Steam is integrated along camera rays in the compositor (`scene/shaders/steam_comp.slang`, `steam_apply.slang`). |
| Camera | `scene/camera.py`: one take on a 20 mm lens, riding the real ground, with a focus pull, an operator's exposure change on leaving the forest, and a stabiliser's residual drift. `scene/shaders/finish.slang` adds corner fall-off and grain. |
| Sound | `scene/06_sound.py`: every source is placed in the world (stalks, drips, pools, channels, the fan's falls, the vent) and heard from the camera's position and heading; -14 LUFS. |


## Rebuild the film

Start at the repository root with Python 3, FFmpeg and vork installed. To change the fly-through, edit the ground track in `scene/layout.py` and camera motion in `scene/camera.py`. For a different forest, edit the branching and membrane rules in `scene/02_flora.py` and run the build again. The published film was rendered with a vork development build from after the 0.9.2 release.

```sh
python3 tools/fetch_assets.py examples/photoreal/forest-moon
cd examples/photoreal/forest-moon
python3 -m pip install -r requirements.txt
sh scene/build.sh
mkdir -p renders
vork render generated/film/film.json --profile generated/film/final.profile.json --frame-start 24 --frame-end 24 --out renders/frame.png
sh scene/08_render.sh
sh scene/09_encode.sh
```

The build writes the render inputs under `generated/film/` and the stereo mix under `generated/audio/`. The renderer writes numbered PNGs under `renders/final/frames/`. The compositor grades the frames before encoding. The encoder writes `film.mp4` and `film-share.mp4` in this directory. At 1920×1080 and 96 samples, the final 1,440 frames averaged 19.1 seconds per frame on an NVIDIA L4.

## Public version check

This scene renders on 0.9.2. On an NVIDIA L4 (driver 620.70.06), frame 24 at 320×180 and one sample took 67.7 seconds including scene and shader preparation. The gallery clip uses the full-resolution settings above.

## Limits

The plants are stationary. Per-instance displacement stalls at this scale. The compositor draws steam over the pools. It casts no shadows and does not appear in reflections.

[Asset credits](CREDITS.md) · [forest floor](media/forest_floor.jpg) · [light shafts](media/light_shafts.jpg) · [parasols](media/parasols.jpg) · [forest edge](media/forest_edge.jpg) · [toe pools](media/toe_pools.jpg)
