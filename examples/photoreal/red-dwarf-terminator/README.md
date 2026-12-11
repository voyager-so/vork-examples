# Red-Dwarf Terminator

![Red-Dwarf Terminator](media/poster.jpg)

[Watch the 72-second film](media/film-share.mp4) (9.89 MB, 1080p). The camera crosses a permanent twilight valley, following meltwater from the frost line into ranks of dark sea-fan trees.

## The world

A rocky planet 0.018 AU from a 2700 K M7 dwarf, locked with one face to its star, year 2.9 days.
From the film site the star is 3.55 degrees across, almost seven times our Sun, and its centre sits one degree
above the horizon. It has always been there and always will be.

- **Light.** The star's light crosses about twenty air masses of a 1.2 bar atmosphere to reach the site. `scene/10_sky.py`
  computes what survives: a spectral single-scattering march through a spherical Rayleigh, haze and ozone atmosphere with a
  multiple-scattering term, white-balanced as a camera set to 2800 K would record it (the grade trims it cooler still,
  toward what an eye adapted to the star would see). Direct light arrives red and nearly horizontal; shade is lit by a
  dim sky and reads blue-violet beside it. The disc is drawn for the camera with limb darkening, starspots,
  refraction's flattening and the extinction gradient from its upper limb to the horizon.
- **Shadow.** The star never moves, so every point has one permanent answer to "how much of the disc can I see?".
  `scene/35_ground.py` sweeps the terrain for it. That one field decides where frost lies and where anything can grow.
- **Water.** Meltwater leaves the night-side ice and braids down a basalt valley toward the light, evaporating as it
  goes: wet margins, microbial mats at the waterline, a strand line of dead matter, salt rings above it, salt crust on the old terraces.
- **Rock.** Flood basalt. Mesas are stacks of flows; an old flow front lies across the valley floor as a ridge of columnar
  basalt (`scene/23_basalt.py`: Voronoi columns, broken into drums, shedding them), breached where the stream found a way.
  The ridge's shadow is more than a hundred metres long and permanent; behind it the ground is frost-heaved into polygons.
- **Wind.** One steady surface wind off the night side.
  So every stone has a rimed side and a living side.
- **Life.** Light comes sideways, dim and red. Tissue keeps everything it catches: faces are blue-black, and only rims and
  new growth pass a deep red. Nothing is radially symmetric; every form is a collector held broadside to the star with
  its back braced to the wind. `scene/flora_gen.py` grows 62 prototypes of eight forms from rules:
  crust (in the rock and ground programs), mats, shingles (phyllotaxis on a dome), cushions, combs, pleated fans,
  sea-fan trees (space colonisation confined to the plane that faces the star), and their litter.
  A plant's worst competitor is the one standing sunward of it, so fans and trees grow in ranks across the light, as tiger bush does.

## The take

One continuous move, `scene/campath.py`: the camera starts in the ridge's shadow looking back at the night side, pans
round to the star sitting in the notch, follows the stream through the columns into the garden, passes down an avenue
of sea-fan trees, and climbs to 120 m over the braid plain.


## Rebuild the film

Start at the repository root with Python 3, FFmpeg and vork installed. To change the flight, edit `scene/campath.py`. To change which banks thaw and support fans, edit the terrain in `scene/world.py` and rebuild the exposure and placement fields with the full build. The published film was rendered with a vork development build from after the 0.9.2 release.

```sh
python3 tools/fetch_assets.py examples/photoreal/red-dwarf-terminator
cd examples/photoreal/red-dwarf-terminator
python3 -m pip install -r requirements.txt
sh scene/build.sh
mkdir -p renders
vork render generated/film/scene.json --profile generated/film/profiles/final.json --frame-start 24 --frame-end 24 --out 'renders/f_%06d.exr'
sh scene/70_render.sh
python3 scene/80_sound.py
python3 scene/85_grade.py renders/exr renders/graded
sh scene/90_encode.sh
```

The renderer writes scene-linear EXRs under `renders/exr/`. The sound script synthesizes a stereo mix at −14 LUFS under `renders/sound/`. The grade develops the EXRs with a 24-stop shoulder, veiling glare, vignette and grain into numbered PNGs under `renders/graded/`. The curve preserves colour across the bright stellar disc. The encoder writes `film.mp4` and `film-share.mp4` in this directory. At 1920×1080 and 128 samples, the final 1,728 frames averaged 12.0 seconds per frame on an NVIDIA L4.

## Public version check

This scene renders on 0.9.2. On an NVIDIA L4 (driver 620.70.06), frame 24 at 320×180 and one sample took 206.3 seconds including scene and shader preparation. The gallery clip uses the full-resolution settings above.

## Limits

The plants are stationary. Per-instance displacement stalls at this scale. The stars are brighter than a camera exposed for the ground would record.

[Asset credits](CREDITS.md) · [Night-side frost](media/f000040.jpg) · [Meltwater pool](media/f000760.jpg) · [The garden](media/f000884.jpg) · [Sea-fan lattice](media/f001056.jpg) · [Braid plain](media/f001500.jpg)
