# Small Hours

[![A model town at blue hour seen through a tilt-shift lens: a stone church and clock tower beside a market square, windows lit warm through curtains, roofs blurring above and below a sharp band](media/poster.jpg)](media/clip.mp4)

[Watch Small Hours · 22 seconds · H.264 with sound, 1280 × 720 · 10.7 MB](media/clip.mp4)

| Noon over the market · frame 40 | Shade crosses the square · frame 150 | The tower view · frame 230 |
| --- | --- | --- |
| ![Almost straight down on a market square: terracotta roofs, plane trees, striped stalls, a fountain and a crowd with short noon shadows](media/frame-040.jpg) | ![The same square later, the shadows of the houses reaching across it as the crowd re-forms](media/frame-150.jpg) | ![A high view past the church and its green-spired clock tower over terraced houses in afternoon sun, a narrow band in focus](media/frame-230.jpg) |

| Golden hour · frame 290 | Blue hour · frame 360 | Night · frame 470 |
| --- | --- | --- |
| ![Low sun raking across pastel facades and red roofs, long shadows, the church in warm light](media/frame-290.jpg) | ![After sunset the town turns blue and the first windows and shopfronts glow](media/frame-360.jpg) | ![Night: hundreds of lit windows, the church's tall windows and clock face glowing, lamp pools on the empty square](media/frame-470.jpg) |

A model-railway town in HO scale, photographed like a tilt-shift picture from a church tower, runs from noon to night in
one time-lapse. The camera hangs over the market square while the crowd shuffles and re-forms and cars hop round the
blocks, and the shadows of the houses sweep across the square. Then the view swings past the clock tower: the light goes
gold, the sun sets, the sky turns blue, and the town's windows switch on one by one, the shops first, before the street
lamps come up in a ripple. The tower clock tells the time you are looking at, and a bell strikes every hour it passes.

The miniature look is optics, not a filter. The town is built at its real model size, and the camera is a tilt lens:
[a small camera program](scene/shaders/tiltcam.slang) swings the plane of focus the way a tilt-shift lens does, so one
band across the square and the church stays sharp from edge to edge while the roofs above and below melt away. Every
house is drawn from rules: window openings with reveals, frames and glazing bars, shutters, sills and flower boxes,
curtains and blinds behind the glass, cornices and quoins, roofs laid tile course by tile course, chimneys with pots and
cowls, gutters and downpipes, back gardens with washing lines and sheds. A limited palette is fixed in code, so colour
changes only where a house changes. The night is lit by the windows themselves, each switched on by its own time, and
the motion steps like a real time-lapse: cars and people jump between positions while the camera glides.

## The prompt

This is the request an agent was given, merged from its two rounds and shortened. Paste it into a coding agent that can
run vork.

> Make a 15 to 30 second film in vork that looks like a tilt-shift photograph of a model town: a real-looking 1:87 model-railway town, shot like a macro photograph from above, running as a time-lapse from midday to night. Tiny cars and people, never close enough to need faces.
>
> Build the town from rules in code: terraced houses in blocks around courtyards, a market square with stalls and parasols, a church with a clock tower, streets, roofs, trees and thousands of windows. Make it look designed rather than procedural: a limited palette fixed in code, a clear focal point, and variation that has a reason.
>
> It must look like a real model, not cubes and triangles. Use the overscaled detail of a model kit: window frames and glazing bars with depth, sills, shutters, cornices, door steps, drainpipes, roof tiles in relief, chimneys of several kinds with pots, satellite dishes, washing lines, cars with wheels and windows, people in two-colour clothes, trees with trunks and layered foliage, flocked grass, painted plaster texture, weathering and dirt in the corners.
>
> Get the tilt-shift feel right. A real tilt-shift lens tilts the plane of focus, so a band across the ground stays sharp from left to right while near and far blur strongly. Find out whether vork's camera can tilt its focus plane; if it can't, write a camera program that does. Grade like classic tilt-shift photographs: bright, saturated, contrasty daylight.
>
> The motion: one clock drives everything. The sun follows a real solar path and sweeps the shadows across the streets, through golden hour, sunset and blue hour; then the windows switch on one by one and the street lamps come up. Let the windows light the night. People and cars move fast and slightly stepped, like a real time-lapse, while the camera moves smoothly and calmly.
>
> Render 1920 × 1080 at 24 fps with adaptive sampling off, so glow and glossy surfaces don't crawl. Every frame must be a vork render, built from code; no downloaded textures. Synthesise the sound in NumPy: a town murmur, birds by day, crickets at night, and a bell at each hour the clock passes; give every note a soft attack and a real release, and put everything through one simple convolution reverb. Iterate on full-quality stills before rendering motion, and contact-sheet the film at 4 fps and watch it end to end before you call it done.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run
these commands from the repository root. `gen.py` calls `vork std sky`, so vork must be on your `PATH`.

```sh
python -m pip install numpy scipy
example=examples/stylized/small-hours
cd "$example"
python scene/gen.py
mkdir -p renders
vork render generated/tower.json --profile std/path --set samples=128 --at 15.5 --out renders/blue-hour.png
```

`renders/blue-hour.png` is frame 372 of the film, the blue hour. `gen.py` builds the whole town and both shots in well
under a minute and writes `generated/`: `market.json` and `tower.json`, the shared `town.bin`, the five Slang programs
and the AgX table. For a quick look, add `--set resolution=960x540 --set samples=16`. Any time from 0 to 22 seconds
works in either scene; the market camera is framed for the first eight seconds and the tower camera for the rest.

## Render the film

The film is two shots on one clock: the market from above for frames 0 to 191, then the tower view for frames 192 to
527. Render both into one folder, make the sound, then join them.

```sh
vork render generated/market.json --profile std/path --set samples=128 --frame-start 0 --frame-end 191 --out renders/frames/
vork render generated/tower.json --profile std/path --set samples=128 --frame-start 192 --frame-end 527 --out renders/frames/
python scene/sound.py renders/sound.wav
ffmpeg -framerate 24 -i renders/frames/%06d.png -i renders/sound.wav -c:v libx264 -preset slow -crf 16 \
  -pix_fmt yuv420p -c:a aac -b:a 192k -shortest -movflags +faststart renders/small-hours.mp4
```

Frame ranges can go to different machines; each needs only `generated/`. The encode adds no grade: the colour is in the
frames.

## How it is built

| Source | Role |
| --- | --- |
| [town.py](scene/town.py) | The town in real metres under one node scaled 1/87: perimeter blocks and plots, houses with their storeys, windows, doors, shopfronts, cornices, roofs, chimneys and dormers, gardens, the square with its stalls and fountain, the church and clock tower, streets, kerbs, cobbles, lamps, and the canal. |
| [props.py](scene/props.py), [mesh.py](scene/mesh.py) | Six tree species built from trunks, branches and foam clumps, four car models, walking and standing figures, and the mesh toolkit that packs everything into one buffer. |
| [parts.py](scene/parts.py) | Assembles the parts into a scene: materials and per-instance colours, parked cars, people, the tilt camera and the graded view. |
| [timeline.py](scene/timeline.py) | The clock. The sun follows a solar-position formula for a mid-latitude late-summer day, with sky colour from `std/sky`; exposure, sky fill, window and lamp switch-on times, headlights, the tower clock's hands, and the stepped cars and crowds are all keyed from it. Its `CAMS` table holds the two cameras. |
| [gen.py](scene/gen.py) | Builds both shots into `generated/` and copies the programs and the table beside them. |
| [tiltcam.slang](scene/shaders/tiltcam.slang) | The tilt lens: a thin lens whose plane of focus swings about the camera's horizontal axis. |
| [grade.slang](scene/shaders/grade.slang) | The view: a saturation lift in scene-linear light, then Blender's AgX with its Punchy look, read from [lut/agx.exr](scene/lut/agx.exr). |
| [paint.slang](scene/shaders/paint.slang), [windows.slang](scene/shaders/windows.slang), [leaf.slang](scene/shaders/leaf.slang) | Surfaces: plaster with mottling, grime and rain streaks, brick patches, tiles with moss and lichen, cobbles and asphalt; window panes that light up, behind curtains or blinds, when the clock passes each one's own time; foam foliage. |
| [sound.py](scene/sound.py) | The soundtrack: town murmur and traffic, birds, swifts and crickets, the hour bells and a small music-box tune that slows after sunset, all through one convolution reverb. |

Change the clock or the switch-on timing in `timeline.py`, the cameras in its `CAMS` table, the town in `town.py`, or
the look in `parts.py` and the programs, then run `gen.py` again. The tilt and aperture are camera inputs: `tilt` 0 is an
ordinary lens, and larger values narrow the sharp band.

Checked on vork 0.7.0: `gen.py` writes byte for byte the scenes the film was rendered from, and frame 96 of the
market shot and frames 288 and 372 of the tower view, rendered at the film's settings on an NVIDIA L4, match the film's
frames (the first bit for bit, the other two within sampling noise), with no warnings and no invalid pixels.

Everything is generated by the code in `scene/`, with one exception: [lut/agx.exr](scene/lut/agx.exr) is Blender's AgX
view transform (Troy Sobotka; further developed by Zijun Eary Zhou, Mark Faderbauer and Sakari Kapanen), baked to a table
by vork from Blender's colour management configuration and bundled with its BSD 3-clause licence in
[lut/LICENSE](scene/lut/LICENSE).

Exact render settings, per-shot times and the check's figures are in the [manifest](example.json). See the
[credits](CREDITS.md).
