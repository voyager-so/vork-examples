# Evening in the Valley

[![A backlit cut-paper shadow box at dusk: a black spruce and bridge in front, a meadow, a hilltop village with lit windows and a church, the full moon rising behind a windmill's sails and a little steam train with glowing windows crossing the viaduct](media/poster.jpg)](media/clip.mp4)

[Watch the film · 20 seconds · with sound · H.264, 1280 × 720 · 10.2 MB](media/clip.mp4)

| Golden hour · frame 72 | Swallows at dusk · frame 156 | The train · frame 252 |
| --- | --- | --- |
| ![Warm golden light through stacked paper hills, swallows crossing the sun's glow under a bare twig with a hanging lantern](media/frame-0072.jpg) | ![The light turning rose and lilac as the flock crosses the sky and smoke rises from the village chimneys](media/frame-0156.jpg) | ![A black-card steam train with lit windows enters along the viaduct while the first village windows and the lantern light up](media/frame-0252.jpg) |

| Moonrise · frame 312 | Fireflies · frame 446 |
| --- | --- |
| ![The full moon rising through the paper behind the windmill's turning sails as the train crosses below](media/frame-0312.jpg) | ![Deep blue night, every window lit, fireflies drifting up over the bridge from a moonlit stream under the arches](media/frame-0446.jpg) |

A paper lightbox sits on a desk: eight sheets of cut card stand one behind another in a black frame, with light in the
air gaps between them. Through the opening is a valley: a spruce and a stone bridge in black card, a meadow and a
fence, a hilltop village round its church, two ridges of forest, far peaks, and a sky pricked with stars. Over twenty
seconds evening falls. The sun sinks behind the peaks and the sky goes from amber through rose to deep blue. Swallows
cross the sun, smoke curls from the chimneys, the windmill's sails turn more slowly as the wind drops, and a steam train
with lit windows crosses the viaduct, puffing vellum steam. The lamp and lantern come on, then the village windows one
by one, the church last. The moon rises behind the sails, a glint shimmers on the stream under the bridge, and at the
end fireflies rise out of the reeds, one note each.

No pixel is painted. Every colour is light passing through or bouncing between sheets of white paper: the fibres show
when backlit, window light soaks into the card round each opening, each sheet glows above the one in front like mist in
a valley, and the moon is a soft spot of light behind the paper, not a drawn disc. The path tracer gets all of this from
thin-walled paper with subsurface transmission and a light in each air gap; nothing is faked in a grade. Every moving
part moves the way paper can: on a pin (sails, wings, the twig and its lantern), in a slot (the train, the clouds) or on
a wire (the swallows, the smoke). The water is a lantern-slide trick: a grey card with ripple slits, a glow card behind
it, and a slowly turning wheel of moon-coloured flecks behind the slits of the moon's path, so each fleck crossing a slit
is a glint. Windows, lamps, stream, glint and fireflies are all glowing cards rather than lights, so the busiest night
frame costs no more than golden hour. Every shape is a rule: spruces stacked from drooping skirts, ridges placed tree by
tree along noise curves, houses sized down away from the church, four-pane windows, a twig grown by recursive branching.
Each sheet is a single connected outline with holes, something you could cut from one piece of card.

## The prompt

This is the request an agent was given, merged from its three rounds and shortened. Paste it into a coding agent that
can run vork.

> Make a short film in vork in the style of a layered papercut lightbox: flat paper silhouettes cut in depth layers, lit from behind and inside so light glows through the paper and the layers cast soft shadows on each other. Paper texture and a slight thickness matter. Pick the subject (I'd pick a valley with a village at evening), and let the light change from golden hour to night through the layers while the camera drifts slowly enough to show the parallax.
>
> Light inside paper is expensive the honest way. Find the cheap way to get light through the paper, and measure frame times before you commit.
>
> Make it look designed, not procedural-generic: a limited palette, a clear focal point, composition, and variation with a reason. Build every shape from rules in code, each sheet one outline that could really be cut.
>
> Give every depth plane some motion with a reason: slim swallows (forked tails, long swept wings, not ducks) crossing the sun, chimney smoke as vellum puffs, a little train with lit windows running between the layers, a windmill, windows lighting one by one, a swaying lantern. Paper should move like paper: on pins, in slots or on wires, never floating freely, and the moving pieces shouldn't multiply lights. Don't leave the bottom of the frame a dark sill: put a moonlit stream under the bridge arches with a moving glint and reeds in front. Give the last seconds an event, such as fireflies rising at night. Make the night a deep blue, not lavender, with light colour rather than a grade.
>
> 1. Iterate on full-quality 1920 × 1080 stills and judge them as a viewer would before rendering any motion.
> 2. The film: 1920 × 1080, 24 fps, about 15 to 30 seconds, with adaptive sampling off so glow and paper grain don't crawl.
> 3. Sound: synthesise it in NumPy, timed to the picture's own events. Give every note a real release so nothing clicks, and mix in a light convolution reverb. Measure the result for clipping and clicks, and check the click detector by injecting test clicks.
> 4. Watch the finished film end to end and on a contact sheet at four frames a second before you call it done.

## Render a still

Install vork and activate a Python environment as described in [getting started](../../../docs/getting-started.md). Run
these commands from the repository root. `gen.py` calls `vork std extrude` to cut the sheets, so vork must be on your
`PATH`.

```sh
python -m pip install numpy scipy pillow shapely
example=examples/stylized/evening-in-the-valley
cd "$example"
python scene/gen.py
mkdir -p renders
vork render generated/film.json --profile std/path --set samples=512 --at 13 --out renders/moonrise.png
```

`renders/moonrise.png` is frame 312 of the film, the poster. `gen.py` takes about ten seconds on a CPU and writes
`generated/`: `film.json`, the cut sheets and pieces as buffers in `geo/`, and the paper textures in `tex/`. Any time
from 0 to 20 seconds works. For a quick look, add `--set resolution=960x540 --set samples=32`.

The same moment can be built as a still scene through a different camera, for close-ups of the stack:

```sh
python scene/gen.py bridge --t 18.2 --shot bridge
vork render generated/bridge.json --profile std/path --set samples=512 --out renders/bridge.png
```

The cameras are `front` (the film's), `macro`, `train`, `mill`, `bridge` and `oblique`. For a two-second check of
composition and timing without a GPU, `python scene/preview2d.py renders/sheet.png 3 10 13 18.6` draws each sheet and
piece as a flat tone by depth.

## Render the film

The film is one shot of 480 frames.

```sh
vork render generated/film.json --profile std/path --set samples=512 --out renders/frames/
python scene/sound.py renders/sound.wav
python scene/encode.py
```

`encode.py` needs FFmpeg with libx264 and writes `renders/evening-in-the-valley.mp4`. It adds no grade and no fade: the
colour is in the frames, and the sound fades in and out on its own. The frames took about 5.2 GPU-hours of rendering, as twelve
chunks of 40 frames in parallel. To split the work, add `--frame-start` and `--frame-end`; each machine needs only
`generated/`.

`sound.py` synthesises the sound in NumPy and SciPy from the same motion code as the picture, so every sound sits on
the event that makes it: the wind, swallow wings and twitter, a creak each time a sail passes, the train's whistle,
chuffs and rail joints panned with it, the stream, a music-box note as the lamp, the lantern and each group of windows
light, the church bell, crickets and an owl at night, and a celesta note as each firefly first glows. Every sound ends
on a soft release, and a small convolution room is mixed in low. The master peaks at −3 dBFS.

## How it is built

| Source | Role |
| --- | --- |
| [layers.py](scene/layers.py), [shapes.py](scene/shapes.py) | The eight sheets, front to back, and the stream sheet with its ripple and moon-path slits, each one connected outline with holes, built with Shapely from a vocabulary of spruces, round and branching trees, ridges, gabled houses, the church, the fence and the bridge arches. |
| [pieces.py](scene/pieces.py) | The moving pieces, each in the frame of its pin or slot: windmill sails and tower, train, smoke puffs, swallow bodies and wings, clouds, the glint wheel, the twig and its lantern. |
| [motion.py](scene/motion.py) | Where every piece is at each clip time, and the clip-to-evening clock. The picture, the 2D preview and the sound all read it. |
| [gen.py](scene/gen.py) | Extrudes the shapes with `vork std extrude`, keeps each sheet's front face and cut edges as one thin-walled surface, and builds the scene: paper and card materials, the shadow box, the lights in the air gaps, the glowing cards, the lighting as a function of evening time sampled into tracks, the poses keyed every frame, and the camera. Its `LOOK` table holds the gains and card tones; `--set key=value` overrides one. |
| [paper_tex.py](scene/paper_tex.py) | Tileable paper textures from NumPy noise: fibres and tooth as a normal map, a warm albedo with faint flecks, and formation clouds that vary how much light passes through. |
| [sound.py](scene/sound.py) | The soundtrack described above. |
| [preview2d.py](scene/preview2d.py) | The flat-tone composition and timing preview. |
| [encode.py](scene/encode.py) | Joins the frames and the sound. |

To change the evening, edit `state()` in `gen.py`: it maps evening time (0 golden hour, 1 blue hour, 2 night) to every
light's colour and energy, the sun and moon positions and the switch-on times. The village, hills and trees are in
`layers.py`, the timing of every moving piece in `motion.py`. Run `python scene/gen.py --rebuild` after changing a shape.

| Setting | Value |
| --- | --- |
| Render | std/path, 512 samples with adaptive sampling off (the scene declares an unused AOV), denoised |
| View | vork's AgX with the Punchy look, exposure 0.2; no other grade |
| Lighting | twelve area lights, all in the air gaps or out of frame; every other glow is an emissive card |
| Hardware | NVIDIA L4, driver 620.70.06 |
| Time per frame | 39 to 42 s, night frames dearer, mean 40.9 s |
| Encoding | H.264 CRF 14 with AAC 192 kb/s for the master; the gallery clip is a 1280 × 720 two-pass re-encode at 3.9 Mb/s with AAC 160 kb/s |

The film was rendered on a development build. Checked on vork 0.7.0: `gen.py` writes byte for byte the scene the film was
rendered from, and frames 72, 312 and 444, rendered at the film's settings on an NVIDIA L4, match the film's frames within
sampling noise, with no warnings and no invalid pixels.

Exact render settings, per-frame times and the check's figures are in the [manifest](example.json). See the
[credits](CREDITS.md).
