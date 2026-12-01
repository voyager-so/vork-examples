# Add an example

Create `examples/<category>/<slug>/`. Choose `photoreal`, `stylized`, `science` or `motion-graphics`. Create a category's directory with its first example. Give the example a short kebab-case slug unique across the collection.

```text
examples/photoreal/critter-cam/
  README.md
  example.json
  CREDITS.md
  media/           poster.jpg or poster.png, share-size video and selected stills
  scene/           generator, conversion scripts and small authored scenes
    shaders/       custom Slang sources, when used
  assets/          verified original files, downloaded on demand
  generated/       complete render input, rebuilt locally
  renders/         local pictures and video
```

Lead the README with the poster and a link to the full still or video. Describe what happens, how to change the scene, dependencies, exact fetch/generate/render commands and where output lands. Give measured timings, settings and hardware. State whether a look was graded during encoding. Publish the source of the gallery pictures and keep a reduced-sample compatibility check separate. Use PNG for posters and stills when it preserves the original colours and gives smaller files. Aim for each shared clip around 10 MB or smaller. Keep the original encode when preserving the supplied picture requires it, and give the file size next to the video link.

Paths in the manifest use forward slashes. Render scene paths are relative to the example directory. Within a generated scene, refer to files relative to that scene. Copy custom shader sources into the generated tree if the scene needs them there. A prepared tree should render after copying it to another machine. Do not rely on an earlier example, a global asset library or hand-prepared binaries.

## example.json

Use [the complete Critter cam manifest](../examples/photoreal/critter-cam/example.json) as a starting point.

| Field | Meaning |
| --- | --- |
| `title`, `slug`, `category`, `tags` | Display name, unique folder name, category folder and an array of technique or subject strings. |
| `resolution`, `fps`, `frames` | Final [width, height] in pixels, frame rate and total frame count. Use one frame for a still. Frame indices start at zero. |
| `render.scene`, `render.profile`, `render.samples` | Render entry point, exact profile and final samples per pixel where applicable. |
| `render.seed`, `render.denoise`, `render.shutter_frames`, `render.encode_filter` | Random seed, denoiser, shutter duration in output frames and any final encode filter. Omit inapplicable settings. |
| `render.timing` | GPU, driver, backend, measured mean or median seconds per frame, inclusive frame range and, when relevant, frames per batch and range of batch means. |
| `verification` | A separate check can record its GPU, driver, resolution, samples and elapsed seconds. Use `frame_range` for a contiguous inclusive range or `frames` for individual frame indices. Use `verification.shot` to identify one checked shot, or `verification.shots` for several, each with its own shot ID, frame selection and elapsed seconds. |
| `assets` | Array of original art downloads, one per object. Use an empty array when the example uses no external art assets. |
| `inputs` | Optional array of build inputs such as fonts, software fixtures and recorded simulation data. Each has `id`, `file`, `url`, `sha256` and `bytes` and uses the same fetcher as `assets`. Describe their origin and any applicable licence in the example README. |

### Multiple shots

Keep shots that share a generator or world in one example. Keep the example poster as the collection thumbnail and link each clip and still in the example README.

List shots in playback order in the `shots` array. Give each shot a unique `id`, a `title`, a `frames` count starting at frame zero and a `media.poster` path. Put common settings in the top-level fields and shot-specific settings in each shot, including its `render.scene` and `render.timing`.

For individual clips, set each shot’s `media.clip` and use the sum of shot frames as top-level `frames`. See the [Ocean manifest](../examples/photoreal/ocean/example.json). For one edited clip, set top-level `media.clip` and give the edited frame count after overlaps or trims. See the [Macro insects manifest](../examples/photoreal/macro-insects/example.json). The generated index includes the declared media.

### Assets

Each asset has a unique string `id`, a local relative `file`, an exact `url`, lowercase hex `sha256` and integer `bytes`. Record `license`, `creator`, `source` (original work's page) and `attribution`. Add `modifications` for changes made during preparation. Use `CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0` or `fal-generated` with a commercial-output `terms_url`. Use `CC-BY` with a `license_url` when the publisher explicitly lists CC BY without a version. For ZIP inputs add `unpack_to` relative to the asset root. See [assets and credits](assets.md).

When an upstream ZIP contains loose files, give each required file a `zip_member` and pin its own size and hash. For a whole ZIP with `unpack_to`, pin the archive itself.

For a multi-file work, repeat the credit and modification fields on its component files. The index builder prints matching credit lines once. Store exact object lengths and hashes from the original downloads. Measure the scene that produced the gallery media. Label an estimate or an unmeasured field explicitly.

## Before sharing

1. Reproduce the scene from a fresh clone with the documented commands. Open the rendered still or sequence frames.
2. Add the technique and its example link to [techniques.md](techniques.md).
3. Run `python3 tools/build_index.py` from the root. Commit `index.json`, the updated README gallery and generated `CREDITS.md` alongside the example. The index contains slug, title, category, tags and the root-relative poster path, plus shot media when present.
4. Check the Git file list. Only authoring sources and share-size media belong in the example. Downloads, converted textures, baked meshes and full frames belong in the ignored directories above.
