# Assets and credits

The repository carries scripts, a poster, stills and a small video. Original meshes, texture maps and HDR images are large and often have their own licences. Each example declares exactly which files it reads. You can fork the code without copying the entire asset library.

Run the fetcher from the repository root.

```sh
python3 tools/fetch_assets.py examples/photoreal/critter-cam
```

The fetcher reads `example.json` and places each object at `assets/<file>` inside the example. Downloads use HTTPS links to the original providers or the [examples asset release](https://github.com/voyager-so/vork-examples/releases/tag/assets-v1). Each file must match both its byte count and SHA-256 before it replaces a local copy. A rerun checks existing files and downloads missing or damaged ones. If a checksum keeps failing, check the original object and its provenance before changing the manifest.

Use one manifest entry per file that the example needs. For a loose glTF model that means the .gltf, its buffers, image files and any separate opacity map the generator reads. Preserve the relative layout required by the model. For a ZIP, give the archive its own `file` and an `unpack_to` directory. The fetcher verifies the ZIP and extracts its members there, preserving subdirectories. Give each archive a separate destination. If a provider offers a file only in a ZIP, use the ZIP URL and set `zip_member` to the member name. The manifest pins the extracted file. The fetcher downloads that ZIP once per run and extracts the requested members to their declared paths. To change hosts, update the URL and serve the same bytes.

## Adding material

Use CC0, CC BY or a fal-generated model with documented commercial output terms. Record the CC BY version when the publisher specifies it. If the publisher lists CC BY without a version, use the publisher’s licence statement in `license_url`. Record the creator, source page, attribution line and any modifications. For a generated model, include the specific terms URL. Keep the licence of each original asset attached to it.

Rebuild credits with `python3 tools/build_index.py` from the repository root. When you share an image or video, include the applicable credits or link its example's CREDITS.md where viewers can find it. The credits name the creators and link the source and licence for every credited work.

Declare build inputs such as fonts, software fixtures and recorded simulation data in the manifest's optional `inputs` array. The fetcher verifies these downloads alongside the art assets and writes them under `assets/`. Document their provenance and licences in the example README. List the exact upstream font downloads and bake the lettering or label art so the prepared scene can render without the fonts.

Conversion belongs in the example. Write processed textures, extracted mesh buffers and generated scene files under `generated/`. Keep raw downloads under `assets/` so a second run can rebuild from the same bytes.
