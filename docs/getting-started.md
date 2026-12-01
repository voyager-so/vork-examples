# Render your first frame

You need Git, Python 3.10 or newer, and a GPU supported by vork. The commands below use a POSIX shell. On Apple Silicon, use macOS 15 or newer. On Linux, use a working Vulkan driver.

## Install vork

The release installer puts vork and its tools together. These commands install it on Apple Silicon or x86-64 Linux.

```sh
curl -fL https://github.com/voyager-so/vork/releases/latest/download/install.sh -o vork-install.sh
sh vork-install.sh
export PATH="$HOME/.local/bin:$PATH"
vork --version
vork setup
```

Check the adapter reported by setup. For a source build, follow the [vork build guide](https://github.com/voyager-so/vork/blob/main/docs/BUILD.md).

## Clone and fetch the tree climb

Clone your fork if you plan to edit it. The commands below use the original collection.

```sh
git clone https://github.com/voyager-so/vork-examples.git
cd vork-examples
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy pillow
example=examples/photoreal/critter-cam
python tools/fetch_assets.py "$example"
cd "$example"
```

The download is 2.00 GB. Allow several more GB for prepared geometry, textures and final frames. If a transfer stops, run the fetch command again.

## Generate and render

```sh
python scene/prep.py
python scene/gen.py
mkdir -p renders
vork render generated/scene.json --profile std/path --at 8.25 --set resolution=480x270 --set samples=4 --out renders/climb.png
```

Open `renders/climb.png`. The camera is partway up the oak and points into the canopy. The first render may spend several minutes preparing shaders. Edit the camera path in `scene/gen.py`, run the generator again and repeat the last command. Preparation is needed again only when the input files or their conversion changes.

See the [example README](../examples/photoreal/critter-cam/README.md) for the full sequence and its display grade.
