"""Build generated/, the complete render input, from the sources and the fetched assets.

    python scene/build.py

Steps:
  1. block.py lays out the set and 1,533 rigid bodies; `vork sim rigid` expands them into a simulation
     scene, written as generated/live.json. This is the scene `vork take publish` simulates.
  2. `vork take publish` simulates live.json and writes the take, generated/city-block.vtake (270 MB, about
     8 minutes on an NVIDIA L4). A rebuild keeps the take while live.json is unchanged.
  3. The simulation is taken out of that scene and every pieces node is bound to the take file, played
     at 0.28x; look.py sets the look, lights and cameras. The result is generated/scene.json.
  4. The shaders, the render profile and the textures are copied beside the scenes, so generated/ renders
     on its own.

Needs vork on PATH.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")
OUT = os.path.join(ROOT, "generated")
sys.path.insert(0, HERE)

import block  # noqa: E402
import look  # noqa: E402

TAKE = "city-block.vtake"
# What `vork take publish` printed for the take, plus the SHA-256 of the live.json it simulated.
PUBLISHED = "city-block.take.json"


def vork(*args):
    p = subprocess.run(["vork", *args], cwd=OUT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"vork {' '.join(args)} failed:\n{p.stdout}{p.stderr}")
    return p.stdout


def place(src, dst):
    """Hard-link a large file when it is on the same disk, otherwise copy it."""
    if not os.path.isfile(src):
        sys.exit(f"missing {src}; run tools/fetch_assets.py for this example first")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def simulation_scene():
    """Lay out the block, expand it with `vork sim rigid`, and give each window and neon material the
    rest positions of its own bodies."""
    b = block.Block()
    scene = b.build_all()
    print(f"{len(b.bodies)} rigid bodies, {len(b.colliders)} colliders, {len(b.geometries)} geometries")
    with open(os.path.join(OUT, "rigid-request.json"), "w", encoding="utf-8") as f:
        json.dump(b.request(scene), f)
    vork("sim", "rigid", "rigid-request.json", "--output", "rigid.json")
    with open(os.path.join(OUT, "rigid.json"), encoding="utf-8") as f:
        reply = json.load(f)
    os.remove(os.path.join(OUT, "rigid-request.json"))
    os.remove(os.path.join(OUT, "rigid.json"))  # its buffers stay, as rigid.json.buffers.<hash>.bin

    live = reply["scene"]
    pieces = reply["result"]["added"]["pieces"]
    rest = [body["translation"] for body in b.bodies]
    nodes = {n["name"]: n for n in live["nodes"] if "name" in n}
    filled = set()
    for pc in pieces:
        material = nodes[pc["node"]]["materials"][0]
        buffer = f"init_pos_{material}"
        if buffer in live["buffers"]:
            if buffer in filled:
                sys.exit(f"{material} is on two pieces nodes; give each window or neon geometry its own material")
            filled.add(buffer)
            live["buffers"][buffer] = {"type": "vec3", "data": [rest[i] for i in pc["id"]]}

    meta = {
        "pieces": pieces,
        "body_tags": b.body_tags,
        "body_masses": [body["mass"] for body in b.bodies],
        "body_init_pos": rest,
        "sim_duration": block.SIM_DURATION,
        "playback_speed": block.PLAYBACK_SPEED,
        "fps": block.FPS,
        "dt": block.SIM_DT,
        "gravity_y": block.GRAVITY_Y,
    }
    return live, meta


def playback_scene(live, generation):
    """The simulation scene with its solver removed and every pieces node reading the take."""
    sc = json.loads(json.dumps(live))
    sc.pop("simulation", None)
    programs = {k for k, v in sc.get("programs", {}).items() if v.get("schedule") == "simulation"}
    for k in programs:
        sc["programs"].pop(k)
    for k in [k for k, v in sc["materials"].items() if v.get("program") in programs]:
        sc["materials"].pop(k)
    bound = 0
    for n in sc["nodes"]:
        inst = n.get("instances")
        if inst is not None and n.get("name", "").startswith("cb_pieces_"):
            inst["take"] = TAKE
            inst["generation"] = generation
            inst["output"] = n["name"]
            n["time"] = {"speed": block.PLAYBACK_SPEED}
            bound += 1
    sc["render"]["duration"] = round(sc["render"]["duration"] / block.PLAYBACK_SPEED, 3)
    print(f"bound {bound} pieces nodes to {TAKE}, generation {generation}")
    return sc


def publish(live_sha):
    """Simulate live.json into the take unless the kept take was made from the same live.json."""
    path = os.path.join(OUT, PUBLISHED)
    if os.path.isfile(path) and os.path.isfile(os.path.join(OUT, TAKE)):
        with open(path, encoding="utf-8") as f:
            published = json.load(f)
        if published.get("live_sha256") == live_sha:
            print(f"kept {TAKE}, generation {published['generation']}")
            return published["generation"]
    print(f"simulating the take with vork take publish (about 8 minutes on an NVIDIA L4)")
    published = json.loads(vork("take", "publish", "live.json", "--output", TAKE))
    published["live_sha256"] = live_sha
    with open(path, "w", encoding="utf-8") as f:
        json.dump(published, f, indent=2)
    return published["generation"]


def main():
    # Rebuild generated/ from scratch but keep the take: it costs minutes of GPU and only changes with live.json.
    keep = OUT + ".keep"
    shutil.rmtree(keep, ignore_errors=True)
    os.makedirs(keep)
    for name in (TAKE, PUBLISHED):
        if os.path.isfile(os.path.join(OUT, name)):
            os.replace(os.path.join(OUT, name), os.path.join(keep, name))
    shutil.rmtree(OUT, ignore_errors=True)
    os.replace(keep, OUT)
    shutil.copytree(os.path.join(HERE, "shaders"), os.path.join(OUT, "shaders"))
    shutil.copytree(os.path.join(HERE, "profiles"), os.path.join(OUT, "profiles"))
    os.makedirs(os.path.join(OUT, "tex"))
    for image in block.TEXTURES:
        place(os.path.join(ASSETS, "tex", image), os.path.join(OUT, "tex", image))

    live, meta = simulation_scene()
    with open(os.path.join(OUT, "live.json"), "w", encoding="utf-8") as f:
        json.dump(live, f)
    print(vork("check", "live.json", "--profile", "profiles/delivery.json").strip())
    with open(os.path.join(OUT, "live.json"), "rb") as f:
        live_sha = hashlib.sha256(f.read()).hexdigest()
    generation = publish(live_sha)

    scene = playback_scene(live, generation)
    meta["camera_metrics"] = look.apply(scene)
    meta["duration"] = look.DURATION
    meta["cuts"] = look.CUTS
    with open(os.path.join(OUT, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(vork("check", "scene.json", "--profile", "profiles/delivery.json").strip())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
