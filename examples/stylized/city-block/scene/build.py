"""Build generated/, the complete render input, from the sources and the fetched assets.

    python scene/build.py                                       # with the recorded take from assets/
    python scene/build.py --take T.vtake --published T.json     # with a take you simulated yourself

Steps:
  1. block.py lays out the set and 1,533 rigid bodies; `vork sim rigid` expands them into a simulation
     scene, written as generated/live.json. This is the scene `vork take publish` simulates.
  2. The simulation is taken out of that scene and every pieces node is bound to the take file, played
     at 0.28x; look.py sets the look, lights and cameras. The result is generated/scene.json.
  3. The shaders, the render profile, the textures and the take are copied beside the scenes, so
     generated/ renders on its own.

Needs vork on PATH. Takes a few seconds.
"""
import argparse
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
# The generation `vork take publish` printed for the recorded take.
GENERATION = "571c329e12ae1fed42d001487e41f22c"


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--take", default=os.path.join(ASSETS, TAKE), help="a .vtake from `vork take publish`")
    ap.add_argument("--published", help="the JSON `vork take publish` printed for --take (it holds the generation)")
    args = ap.parse_args()
    generation = GENERATION
    if args.published:
        with open(args.published, encoding="utf-8") as f:
            generation = json.load(f)["generation"]
    elif os.path.abspath(args.take) != os.path.join(ASSETS, TAKE):
        sys.exit("--take needs --published, the JSON `vork take publish` printed for it")
    take = os.path.abspath(args.take)

    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    shutil.copytree(os.path.join(HERE, "shaders"), os.path.join(OUT, "shaders"))
    shutil.copytree(os.path.join(HERE, "profiles"), os.path.join(OUT, "profiles"))
    os.makedirs(os.path.join(OUT, "tex"))
    for image in block.TEXTURES:
        place(os.path.join(ASSETS, "tex", image), os.path.join(OUT, "tex", image))
    place(take, os.path.join(OUT, TAKE))

    live, meta = simulation_scene()
    with open(os.path.join(OUT, "live.json"), "w", encoding="utf-8") as f:
        json.dump(live, f)
    print(vork("check", "live.json", "--profile", "profiles/delivery.json").strip())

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
