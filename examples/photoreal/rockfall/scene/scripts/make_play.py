#!/usr/bin/env python3
"""Convert a renderable rigid-body producer scene (`scene_live.json`) into a
playback-only scene (`play.json`) referencing a published `.vtake` archive.

Follows `vork help take`:
- Removes `simulation` block
- Removes all programs with schedule == "simulation" and materials that run them
- Sets `take`, `generation`, and `output` on each rigid pieces mesh node's `instances` block
- Keeps render geometry, render materials, and buffers referenced by instances
"""
import json
import sys
from pathlib import Path


def make_play(live_path: Path, publish_json_path: Path, take_rel: str, out_play_path: Path, pieces_result_path: Path = None):
    scene = json.loads(live_path.read_text())
    pub = json.loads(publish_json_path.read_text())
    generation = pub["generation"]

    # Collect producer pieces node names from rigid_result.json or by inspecting instances
    pieces_nodes = set()
    if pieces_result_path and pieces_result_path.exists():
        res = json.loads(pieces_result_path.read_text())
        for p in res.get("added", {}).get("pieces", []):
            pieces_nodes.add(p["node"])

    # Remove simulation block
    scene.pop("simulation", None)

    # Remove simulation-scheduled programs
    sim_progs = set()
    progs = scene.get("programs", {})
    for pname, pdef in list(progs.items()):
        if isinstance(pdef, dict) and pdef.get("schedule") == "simulation":
            sim_progs.add(pname)
            del progs[pname]

    # Remove materials that run simulation-scheduled programs
    mats = scene.get("materials", {})
    for mname, mdef in list(mats.items()):
        if isinstance(mdef, dict) and mdef.get("program") in sim_progs:
            del mats[mname]

    # Bind take, generation, and output on every rigid pieces mesh node
    bound_count = 0
    for node in scene.get("nodes", []):
        if node.get("type") == "mesh" and isinstance(node.get("instances"), dict):
            nname = node.get("name", "")
            if (pieces_nodes and nname in pieces_nodes) or (not pieces_nodes and nname.startswith("rockfall_")):
                inst = node["instances"]
                inst["take"] = take_rel
                inst["generation"] = generation
                inst["output"] = nname
                bound_count += 1

    out_play_path.write_text(json.dumps(scene))
    print(f"OK wrote {out_play_path} (generation={generation}, bound {bound_count} rigid pieces nodes -> {take_rel})")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: make_play.py LIVE.json PUBLISH.json TAKE_REL OUT_PLAY.json [RIGID_RESULT.json]")
        sys.exit(1)
    rp = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    make_play(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), rp)
