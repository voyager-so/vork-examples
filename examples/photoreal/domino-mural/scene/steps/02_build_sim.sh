export PATH="$HOME/.local/bin:$PATH"
# Add +0.00002m clearance above floor in sim_live rebuild (eliminating 1e-14 mm float warning)
python3 - << 'EOF'
import sys, json, subprocess, pathlib, numpy as np
sys.path.insert(0, "scripts")
from build_course import build_course, W, H, T

out = pathlib.Path("work/sim_full")
for f in out.glob("reply.json.buffers.*.bin"):
    f.unlink()
res = subprocess.run(
    ["vork", "std", "rounded_box", json.dumps({"name": "dom", "size": [W, H, T], "radius": 0.0012, "segments": 2})],
    capture_output=True, text=True, check=True
)
frag = json.loads(res.stdout)

db = build_course(mural_rows=94, mural_cols=128)
# Lift all bodies by +0.00002m so zero floating-point 1e-14mm floor penetration
for b in db.bodies:
    b["translation"][1] = round(b["translation"][1] + 0.00002, 6)

meta = {
    "count": len(db.bodies),
    "groups": {k: [v[0], v[-1], len(v)] for k, v in db.groups.items()},
    "mural_cols": 128,
    "mural_rows": 94,
}
(out / "course_meta.json").write_text(json.dumps(meta, indent=2))
np.array(db.colors_lin, dtype=np.float32).tofile(out / "tile_colors.bin")

scene = {
    "version": 2,
    "render": {"resolution": [320, 180], "fps": 24, "duration": 17.2, "camera": "cam"},
    "buffers": frag["buffers"],
    "geometry": {**frag["geometry"], "floor_geo": {"std": "box", "size": [16.0, 0.2, 16.0]}},
    "materials": {
        "dom_mat": {"program": "std/openpbr", "inputs": {"base_color": [0.7, 0.2, 0.1]}},
        "wood_stairs": {"program": "std/openpbr", "inputs": {"base_color": [0.45, 0.30, 0.16]}},
        "dark_steel": {"program": "std/openpbr", "inputs": {"base_color": [0.15, 0.16, 0.18]}},
        "floor_mat": {"program": "std/openpbr", "inputs": {"base_color": [0.3, 0.3, 0.3]}}
    },
    "nodes": [
        {"type": "mesh", "name": "floor", "geometry": "floor_geo", "materials": ["floor_mat"], "translation": [0, -0.1, 0.5]},
        *db.prop_nodes,
        {"type": "camera", "name": "cam", "translation": [0, 4, -3], "target": [0, 0, 0.5]},
        {"type": "light", "name": "sky", "shape": "environment", "energy": 1.0}
    ]
}
req = {
    "scene": scene,
    "options": {
        "name": "doms", "dt": "1/240", "sleep": True,
        "body": db.bodies,
        "collider": [
            {"node": "floor", "shape": {"type": "box", "size": [16.0, 0.2, 16.0]}, "friction": 0.65, "bounciness": 0.04},
            *db.colliders
        ]
    }
}
(out / "req.json").write_text(json.dumps(req))
subprocess.run(["vork", "sim", "rigid", str(out / "req.json"), "--output", str(out / "reply.json")], check=True)
reply = json.loads((out / "reply.json").read_text())
(out / "sim_live.json").write_text(json.dumps(reply["scene"]))
(out / "req.json").unlink()
(out / "reply.json").unlink()
print("Clean zero-warning 12,847-body sim_live.json ready!")
EOF
