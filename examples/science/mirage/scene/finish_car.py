"""Apply glTF panel clearcoat and window transmission to the MMC Works source GLB."""

import json
import struct
import sys
from copy import deepcopy
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
data = src.read_bytes()
end = 20 + struct.unpack_from("<I", data, 12)[0]
asset = json.loads(data[20:end])
# The atlas also covers lamps and trim. Give only painted panels a new finish.

body = next(m for m in asset["materials"] if m["name"] == "car-body")
paint = deepcopy(body)
paint["name"] = "Vermilion enamel"
pbr = paint["pbrMetallicRoughness"]
pbr.pop("baseColorTexture", None)
pbr.update(
    baseColorFactor=[0.69, 0.019, 0.011, 1], roughnessFactor=0.32, metallicFactor=0.6
)
paint["extensions"] = {
    "KHR_materials_clearcoat": {"clearcoatFactor": 1, "clearcoatRoughnessFactor": 0.095}
}
paint_index = len(asset["materials"])
asset["materials"].append(paint)
for node in asset["nodes"]:
    name = node.get("name", "").lower()
    if "mesh" in node and name.startswith(
        ("body_", "hood_", "door.", "front-bumper_", "rear-bumper_", "trunk")
    ):
        for prim in asset["meshes"][node["mesh"]]["primitives"]:
            if asset["materials"][prim["material"]]["name"] == "car-body":
                prim["material"] = paint_index
for mat in asset["materials"]:
    if mat["name"].startswith("Glass_ext"):
        mat.update(alphaMode="BLEND")
        mat.setdefault("extensions", {})["KHR_materials_transmission"] = {
            "transmissionFactor": 1.0
        }
        mat["pbrMetallicRoughness"].update(
            baseColorFactor=[0.98, 0.995, 0.99, 0.64],
            roughnessFactor=0.012,
            metallicFactor=0,
        )
# Sunlit seat backs give the glazing a visible interior reference.
seat = deepcopy(next(m for m in asset["materials"] if m["name"] == "interior"))
seat["name"] = "Sand cloth"
seat["pbrMetallicRoughness"] = {
    "baseColorFactor": [0.42, 0.31, 0.20, 1],
    "metallicFactor": 0,
    "roughnessFactor": 0.88,
}
for node in asset["nodes"]:
    if "mesh" in node and node["name"].startswith("seat-"):
        for primitive in asset["meshes"][node["mesh"]]["primitives"]:
            primitive["material"] = len(asset["materials"])
asset["materials"].append(seat)
asset["extensionsUsed"] = sorted(
    set(asset.get("extensionsUsed", []))
    | {"KHR_materials_clearcoat", "KHR_materials_transmission"}
)
chunk = json.dumps(asset, separators=(",", ":")).encode()
chunk += b" " * (-len(chunk) % 4)
dst.write_bytes(
    struct.pack(
        "<4sIIII", b"glTF", 2, 20 + len(chunk) + len(data) - end, len(chunk), 0x4E4F534A
    )
    + chunk
    + data[end:]
)
