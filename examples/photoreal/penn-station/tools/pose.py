"""Orthographic bind/weight diagnostic. Only used to check elbows and foot placement."""

import json, numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from pathlib import Path

root = Path("generated/rigtest")
d = json.load(open(root / "test.json"))
b = (root / "test.bin").read_bytes()


def arr(rec):
    t = rec["type"]
    n = dict(f32=1, u32=1, vec4=4, vec3=3, vec2=2, mat4=16, uvec4=4)[t]
    return np.frombuffer(
        b, "<u4" if t.startswith("u") else "<f4", rec["count"] * n, rec["offset"]
    ).reshape(-1, n)


T = {
    (t["path"][1], t["path"][2]): arr(t["keys"]["values"])[5]
    for t in d["animation"][0]["tracks"]
    if isinstance(t["keys"], dict)
}
world = {}


def build(n, p):
    key = n["name"]
    a = np.eye(4)
    a[:3, :3] = Rotation.from_quat(T.get((key, "rotation"), n.get("rotation", [0, 0, 0, 1]))).as_matrix()
    a[:3, 3] = T.get((key, "translation"), n.get("translation", [0, 0, 0]))
    world[key] = p @ a
    for c in n.get("children", []):
        build(c, p @ a)


for n in d["nodes"]:
    build(n, np.eye(4))
img = Image.new("RGB", (960, 520), "#b0b0b0")
draw = ImageDraw.Draw(img)
for i, node in enumerate(n for n in d["nodes"] if n["type"] == "mesh"):
    k = node["geometry"]
    g = d["geometry"][k]
    a = {key: arr(rec) for key, rec in g["attributes"].items()}
    bind = arr(node["skin"]["inverse_bind_matrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    skin = np.array([world[j] for j in node["skin"]["joints"]]) @ bind
    P = np.column_stack([a["POSITION"], np.ones(len(a["POSITION"]))])
    V = np.einsum("vj,vjab,vb->va", a["WEIGHTS_0"], skin[a["JOINTS_0"]], P)
    V[:, 0] = (V[:, 0] - node.get("translation", [0])[0]) * 130 + 480
    V[:, 1] = 250 + (i // 6) * 260 - 130 * V[:, 1]
    F = arr(g["indices"]).reshape(-1, 3)
    uv = a["TEXCOORD_0"][F].mean(1)
    tex = np.array(Image.open(root / (k + ".jpg")))
    col = tex[(uv[:, 1] * 1536).astype(int) % 1536, (uv[:, 0] * 1024).astype(int) % 1024]
    for j in np.argsort(V[F, 2].mean(1)):
        draw.polygon(V[F[j], :2].ravel().tolist(), fill=tuple(col[j]))
img.save("generated/pose.jpg", quality=95)
