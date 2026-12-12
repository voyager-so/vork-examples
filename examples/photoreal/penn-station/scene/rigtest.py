import json, numpy as np
from pathlib import Path
from crowd import crowd

root = Path("generated/rigtest")
root.mkdir(exist_ok=True)
file = (root / "test.bin").open("wb")


def buf(a, t):
    rec = dict(type=t, count=len(a), file="test.bin", offset=file.tell())
    np.asarray(a, "<u4" if t.startswith("u") else "<f4").tofile(file)
    return rec


geo = {}
nodes = []
mats = {}
images = {}
tracks = []


def animate(k, f, v):
    tracks.append(dict(path=["nodes", k, f], keys=v))


crowd(root, buf, geo, nodes, mats, images, animate, True)
nodes.extend(
    [
        dict(name="cam", type="camera", translation=[0, 1.5, 7], target=[0, 1, 0]),
        dict(name="sky", type="light", shape="environment", energy=0.8),
        dict(name="key", type="light", shape="sun", rotation=[-0.38, 0.2, 0, 0.902], energy=3),
    ]
)
file.close()
(root / "test.json").write_text(
    json.dumps(
        dict(
            version=2,
            render=dict(resolution=[1280, 720], fps=24, duration=20),
            images=images,
            geometry=geo,
            nodes=nodes,
            materials=mats,
            animation=[dict(tracks=tracks)],
        )
    )
)
