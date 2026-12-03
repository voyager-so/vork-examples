"""Build both shots into generated/:   python scene/gen.py

generated/market.json is the square from above (the film's frames 0-191) and generated/tower.json the view past the
clock tower (frames 192-527).  Both run on one 22-second clock and share generated/town.bin; the Slang programs and
the AgX table are copied beside them.  Needs vork on PATH (the sky colours come from `vork std sky`)."""
import json, os, shutil
import timeline as TL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "generated")


def market_from(tower, out):
    """The same time-lapse through the market camera: drop the tower camera's move and key the market camera's."""
    c = TL.CAMS["market"]
    sc = json.load(open(tower))
    tr = sc["animation"][0]["tracks"]
    tr[:] = [t for t in tr if t["path"][:2] not in (["nodes", "cam"], ["nodes", "cam_aim"], ["nodes", "focus_pt"])]
    for n in sc["nodes"]:
        if n["name"] == "cam":
            n["translation"] = c["keys"][0][1]
            n["material"]["inputs"].update({"lens": c["lens"], "aperture_fstop": c["fstop"], "tilt": c.get("tilt", 0.0)})
        if n["name"] == "cam_aim":
            n["translation"] = c["keys"][0][2]
        if n["name"] == "focus_pt":
            n["translation"] = c.get("focus_at", c["keys"][0][2])
    tr.append({"path": ["nodes", "cam", "translation"], "interpolation": "CUBICSPLINE", "keys": [[t, p] for t, p, _ in c["keys"]]})
    tr.append({"path": ["nodes", "cam_aim", "translation"], "interpolation": "CUBICSPLINE", "keys": [[t, a] for t, _, a in c["keys"]]})
    json.dump(sc, open(out, "w"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tower = os.path.join(OUT, "tower.json")
    sc, T = TL.build(tower, "tower")
    market_from(tower, os.path.join(OUT, "market.json"))
    for f in sorted(os.listdir(os.path.join(HERE, "shaders"))):
        shutil.copy(os.path.join(HERE, "shaders", f), OUT)
    shutil.copy(os.path.join(HERE, "lut", "agx.exr"), OUT)
    print("generated/tower.json, generated/market.json:", T.stats, "triangles", T.ntri)
