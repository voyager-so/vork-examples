"""Fast 2D check of composition and motion: each sheet and piece filled with a tone by depth (front dark, back
light), pieces posed by motion.py at clip time t.

  python scene/preview2d.py OUT.png T [T ...]     several times -> a contact sheet
"""
import sys
import pickle
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import MultiPolygon, Polygon
from shapely import affinity
import layers as L
import pieces as P
import motion as M

W, H = 960, 540
CACHE = Path(__file__).resolve().parent.parent / "generated" / "preview-sheets.pkl"


def to_px(x, y):
    return ((x + L.OPEN_W / 2) / L.OPEN_W * W, (L.OPEN_H / 2 - y) / L.OPEN_H * H)


def mask_of(g):
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    polys = g.geoms if hasattr(g, "geoms") else [g]
    for q in polys:
        if q.is_empty or not hasattr(q, "exterior"):
            continue
        md.polygon([to_px(*c) for c in q.exterior.coords], fill=255)
        for r in q.interiors:
            md.polygon([to_px(*c) for c in r.coords], fill=0)
    return mask


def posed(g, pose):
    x, y, z, a, turn, s = pose
    g = affinity.scale(g, s * abs(np.cos(turn)) + 1e-6, s, origin=(0, 0))
    g = affinity.rotate(g, a, origin=(0, 0), use_radians=True)
    return affinity.translate(g, x, y)


def load_sheets():
    if CACHE.exists() and CACHE.stat().st_mtime > max(Path(f).stat().st_mtime for f in (L.__file__, P.__file__, Path(L.__file__).parent / "shapes.py")):
        return pickle.loads(CACHE.read_bytes())
    s = L.build_all()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(s))
    return s


def tone_for_z(z):
    tones = [(20, 18, 30), (50, 46, 66), (74, 68, 92), (102, 92, 118), (135, 118, 140), (168, 145, 160), (200, 172, 170), (232, 205, 185)]
    k = int(np.argmin([abs(z - zz) for zz in L.Z]))
    return tones[k]


def frame(t, sheets, kit):
    img = Image.new("RGB", (W, H), (250, 230, 200))
    items = [(L.Z[k], g, tone_for_z(L.Z[k])) for k, (g, m) in enumerate(sheets)]
    meta3, meta4 = sheets[3][1], sheets[4][1]
    items.append((L.Z[4] + 0.003, posed(kit["sails"], (*meta4["hub"], L.Z[4] + 0.003, M.mill_angle(t), 0, 1)), (60, 50, 70)))
    items.append((L.Z[1] - 0.0045, posed(kit["train"], M.train_pose(t)), (25, 22, 30)))
    for p in M.train_puff_poses(t, kit["funnel"]):
        items.append((p[2], posed(kit["puff_s"], p), (150, 140, 150)))
    chim = [meta3["chimneys"][i] for i in CHIMNEYS]
    for ps in M.chimney_poses(t, chim):
        for p in ps:
            items.append((p[2], posed(kit["puff"], p), (190, 170, 175)))
    for (pose, wing), s in zip(M.bird_poses(t), [b[2] for b in M.BIRDS]):
        x, y, z, a, turn, sc = pose
        items.append((z, posed(kit["bird"], pose), (40, 36, 50)))
        wp = (x, y, z, a + wing, 0, sc)
        items.append((z + 0.0005, posed(kit["wing"], wp), (40, 36, 50)))
    for c, pose in zip(kit["clouds"], M.cloud_poses(t)):
        items.append((pose[2], posed(c, pose), (215, 190, 180)))
    items.append((L.Z_STREAM, kit["stream"], (150, 160, 190)))
    items.append((L.Z_STREAM - 0.0018, posed(kit["glint"], (L.GLINT_X, L.GLINT_HUB, 0, M.glint_angle(t), 0, 1)), (255, 255, 255)))
    for k in range(len(M.FIREFLIES)):
        p = M.firefly_pose(t, k)
        if p[5] > 0.05:
            items.append((p[2], posed(kit["ff"], p), (220, 255, 80)))
    items.append((-0.0016, posed(kit["twig"], M.twig_pose(t)), (20, 18, 30)))
    items.append((-0.0034, posed(kit["lantern"], M.lantern_pose(t)), (20, 18, 30)))
    for z, g, tone in sorted(items, key=lambda it: it[0]):
        img.paste(Image.new("RGB", (W, H), tone), (0, 0), mask_of(g))
    d = ImageDraw.Draw(img)
    d.text((6, 4), f"t={t:.2f}s ev={M.evening(t):.2f}", fill=(255, 255, 255))
    return img


CHIMNEYS = (2, 3)


def make_kit():
    rng = np.random.default_rng(5)
    kit = {}
    kit["sails"], _ = P.mill_sails(0.026)
    kit["train"], tm = P.train()
    kit["funnel"] = tm["funnel"]
    kit["puff"], _ = P.puff(0.0085, rng)
    kit["puff_s"], _ = P.puff(0.0065, rng)
    kit["bird"] = P.bird_body()
    kit["wing"] = P.bird_wing()
    kit["clouds"] = [P.cloud(w, h, np.random.default_rng(20 + i))[0] for i, (x, y, w, h, v, dz) in enumerate(M.CLOUDS)]
    kit["twig"], _ = P.twig()
    kit["stream"], _ = L.stream_sheet(np.random.default_rng(808))
    kit["glint"], _ = P.glint_wheel(0.054, 0.081, np.random.default_rng(90))
    from shapely.geometry import Point
    kit["ff"] = Point(0, 0).buffer(0.0013, 12)
    kit["lantern"], _ = P.lantern()
    return kit


if __name__ == "__main__":
    out = sys.argv[1]
    ts = [float(a) for a in sys.argv[2:]] or [0.0]
    sheets = load_sheets()
    kit = make_kit()
    frames = [frame(t, sheets, kit) for t in ts]
    if len(frames) == 1:
        frames[0].save(out)
    else:
        cols = 4
        sw, sh = W // 2, H // 2
        rows = (len(frames) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * sw, rows * sh))
        for i, f in enumerate(frames):
            sheet.paste(f.resize((sw, sh), Image.LANCZOS), ((i % cols) * sw, (i // cols) * sh))
        sheet.save(out)
    print("wrote", out)
