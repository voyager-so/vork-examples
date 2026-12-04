"""Debug drawings of flat-fold states (PIL)."""
import numpy as np
from PIL import Image, ImageDraw
from flatfold import apply

FRONT = (205, 70, 55)
BACK = (240, 232, 210)


def draw_state(sheet, state, size=360, scale=150, center=(0, -0.2)):
    label, st = state
    im = Image.new("RGB", (size, size), (60, 60, 70))
    dr = ImageDraw.Draw(im)
    items = []
    for f in sheet.alive():
        anc = sheet.ancestor_in(f.id, st)
        m, z = st[anc]
        det = np.linalg.det(m[:2, :2])
        items.append((z, apply(m, f.poly), det, f.id))
    items.sort(key=lambda t: t[0])
    for z, img, det, fid in items:
        pts = [(size / 2 + scale * (x - center[0]), size / 2 - scale * (y - center[1])) for x, y in img]
        dr.polygon(pts, fill=FRONT if det > 0 else BACK, outline=(20, 20, 20))
    dr.text((6, 6), label, fill=(255, 255, 255))
    return im


def draw_states(sheet, path, cols=4):
    ims = [draw_state(sheet, s) for s in sheet.states]
    rows = (len(ims) + cols - 1) // cols
    W, H = ims[0].size
    sheetim = Image.new("RGB", (W * cols, H * rows), (0, 0, 0))
    for i, im in enumerate(ims):
        sheetim.paste(im, ((i % cols) * W, (i // cols) * H))
    sheetim.save(path)
