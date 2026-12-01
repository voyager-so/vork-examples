#!/usr/bin/env python3
"""Draw the truck’s side decal and layer weathering over it."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import paint

W, H = 4096, 1594
im = Image.new('RGB', (W, H), paint.srgb8(paint.BODY)); d = ImageDraw.Draw(im)
f = lambda s: ImageFont.truetype(paint.ANTON, int(s))
cream, orange = paint.srgb8(paint.CREAM), paint.srgb8(paint.STRIPE)
# DDR5 module graphic, left, tilted slightly: green board, eight black chips, gold edge fingers, key notch
mod = Image.new('RGBA', (1500, 380), (0, 0, 0, 0)); md = ImageDraw.Draw(mod)
green, gold = (24, 92, 44, 255), (214, 170, 70, 255)
md.rounded_rectangle([0, 0, 1499, 330], 14, fill=green)
md.rectangle([0, 330, 1499, 379], fill=green)
for i in range(52):
    x = 30 + i * 28
    if 680 < x < 730: continue
    md.rectangle([x, 334, x + 18, 376], fill=gold)
md.rectangle([690, 340, 722, 380], fill=(0, 0, 0, 0))
for i in range(8):
    x = 60 + i * 172 + (40 if i >= 4 else 0)
    md.rectangle([x, 70, x + 130, 250], fill=(16, 16, 18, 255))
    md.text((x + 14, 140), 'DDR5', font=f(34), fill=(120, 120, 120, 255))
md.rectangle([690, 120, 760, 200], fill=(20, 20, 22, 255))
for k in range(60):
    md.line([20 + k * 24, 20, 20 + k * 24, 50], fill=(60, 140, 80, 255), width=3)
mod = mod.rotate(4, expand=True, resample=Image.BICUBIC)
sc = 1180 / mod.width
mod = mod.resize((int(mod.width * sc), int(mod.height * sc)), Image.LANCZOS)
im.paste(mod, (90, 260), mod)
# word mark across the rest of the panel
def fit(text, width, hmax):
    sz = int(hmax)
    while d.textlength(text, font=f(sz)) > width: sz -= 4
    return sz
sz = fit('RAMGUARD', W - 1400, H * 0.62)
d.text((1340 + (W - 1400) / 2, int(H * 0.33)), 'RAMGUARD', font=f(sz), fill=cream, anchor='mm')
# orange band with the tagline, full width
d.rectangle([0, int(H * 0.66), W, int(H * 0.86)], fill=orange)
sz2 = fit('DDR5 MEMORY TRANSPORT', W - 220, H * 0.15)
d.text((W / 2, int(H * 0.76)), 'DDR5 MEMORY TRANSPORT', font=f(sz2), fill=paint.srgb8((0.02, 0.02, 0.02)), anchor='mm')
d.rectangle([0, int(H * 0.875), W, int(H * 0.89)], fill=paint.srgb8((0.0, 0.45, 0.55)))
col = np.asarray(im, np.float32) / 255
rough = np.full((H, W), 0.3, np.float32)
col, rough = paint.weather(col, rough, H, W, 51)
Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(paint.TEX / 'livery_side.jpg', quality=93)
Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8)).save(paint.TEX / 'livery_rough.jpg', quality=93)
print('ok')
