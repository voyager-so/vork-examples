#!/usr/bin/env python3
"""Draws every pixel-art asset of Miami chase in code, at 1x on the 384x216 grid:
  pix/sky.png      the sky band (480 wide so the bend can pan it): dusk gradient, low sun, haze bands, skyline
  pix/refl.png     the sky mirrored and darkened into water colours (the compositor ripples it)
  pix/atlas.png    roadside sprites drawn natively at every size step (no resampling), fog baked in per size
  pix/atlas.json   where each (kind, size) sits in the atlas and its ground anchor
Every colour comes from palette.py."""
import json, math
import numpy as np
from PIL import Image, ImageDraw
import world as W
from palette import PAL, HEX, rgb, nearest

from pixlib import Canvas, BAYER, CLEAR, OUT


def is_clear(px): return px[3] == 0


# ====================================================================== sky
SKY_W = W.PW + 96
SKY_CX = SKY_W // 2                   # sky column of the road's heading angle 0
HZ = W.HZ
SUN_C = SKY_CX + W.FOC * W.SUN_ALPHA
SUN_R0 = W.SUN_ROW
RAMP = [f'k{i}' for i in range(16)]
STOPS = [(0, 0.0), (10, 1.0), (19, 2.0), (27, 3.0), (35, 4.0), (42, 5.0), (49, 6.0), (55, 7.0), (61, 8.0),
         (66, 9.0), (71, 10.0), (76, 11.0), (81, 12.0), (86, 13.0), (92, 14.0), (99, 15.0)]


def ramp_v(x, y):
    for i in range(len(STOPS) - 1):
        if STOPS[i][0] <= y <= STOPS[i + 1][0]: break
    (ya, va), (yb, vb) = STOPS[i], STOPS[i + 1]
    v = va + (vb - va) * (y - ya) / (yb - ya)
    d = math.hypot((x - SUN_C) / 2.2, (y - SUN_R0) * 1.0)       # warm glow around the sun
    v += 2.6 * max(0.0, 1.0 - d / 70.0) ** 2.0
    v -= 1.2 * min(1.0, abs(x - SUN_C) / 260.0) * max(0.0, (y - 40) / 60)   # the horizon cools away from the sun
    return max(0.0, min(v, 15.0))


def banded(v, x, y, edge=0.28):
    i = int(math.floor(v)); f = v - i
    if f > 1 - edge and i + 1 < 16 and (f - (1 - edge)) / edge > BAYER[y % 4, x % 4]: i += 1
    return RAMP[min(i, 15)]


sky = Canvas(SKY_W, HZ)
for y in range(HZ):
    for x in range(SKY_W):
        sky.put(x, y, banded(ramp_v(x, y), x, y))
rs = np.random.default_rng(7)
for _ in range(40):                                            # first stars, high and sparse
    x, y = rs.integers(0, SKY_W), rs.integers(0, 30)
    if ramp_v(x, y) < 2.6: sky.put(x, y, 'star' if rs.random() < 0.3 else 'star1')

# sun: a soft-edged disc sinking into the haze
sky.disc(SUN_C, SUN_R0, W.SUN_R + 1.5, 'k15')
sky.disc(SUN_C, SUN_R0, W.SUN_R, 'sun0')
sky.disc(SUN_C - 1.5, SUN_R0 - 1.5, W.SUN_R - 3.5, 'sun1')


def band(cx, cy, length, rows, seed, lit_side=1.0):
    """A thin stratus streak: a few stacked runs, colour by distance from the sun (lit from below)."""
    r = np.random.default_rng(seed)
    off = 0.0
    for i, frac in enumerate(rows):
        off += r.uniform(-4, 4)
        L = length * frac
        x0, x1 = cx - L / 2 + off, cx + L / 2 + off
        for x in range(int(x0), int(x1)):
            d = math.hypot((x - SUN_C) / 3.0, (cy + i - SUN_R0) * 1.2)
            heat = max(0.0, 1.0 - d / 75.0)
            lvl = 1 + heat * 4.2 + (0.6 if i == len(rows) - 1 else 0) - (0.25 * (cy < 50))
            edge = min(x - x0, x1 - x) < 3 and BAYER[(cy + i) % 4, x % 4] > 0.5
            if edge: continue
            sky.put(x, cy + i, f'cl{max(0, min(5, int(lvl)))}')


BANDS = [(150, 30, 210, [0.5, 1.0, 0.7], 1), (390, 22, 160, [0.6, 1.0], 2), (60, 46, 150, [0.7, 1.0, 0.5], 3),
         (300, 52, 260, [0.4, 0.9, 1.0, 0.6], 4), (170, 62, 190, [0.8, 1.0], 5), (SUN_C + 10, 71, 150, [0.6, 1.0], 6),
         (SUN_C - 30, 80, 120, [1.0, 0.7], 7), (420, 66, 120, [1.0, 0.6], 8), (40, 74, 130, [0.7, 1.0], 9),
         (SUN_C + 40, 86, 170, [0.5, 1.0], 10)]
for cx, cy, L, rows, seed in BANDS:
    band(cx, cy, L, rows, seed)

# ---- skyline: the city at the end of the causeway, left of the sun; backlit, windows and a little neon
CITY_C = SKY_CX - 88
rb = np.random.default_rng(1986)
BLD = []
x = CITY_C - 130
while x < CITY_C + 105:
    kind = rb.choice(['deco', 'deco', 'tower', 'slab', 'low'], p=[0.25, 0.15, 0.25, 0.2, 0.15])
    w = int({'deco': rb.integers(9, 15), 'tower': rb.integers(6, 10), 'slab': rb.integers(10, 18), 'low': rb.integers(8, 16)}[kind])
    centre = 1.0 - min(1.0, abs(x - CITY_C) / 130.0)
    h = int({'deco': rb.integers(7, 12), 'tower': rb.integers(14, 26), 'slab': rb.integers(10, 17), 'low': rb.integers(3, 6)}[kind] * (0.55 + 0.6 * centre))
    BLD.append((int(x), w, max(3, h), kind, int(rb.integers(0, 1 << 30))))
    x += w + int(rb.integers(-3, 3))
BLD.sort(key=lambda b: -b[2])            # tall ones behind
base = HZ - 1
# far layer of hazy towers first
for (x0, w, h, kind, seed) in BLD:
    r = np.random.default_rng(seed)
    if kind != 'tower' and kind != 'slab': continue
    top = base - h - 6
    sky.rect(x0 + 2, top, x0 + w + 2, base, 'bd3')
    sky.rect(x0 + w // 2 + 2, top - 2, x0 + w // 2 + 3, top, 'bd3')
for (x0, w, h, kind, seed) in BLD:
    r = np.random.default_rng(seed)
    top = base - h
    body, shade = ('bd1', 'bd0') if kind in ('tower', 'slab') else ('bd2', 'bd1')
    sky.rect(x0, top, x0 + w, base + 1, body)
    sky.vline(x0 + w - 1, top, base + 1, shade)
    sky.hline(x0, x0 + w, top, 'bd3')                                       # sky-lit roof edge
    if kind == 'tower':
        sky.vline(x0 + w // 2, top - 3, top, body)                           # mast with an aviation light
        sky.put(x0 + w // 2, top - 4, 'red')
        for yy in range(top + 2, base - 1, 2):
            for xx in range(x0 + 1, x0 + w - 1):
                if r.random() < 0.18: sky.put(xx, yy, 'win1' if r.random() < 0.7 else 'win2')
    elif kind == 'slab':
        for yy in range(top + 2, base - 1, 2):
            for xx in range(x0 + 1, x0 + w - 1, 2):
                if r.random() < 0.28: sky.put(xx, yy, 'win0' if r.random() < 0.5 else 'win1')
    elif kind == 'deco':                                                    # stepped crown, neon edge, fin
        sky.rect(x0 + w // 3, top - 2, x0 + w - w // 3, top, body)
        sky.rect(x0 + w // 2 - 1, top - 5, x0 + w // 2 + 1, top - 2, body)
        neon = 'neonp' if r.random() < 0.6 else 'neont'
        sky.hline(x0 + 1, x0 + w - 1, top + 1, neon)
        if r.random() < 0.5: sky.vline(x0, top + 1, base - 2, neon)          # neon down one corner
        for yy in range(top + 3, base - 1, 2):
            for xx in range(x0 + 1, x0 + w - 1):
                if xx % 2 == 0 and r.random() < 0.35: sky.put(xx, yy, 'win1')
    else:
        for xx in range(x0 + 1, x0 + w - 1):
            if r.random() < 0.4: sky.put(xx, top + 1, 'win2' if r.random() < 0.3 else 'win1')
SKY_NOPALMS = sky.a.copy()
# land line at the water
sky.hline(CITY_C - 140, CITY_C + 112, base, 'bd0')
sky.hline(0, SKY_W, HZ - 1, sky.get(0, HZ - 1)[:3].tolist() and 'k14')    # bright horizon line over open water
sky.hline(CITY_C - 140, CITY_C + 112, HZ - 1, 'bd0')
for k in range(1, 7):                                   # land tapers out at both ends
    if k % 2: sky.put(CITY_C - 140 - k * 2, HZ - 1, 'bd0'); sky.put(CITY_C + 112 + k * 2, HZ - 1, 'bd0')
sky.save('sky.png')

# ---- reflection: the sky mirrored about the horizon, mapped to water colours
REFL_MAP = {**{f'k{i}': f'w{j}' for i, j in zip(range(16), [0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11])},
            'sun0': 'w12', 'sun1': 'w13', 'star': 'w1', 'star1': 'w0',
            'cl0': 'w1', 'cl1': 'w3', 'cl2': 'w4', 'cl3': 'w6', 'cl4': 'w8', 'cl5': 'w10',
            'bd0': 'w0', 'bd1': 'w0', 'bd2': 'w1', 'bd3': 'w2', 'bd4': 'w2',
            'win0': 'w5', 'win1': 'win0', 'win2': 'w11', 'neonp': 'neonp1', 'neonp1': 'w5', 'neont': 'neont1',
            'neont1': 'w3', 'red': 'w7'}
NAME_OF = {tuple(rgb(v)): k for k, v in HEX.items()}
RH = W.PH - HZ
refl = Canvas(SKY_W, RH)
for r in range(RH):
    sy = max(0, HZ - 1 - int(r * 1.15))
    for x in range(SKY_W):
        nm = NAME_OF[tuple(SKY_NOPALMS[sy, x, :3])]
        refl.put(x, r, REFL_MAP.get(nm, 'w2'))
refl.save('refl.png')

# ====================================================================== roadside sprites
HAZE = rgb(HEX['bd3']).astype(float)
SPRITE_SET = [k for k in HEX if k[0] in 'pl' or k in ('hz0', 'hz1', 'k9', 'k10', 'k8', 'k7', 'bd1', 'bd2', 'bd3', 'bd4',
                                                       'c0', 'c1', 'c2', 'c3', 'cr2', 'cr3', 'hl0', 'hl1', 'gl0', 'k11')]


def fogged(img, z, strength=1.0):
    """Bake distance haze into a sprite: mix towards the horizon haze, snap to the palette."""
    f = strength * min(0.8, max(0.0, (z - 25.0) / 380.0) ** 0.75)
    if f <= 0.02: return img
    out = img.copy()
    cache = {}
    ys, xs = np.nonzero(img[..., 3] > 0)
    for y, x in zip(ys, xs):
        key = tuple(img[y, x, :3])
        if key not in cache:
            c = np.array(key, float) * (1 - f) + HAZE * f
            cache[key] = PAL[nearest(c, SPRITE_SET)]
        out[y, x] = cache[key]
    return out


def draw_palm(h, shape, rim_right, seed):
    """A palm of total height h px (ground to crown top), drawn natively at that size. Backlit: dark body, warm
    rim on the sun side (right when rim_right). Returns (canvas, anchor_x, anchor_y)."""
    r = np.random.default_rng(seed)
    lean = [0.10, -0.06, 0.16][shape] * (1 if rim_right else -1) * 0.0 + [0.10, -0.07, 0.15][shape]
    crown = 0.36 * h
    trunk_h = h - 0.12 * h
    pad = int(crown * 1.25) + 3
    cw, chh = int(2 * pad + abs(lean) * h + 4), int(h + crown * 0.9 + 4)
    c = Canvas(cw, chh)
    bx, by = pad + (abs(lean) * h if lean < 0 else 0) + 1, chh - 1
    topx, topy = bx + lean * trunk_h, by - trunk_h
    sun = 1 if rim_right else -1
    # trunk
    n = max(1, int(trunk_h))
    for i in range(n + 1):
        t = i / n
        x = bx + lean * trunk_h * t ** 1.5
        y = by - t * trunk_h
        wdt = max(1.0, h * (0.045 - 0.018 * t) + (0.6 if t < 0.05 and h > 40 else 0))
        xl, xr = int(round(x - wdt / 2)), int(round(x + wdt / 2 - (1 if wdt < 1.5 else 0)))
        for xx in range(xl, xr + 1):
            col = 'p1'
            if h > 22:
                if (xx == xr and sun > 0) or (xx == xl and sun < 0): col = 'pr0' if t > 0.15 else 'p2'
                if h > 60 and int(y) % 3 == 0: col = 'p0'
            c.put(xx, y, col)
    # fronds
    if h < 7:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (-2, 1), (2, 1)):
            c.put(topx + dx * max(1, h / 6), topy + dy, 'p1')
        return c, bx, by
    nf = 9 if h < 30 else 14
    base_angles = [(-math.pi * 0.97 + math.pi * 0.94 * (i + r.uniform(-0.3, 0.3)) / (nf - 1)) for i in range(nf)]
    base_angles = sorted(base_angles, key=lambda a: -abs(a + math.pi / 2))   # side fronds behind, top ones front
    L = crown
    for a in base_angles:
        length = L * r.uniform(0.8, 1.1) * (0.75 if abs(a + math.pi / 2) < 0.5 else 1.0)
        droop = r.uniform(0.7, 1.15)
        steps = max(3, int(length * 1.8))
        pts = []
        for j in range(steps + 1):
            s = j / steps
            x = topx + math.cos(a) * length * s
            y = topy + math.sin(a) * length * s * 0.7 + droop * length * 0.6 * s * s
            pts.append((x, y, s))
        for (x, y, s) in pts:
            col = 'p2' if s < 0.6 else 'p1'
            c.put(x, y, col)
            if h >= 18 and s > 0.12:                           # leaflets hang from the rib
                hang = (0.8 + 2.4 * math.sin(math.pi * min(1, s * 1.1))) * min(1.0, h / 90) * 2.2
                for hh in range(1, int(hang) + 1):
                    if (int(x) + hh) % 2 == 0 or hh == 1:
                        c.put(x + 0.35 * hh * (1 if math.cos(a) > 0 else -1), y + hh, 'p1' if hh > 1 else 'p2')
            facing = math.cos(a) * sun
            if h >= 14 and s > 0.15 and facing > 0.15 and math.sin(a) < 0.6:  # warm rim on sun-facing upper edges
                c.put(x, y - 1, 'pr2' if (facing > 0.6 and s > 0.35 and h > 50) else 'pr1')
    # crown core
    k = max(1, int(h / 40))
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            if abs(dx) + abs(dy) <= k: c.put(topx + dx, topy + dy, 'p0')
    return c, bx, by


def draw_lamp(h, seed):
    """Median street lamp: slim pole, arm reaching right over our lanes, glowing head."""
    arm = 0.30 * h
    pad = 3
    c = Canvas(int(arm + 2 * pad + 4), int(h + 4))
    bx, by = pad, c.h - 1
    pw = max(1, int(round(h * 0.022)))
    for x in range(pw):
        c.vline(bx + x, by - h + max(1, h * 0.05), by + 1, 'lp1' if (x == pw - 1 and pw > 1) else 'lp0')
    if h > 30: c.rect(bx - 1, by - max(2, h * 0.04), bx + pw + 1, by + 1, 'lp1')     # base plinth
    # arm: a gentle rise then level
    top = by - h
    n = max(2, int(arm))
    for i in range(n + 1):
        t = i / n
        x = bx + t * arm
        y = top + (1 - t) ** 2 * h * 0.05
        for k in range(max(1, int(round(h * 0.012)))):
            c.put(x, y + k, 'lp0')
    hx, hy = bx + arm, top + 1
    hw = max(1, int(round(h * 0.05)))
    for x in range(-hw, hw + 1):
        c.put(hx + x, hy, 'lp1')
        if h > 20: c.put(hx + x, hy + 1, 'lh1' if abs(x) < hw else 'lh0')
    if h <= 20: c.put(hx, hy + 1, 'lh1')
    if h > 60:
        for x in range(-hw + 1, hw):
            c.put(hx + x, hy + 2, 'lh2' if abs(x) < hw - 1 else 'lh1')
    return c, bx, by


def draw_car_far(h, front):
    """A distant car of height h px: front view with headlights (oncoming) or rear view with tail lights."""
    w = max(3, int(round(h * 1.4)))
    pad = 2
    c = Canvas(w + 2 * pad, h + 2 * pad)
    x0, by = pad, c.h - 1 - pad
    x1 = x0 + w - 1
    belt = by - max(1, int(round(h * 0.5)))
    c.rect(x0, belt, x1 + 1, by + 1, 'c0')                                    # body
    if h >= 4:                                                                # cabin, narrower at the roof
        top = by - h + 1
        for y in range(top, belt):
            f = (y - top) / max(1, belt - top)
            inset = int(round(w * (0.24 - 0.12 * f)))
            c.hline(x0 + inset, x1 + 1 - inset, y, 'c0' if (y == top or not front) else 'gl0')
    if h >= 6: c.hline(x0, x1 + 1, by, 'ty0')                                 # bumper shadow
    lw = max(1, int(round(w * 0.16)))
    ly = by - max(1, int(round(h * 0.3)))
    core, edge = ('hl1', 'hl0') if front else ('cr3', 'cr2')
    for lx in (x0, x1 - lw + 1):
        c.hline(lx, lx + lw, ly, core)
        if h >= 10: c.hline(lx, lx + lw, ly + 1, edge)
    if front and h >= 12:                                                     # a faint halo round each lamp
        for lx in (x0 + lw // 2, x1 - lw // 2):
            for dx, dy in ((-lw, 0), (lw, 0), (0, -2), (0, 2)):
                if c.get(lx + dx, ly + dy)[3] == 0: c.put(lx + dx, ly + dy, 'lh0')
    return c, (x0 + x1) / 2, by


KINDS = []   # (name, sizes up to, drawer, nominal world height); the sun is right of every palm we see, so one rim side
for shape in range(3):
    KINDS.append((f'palm{shape}', 640, (lambda sh: lambda h: draw_palm(h, sh, True, 50 + sh))(shape), 8.1))
KINDS.append(('lamp', 560, lambda h: draw_lamp(h, 0), W.LAMP_H))
KINDS.append(('onc', 45, lambda h: draw_car_far(h, True), 1.35))
KINDS.append(('ahead', 30, lambda h: draw_car_far(h, False), 1.35))

sprites = []   # (kind index, size index, image array, ax, ay)
for ki, (name, hmax, fn, Hm) in enumerate(KINDS):
    for si, h in enumerate(W.SIZES):
        if h > hmax: break
        c, ax, ay = fn(h)
        z = Hm * W.FOC / h
        img = fogged(c.a, z, 0.9 if name.startswith(('onc', 'ahead')) else 1.0)
        ys, xs = np.nonzero(img[..., 3] > 0)
        if len(xs) == 0:
            img = np.zeros((1, 1, 4), np.uint8); x0 = y0 = 0
        else:
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            img = img[y0:y1, x0:x1]
        sprites.append((ki, si, img, int(round(ax)) - x0, int(round(ay)) - y0))

# shelf-pack, tallest first
order = sorted(range(len(sprites)), key=lambda i: -sprites[i][2].shape[0])
AW = 4096
x = y = shelf = 0
pos = {}
for i in order:
    hh, ww = sprites[i][2].shape[:2]
    if x + ww + 1 > AW: x, y, shelf = 0, y + shelf + 1, 0
    pos[i] = (x, y); x += ww + 1; shelf = max(shelf, hh)
AH = y + shelf + 1
atlas = np.zeros((AH, AW, 4), np.uint8)
table = {}
for i, (ki, si, img, ax, ay) in enumerate(sprites):
    px, py = pos[i]
    atlas[py:py + img.shape[0], px:px + img.shape[1]] = img
    table.setdefault(ki, []).append([int(v) for v in (px, py, img.shape[1], img.shape[0], ax, ay)])
Image.fromarray(atlas, 'RGBA').save(OUT / 'atlas.png')
(OUT / 'atlas.json').write_text(json.dumps({'kinds': [k[0] for k in KINDS], 'entries': [table[k] for k in range(len(KINDS))]}))
print('atlas', AW, AH, 'sprites', len(sprites))
