"""Shared pixel-drawing helpers: a binary-alpha RGBA canvas whose colours all come from palette.py."""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from palette import PAL

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'generated' / 'pix'
OUT.mkdir(parents=True, exist_ok=True)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0 + 1 / 32
CLEAR = np.zeros(4, np.uint8)


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.a = np.zeros((h, w, 4), np.uint8)
    def put(self, x, y, c):
        x, y = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))
        if 0 <= x < self.w and 0 <= y < self.h: self.a[y, x] = PAL[c] if isinstance(c, str) else c
    def get(self, x, y):
        return self.a[y, x] if 0 <= x < self.w and 0 <= y < self.h else CLEAR
    def rect(self, x0, y0, x1, y1, c):
        x0, x1 = max(0, int(round(x0))), min(self.w, int(round(x1)))
        y0, y1 = max(0, int(round(y0))), min(self.h, int(round(y1)))
        if x1 > x0 and y1 > y0: self.a[y0:y1, x0:x1] = PAL[c]
    def hline(self, x0, x1, y, c): self.rect(x0, y, x1, y + 1, c)
    def vline(self, x, y0, y1, c): self.rect(x, y0, x + 1, y1, c)
    def line(self, x0, y0, x1, y1, c):
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0); sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1; err = dx + dy
        while True:
            self.put(x0, y0, c)
            if x0 == x1 and y0 == y1: break
            e2 = 2 * err
            if e2 >= dy: err += dy; x0 += sx
            if e2 <= dx: err += dx; y0 += sy
    def disc(self, cx, cy, r, c):
        for y in range(int(cy - r - 1), int(cy + r + 2)):
            for x in range(int(cx - r - 1), int(cx + r + 2)):
                if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r: self.put(x, y, c)
    def poly(self, pts, c):
        im = Image.new('L', (self.w, self.h), 0)
        ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=255)
        m = np.asarray(im) > 0
        self.a[m] = PAL[c]
    def save(self, name):
        Image.fromarray(self.a, 'RGBA').save(OUT / name); return name
