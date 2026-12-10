"""Text as geometry: glyph outlines from a font file to shapely polygons (mm)."""
import functools
import pathlib

import numpy as np
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import affinity

FONT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / 'assets' / 'fonts'


@functools.lru_cache(None)
def _font(name):
    font = TTFont(str(FONT_DIR / name))
    return font, font.getGlyphSet(), font.getBestCmap(), font['head'].unitsPerEm


def _flatten(ops, steps=10):
    contours, cur = [], []
    pos = (0.0, 0.0)
    for op, args in ops:
        if op == 'moveTo':
            if cur:
                contours.append(cur)
            cur = [args[0]]
            pos = args[0]
        elif op == 'lineTo':
            cur.append(args[0])
            pos = args[0]
        elif op == 'qCurveTo':
            pts = [pos] + list(args)
            # TrueType quadratic splines with implied on-curve points
            p0 = pts[0]
            for i in range(1, len(pts) - 1):
                c = pts[i]
                p1 = pts[i + 1] if i == len(pts) - 2 else ((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)
                for t in np.linspace(0, 1, steps + 1)[1:]:
                    cur.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0],
                                (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1]))
                p0 = p1
            pos = pts[-1]
        elif op == 'curveTo':
            p0, c1, c2, p1 = pos, *args
            for t in np.linspace(0, 1, steps + 1)[1:]:
                a = (1 - t) ** 3
                b = 3 * (1 - t) ** 2 * t
                c = 3 * (1 - t) * t * t
                d = t ** 3
                cur.append((a * p0[0] + b * c1[0] + c * c2[0] + d * p1[0], a * p0[1] + b * c1[1] + c * c2[1] + d * p1[1]))
            pos = p1
        elif op in ('closePath', 'endPath'):
            if cur:
                contours.append(cur)
            cur = []
    if cur:
        contours.append(cur)
    return contours


@functools.lru_cache(None)
def glyph(char, font_name):
    """(shape in font units, advance) for one character."""
    font, glyphs, cmap, upm = _font(font_name)
    name = cmap.get(ord(char))
    if name is None:
        return None, upm * 0.3
    pen = DecomposingRecordingPen(glyphs)
    glyphs[name].draw(pen)
    shape = None
    for contour in _flatten(pen.value):
        if len(contour) < 3:
            continue
        poly = Polygon(contour).buffer(0)
        if poly.is_empty:
            continue
        shape = poly if shape is None else shape.symmetric_difference(poly)   # even-odd fill
    return shape, glyphs[name].width


def layout(text, size, font_name='Aileron-Regular.otf', tracking=0.0, align='center'):
    """Text set on a straight baseline at the origin; size is the em height in mm."""
    upm = _font(font_name)[3]
    k = size / upm
    x = 0.0
    shapes = []
    for ch in text:
        shape, adv = glyph(ch, font_name)
        if shape is not None:
            shapes.append(affinity.translate(affinity.scale(shape, k, k, origin=(0, 0)), x, 0))
        x += adv * k + tracking * size
    width = x - tracking * size
    out = unary_union(shapes) if shapes else Polygon()
    dx = {'center': -width / 2, 'left': 0.0, 'right': -width}[align]
    return affinity.translate(out, dx, 0), width


def on_arc(text, size, radius, centre_angle, font_name='Aileron-Regular.otf', tracking=0.0, inward=False):
    """Text along a circle about the origin, centred on centre_angle (radians).

    inward=False: letter tops point away from the centre and the text reads clockwise
    (as on the upper half of a dial). inward=True: tops point to the centre, reading
    counter-clockwise (as on the lower half).
    """
    upm = _font(font_name)[3]
    k = size / upm
    advances = [glyph(ch, font_name)[1] * k + tracking * size for ch in text]
    total = sum(advances) - tracking * size
    shapes = []
    pos = -total / 2
    for ch, adv in zip(text, advances):
        shape, _ = glyph(ch, font_name)
        mid = pos + (adv - tracking * size) / 2
        if shape is not None:
            g = affinity.translate(affinity.scale(shape, k, k, origin=(0, 0)), -(adv - tracking * size) / 2, 0)
            if inward:
                ang = centre_angle + mid / radius
                g = affinity.translate(g, 0, -radius)
                g = affinity.rotate(g, ang + np.pi / 2, origin=(0, 0), use_radians=True)
                g = affinity.rotate(g, np.pi, origin=(0, 0), use_radians=True) if False else g
            else:
                ang = centre_angle - mid / radius
                g = affinity.translate(g, 0, radius)
                g = affinity.rotate(g, ang - np.pi / 2, origin=(0, 0), use_radians=True)
            shapes.append(g)
        pos += adv
    return unary_union(shapes)
