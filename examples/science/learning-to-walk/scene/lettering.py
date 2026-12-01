"""Bake the readout's single-line monospaced labels to canvas paths."""

from functools import lru_cache

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

from paths import ASSETS


@lru_cache(maxsize=2)
def face(name):
    with TTFont(ASSETS / "fonts" / f"JetBrainsMono-{name}.ttf") as font:
        return (
            font.getGlyphSet(),
            font.getBestCmap(),
            font["head"].unitsPerEm,
            font["hhea"].ascent + font["hhea"].lineGap / 2,
        )


def label(name, content, x, y, size, fill, font="Regular", *, width=0,
          align="left", spacing=0, active=True):
    glyphs, cmap, em, baseline = face(font)
    scale = size / em
    glyph_names = [cmap[ord(char)] for char in content]
    advances = [glyphs[glyph].width * scale + spacing for glyph in glyph_names]
    if align == "right":
        x += width - sum(advances)
    elif align == "center":
        x += (width - sum(advances)) / 2

    pen = SVGPathPen(glyphs, ntos=lambda value: f"{value:.3f}".rstrip("0").rstrip("."))
    for glyph, advance in zip(glyph_names, advances):
        glyphs[glyph].draw(TransformPen(pen, (scale, 0, 0, -scale, x, y + baseline * scale)))
        x += advance
    return {"name": name, "type": "path", "d": pen.getCommands(), "fill": fill, "active": active}
