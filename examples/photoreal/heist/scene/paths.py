"""Local inputs and portable render output."""
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
EXAMPLE = SOURCE.parent
ASSETS = EXAMPLE / 'assets'
GENERATED = EXAMPLE / 'generated'
TEXTURES = GENERATED / 'tex'
FONTS = ASSETS / 'fonts'
