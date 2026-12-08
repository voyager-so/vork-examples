"""sheet.py DIR OUT [start end step cols scale]: tile numbered PNG frames into one labelled contact sheet."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
d, out = sys.argv[1], sys.argv[2]
a = [float(x) for x in sys.argv[3:]]
start, end, step, cols, scale = (a + [0, 1e9, 1, 6, 0.5][len(a):])
files = sorted(Path(d).glob('*.png'))
files = [f for i, f in enumerate(files) if start <= i <= end and (i - int(start)) % int(step) == 0]
ims = [Image.open(f) for f in files]
w, h = int(ims[0].width * scale), int(ims[0].height * scale)
cols = int(cols); rows = (len(ims) + cols - 1) // cols
sheet = Image.new('RGB', (cols * w, rows * h), (20, 20, 20))
dr = ImageDraw.Draw(sheet)
for i, (f, im) in enumerate(zip(files, ims)):
    x, y = i % cols * w, i // cols * h
    sheet.paste(im.convert('RGB').resize((w, h)), (x, y))
    dr.text((x + 4, y + 3), f.stem, fill=(255, 255, 0))
sheet.save(out, quality=88)
print(out, sheet.size, len(ims))
