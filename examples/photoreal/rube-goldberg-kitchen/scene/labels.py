"""Hand-drawn (PIL) packaging and book-cover art for the props. Own work; fonts are macOS system fonts."""
import random, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
OUT = Path(__file__).parent / 'tex'
F = '/System/Library/Fonts/Supplemental/'

def font(name, size, index=0):
    return ImageFont.truetype(F + name, size, index=index)

def worn(im, seed, amount=1.0):
    """Scuffs, a little fading toward edges and print grain so nothing is factory-clean."""
    rnd = random.Random(seed)
    w, h = im.size
    noise = Image.effect_noise((w, h), 22).convert('L')
    im = Image.blend(im, Image.merge('RGB', [noise] * 3), 0.05 * amount)
    d = ImageDraw.Draw(im, 'RGBA')
    for _ in range(int(90 * amount)):
        x, y = rnd.randrange(w), rnd.randrange(h)
        l = rnd.randrange(4, 40)
        a = rnd.uniform(0, math.pi)
        d.line([x, y, x + l * math.cos(a), y + l * math.sin(a)], fill=(255, 250, 235, rnd.randrange(14, 46)), width=1)
    for _ in range(int(14 * amount)):   # edge wear
        x = rnd.choice([rnd.randrange(0, 10), rnd.randrange(w - 10, w)])
        y = rnd.randrange(h)
        d.ellipse([x - 6, y - 14, x + 6, y + 14], fill=(240, 232, 215, 60))
    return im.filter(ImageFilter.GaussianBlur(0.4))

def centered(d, xy, text, fnt, fill, spacing=4):
    d.multiline_text(xy, text, font=fnt, fill=fill, anchor='mm', align='center', spacing=spacing)

def cover(name, bg, fg, title, author, style, seed):
    w, h = 512, 768
    im = Image.new('RGB', (w, h), bg)
    d = ImageDraw.Draw(im)
    if style == 'frame':
        d.rectangle([28, 28, w - 28, h - 28], outline=fg, width=5)
        d.rectangle([40, 40, w - 40, h - 40], outline=fg, width=2)
        centered(d, (w / 2, 250), title, font('Didot.ttc', 52, 2), fg, 14)
        d.line([150, 420, w - 150, 420], fill=fg, width=3)
        centered(d, (w / 2, 640), author, font('Baskerville.ttc', 30), fg)
    elif style == 'band':
        d.rectangle([0, 150, w, 420], fill=fg)
        centered(d, (w / 2, 285), title, font('Rockwell.ttc', 58, 1), bg, 22)
        centered(d, (w / 2, 600), author, font('GillSans.ttc', 30), fg)
        d.ellipse([w / 2 - 34, 480, w / 2 + 34, 548], outline=fg, width=4)
    elif style == 'modern':
        d.rectangle([0, 0, w, 300], fill=fg)
        centered(d, (w / 2, 150), title, font('Futura.ttc', 60, 2), bg, 6)
        for i in range(5):
            d.ellipse([70 + i * 80, 420, 130 + i * 80, 480], fill=fg)
        centered(d, (w / 2, 660), author, font('Futura.ttc', 28), fg)
    else:
        centered(d, (w / 2, 300), title, font('Georgia Bold.ttf', 58), fg, 10)
        d.rectangle([60, 520, w - 60, 526], fill=fg)
        centered(d, (w / 2, 610), author, font('Georgia Italic.ttf', 30), fg)
    worn(im, seed, 1.3).save(OUT / f'{name}.png')
    # spine: runs bottom-to-top like a real book
    sp = Image.new('RGB', (768, 96), bg)
    ds = ImageDraw.Draw(sp)
    ds.rectangle([24, 0, 34, 96], fill=fg); ds.rectangle([734, 0, 744, 96], fill=fg)
    centered(ds, (384, 46), title.replace('\n', ' '), font('Georgia Bold.ttf', 44), fg)
    worn(sp.rotate(90, expand=True), seed + 1, 1.0).save(OUT / f'{name}_spine.png')

def box_art(name, size, bg, draw, seed, wear=1.0):
    im = Image.new('RGB', size, bg)
    draw(ImageDraw.Draw(im), *size)
    worn(im, seed, wear).save(OUT / f'{name}.png')

def main():
    OUT.mkdir(exist_ok=True)
    books = [
        ((120, 28, 30), (238, 214, 160), 'FARMHOUSE\nKITCHEN', 'M. Hollis', 'frame'),
        ((28, 62, 104), (236, 226, 200), 'BREAD\n& BUTTER', 'a baker’s year', 'band'),
        ((214, 190, 120), (70, 40, 24), 'Preserves', 'jams · pickles · chutneys', 'plain'),
        ((40, 82, 58), (232, 220, 180), 'THE\nKITCHEN\nGARDEN', 'R. Ashby', 'frame'),
        ((196, 96, 38), (250, 240, 215), 'EGGS', 'one hundred ways', 'modern'),
        ((72, 70, 78), (230, 196, 92), 'Sunday\nRoasts', 'E. Marsh', 'plain'),
        ((226, 222, 206), (150, 40, 34), 'SOUPS\n& STEWS', 'for cold days', 'band'),
    ]
    for i, (bg, fg, t, a, st) in enumerate(books):
        cover(f'book{i}', bg, fg, t, a, st, 100 + i)

    def cereal(d, w, h):
        d.rectangle([0, 0, w, 210], fill=(190, 40, 30))
        centered(d, (w / 2, 105), 'GOLDEN\nPUFFS', font('Rockwell.ttc', 72, 1), (255, 232, 120), 20)
        d.ellipse([86, 300, w - 86, 300 + (w - 172)], fill=(250, 244, 228), outline=(60, 90, 150), width=10)
        rnd = random.Random(5)
        for _ in range(46):
            a, r = rnd.uniform(0, 6.28), rnd.uniform(0, 118)
            x, y = w / 2 + r * math.cos(a), 300 + (w - 172) / 2 + r * math.sin(a) * 0.9
            c = rnd.choice([(214, 150, 50), (196, 128, 40), (228, 170, 70)])
            d.ellipse([x - 19, y - 19, x + 19, y + 19], fill=c, outline=(150, 96, 30))
        centered(d, (w / 2, 700), 'toasted corn cereal', font('Georgia Italic.ttf', 30), (90, 50, 20))
    box_art('cereal', (512, 768), (246, 196, 60), cereal, 11)

    def crackers(d, w, h):
        d.rectangle([24, 24, w - 24, h - 24], outline=(250, 240, 220), width=6)
        centered(d, (w / 2, 150), 'WATER\nCRACKERS', font('Copperplate.ttc', 54, 1), (250, 240, 220), 6)
        for i in range(3):
            d.ellipse([70 + i * 130, 300, 180 + i * 130, 410], fill=(228, 196, 140), outline=(170, 130, 80), width=3)
    box_art('crackers', (512, 512), (140, 30, 40), crackers, 12)

    def tea(d, w, h):
        d.rectangle([0, 140, w, 380], fill=(240, 232, 206))
        centered(d, (w / 2, 260), 'BREAKFAST\nTEA', font('Didot.ttc', 58, 2), (30, 70, 50), 8)
        centered(d, (w / 2, 450), '80 bags', font('Georgia Italic.ttf', 28), (240, 232, 206))
    box_art('tea', (512, 512), (36, 86, 62), tea, 13)

    def matches(d, w, h):
        d.rectangle([20, 20, w - 20, h - 20], outline=(180, 30, 30), width=8)
        centered(d, (w / 2, h / 2 - 40), 'COOK’S\nMATCHES', font('Rockwell.ttc', 40, 1), (180, 30, 30), 16)
        d.polygon([(w / 2, h - 150), (w / 2 - 30, h - 80), (w / 2 + 30, h - 80)], fill=(230, 120, 30))
    box_art('matchbox', (320, 512), (250, 214, 90), matches, 14)

    def butter(d, w, h):
        d.rectangle([0, 0, w, 70], fill=(40, 70, 130)); d.rectangle([0, h - 70, w, h], fill=(40, 70, 130))
        centered(d, (w / 2, h / 2), 'FARM\nBUTTER', font('Georgia Bold.ttf', 52), (40, 70, 130), 6)
    box_art('butter', (384, 512), (238, 220, 150), butter, 15, 0.6)

    def flour(d, w, h):
        centered(d, (w / 2, 200), 'PLAIN\nFLOUR', font('Rockwell.ttc', 70, 1), (150, 40, 34), 24)
        d.line([80, 360, w - 80, 360], fill=(150, 40, 34), width=5)
        centered(d, (w / 2, 430), '1.5 kg', font('Georgia.ttf', 34), (90, 70, 60))
    box_art('flour', (512, 640), (236, 228, 208), flour, 16)

    def tin(colour, word):
        def f(d, w, h):
            d.rectangle([0, 40, w, h - 40], fill=colour)
            for k in range(4):
                centered(d, (128 + k * 256, h / 2), word, font('Rockwell.ttc', 50, 1), (252, 244, 224), 16)
        return f
    box_art('tin_tomato', (1024, 320), (232, 226, 210), tin((178, 34, 28), 'PLUM\nTOMATOES'), 17, 0.7)
    box_art('tin_beans', (1024, 320), (232, 226, 210), tin((40, 110, 140), 'BAKED\nBEANS'), 18, 0.7)

    def bread(d, w, h):
        centered(d, (w / 2, h / 2), 'BREAD', font('Copperplate.ttc', 120, 1), (44, 52, 66))
    box_art('breadbin', (1024, 512), (226, 220, 200), bread, 19, 1.6)
    print('labels written to', OUT)

if __name__ == '__main__':
    main()
