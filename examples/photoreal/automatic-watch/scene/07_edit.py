"""Assemble a film: the cut from the voiceover, captions, on-part labels, soundtrack.

usage: 07_edit.py --format h|v [--voice brian] [--source renders/final] [--size WxH]
                  [--out film.mp4] [--share film-share.mp4] [--audio generated/audio/mix_<voice>.wav]
                  [--still FILM_SECONDS:OUT.png[,...]] [--no-captions] [--no-labels]
Frames are read from SOURCE/<shot>_<format>/%06d.png. Captions and labels are set in Aileron (CC0).
The cut, the captions and the labels all come from vo/<voice>.json through scene/edit.py.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
import edit

FPS = 24
FONTS = ROOT / 'assets' / 'fonts'
SIZES = {'h': (1920, 1080), 'v': (1080, 1920)}
YELLOW = (255, 214, 64)
WHITE = (255, 255, 255)
# where the captions sit (fraction of frame height, centre of the line) unless a shot says otherwise.
# Vertical: above the bottom fifth that the apps cover, and kept off the right edge.
CAPTION_Y = {'h': 0.80, 'v': 0.685}
CAPTION_X = {'h': 0.50, 'v': 0.485}                       # vertical: a little left, clear of the icon column
CAPTION_SIZE = {'h': 1 / 11.5, 'v': 1 / 21.0}             # font size as a fraction of frame height
LABEL_SIZE = {'h': 1 / 30.0, 'v': 1 / 50.0}


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Captions:
    """Burned-in captions: a few words at a time, the word being spoken picked out."""

    def __init__(self, voice, fmt, size):
        self.groups = edit.captions(voice)
        self.fmt, self.size = fmt, size
        w, h = size
        self.font = ImageFont.truetype(str(FONTS / 'Aileron-Heavy.otf'), int(h * CAPTION_SIZE[fmt]))
        self.cache = {}

    def layer(self, t, y_frac):
        """RGBA overlay (premultiplied float) for film time t, or None."""
        w, h = self.size
        for gi, g in enumerate(self.groups):
            start = g[0][1] - 0.06
            nxt = self.groups[gi + 1][0][1] - 0.06 if gi + 1 < len(self.groups) else 1e9
            end = min(g[-1][2] + 0.35, nxt)
            if start <= t < end:
                current = -1
                for wi, (text, a, b) in enumerate(g):
                    if t >= a - 0.03:
                        current = wi
                pop = float(smoothstep((t - start) / 0.09))
                key = (gi, current, round(pop, 2), round(y_frac, 3))
                if key not in self.cache:
                    if len(self.cache) > 40:
                        self.cache.clear()
                    self.cache[key] = self.draw(g, current, pop, y_frac)
                return self.cache[key]
        return None

    def draw(self, group, current, pop, y_frac):
        w, h = self.size
        font = self.font
        words = [x[0].rstrip('.,:;') for x in group]
        space = font.getlength(' ')
        widths = [font.getlength(x) for x in words]
        total = sum(widths) + space * (len(words) - 1)
        scale = 0.90 + 0.10 * pop
        img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x = w * CAPTION_X[self.fmt] - total / 2
        asc, desc = font.getmetrics()
        y = h * y_frac - (asc + desc) / 2
        stroke = max(3, int(font.size * 0.085))
        for i, (text, tw) in enumerate(zip(words, widths)):
            colour = YELLOW if i == current else WHITE
            d.text((x, y), text, font=font, fill=colour + (255,), stroke_width=stroke, stroke_fill=(8, 8, 10, 255))
            x += tw + space
        if scale < 0.999:
            box = img.getbbox()
            if box:
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                img = img.transform((w, h), Image.AFFINE, (1 / scale, 0, cx - cx / scale, 0, 1 / scale, cy - cy / scale), Image.BICUBIC)
        # soft shadow under the outlined text, for bright metal behind
        alpha = img.split()[3]
        shadow = alpha.filter(ImageFilter.GaussianBlur(font.size * 0.16))
        rgba = np.asarray(img, np.float32) / 255.0
        sh = np.asarray(shadow, np.float32) / 255.0 * 0.55 * pop
        a = rgba[..., 3:4] * pop
        return rgba[..., :3] * a, a[..., 0], sh


class Projector:
    """Screen positions of tracked points, from a shot's sidecar."""

    def __init__(self, side, size):
        self.s = side
        self.size = size

    def at(self, name, frame):
        return self.interp('pt_' + name, frame)

    def interp(self, key, frame):
        arr = self.s[key]
        f = float(np.clip(frame, 0, len(arr) - 1.001))
        i = int(f)
        return arr[i] * (1 - (f - i)) + arr[i + 1] * (f - i)

    def project(self, p, frame):
        e, tg, up = self.interp('eye', frame), self.interp('target', frame), self.interp('up', frame)
        lens = float(self.interp('lens', frame))
        z = e - tg
        z /= np.linalg.norm(z)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        d = np.asarray(p, float) - e
        xc, yc, zc = d @ x, d @ y, d @ z
        k = lens / 36.0
        w, h = self.size
        return np.array([(0.5 + xc / (-zc) * k) * w, (0.5 - yc / (-zc) * k * w / h) * h])


def nice_factor(rate):
    """A round number for a speed tag."""
    steps = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000]
    x = rate if rate >= 1 else 1 / rate
    return min(steps, key=lambda s: abs(np.log(s / x)))


class Labels:
    """The few words that sit on the parts: PULL, PUSH, GRAVITY, a reserve counter, speeds."""

    def __init__(self, fmt, size, voice, scale=2):
        self.fmt, self.size, self.voice, self.k = fmt, size, voice, scale
        w, h = size
        px = int(h * LABEL_SIZE[fmt] * scale)
        self.font = ImageFont.truetype(str(FONTS / 'Aileron-Bold.otf'), px)
        self.small = ImageFont.truetype(str(FONTS / 'Aileron-Bold.otf'), int(px * 0.78))
        self.unit = h / (1080.0 if fmt == 'h' else 1920.0)

    def spaced(self, d, xy, text, font, fill, tracking=0.12, anchor='l'):
        """Letter-spaced capitals; returns the box."""
        x, y = xy
        widths = [font.getlength(c) for c in text]
        gap = font.size * tracking
        total = sum(widths) + gap * (len(text) - 1)
        if anchor == 'm':
            x -= total / 2
        elif anchor == 'r':
            x -= total
        x0 = x
        for c, cw in zip(text, widths):
            d.text((x, y), c, font=font, fill=fill)
            x += cw + gap
        return (x0, y, x0 + total, y + font.size)

    def render(self, items):
        """items: drawing callbacks taking (draw, k). Returns (rgb premultiplied, alpha, shadow)."""
        w, h = self.size
        k = self.k
        img = Image.new('RGBA', (w * k, h * k), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for fn in items:
            fn(d, k)
        img = img.resize((w, h), Image.LANCZOS)
        alpha = img.split()[3]
        shadow = alpha.filter(ImageFilter.GaussianBlur(h / 260.0))
        rgba = np.asarray(img, np.float32) / 255.0
        a = rgba[..., 3]
        return rgba[..., :3] * a[..., None], a, np.clip(np.asarray(shadow, np.float32) / 255.0 * 1.8, 0, 1) * 0.6

    def for_frame(self, shot, info, proj, frame, t_film):
        """Drawing callbacks for one frame of a shot."""
        items = []
        u = self.unit
        side = proj.s
        fi = int(np.clip(round(frame), 0, len(side['t']) - 1))
        for lab in info.get('labels', []):
            kind = lab['kind']
            if kind == 'claw':
                p = proj.project(proj.at(lab['point'], frame), frame)
                c = proj.project(proj.at('pawl_centre', frame), frame)
                out = p - c
                out /= max(np.linalg.norm(out), 1e-6)
                # bright while this claw is the one bearing on a tooth and the wheel is moving
                lo, hi = max(fi - 2, 0), min(fi + 3, len(side['t']) - 1)
                moving = side['ch_advance'][hi] - side['ch_advance'][lo] > 2e-3
                bearing = (int(round(float(side['ch_bearing'][fi]))) >> lab['bearing']) & 1
                level = 1.0 if (moving and bearing) else 0.42
                colour = YELLOW if level > 0.9 else WHITE
                if self.fmt == 'v':
                    # vertical: keep the word off the right-hand edge, which the apps cover
                    out = np.array([-0.45 if p[0] > self.size[0] / 2 else 0.45, -0.89])
                pos = p + out * 78 * u + np.array([0, -8 * u])

                def draw(d, k, p=p, pos=pos, out=out, text=lab['text'], level=level, colour=colour):
                    a = int(255 * level)
                    start = (p + out * 14 * u) * k
                    end = (pos - out * 30 * u) * k
                    d.line([tuple(start), tuple(end)], fill=WHITE + (int(a * 0.9),), width=max(1, int(2.2 * u * k)))
                    r = 4.5 * u * k
                    d.ellipse([start[0] - r, start[1] - r, start[0] + r, start[1] + r], fill=colour + (a,))
                    anchor = 'l' if out[0] >= 0 else 'r'
                    big = ImageFont.truetype(str(FONTS / 'Aileron-Bold.otf'), int(self.font.size * 1.3))
                    self.spaced(d, (pos[0] * k, pos[1] * k - big.size * 0.5), text, big, colour + (a,), anchor=anchor)
                items.append(draw)
            elif kind == 'gravity':
                t0 = self.voice.word_time(*lab['start'][:2], lab['start'][2])
                t1 = self.voice.word_time(*lab['end'][:2], lab['end'][2], end=True)
                fade = float(smoothstep(min((t_film - t0) / 0.3, (t1 - t_film) / 0.4)))
                if fade <= 0:
                    continue
                com = proj.at('rotor_com', frame)
                p = proj.project(com, frame)
                # gravity is along -x on the stage for this shot
                q = proj.project(com + np.array([-7.0, 0.0, 0.0]), frame)
                dirn = (q - p) / max(np.linalg.norm(q - p), 1e-6)
                a0 = p - dirn * 150 * u
                a1 = p + dirn * 110 * u

                def draw(d, k, a0=a0, a1=a1, dirn=dirn, fade=fade):
                    a = int(255 * fade)
                    d.line([tuple(a0 * k), tuple(a1 * k)], fill=YELLOW + (a,), width=max(2, int(5.0 * u * k)))
                    n = np.array([-dirn[1], dirn[0]])
                    tip = a1 + dirn * 30 * u
                    d.polygon([tuple(tip * k), tuple((a1 + n * 18 * u) * k), tuple((a1 - n * 18 * u) * k)], fill=YELLOW + (a,))
                    big = ImageFont.truetype(str(FONTS / 'Aileron-Bold.otf'), int(self.font.size * 1.25))
                    mid = (a0 + a1) / 2 + n * 22 * u
                    self.spaced(d, (mid[0] * k, mid[1] * k - big.size * 0.5), 'GRAVITY', big, WHITE + (a,), anchor='l' if n[0] >= 0 else 'r')
                items.append(draw)
            elif kind == 'forward':
                t0 = self.voice.word_time(*lab['start'][:2], lab['start'][2])
                fade = float(smoothstep((t_film - t0) / 0.3))
                if fade <= 0:
                    continue
                centre = proj.at('pawl_centre', frame)
                lo, hi = max(fi - 2, 0), min(fi + 3, len(side['t']) - 1)
                moving = side['ch_advance'][hi] - side['ch_advance'][lo] > 2e-3
                level = fade * (1.0 if moving else 0.5)
                # an arc outside the wheel, pointing the way it is driven (clockwise from the back)
                angs = np.radians(np.linspace(215, 125, 28))
                pts = [proj.project(centre + np.array([2.25 * np.cos(a_), 2.25 * np.sin(a_), 0.0]), frame) for a_ in angs]

                def draw(d, k, pts=pts, level=level, moving=moving):
                    a = int(255 * level)
                    colour = YELLOW if moving else WHITE
                    d.line([tuple(q * k) for q in pts], fill=colour + (a,), width=max(2, int(5.5 * u * k)), joint='curve')
                    tip_dir = pts[-1] - pts[-3]
                    tip_dir /= max(np.linalg.norm(tip_dir), 1e-6)
                    n = np.array([-tip_dir[1], tip_dir[0]])
                    tip = pts[-1] + tip_dir * 30 * u
                    d.polygon([tuple(tip * k), tuple((pts[-1] + n * 18 * u) * k), tuple((pts[-1] - n * 18 * u) * k)], fill=colour + (a,))
                items.append(draw)
            elif kind == 'reserve':
                hours = float((side['ch_total_turns'][fi] - side['total_min']) * side['hours_per_turn'])
                hours = max(0.0, min(hours, float(side['reserve_h'])))
                swings = float(side['tau'][fi] - side['tau'][0]) * lab['swing_hz']
                full = side['ch_slip'][fi] > 0 or hours >= float(side['reserve_h']) - 0.05
                p = proj.project(proj.at('barrel', frame), frame)
                w, h = self.size
                pos = np.array([w * (0.06 if self.fmt == 'h' else 0.08), h * (0.14 if self.fmt == 'h' else 0.20)])

                def draw(d, k, pos=pos, hours=hours, swings=swings, full=full):
                    f, sm = self.font, self.small
                    self.spaced(d, (pos[0] * k, pos[1] * k), 'POWER RESERVE', sm, WHITE + (235,))
                    big = ImageFont.truetype(str(FONTS / 'Aileron-Heavy.otf'), int(f.size * 2.1))
                    txt = f'{hours:.0f} h'
                    d.text((pos[0] * k, pos[1] * k + sm.size * 1.35), txt, font=big, fill=(YELLOW if full else WHITE) + (255,))
                    self.spaced(d, (pos[0] * k, pos[1] * k + sm.size * 1.5 + big.size * 1.15), f'{int(round(swings, -1)):,} SWINGS OF THE ARM', sm, WHITE + (220,))
                items.append(draw)
            elif kind == 'slip':
                s = side['ch_slip']
                frac = float(s[fi] - np.floor(s[fi]))
                # shown from the start of a slip until shortly after it
                recent = np.where(np.diff(np.floor(s[:fi + 2] + 1e-9)) > 0)[0]
                started = np.where(np.diff((s[:fi + 2] > np.floor(s[fi] + 1e-9) + 1e-4).astype(int)) > 0)[0]
                sliding = 1e-3 < frac < 0.999
                since = (fi - recent[-1]) / FPS if len(recent) else 9.0
                level = 1.0 if sliding else float(smoothstep(1 - since / 0.7))
                if level <= 0.01:
                    continue
                p = proj.project(proj.at('bridle_end', frame), frame)
                c = proj.project(proj.at('barrel', frame), frame)
                out = (c - p) / max(np.linalg.norm(c - p), 1e-6)
                pos = p + out * 120 * u

                def draw(d, k, p=p, pos=pos, out=out, level=level, text=lab['text']):
                    a = int(255 * level)
                    d.line([tuple((p + out * 16 * u) * k), tuple((pos - out * 20 * u) * k)], fill=WHITE + (int(a * 0.9),), width=max(1, int(2.2 * u * k)))
                    r = 4.5 * u * k
                    q = (p + out * 16 * u) * k
                    d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=YELLOW + (a,))
                    self.spaced(d, (pos[0] * k, pos[1] * k - self.font.size * 0.5), text, self.font, YELLOW + (a,), anchor='m')
                items.append(draw)
            elif kind == 'speed':
                lo, hi = max(fi - 1, 0), min(fi + 1, len(side['t']) - 1)
                rate = float((side['tau'][hi] - side['tau'][lo]) / max(side['t'][hi] - side['t'][lo], 1e-9))
                if 0.7 < rate < 1.5:
                    text = 'REAL TIME' if lab.get('show_real', True) else None
                elif rate <= 0.7:
                    text = f'SLOWED {nice_factor(rate)}×'
                else:
                    text = f'TIME-LAPSE {nice_factor(rate):,}×'
                if text is None:
                    continue
                w, h = self.size
                pos = np.array([w * (0.06 if self.fmt == 'h' else 0.08), h * (0.12 if self.fmt == 'h' else 0.20)])

                def draw(d, k, pos=pos, text=text):
                    self.spaced(d, (pos[0] * k, pos[1] * k), text, self.font, WHITE + (240,))
                items.append(draw)
        return items


def composite(frame, layer):
    rgb, alpha, shadow = layer
    frame = frame * (1 - shadow[..., None])
    return frame * (1 - alpha[..., None]) + rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--format', default='h', choices=['h', 'v'])
    ap.add_argument('--voice', default='brian')
    ap.add_argument('--source', default='renders/final')
    ap.add_argument('--size', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--share', default=None)
    ap.add_argument('--audio', default=None)
    ap.add_argument('--crf', default='15')
    ap.add_argument('--still', default=None, help='FILM_SECONDS:OUT.png[,...] writes composited frames and exits')
    ap.add_argument('--no-captions', action='store_true')
    ap.add_argument('--no-labels', action='store_true', help='with --no-captions: the rendered frame as it is')
    ap.add_argument('--plan', action='store_true', help='print the cut and exit')
    args = ap.parse_args()
    fmt = args.format
    w, h = map(int, args.size.split('x')) if args.size else SIZES[fmt]
    voice = edit.Voice(ROOT, args.voice)
    shots = json.load(open(ROOT / 'generated' / 'film' / 'shots.json'))
    cut, notes, total = edit.plan(ROOT, voice, shots)
    print(f'{args.voice}: {total} frames, {total / FPS:.2f} s')
    for c in cut:
        print(f"  {c['name']:12s} film {c['start'] / FPS:6.2f}-{(c['start'] + c['count']) / FPS:6.2f} s  scene frames {c['source'][0]:6.1f}-{c['source'][-1]:6.1f} of {shots[c['name']]['frames']}")
    for n in notes:
        print('  note:', n)
    if args.plan:
        return
    caps = None if args.no_captions else Captions(voice, fmt, (w, h))
    labels = Labels(fmt, (w, h), voice)
    sides = {}

    def frame_at(g):
        """Composited film frame g (0-based), float RGB."""
        for c in cut:
            if c['start'] <= g < c['start'] + c['count']:
                break
        else:
            return np.zeros((h, w, 3), np.float32)
        name = c['name']
        info = shots[name]
        src = float(c['source'][g - c['start']])
        src = min(max(src, 1.0), float(info['frames']))
        d = ROOT / args.source / f'{name}_{fmt}'
        lo = int(np.floor(src + 1e-6))
        frac = src - lo

        def load(n):
            img = Image.open(d / f'{min(max(n, 1), info["frames"]):06d}.png').convert('RGB')
            if img.size != (w, h):
                img = img.resize((w, h), Image.LANCZOS)
            return np.asarray(img, np.float32) / 255.0
        frame = load(lo) if frac < 0.02 else (load(lo + 1) if frac > 0.98 else load(lo) * (1 - frac) + load(lo + 1) * frac)
        t_film = g / FPS
        if name not in sides:
            z = np.load(ROOT / 'generated' / 'film' / f'{name}_{fmt}.npz')
            sides[name] = {k: z[k] for k in z.files}
        proj = Projector(sides[name], (w, h))
        items = [] if args.no_labels else labels.for_frame(name, info, proj, src, t_film)
        if items:
            frame = composite(frame, labels.render(items))
        if caps is not None:
            y = edit.CAPTION_Y.get(name, {}).get(fmt, CAPTION_Y[fmt])
            layer = caps.layer(t_film, y)
            if layer is not None:
                frame = composite(frame, layer)
        env = min(1.0, (g + 1) / 6.0, (total - g) / 20.0)
        if env < 1.0:
            frame = frame * max(env, 0.0)
        return frame

    if args.still:
        for spec in args.still.split(','):
            sec, out = spec.split(':')
            img = frame_at(int(round(float(sec) * FPS)))
            Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(ROOT / out)
            print('wrote', out)
        return
    out = args.out or ('film.mp4' if fmt == 'h' else 'film-vertical.mp4')
    audio = args.audio or f'generated/audio/mix_{args.voice}.wav'
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(FPS), '-i', '-']
    if (ROOT / audio).exists():
        cmd += ['-i', str(ROOT / audio)]
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-crf', args.crf, '-pix_fmt', 'yuv420p',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    if (ROOT / audio).exists():
        cmd += ['-c:a', 'aac', '-b:a', '256k', '-shortest']
    cmd += ['-movflags', '+faststart', str(ROOT / out)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for g in range(total):
        enc.stdin.write((np.clip(frame_at(g), 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise subprocess.CalledProcessError(enc.returncode, cmd)
    print('wrote', out, total, 'frames', f'{total / FPS:.2f} s')
    if args.share:
        seconds = total / FPS
        video_kbps = int(9.6 * 8192 / seconds - 140)
        sw, sh = (1280, 720) if fmt == 'h' else (720, 1280)
        for p in (1, 2):
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(ROOT / out), '-vf', f'scale={sw}:{sh}:flags=lanczos',
                            '-c:v', 'libx264', '-preset', 'slow', '-b:v', f'{video_kbps}k', '-pass', str(p),
                            '-passlogfile', str(ROOT / 'generated' / f'x264pass_{fmt}'), '-pix_fmt', 'yuv420p',
                            *(['-an', '-f', 'null', os.devnull] if p == 1 else
                              ['-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(ROOT / args.share)])], check=True)
        print('wrote', args.share, f'{(ROOT / args.share).stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
