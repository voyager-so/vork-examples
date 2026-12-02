"""Score and sound effects for "A Place on the River", synthesised in numpy (no samples, nothing downloaded).
  python scene/sound.py generated/mix.wav     # 48 kHz stereo 24-bit, 26.0 s, cues taken from the shots' own timings

Score: one beat is 0.61 s, the length of Toro's stride across the stones. The theme is four plucked notes.
Cold, it is in the in scale (D Eb G A Bb); when he lands on the raft it returns in the yo scale (D E G A B):
two notes each rise a semitone and the tune turns from night to gold."""
import os, sys, math, wave
import numpy as np

SR = 48000
DUR = 26.0
N = int(SR * DUR)
rng = np.random.default_rng(7)
OFF = {"s1": 0.0, "s2": 3.5, "s3": 6.5, "s4": 9.5, "s5": 12.5, "s6": 16.0, "s7": 22.0}
BEAT = 0.61


def hz(n):                      # midi note to Hz
    return 440.0 * 2 ** ((n - 69) / 12)


def filt(x, lo=None, hi=None, slope=0.25):
    """Zero-phase band filter by FFT with soft edges (slope as a fraction of the corner)."""
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); g = np.ones_like(f)
    if lo: g *= np.clip((f - lo * (1 - slope)) / (lo * slope), 0, 1) ** 2
    if hi: g *= np.clip((hi * (1 + slope) - f) / (hi * slope), 0, 1) ** 2
    return np.fft.irfft(X * g, len(x))


def noise(n):
    return rng.standard_normal(n)


def env_ad(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(t / max(a, 1e-4), 1.0) * np.exp(-np.maximum(t - a, 0) / d)


class Mix:
    def __init__(self):
        self.L = np.zeros(N + SR); self.R = np.zeros(N + SR)

    def add(self, t, x, gain=1.0, pan=0.0):
        i = int(t * SR)
        if i < 0: x = x[-i:]; i = 0
        n = min(len(x), len(self.L) - i)
        if n <= 0: return
        a = (pan + 1) * math.pi / 4
        self.L[i:i + n] += x[:n] * gain * math.cos(a); self.R[i:i + n] += x[:n] * gain * math.sin(a)


# ------------------------------------------------------------------ instruments
def koto(note, dur=2.2, bright=0.5, bend=0.0):
    """Plucked string (Karplus-Strong) with a soft pick, a touch of pitch bend at the attack."""
    f = hz(note); n = int(dur * SR); p = SR / f; ip = int(p)
    buf = filt(noise(ip + 2), None, 1800 + 5000 * bright) ; buf -= buf.mean()
    out = np.zeros(n); d = buf.copy(); frac = p - ip
    damp = 0.996 - 0.0015 * (f / 440); mixc = 0.5 - 0.12 * bright
    for i in range(n):
        j = i % ip
        out[i] = d[j]
        nxt = d[(j + 1) % ip]
        d[j] = damp * ((1 - mixc) * d[j] + mixc * nxt)
    # body: two gentle resonances, and a short pick click
    out = out + 0.35 * filt(out, 180, 420) + 0.2 * filt(out, 900, 1500)
    if bend:
        t = np.arange(n) / SR; out = np.interp(t + bend * 0.004 * np.exp(-t / 0.06), t, out)
    return out * env_ad(n, 0.002, dur * 0.45) / (np.abs(out).max() + 1e-9)


def flute(note, dur, vib=0.012, breath=0.35, glide_from=None):
    """Breathy end-blown flute: sines with vibrato that grows, plus breath noise round the pitch."""
    n = int(dur * SR); t = np.arange(n) / SR
    f = np.full(n, hz(note))
    if glide_from is not None:
        f = hz(glide_from) + (hz(note) - hz(glide_from)) * np.clip(t / 0.16, 0, 1) ** 0.7
    f = f * (1 + vib * np.clip(t / 0.5, 0, 1) * np.sin(2 * math.pi * 5.1 * t))
    ph = 2 * math.pi * np.cumsum(f) / SR
    x = np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.10 * np.sin(3 * ph) + 0.04 * np.sin(4 * ph)
    br = filt(noise(n), hz(note) * 0.8, hz(note) * 3.2) * 2.2
    a = np.clip(t / 0.09, 0, 1) * np.clip((dur - t) / 0.25, 0, 1)
    chiff = filt(noise(n), 1500, 5000) * np.exp(-t / 0.035) * 0.8
    return (x * (0.85 + 0.15 * np.sin(2 * math.pi * 0.7 * t)) + breath * br + chiff) * a * 0.5


def pad(notes, dur, attack=1.2, release=1.5, bright=900):
    n = int(dur * SR); t = np.arange(n) / SR; x = np.zeros(n)
    for nt in notes:
        for det in (-0.07, 0.0, 0.06):
            f = hz(nt + det); ph = rng.uniform(0, 6.28)
            for h, a in ((1, 1.0), (2, 0.35), (3, 0.16), (4, 0.08)):
                x += a * np.sin(2 * math.pi * f * h * t + ph * h)
    x = filt(x, None, bright)
    return x * np.clip(t / attack, 0, 1) ** 1.5 * np.clip((dur - t) / release, 0, 1) ** 1.5 / (len(notes) * 3)


def bell(note, dur=2.5, level=1.0):
    n = int(dur * SR); t = np.arange(n) / SR; f = hz(note); x = np.zeros(n)
    for r, a, d in ((1.0, 1.0, 1.0), (2.76, 0.35, 0.45), (5.4, 0.15, 0.2), (0.5, 0.25, 1.2)):
        x += a * np.sin(2 * math.pi * f * r * t) * np.exp(-t / (dur * 0.3 * d))
    return x * np.clip(t / 0.004, 0, 1) * level


def thump(f0=95, dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    f = f0 * (1 + 1.2 * np.exp(-t / 0.02)); ph = 2 * math.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / 0.13) + 0.25 * filt(noise(n), 80, 400) * np.exp(-t / 0.03)


# ------------------------------------------------------------------ effects
def wood(freqs, decay, dur=0.3, click=0.5):
    n = int(dur * SR); t = np.arange(n) / SR; x = np.zeros(n)
    for f, a in freqs:
        x += a * np.sin(2 * math.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / (decay * (600 / max(f, 200)) ** 0.5))
    return x + click * filt(noise(n), 1200, 6000) * np.exp(-t / 0.004)


def foot_ticks(strength=1.0):
    """Two wooden feet on stone, a hair apart, and the paper body's soft drum."""
    n = int(0.4 * SR); x = np.zeros(n)
    for dt, f in ((0.0, 1500), (0.016, 1750)):
        w = wood([(f, 1.0), (f * 2.3, 0.4)], 0.012, 0.12, 0.8); i = int(dt * SR); x[i:i + len(w)] += w * 0.5
    t = np.arange(n) / SR
    drum = np.sin(2 * math.pi * 210 * t * (1 + 0.3 * np.exp(-t / 0.02))) * np.exp(-t / 0.05) + 0.6 * filt(noise(n), 300, 2500) * np.exp(-t / 0.03)
    return (x + 0.55 * drum) * strength


def whoosh_up(dur=0.3):
    n = int(dur * SR); t = np.arange(n) / SR
    x = filt(noise(n), 500, 4000) * np.sin(math.pi * t / dur) ** 2
    return x * (0.4 + 0.6 * t / dur)


def splash(dur=1.1):
    n = int(dur * SR); t = np.arange(n) / SR
    body = filt(noise(n), 250, 2600) * np.exp(-t / 0.12) + 0.6 * filt(noise(n), 1800, 9000) * np.exp(-t / 0.22) * np.clip(t / 0.01, 0, 1)
    x = body
    for _ in range(14):                       # drops falling back
        t0 = rng.uniform(0.18, 0.75); f = rng.uniform(1400, 4200); m = int(0.05 * SR); tt = np.arange(m) / SR
        blip = np.sin(2 * math.pi * f * (1 + 0.6 * tt / 0.05) * tt) * np.exp(-tt / 0.012) * rng.uniform(0.1, 0.3)
        i = int(t0 * SR); x[i:i + m] += blip[:max(0, min(m, n - i))]
    return x


def flame_flare(dur=1.3):
    n = int(dur * SR); t = np.arange(n) / SR
    x = filt(noise(n), 90, 1400) * (0.6 + 0.4 * np.sin(2 * math.pi * 23 * t + 3 * np.sin(2 * math.pi * 7 * t)))
    return x * np.clip(t / 0.07, 0, 1) * np.exp(-t / 0.35)


def flame_gutter(dur=0.9):
    n = int(dur * SR); t = np.arange(n) / SR
    flut = np.clip(np.sin(2 * math.pi * 31 * t) * np.sin(2 * math.pi * 17 * t), 0, 1)
    return filt(noise(n), 150, 2200) * flut * np.exp(-t / 0.4) * np.clip(t / 0.03, 0, 1)


def wind(dur=2.6):
    n = int(dur * SR); t = np.arange(n) / SR
    sw = np.exp(-((t - dur * 0.42) / (dur * 0.24)) ** 2)
    low = filt(noise(n), 180, 700) * sw
    reeds = filt(noise(n), 2500, 9000) * sw ** 1.5 * (0.6 + 0.4 * np.sin(2 * math.pi * 6.3 * t + 2 * np.sin(2 * math.pi * 1.1 * t)))
    return low, reeds


def water_bed():
    n = N + SR; t = np.arange(n) / SR
    a = filt(noise(n), 200, 1400) * (0.55 + 0.45 * np.sin(2 * math.pi * 0.23 * t + 1)) * 0.5
    b = filt(noise(n), 900, 4200) * (0.5 + 0.5 * np.sin(2 * math.pi * 0.37 * t)) ** 2 * 0.35
    laps = np.zeros(n)
    for _ in range(46):
        t0 = rng.uniform(0, DUR); m = int(rng.uniform(0.12, 0.3) * SR); tt = np.arange(m) / SR
        lap = filt(noise(m), 400, 2600) * np.sin(math.pi * tt / tt[-1]) ** 2 * rng.uniform(0.3, 1.0)
        i = int(t0 * SR); laps[i:i + m] += lap[:n - i]
    return a + b + 0.6 * laps


def crickets():
    n = N + SR; t = np.arange(n) / SR; x = np.zeros(n)
    for f, rate, ph in ((4300, 2.3, 0.0), (4750, 1.9, 0.4), (5200, 2.7, 0.7)):
        chirp = (np.sin(2 * math.pi * rate * t + ph * 6) > 0.55) * (0.5 + 0.5 * np.sin(2 * math.pi * 38 * t))
        x += np.sin(2 * math.pi * f * t) * chirp
    return x / 3


# ------------------------------------------------------------------ the film
def build():
    m = Mix()
    D2, A2, D3, G3, A3, Bb3, D4, Eb4, E4, G4, A4, Bb4, B4, D5, Eb5, E5, G5, A5, B5, D6 = 38, 45, 50, 55, 57, 58, 62, 63, 64, 67, 69, 70, 71, 74, 75, 76, 79, 81, 83, 86
    # ---- ambience: water all through, crickets in the cold, both ducked under the music at the end
    t = np.arange(N + SR) / SR
    w = water_bed()
    m.add(0, w * (0.75 + 0.25 * np.sin(2 * math.pi * 0.11 * t)), 0.050, -0.25); m.add(0, np.roll(w, SR // 3), 0.045, 0.3)
    cr = crickets() * (1 - 0.75 * np.clip((t - 3.0) / 3.0, 0, 1) + 0.6 * np.clip((t - 12.5) / 2, 0, 1) * (1 - np.clip((t - 19.3) / 0.6, 0, 1)))
    m.add(0, filt(cr, 3500, 6500), 0.012, 0.5); m.add(0, np.roll(filt(cr, 3500, 6500), SR // 2), 0.009, -0.6)
    # ---- shot 1 (0-3.5): cold. A low fifth, the theme alone, two far glints when the lanterns show
    m.add(0.0, pad([D2, A2, D3], 7.0, 1.5, 3.0, 600), 0.26)
    for i, (nt, tt) in enumerate(((A4, 0.30), (D5, 0.30 + BEAT), (Eb5, 0.30 + 2 * BEAT), (D5, 0.30 + 3.5 * BEAT))):
        m.add(tt, koto(nt, 2.4, 0.35, 1.0), 0.20, -0.2 + 0.1 * i)
    m.add(1.28, bell(A5 + 12, 2.2), 0.045, 0.5); m.add(1.28 + BEAT, bell(D6 + 12, 2.4), 0.04, 0.6)
    for tl, st in ((1.97, 0.8), (2.81, 0.5), (3.21, 0.5)):
        m.add(tl, foot_ticks(st), 0.10, -0.3)
    # ---- shot 2 (3.5-6.5): they come. The warm scale answers; a flute rises
    o = OFF["s2"]
    m.add(o - 0.3, pad([D3, A3, E4, B4], 5.8, 1.6, 2.2, 1500), 0.20)
    for i, nt in enumerate((D4, A4, E5, G5, A5, B5, D6)):
        m.add(o + 0.1 + i * BEAT / 2, koto(nt, 2.0, 0.6, 0.6), 0.15, -0.5 + 0.16 * i)
    m.add(o + 0.9, flute(D5, 0.62), 0.16, 0.2); m.add(o + 0.9 + BEAT, flute(E5, 0.62, glide_from=D5), 0.17, 0.2)
    m.add(o + 0.9 + 2 * BEAT, flute(G5, 0.62, glide_from=E5), 0.18, 0.2); m.add(o + 0.9 + 3 * BEAT, flute(A5, 1.5, glide_from=G5), 0.19, 0.2)
    m.add(o + 1.18, whoosh_up(0.16), 0.03); m.add(o + 1.33, foot_ticks(0.7), 0.10, -0.1); m.add(o + 1.33, bell(A5, 1.5), 0.05)
    # ---- shot 3 (6.5-9.5): the stones. One hop a beat, a note and a soft drum on every landing; then the stumble
    o = OFF["s3"]
    m.add(o - 0.2, pad([D3, A3, D4, E4, A4], 2.6, 0.4, 0.8, 1800), 0.20)
    ost = (D4, A4, E4, A4, G4, A4, B4, A4, D5, A4)
    for i in range(7):
        m.add(o + 0.0 + i * BEAT / 2, koto(ost[i % len(ost)], 0.9, 0.7), 0.10, 0.3 * (-1) ** i)
    for (tk, tl), nts in zip(((0.25, 0.54), (0.85, 1.15), (1.46, 1.79)), ((G4, D5), (A4, E5), (B4, G5))):
        m.add(o + tk, whoosh_up(tl - tk), 0.05, -0.4 + tk * 0.4)
        m.add(o + tl, foot_ticks(1.0), 0.13, -0.4 + tl * 0.4); m.add(o + tl, thump(88), 0.17)
        for nt in nts:
            m.add(o + tl, koto(nt, 1.8, 0.8, 1.0), 0.19, -0.3 + tl * 0.3)
    m.add(o + 1.79, bell(A5, 1.6), 0.05)
    # the stumble: the cold note intrudes, a shiver of plucks
    for i in range(9):
        m.add(o + 1.95 + i * 0.075, koto((Eb5, D5, Bb4)[i % 3], 0.5, 0.5), 0.085 * (1 - i / 12), 0.4 - 0.1 * i)
    m.add(o + 1.9, pad([D3, A3, Eb4, Bb4], 2.4, 0.4, 1.2, 1100), 0.16)
    # ---- shot 4 (9.5-12.5): out of stones. A long reaching note, bells for the lanterns going by; then it falls
    o = OFF["s4"]
    m.add(o - 0.1, pad([D3, A3, E4, A4], 2.4, 0.8, 1.2, 1500), 0.17); m.add(o + 1.9, pad([D3, G3, Bb3, D4], 2.6, 0.9, 1.5, 900), 0.17)
    m.add(o + 0.35, flute(A5, 1.5, vib=0.016), 0.18, 0.1); m.add(o + 1.75, flute(B5, 0.62, glide_from=A5), 0.17, 0.1)
    for nt, tt in ((A5, 2.35), (G5, 2.35 + BEAT / 2), (E5, 2.35 + BEAT), (D5, 2.35 + 1.5 * BEAT)):
        m.add(o + tt, flute(nt, 0.4, breath=0.45), 0.13 * (1 - (tt - 2.35) * 0.3), 0.1)
    for i, tt in enumerate((0.5, 0.95, 1.3, 1.85, 2.3, 2.75)):
        m.add(o + tt, bell((A5, D6, E5 + 12, B5, A5, G5)[i], 1.8), 0.035, 0.7 - 0.28 * i)
    m.add(o + 1.66, whoosh_up(0.13), 0.03); m.add(o + 1.79, foot_ticks(0.6), 0.10)
    # ---- shot 5 (12.5-16): gone. Wind, the flame gutters; the theme alone, cold, slowing; near silence
    o = OFF["s5"]
    m.add(o - 0.4, pad([D2, A2, D3], 5.2, 1.2, 2.6, 500), 0.24)
    lo, re = wind(2.8)
    m.add(o + 0.35, lo, 0.14, -0.4); m.add(o + 0.35, re, 0.05, 0.5); m.add(o + 0.5, np.roll(re, 4000), 0.04, -0.6)
    m.add(o + 1.25, flame_gutter(0.9), 0.16)
    for nt, tt, g in ((A4, 0.25, 0.17), (D5, 0.25 + BEAT, 0.16), (Eb5, 0.25 + 2 * BEAT, 0.15), (D5, 2.35, 0.12), (Bb4, 2.35 + 1.3 * BEAT, 0.09)):
        m.add(o + tt, koto(nt, 2.6, 0.3, 1.0), g, -0.1)
    # ---- shot 6 (16-22): the turn. Near silence; two knocks; a question; the leap; gold
    o = OFF["s6"]
    m.add(o + 1.2, wood([(520, 1.0), (790, 0.6), (1310, 0.25)], 0.05, 0.35, 0.5), 0.22, 0.25); m.add(o + 1.2, filt(noise(SR // 4), 300, 2000) * env_ad(SR // 4, 0.004, 0.05), 0.05, 0.25)
    m.add(o + 1.2 + 0.449, wood([(540, 1.0), (800, 0.5)], 0.045, 0.3, 0.3), 0.15, 0.25)
    m.add(o + 1.62, koto(A4, 2.0, 0.4, 1.0), 0.13, 0.0)                                   # a question
    m.add(o + 2.14, flute(D5, 0.36, breath=0.5), 0.09, -0.2); m.add(o + 2.50, flute(E5, 0.5, glide_from=D5, breath=0.5), 0.11, -0.2)
    m.add(o + 2.78, whoosh_up(0.16), 0.03); m.add(o + 2.94, foot_ticks(0.7), 0.11)
    # anticipation: a tremolo that climbs, and the breath before the jump
    for i in range(12):
        tt = 3.02 + 0.30 * (i / 12) ** 0.8
        m.add(o + tt, koto((A4, D5, E5, G5)[min(i // 3, 3)], 0.35, 0.6 + 0.03 * i), 0.05 + 0.008 * i, -0.3 + 0.05 * i)
    m.add(o + 3.36, whoosh_up(0.27), 0.09)
    tl = o + 3.63
    m.add(tl, wood([(240, 1.0), (410, 0.7), (660, 0.3)], 0.09, 0.5, 0.4), 0.20, 0.1); m.add(tl, thump(70, 0.6), 0.15)
    m.add(tl + 0.01, splash(1.1), 0.15, 0.15); m.add(tl + 0.02, np.roll(splash(1.0), 300), 0.08, -0.3)
    m.add(tl + 0.03, flame_flare(1.3), 0.17)
    m.add(tl - 0.05, pad([D3, A3, D4, E4, A4, B4], 9.5, 0.25, 3.0, 2400), 0.26)            # gold: the warm chord, to the end
    for i, nt in enumerate((D4, A4, D5, E5, A5, B5)):
        m.add(tl + 0.02 * i, koto(nt, 3.0, 0.85, 0.5), 0.17, -0.5 + 0.2 * i)
    m.add(tl, bell(D6, 3.0), 0.07, 0.3); m.add(tl + 0.3, bell(A5 + 12, 2.5), 0.04, -0.4)
    # the theme, warm: A D E D | G B A
    th = ((A4, 0.55), (D5, 0.55 + BEAT), (E5, 0.55 + 2 * BEAT), (D5, 0.55 + 3 * BEAT))
    for nt, tt in th:
        m.add(tl + tt, koto(nt, 2.4, 0.8, 0.8), 0.20, -0.15); m.add(tl + tt, koto(nt - 12, 2.4, 0.5), 0.09, 0.2)
    m.add(tl + 0.55, flute(A5, 3 * BEAT + 0.3, vib=0.014), 0.13, 0.25)
    for tk, tlnd in ((4.64, 4.83), (5.11, 5.30)):
        m.add(o + tk, whoosh_up(tlnd - tk), 0.035); m.add(o + tlnd, wood([(260, 1.0), (430, 0.6)], 0.07, 0.35, 0.5), 0.15, 0.1)
        m.add(o + tlnd, filt(noise(SR // 3), 400, 3000) * env_ad(SR // 3, 0.005, 0.07), 0.05, 0.1)
    # ---- shot 7 (22-26): among them. The theme's answer with the flute; bells; a last chord
    o = OFF["s7"]
    for nt, tt in ((G5, 0.12), (B5, 0.12 + BEAT), (A5, 0.12 + 2 * BEAT), (D5, 0.12 + 3.5 * BEAT), (E5, 0.12 + 4.5 * BEAT)):
        m.add(o + tt, koto(nt, 2.6, 0.8, 0.8), 0.19, 0.1); m.add(o + tt, koto(nt - 12, 2.6, 0.5), 0.08, -0.3)
    m.add(o + 0.12, flute(G5, 0.62), 0.13, -0.25); m.add(o + 0.12 + BEAT, flute(B5, 0.62, glide_from=G5), 0.14, -0.25)
    m.add(o + 0.12 + 2 * BEAT, flute(A5, 1.8, glide_from=B5, vib=0.015), 0.15, -0.25)
    for i, tt in enumerate((0.3, 0.9, 1.4, 2.0, 2.5, 3.0)):
        m.add(o + tt, bell((D6, A5 + 12, B5, E5 + 12, A5, D6)[i], 2.2), 0.035, -0.7 + 0.28 * i)
    m.add(o + 1.92, whoosh_up(0.15), 0.03); m.add(o + 2.07, wood([(260, 1.0), (430, 0.6)], 0.07, 0.35, 0.5), 0.13, 0.3)
    m.add(o + 2.07, filt(noise(SR // 3), 400, 3000) * env_ad(SR // 3, 0.005, 0.07), 0.045, 0.3)
    for i, nt in enumerate((D3, A3, D4, A4, D5, E5, A5)):                                  # the last chord, rolled
        m.add(o + 2.62 + 0.035 * i, koto(nt, 3.2, 0.75, 0.4), 0.15, -0.6 + 0.2 * i)
    m.add(o + 2.62, bell(D6, 3.0), 0.05)
    # ---- master: gentle room, fades, level, soft ceiling
    L, R = m.L[:N], m.R[:N]
    def room(x, seed):
        r = np.random.default_rng(seed); n = int(1.6 * SR); ir = r.standard_normal(n) * np.exp(-np.arange(n) / (0.45 * SR)); ir = filt(ir, 250, 6000); ir[:int(0.012 * SR)] = 0
        y = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(ir, len(x) + n))[:len(x)]
        return y / (np.abs(ir).sum() ** 0.5 + 1e-9)
    L, R = L + 0.11 * room(L, 1) + 0.04 * room(R, 2), R + 0.11 * room(R, 3) + 0.04 * room(L, 4)
    L = filt(L, 30, 17000); R = filt(R, 30, 17000)
    tt = np.arange(N) / SR
    fade = np.clip(tt / 0.5, 0, 1) * np.clip((DUR - tt) / 1.4, 0, 1) ** 1.3
    L *= fade; R *= fade
    pk = max(np.abs(L).max(), np.abs(R).max())
    g = float(sys.argv[2]) if len(sys.argv) > 2 else 2.2      # sets the programme at about -16.5 LUFS
    L, R = L * g, R * g
    ceil = 0.80                                   # soft knee above 0.6, never past 0.80 (-1.9 dBFS)
    def soft(x):
        a = np.abs(x); k = 0.6
        return np.where(a <= k, x, np.sign(x) * (k + (ceil - k) * np.tanh((a - k) / (ceil - k))))
    return soft(L), soft(R), pk, g


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generated", "mix.wav")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    L, R, pk, g = build()
    st = np.stack([L, R], 1)
    pcm = np.clip(st * (2 ** 23 - 1), -2 ** 23, 2 ** 23 - 1).astype("<i4")
    b = bytearray()
    raw = pcm.astype("<i4").tobytes()
    a = np.frombuffer(raw, np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(3); wf.setframerate(SR); wf.writeframes(a)
    print(f"wrote {out}: raw peak {pk:.3f}, gain {g:.3f}, out peak {np.abs(st).max():.3f} ({20 * math.log10(np.abs(st).max()):.2f} dBFS)")
