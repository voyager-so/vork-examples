"""Lamplighter score and sound effects, synthesised in numpy (no samples). Writes generated/mix.wav (48 kHz stereo 24-bit).

The score follows the light: a lonely music-box theme in D minor over a cold drone; plucked strings mickey-mouse
Pip's hops; a slide whistle and a thump for the fall; a shimmer when the moth arrives; a pizzicato ostinato for the
climb; a held breath; and on the lamp's catch the same theme returns in D major with warm strings and horn.
"""
import math, os, struct, wave
import numpy as np

SR = 48000
rng = np.random.default_rng(3)

# ---------------------------------------------------------------- timeline (seconds, film time)
SHOTS = [("s1", 3.25), ("s1b", 3.0), ("s2", 1.5), ("s3", 2.5), ("s4", 1.25), ("s5r", 2.5), ("s5", 3.5), ("s6a", 1.5), ("s6b", 1.75),
         ("s7", 2.5), ("s8", 3.0), ("s9", 3.5)]
START = {}
_t = 0.0
for n, d in SHOTS:
    START[n] = _t; _t += d
TOTAL = _t          # the mix fades to silence exactly at the last frame


def at(shot, t):
    return START[shot] + t


def note_hz(n):
    """MIDI note number -> Hz."""
    return 440.0 * 2 ** ((n - 69) / 12)


def buf(dur):
    return np.zeros(int(dur * SR) + 1)


def tvec(dur):
    return np.arange(int(dur * SR)) / SR


def env_adsr(n, a, d, s, r, sr=SR):
    a = max(int(a * sr), 1); d = max(int(d * sr), 1); r = max(int(r * sr), 1)
    sus = max(n - a - d - r, 0)
    e = np.concatenate([np.linspace(0, 1, a), np.linspace(1, s, d), np.full(sus, s), np.linspace(s, 0, r)])
    return e[:n] if len(e) >= n else np.pad(e, (0, n - len(e)))


def lowpass(x, fc):
    """One-pole lowpass (applied twice)."""
    a = math.exp(-2 * math.pi * fc / SR)
    y = np.zeros_like(x); z = 0.0
    for _ in range(2):
        out = np.empty_like(x)
        # vectorised IIR via scipy-free trick: use lfilter-like loop in chunks
        z = 0.0
        for i in range(len(x)):
            z = (1 - a) * x[i] + a * z
            out[i] = z
        x = out
    return x


def fft_filter(x, lo=None, hi=None, order=4):
    """Zero-phase smooth band filter in the frequency domain."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    g = np.ones_like(f)
    if lo:
        g *= 1 / np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** (2 * order))
    if hi:
        g *= 1 / np.sqrt(1 + (f / hi) ** (2 * order))
    return np.fft.irfft(X * g, n)


def resonator(x, f0, q):
    """Two-pole resonant bandpass (biquad), sample loop."""
    w = 2 * math.pi * f0 / SR; alpha = math.sin(w) / (2 * q)
    b0, b2 = alpha, -alpha; a0 = 1 + alpha; a1 = -2 * math.cos(w); a2 = 1 - alpha
    b0 /= a0; b2 /= a0; a1 /= a0; a2 /= a0
    y = np.zeros_like(x); x1 = x2 = y1 = y2 = 0.0
    for i in range(len(x)):
        v = b0 * x[i] + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v
    return y


# ---------------------------------------------------------------- instruments (mono)
def celesta(f, dur=2.2, vel=1.0):
    t = tvec(dur)
    idx = 2.2 * np.exp(-t * 7)
    mod = np.sin(2 * np.pi * f * 3.5 * t) * idx
    x = np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 2.6)
    x += 0.25 * np.sin(2 * np.pi * f * 4.07 * t) * np.exp(-t * 9)
    x += 0.12 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t * 3.5)
    att = np.minimum(t / 0.002, 1)
    return x * att * vel * 0.5


def musicbox(f, dur=2.6, vel=1.0):
    t = tvec(dur)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 2.0)
    x += 0.4 * np.sin(2 * np.pi * f * 3.01 * t) * np.exp(-t * 5)
    x += 0.15 * np.sin(2 * np.pi * f * 5.2 * t) * np.exp(-t * 11)
    x += 0.08 * np.sin(2 * np.pi * f * 8.9 * t) * np.exp(-t * 20)
    tick = rng.standard_normal(len(t)) * np.exp(-t * 900) * 0.15
    return (x * np.minimum(t / 0.001, 1) + tick) * vel * 0.45


def pluck(f, dur=0.9, vel=1.0, bright=0.5):
    """Karplus-Strong pizzicato."""
    n = int(dur * SR); p = max(int(SR / f), 2)
    ring = rng.uniform(-1, 1, p)
    ring = fft_filter(np.tile(ring, 4), hi=2000 + 6000 * bright)[:p] if p > 16 else ring
    out = np.zeros(n)
    decay = 0.996 - 0.004 * (1 - bright)
    i = 0
    buf_ = ring.copy()
    for k in range(n):
        out[k] = buf_[i]
        nxt = (i + 1) % p
        buf_[i] = decay * 0.5 * (buf_[i] + buf_[nxt])
        i = nxt
    t = np.arange(n) / SR
    return out * np.exp(-t * 3.0) * vel * 0.6


def strings(freqs, dur, vel=1.0, attack=0.8, release=1.2, bright=1800, vib=5.2):
    """Ensemble pad: detuned saws with vibrato, filtered."""
    t = tvec(dur)
    x = np.zeros(len(t))
    for f in freqs:
        for d in (-0.11, -0.04, 0.0, 0.05, 0.12):
            ff = f * 2 ** (d / 12)
            ph = 2 * np.pi * np.cumsum(ff * (1 + 0.004 * np.sin(2 * np.pi * (vib + d) * t + rng.uniform(0, 6)))) / SR
            saw = 2 * ((ph / (2 * np.pi)) % 1.0) - 1
            x += saw / 5
    x = fft_filter(x, lo=60, hi=bright, order=2)
    e = env_adsr(len(t), attack, 0.3, 0.85, release)
    return x * e * vel * 0.12 / max(len(freqs), 1) ** 0.5


def horn(freqs, dur, vel=1.0, attack=0.25):
    t = tvec(dur)
    x = np.zeros(len(t))
    for f in freqs:
        ph = 2 * np.pi * f * t
        x += sum(np.sin(k * ph) / k ** 1.3 for k in range(1, 9))
    e = env_adsr(len(t), attack, 0.4, 0.8, 0.9)
    x = fft_filter(x, hi=1400, order=2)
    return x * e * vel * 0.08 / max(len(freqs), 1) ** 0.5


def timp(f=55, dur=1.4, vel=1.0):
    t = tvec(dur)
    fr = f * (1 + 0.3 * np.exp(-t * 30))
    x = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 3.2)
    x += fft_filter(rng.standard_normal(len(t)), hi=400) * np.exp(-t * 25) * 0.6
    return x * vel * 0.7


def drone(f, dur, vel=1.0):
    t = tvec(dur)
    x = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 2.003 * t) + 0.25 * np.sin(2 * np.pi * f * 3.01 * t)
    x *= 1 + 0.15 * np.sin(2 * np.pi * 0.21 * t)
    e = env_adsr(len(t), 1.5, 0.5, 0.9, 1.5)
    return x * e * vel * 0.06


# ---------------------------------------------------------------- sound effects
def noise(dur):
    return rng.standard_normal(int(dur * SR))


def tink(f=2800, dur=0.25, vel=1.0):
    t = tvec(dur)
    x = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * dcy) for a, r, dcy in ((1, 1, 30), (0.6, 1.52, 40), (0.35, 2.31, 55), (0.2, 3.17, 70)))
    return x * vel * 0.18


def pat(dur=0.08, vel=1.0):
    t = tvec(dur)
    return fft_filter(noise(dur), lo=150, hi=1800) * np.exp(-t * 70) * vel * 0.35


def clank(f=420, dur=0.7, vel=1.0):
    t = tvec(dur)
    x = sum(a * np.sin(2 * np.pi * f * r * t + rng.uniform(0, 6)) * np.exp(-t * dcy)
            for a, r, dcy in ((1, 1, 9), (0.7, 2.76, 14), (0.5, 5.4, 22), (0.3, 8.93, 30), (0.25, 1.47, 11)))
    x += fft_filter(noise(dur), lo=800) * np.exp(-t * 80) * 0.5
    return x * vel * 0.3


def thump(dur=0.5, vel=1.0):
    t = tvec(dur)
    x = np.sin(2 * np.pi * 70 * t * (1 - 0.3 * t)) * np.exp(-t * 14)
    x += fft_filter(noise(dur), hi=300) * np.exp(-t * 30) * 0.8
    return x * vel * 0.8


def whirr(dur, f0=420, f1=900, vel=1.0):
    t = tvec(dur)
    fr = np.linspace(f0, f1, len(t))
    ph = np.cumsum(fr) / SR
    saw = 2 * (ph % 1.0) - 1
    x = fft_filter(saw, lo=200, hi=2500) * (0.7 + 0.3 * np.sin(2 * np.pi * 37 * t))
    clicks = (np.sin(2 * np.pi * np.cumsum(fr / 18) / SR) > 0.97).astype(float)
    x += fft_filter(clicks, lo=1500) * 0.6
    e = env_adsr(len(t), 0.02, 0.05, 0.9, 0.05)
    return x * e * vel * 0.12


def creak(dur, f0=260, f1=420, vel=1.0):
    t = tvec(dur)
    rate = np.linspace(28, 60, len(t)) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    ph = np.cumsum(rate) / SR
    pulses = (np.diff(np.floor(ph), prepend=0) > 0).astype(float)
    x = resonator(pulses, (f0 + f1) / 2, 6) + 0.6 * resonator(pulses, f1 * 1.7, 9)
    e = env_adsr(len(t), 0.05, 0.1, 0.9, 0.1)
    return x * e * vel * 0.9


def slide_whistle(dur, f0, f1, vel=1.0):
    t = tvec(dur)
    fr = f0 * (f1 / f0) ** (t / dur)
    x = np.sin(2 * np.pi * np.cumsum(fr * (1 + 0.006 * np.sin(2 * np.pi * 6 * t))) / SR)
    x += fft_filter(noise(dur), lo=1500, hi=4000) * 0.04
    e = env_adsr(len(t), 0.03, 0.05, 0.9, 0.08)
    return x * e * vel * 0.12


def flutter(dur, rate=15, vel=1.0):
    t = tvec(dur)
    am = (0.5 + 0.5 * np.sin(2 * np.pi * rate * t)) ** 2
    x = fft_filter(noise(dur), lo=180, hi=1400) * am
    e = env_adsr(len(t), 0.15, 0.1, 1.0, 0.2)
    return x * e * vel * 0.05


def wind(dur, vel=1.0):
    n = noise(dur)
    t = tvec(dur)
    x = fft_filter(n, lo=80, hi=700, order=2)
    gust = 0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t + 1) * np.sin(2 * np.pi * 0.07 * t)
    return x * gust * vel * 0.04


def drip(vel=1.0):
    t = tvec(0.3)
    f = 1200 * (1 + 1.5 * np.exp(-t * 60))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 25) * vel * 0.06


def rain_bed(dur, vel=1.0):
    """Drizzle: a soft high hiss (many tiny drops) with a slow swell, plus a darker wash off the walls."""
    t = tvec(dur)
    hiss = fft_filter(noise(dur), lo=2500, hi=11000, order=2)
    wash = fft_filter(noise(dur), lo=300, hi=2000, order=2)
    sw = 0.8 + 0.2 * np.sin(2 * np.pi * 0.11 * t + 0.4)
    return (hiss * 0.05 + wash * 0.025) * sw * vel


def raintap(vel=1.0, hard=False):
    """One drop landing: on stone a soft tick, on tin a tiny ring."""
    d = 0.12 if not hard else 0.35
    t = tvec(d)
    n = fft_filter(noise(d), lo=1500, hi=9000, order=2) * np.exp(-t * 180)
    if hard:
        f = rng.uniform(2600, 4200)
        ring = np.sin(2 * np.pi * f * t) * np.exp(-t * 28) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 45)
        return (n * 0.5 + ring * 0.35) * vel * 0.12
    return n * vel * 0.08


def squeak(vel=1.0):
    t = tvec(0.14)
    f = 4200 + 1800 * np.sin(np.pi * t / 0.14) - 600 * t / 0.14
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / 0.14) ** 2 * vel * 0.05


def sniff(vel=1.0):
    t = tvec(0.06)
    return fft_filter(noise(0.06), lo=2500, hi=7000, order=2) * np.sin(np.pi * t / 0.06) * vel * 0.05


def sputter(dur=0.6, vel=1.0):
    """The flame guttering: a crackly fizz that dies away."""
    t = tvec(dur)
    cr = (rng.uniform(0, 1, len(t)) < 0.004) * rng.uniform(0.3, 1.0, len(t))
    cr = np.convolve(cr, np.exp(-np.arange(200) / 25.0), mode="same")
    fz = fft_filter(noise(dur), lo=800, hi=5000, order=2) * 0.3
    return (cr * 0.4 + fz) * np.exp(-t * 4.5) * vel * 0.12


def whoosh(dur, vel=1.0, rising=True):
    t = tvec(dur)
    x = noise(dur)
    lo = fft_filter(x, lo=300, hi=1200); hi = fft_filter(x, lo=1500, hi=6000)
    k = t / dur if rising else 1 - t / dur
    y = lo * (1 - k) + hi * k
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    return y * e * vel * 0.25


def sparkle(dur, vel=1.0):
    out = np.zeros(int(dur * SR))
    for k in range(int(dur * 40)):
        s = rng.uniform(0, dur - 0.15)
        f = rng.uniform(3000, 7500)
        tk = tink(f, 0.12, rng.uniform(0.2, 0.6))
        i = int(s * SR); out[i:i + len(tk)] += tk[:len(out) - i]
    return out * vel * 0.4


def ignition(vel=1.0):
    t = tvec(1.6)
    whump = fft_filter(noise(1.6), hi=500) * np.exp(-t * 6) * np.minimum(t / 0.02, 1)
    hiss = fft_filter(noise(1.6), lo=2500, hi=9000) * (0.05 + 0.95 * np.exp(-t * 4)) * 0.25
    return (whump * 0.9 + hiss) * vel * 0.5


def gas_hum(dur, vel=1.0):
    t = tvec(dur)
    x = fft_filter(noise(dur), lo=3000, hi=8000) * 0.06 + 0.2 * np.sin(2 * np.pi * 120 * t) * (1 + 0.1 * np.sin(2 * np.pi * 3 * t))
    e = env_adsr(len(t), 0.4, 0.1, 1.0, 0.8)
    return x * e * vel * 0.03


# ---------------------------------------------------------------- mixing helpers
class Mix:
    def __init__(self, dur):
        self.L = buf(dur); self.R = buf(dur)
        self.mL = buf(dur); self.mR = buf(dur)   # music bus (gets its own reverb)

    def add(self, x, t, pan=0.0, gain=1.0, music=False):
        i = int(t * SR)
        if i >= len(self.L) or i + len(x) <= 0:
            return
        if i < 0:
            x = x[-i:]; i = 0
        x = x[:len(self.L) - i]
        gl = math.cos((pan + 1) * math.pi / 4) * gain; gr = math.sin((pan + 1) * math.pi / 4) * gain
        if music:
            self.mL[i:i + len(x)] += x * gl; self.mR[i:i + len(x)] += x * gr
        else:
            self.L[i:i + len(x)] += x * gl; self.R[i:i + len(x)] += x * gr


def reverb_ir(dur=2.8, decay=2.2, seed=1, lp=6000):
    r = np.random.default_rng(seed)
    t = tvec(dur)
    irL = r.standard_normal(len(t)) * np.exp(-t * 6.9 / decay)
    irR = r.standard_normal(len(t)) * np.exp(-t * 6.9 / decay)
    irL = fft_filter(irL, lo=120, hi=lp); irR = fft_filter(irR, lo=120, hi=lp)
    irL[:int(0.012 * SR)] = 0; irR[:int(0.017 * SR)] = 0
    return irL / np.sqrt((irL ** 2).sum()), irR / np.sqrt((irR ** 2).sum())


def convolve(x, ir):
    n = len(x) + len(ir) - 1
    N = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:len(x)]
    return y


# ---------------------------------------------------------------- the score
D_MIN = {"D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "Bb": 70, "C": 72, "D5": 74, "E5": 76, "F5": 77, "G5": 79, "A5": 81}


def theme(mode="minor"):
    """Four-bar lullaby theme as (beat, midi, length) at 1 beat = 0.5 s. Major version raises F to F#."""
    m = [(0, 74, 1), (1, 72, 0.5), (1.5, 70, 0.5), (2, 69, 1.5), (3.5, 65, 0.5), (4, 67, 1), (5, 69, 0.5), (5.5, 70, 0.5), (6, 69, 2)]
    if mode == "major":
        m = [(b, n + (1 if n % 12 == 5 else 0) + (1 if n % 12 == 0 else 0) if False else n, l) for b, n, l in m]
        conv = {65: 66, 72: 73, 70: 71}
        m = [(b, conv.get(n, n), l) for b, n, l in m]
    return m


def build(out_path):
    mix = Mix(TOTAL)
    beat = 0.5
    # ---- ambience: the drizzle the whole film, a little wind under it, drops ticking on stone and dripping
    mix.add(rain_bed(TOTAL), 0.0, 0.0, 1.0)
    mix.add(wind(TOTAL, 0.6), 0.0, 0.0, 1.0)
    for k in range(int(TOTAL * 9)):
        mix.add(raintap(rng.uniform(0.3, 1.0)), rng.uniform(0, TOTAL), rng.uniform(-0.8, 0.8), 1.0)
    for k in range(int(TOTAL * 0.8)):
        mix.add(drip(rng.uniform(0.5, 1.0)), rng.uniform(0, TOTAL), rng.uniform(-0.7, 0.7), 1.0)
    # ---- cold opening: drone on D and A, music box theme (minor)
    mix.add(drone(note_hz(38), START["s7"] + 1.6), 0.0, 0.0, 1.0, music=True)
    mix.add(drone(note_hz(45), START["s7"] + 1.6), 0.0, 0.0, 0.6, music=True)
    t0 = 0.4
    for b, n, l in theme("minor"):
        mix.add(musicbox(note_hz(n)), t0 + b * beat, 0.15, 0.9, music=True)
    mix.add(strings([note_hz(50), note_hz(57), note_hz(62)], 4.5, 0.7, attack=1.5, release=1.5, bright=1100), 0.0, 0.0, 1.0, music=True)
    # ---- shot 1 hops: a pizzicato on each landing, stepping up the scale; tiny metal tinks and rubber pats
    hop0 = START["s1"] + 0.12
    scale = [62, 64, 65, 67, 69, 67, 65, 64, 62, 64]
    for k in range(10):
        land = hop0 + k * 0.27 + 0.19
        mix.add(pluck(note_hz(scale[k] + 12), 0.6, 0.55, 0.6), land, 0.3 - k * 0.06, 0.8, music=True)
        mix.add(tink(2600 + 150 * (k % 3), 0.2, 0.5), land, 0.3 - k * 0.06, 0.7)
        mix.add(pat(0.08, 0.8), land, 0.3 - k * 0.06, 0.8)
    # ---- shot 1b: the mouse. Patter while it runs, sniffs, a squeak as it rears; a tiptoe pizzicato; a sigh after
    m0 = START["s1b"]
    for tt in np.arange(0.0, 0.56, 1 / 18):
        mix.add(pat(0.03, 0.35), m0 + tt, 0.4 - tt, 0.6)
    for tt in np.arange(1.75, 2.4, 1 / 20):
        mix.add(pat(0.03, 0.35), m0 + tt, -0.1 - (tt - 1.75), 0.6)
    for tt in (0.7, 0.82, 0.95, 1.4, 1.52):
        mix.add(sniff(0.8), m0 + tt, -0.05, 0.8)
    mix.add(squeak(0.9), m0 + 1.12, -0.05, 0.8)
    for k, n in enumerate([74, 76, 74, 79]):
        mix.add(pluck(note_hz(n + 12), 0.35, 0.35, 0.9), m0 + 0.05 + k * 0.13, 0.3, 0.7, music=True)
    for k, n in enumerate([79, 81, 83]):
        mix.add(pluck(note_hz(n + 12), 0.3, 0.3, 0.9), m0 + 1.78 + k * 0.08, -0.3, 0.7, music=True)
    mix.add(musicbox(note_hz(69), 2.4, 0.5), m0 + 2.3, 0.0, 0.9, music=True)
    mix.add(musicbox(note_hz(65), 2.4, 0.45), m0 + 2.62, 0.0, 0.9, music=True)
    # ---- shot 2: the futile hop; harp-ish rising pluck run, then a deflated two-note fall
    s2 = START["s2"]
    for k, n in enumerate([62, 66, 69, 74, 78, 81]):
        mix.add(pluck(note_hz(n), 0.8, 0.45, 0.8), s2 + 0.4 + k * 0.035, -0.2, 0.7, music=True)
    mix.add(whirr(0.25, 500, 1400, 0.8), s2 + 0.38, -0.2)
    mix.add(whirr(0.3, 1200, 500, 0.6), s2 + 0.95, -0.2)
    mix.add(tink(2500, 0.2, 0.6), s2 + 0.9, -0.2); mix.add(pat(0.08, 1.0), s2 + 0.9, -0.2)
    mix.add(celesta(note_hz(69), 1.5, 0.5), s2 + 1.05, 0, 0.8, music=True)
    mix.add(celesta(note_hz(68), 1.5, 0.45), s2 + 1.3, 0, 0.8, music=True)
    # ---- shot 3: stretching (rising tremolo strings + servo whirr), wobble (creaks), the fall (slide whistle)
    s3 = START["s3"]
    mix.add(whirr(0.45, 380, 1600, 1.0), s3 + 0.42, 0.1)
    trem = strings([note_hz(62), note_hz(69)], 1.4, 0.8, attack=0.4, release=0.3, bright=2500, vib=9)
    trem *= 0.6 + 0.4 * np.sin(2 * np.pi * 11 * tvec(1.4 + 1 / SR)[:len(trem)])
    mix.add(trem, s3 + 0.35, 0.0, 1.0, music=True)
    mix.add(creak(0.5, 240, 380, 0.7), s3 + 1.3, -0.1)
    mix.add(creak(0.45, 280, 420, 0.8), s3 + 1.75, 0.1)
    mix.add(creak(0.35, 300, 480, 0.9), s3 + 2.08, 0.15)
    mix.add(slide_whistle(0.85, 1400, 380, 0.9), s3 + 2.1, 0.3, 1.0)
    # ---- shot 4: landing thump + clank + lid clap; the music drops to a lonely two-note sigh
    s4 = START["s4"]
    hit = s4 + 0.2
    mix.add(thump(0.6, 1.0), hit, 0.2, 1.0)
    mix.add(clank(380, 0.9, 0.9), hit, 0.2, 1.0)
    mix.add(clank(900, 0.4, 0.5), hit + 0.02, 0.2, 0.8)
    mix.add(timp(49, 1.6, 0.6), hit, 0.0, 0.8, music=True)
    mix.add(thump(0.4, 0.4), hit + 0.2, 0.2, 0.6)
    mix.add(musicbox(note_hz(69), 2.5, 0.6), s4 + 0.7, 0.1, 0.9, music=True)
    mix.add(musicbox(note_hz(65), 2.5, 0.55), s4 + 1.05, 0.1, 0.9, music=True)
    # ---- shot 5r: rain on Pip. Drops ring on his tin; the fat drop on the glass, the flame sputters, the lid clinks
    r0 = START["s5r"]
    mix.add(strings([note_hz(50), note_hz(53), note_hz(57)], 2.6, 0.55, attack=0.8, release=1.0, bright=850), r0, 0.0, 1.0, music=True)
    for tt in np.sort(rng.uniform(0.05, 2.5, 15)):
        if abs(tt - 1.2) > 0.12:
            mix.add(raintap(rng.uniform(0.6, 1.0), hard=True), r0 + tt, rng.uniform(-0.3, 0.3), 1.0)
    mix.add(raintap(1.6, hard=True), r0 + 1.2, 0.0, 1.0)
    mix.add(tink(5800, 0.4, 0.6), r0 + 1.2, 0.0, 0.8)
    mix.add(sputter(0.8, 1.0), r0 + 1.22, 0.0, 1.0)
    mix.add(clank(1500, 0.3, 0.35), r0 + 1.33, 0.0, 0.8)
    mix.add(musicbox(note_hz(62), 2.0, 0.4), r0 + 1.6, 0.0, 0.9, music=True)
    # ---- shot 5: alone (low strings, minor), the moth (flutter, shimmering celesta), the flame lifts (first warmth)
    s5 = START["s5"]
    mix.add(strings([note_hz(50), note_hz(53), note_hz(57)], 2.2, 0.6, attack=0.6, release=1.0, bright=900), s5, 0.0, 1.0, music=True)
    mix.add(flutter(1.5, 15, 1.0), s5 + 0.3, -0.5, 1.0)
    mix.add(flutter(1.0, 16, 1.0), s5 + 2.6, -0.2, 1.0)
    for k, n in enumerate([81, 86, 88, 93, 88, 86]):
        mix.add(celesta(note_hz(n), 1.6, 0.35), s5 + 0.5 + k * 0.17, -0.4 + k * 0.08, 0.7, music=True)
    land = s5 + 1.75
    mix.add(tink(5200, 0.15, 0.3), land, 0.0, 0.6)
    mix.add(strings([note_hz(62), note_hz(66), note_hz(69), note_hz(74)], 2.6, 0.75, attack=0.6, release=1.0, bright=1800), land + 0.05, 0.0, 1.0, music=True)
    mix.add(celesta(note_hz(78), 1.8, 0.4), land + 0.15, 0.1, 0.8, music=True)
    mix.add(celesta(note_hz(81), 1.8, 0.4), land + 0.35, 0.1, 0.8, music=True)
    mix.add(whirr(0.35, 300, 700, 0.6), s5 + 2.85, 0.0)
    # ---- shot 6: the climb; a pizzicato ostinato rising with each grab, clangs on the pipe, winch whirrs
    s6 = START["s6a"]
    ost = [62, 69, 66, 69, 64, 71, 67, 71, 66, 73, 69, 73, 67, 74, 71, 74]
    for k, n in enumerate(ost):
        mix.add(pluck(note_hz(n + 12 if k % 4 == 0 else n), 0.5, 0.5, 0.6), s6 + k * 0.2, -0.3 + 0.04 * k, 0.85, music=True)
    mix.add(strings([note_hz(50), note_hz(57)], 3.4, 0.55, attack=1.0, release=0.5, bright=1500), s6, 0.0, 1.0, music=True)
    for tt in (0.4, 1.36):
        mix.add(whirr(0.22, 700, 1700, 0.8), s6 + tt - 0.2, -0.3)
        mix.add(clank(620, 0.7, 0.6), s6 + tt, -0.3)
    mix.add(whirr(0.55, 500, 300, 0.7), s6 + 0.5, -0.3)
    s6b = START["s6b"]
    mix.add(whirr(0.55, 500, 280, 0.7), s6b + 0.0, -0.3)
    mix.add(clank(560, 0.8, 0.5), s6b + 0.55, -0.3)
    mix.add(tink(2400, 0.3, 0.8), s6b + 1.3, 0.0); mix.add(clank(1300, 0.5, 0.4), s6b + 1.3, 0.0)
    # ---- shot 7: held breath (suspended chord), the ember (rising sparkle whoosh), the catch (full major theme)
    s7 = START["s7"]
    mix.add(strings([note_hz(62), note_hz(67), note_hz(69)], 1.7, 0.7, attack=0.5, release=0.25, bright=1600), s7, 0.0, 1.0, music=True)
    mix.add(tink(2800, 0.15, 0.4), s7 + 0.3, 0); mix.add(tink(2900, 0.15, 0.4), s7 + 0.62, 0)
    fire = s7 + 1.25; catch = s7 + 1.62
    mix.add(whoosh(0.45, 0.8, True), fire - 0.05, 0.0)
    mix.add(sparkle(0.5, 1.0), fire, 0.0, 1.0)
    for k, n in enumerate([74, 78, 81, 86, 90]):
        mix.add(celesta(note_hz(n), 1.5, 0.4), fire + k * 0.07, 0.0, 0.8, music=True)
    mix.add(ignition(1.0), catch, 0.0, 1.0)
    mix.add(gas_hum(TOTAL - catch), catch + 0.1, 0.0, 1.0)
    # the warm theme in D major from the catch to the end
    warm_t = catch + 0.05
    mix.add(timp(55, 2.0, 0.5), warm_t, 0.0, 0.8, music=True)
    mix.add(strings([note_hz(50), note_hz(57), note_hz(62), note_hz(66), note_hz(69)], TOTAL - warm_t - 0.3, 1.0,
                    attack=0.35, release=1.6, bright=2600), warm_t, 0.0, 1.0, music=True)
    mix.add(horn([note_hz(57), note_hz(62), note_hz(66)], 2.5, 0.9), warm_t + 0.1, 0.0, 1.0, music=True)
    mix.add(horn([note_hz(55), note_hz(59), note_hz(62)], 1.8, 0.7), warm_t + 2.6, 0.0, 1.0, music=True)
    mix.add(strings([note_hz(43), note_hz(55), note_hz(62), note_hz(67), note_hz(71)], 1.6, 0.6, attack=0.4, release=0.8, bright=2200), warm_t + 2.6, 0.0, 1.0, music=True)
    t0 = warm_t + 0.45
    for b, n, l in theme("major"):
        mix.add(celesta(note_hz(n), 2.0, 0.65), t0 + b * 0.42, 0.1, 1.0, music=True)
        mix.add(musicbox(note_hz(n - 12), 2.2, 0.35), t0 + b * 0.42, -0.1, 1.0, music=True)
    # ---- shot 8: the plop. Legs whirr in, the drop, a bonk on the bar with a ring, a blink tink, a settling creak
    p0 = START["s8"]
    mix.add(whirr(0.15, 900, 380, 0.7), p0 + 0.98, -0.1)
    hit8 = p0 + 1.21
    mix.add(thump(0.35, 0.6), hit8, -0.1, 0.9)
    mix.add(clank(1250, 0.9, 0.55), hit8, -0.1, 0.9)
    mix.add(pluck(note_hz(50), 0.6, 0.5, 0.3), hit8, 0.0, 0.8, music=True)
    mix.add(tink(3600, 0.15, 0.4), hit8 + 0.12, -0.1, 0.7)
    mix.add(creak(0.4, 300, 260, 0.4), hit8 + 0.35, -0.1, 0.8)
    mix.add(flutter(2.6, 15, 0.5), p0 + 0.3, 0.3, 1.0)
    # ---- shot 9: the cone. Final chord: D major, held, then resolve to silence; the moth by the lamp
    end_t = START["s9"] + 0.6
    mix.add(strings([note_hz(38), note_hz(50), note_hz(57), note_hz(62), note_hz(66), note_hz(69), note_hz(74)], TOTAL - end_t, 0.8,
                    attack=0.8, release=2.0, bright=2000), end_t, 0.0, 1.0, music=True)
    mix.add(celesta(note_hz(86), 2.0, 0.4), end_t + 0.4, 0.2, 0.9, music=True)
    mix.add(celesta(note_hz(90), 2.0, 0.3), end_t + 1.1, -0.2, 0.9, music=True)
    mix.add(flutter(3.0, 15, 0.45), START["s9"] + 0.2, -0.3, 1.0)

    # ---- reverb: music in a warm hall, effects in the alley (shorter, darker)
    irL, irR = reverb_ir(3.0, 2.6, 1, 5500)
    mL = mix.mL + 0.55 * convolve(mix.mL, irL); mR = mix.mR + 0.55 * convolve(mix.mR, irR)
    aL, aR = reverb_ir(1.3, 0.9, 2, 4000)
    fL = mix.L + 0.3 * convolve(mix.L, aL); fR = mix.R + 0.3 * convolve(mix.R, aR)
    L = mL * 0.9 + fL; R = mR * 0.9 + fR
    # gentle bus compression (soft knee on the envelope) and limiting to -1 dBFS true-ish peak
    env = np.maximum(np.abs(L), np.abs(R))
    k = int(0.01 * SR)
    sm = np.convolve(env, np.ones(k) / k, mode="same")
    thr = 0.25
    gain = np.where(sm > thr, (thr + (sm - thr) * 0.5) / np.maximum(sm, 1e-9), 1.0)
    L *= gain; R *= gain
    # fades
    n = len(L); t = np.arange(n) / SR
    fade_in = np.minimum(t / 0.6, 1.0)
    fade_out = np.clip((TOTAL - t) / 1.6, 0, 1) ** 1.5
    L *= fade_in * fade_out; R *= fade_in * fade_out
    pk = max(np.abs(L).max(), np.abs(R).max())
    target = 10 ** (-1.5 / 20)
    L *= target / pk; R *= target / pk
    # RMS report
    rms = math.sqrt(((L ** 2 + R ** 2) / 2).mean())
    data = np.stack([L, R], -1)
    pcm = np.clip(data * (2 ** 23 - 1), -(2 ** 23), 2 ** 23 - 1).astype(np.int32)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(3); w.setframerate(SR)
        b = pcm.astype("<i4").tobytes()
        b = b"".join(b[i:i + 3] for i in range(0, len(b), 4))
        w.writeframes(b)
    return {"peak_dbfs": 20 * math.log10(target), "rms_dbfs": 20 * math.log10(rms + 1e-12), "dur": TOTAL}


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generated", "mix.wav")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    print(build(out))
