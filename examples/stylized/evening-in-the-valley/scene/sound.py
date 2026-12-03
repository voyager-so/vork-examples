"""Numpy-synthesised soundtrack for the film (48 kHz stereo), timed from motion.py so every sound sits on the picture
event that makes it: wind, the swallows' wings and twitter, the windmill's creak each time a sail passes, the train
(whistle, chuffs, rail joints) panned with it, a music-box note as the lamp, lantern and each window group light, the
church bell, the stream under the bridge, crickets and an owl at night, and a celesta note as each firefly first
lights. Every note has a release; a convolution room (decaying filtered noise, about 1.2 s) is mixed in low.

  python scene/sound.py OUT.wav      also writes OUT.events.json: the start time of every sound
"""
import sys
import math
import wave
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
import motion as M

SR = 48000
DUR = M.DUR
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(5)
L = np.zeros(N)
R = np.zeros(N)
EVENTS = []          # (start seconds, label) of every sound mixed in


def lp(x, f, order=2):
    return sosfilt(butter(order, f, "low", fs=SR, output="sos"), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, "high", fs=SR, output="sos"), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)


def pan_of(x):
    """Box x (m) -> pan 0 (left) .. 1 (right)."""
    return float(np.clip(0.5 + x / 0.6, 0.05, 0.95))


def add(sig, start, pan, gain=1.0, label=""):
    """Mix a mono signal in at start seconds with equal-power pan (pan may be an array as long as sig)."""
    tail = min(len(sig), int(0.008 * SR))           # every sound ends at zero: an 8 ms raised-cosine tail
    sig = sig.copy()
    sig[len(sig) - tail:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, tail))
    pk = float(np.max(np.abs(sig))) + 1e-12
    EVENTS.append((float(start), label, float(start + len(sig) / SR), float(abs(sig[-1])) / pk))
    i0 = int(round(start * SR))
    if i0 >= N:
        return
    j0 = max(0, -i0)
    sig = sig[j0:]
    i0 = max(i0, 0)
    n = min(len(sig), N - i0)
    p = pan[j0:j0 + n] if isinstance(pan, np.ndarray) else pan
    L[i0:i0 + n] += gain * sig[:n] * np.cos(p * np.pi / 2)
    R[i0:i0 + n] += gain * sig[:n] * np.sin(p * np.pi / 2)


def env_adsr(n, a, d, s, r, hold):
    """Attack/decay/sustain/release envelope in seconds; every note ends with a real release, never a cut."""
    ta = np.arange(n) / SR
    e = np.where(ta < a, ta / a, s + (1 - s) * np.exp(-(ta - a) / max(d, 1e-4)))
    rel_start = a + hold
    e = np.where(ta > rel_start, e * np.exp(-(ta - rel_start) / r), e)
    return e


# ------------------------------------------------------------------------------------------------- wind
for ch, seed in ((L, 1), (R, 2)):
    n = np.random.default_rng(seed).standard_normal(N)
    w = lp(n, 380) * 0.9 + bp(n, 600, 1700) * 0.07
    gust = 0.55 + 0.45 * lp(np.random.default_rng(seed + 10).standard_normal(N), 0.3, 1) * 60
    gust = np.clip(gust, 0.15, 1.2)
    ch += 0.10 * w * gust * (1.0 - 0.45 * np.clip(t / DUR, 0, 1))

# ------------------------------------------------------------------------------------------------- windmill creak
# one creak each time a sail passes the top (every quarter turn), a wooden groan: a resonant buzz gliding down
ang = np.array([M.mill_angle(x) for x in np.arange(0, DUR, 0.01)])
quarter = np.floor((ang - 0.3) / (math.pi / 2))
passes = np.arange(0, DUR, 0.01)[1:][np.diff(quarter) > 0]
mill_pan = pan_of(-0.118)
for k, s in enumerate(passes):
    d = 0.42
    n = int(d * SR)
    u = np.arange(n) / SR
    f0 = 150 * (1.08 - 0.1 * u / d) * (1 + 0.04 * ((k * 5) % 3))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    buzz = np.sign(np.sin(ph)) * 0.6 + np.sin(2 * ph) * 0.4
    grain = (np.random.default_rng(100 + k).random(n) < 0.03) * 1.0
    sig = bp(buzz * (0.5 + lp(grain, 60, 1) * 8), 220, 1400) * env_adsr(n, 0.05, 0.12, 0.5, 0.09, 0.18)
    add(sig, s, mill_pan, 0.016 * (1 - 0.4 * s / DUR))

# ------------------------------------------------------------------------------------------------- birds
for b, (t0, y0, sc, hz, ph, dz) in enumerate(M.BIRDS):
    dur = 7.5
    n = int(dur * SR)
    u = np.arange(n) / SR
    x = 0.33 - M.BIRD_V * (0.85 + 0.15 * sc) * u
    pan = np.clip(0.5 + x / 0.6, 0.05, 0.95)
    cyc = (u + ph * 0.3) % 2.2
    beat = (cyc < 1.4) * np.clip(np.sin(2 * np.pi * hz * u + ph), 0, None) ** 3
    flutter = bp(np.random.default_rng(200 + b).standard_normal(n), 900, 3500) * lp(beat, 20, 1)
    vis = np.clip(np.minimum(u / 0.5, (dur - u) / 1.0), 0, 1)
    add(flutter * vis, t0, pan, 0.03)
    # swallow twitter: quick runs of short rising-falling chirps from some of the flock
    if b % 2 == 0:
        brng = np.random.default_rng(400 + b)
        for c in range(2):
            s0 = t0 + 1.1 + c * 1.6 + b * 0.17
            for q in range(int(brng.integers(4, 8))):
                s = s0 + q * brng.uniform(0.055, 0.09)
                d = brng.uniform(0.035, 0.06)
                m = int(d * SR)
                uu = np.arange(m) / SR / d
                f = (3600 + 250 * b) * (1 + brng.uniform(0.15, 0.35) * np.sin(np.pi * uu)) * brng.uniform(0.85, 1.1)
                sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * uu) ** 2
                xb = 0.33 - M.BIRD_V * (0.85 + 0.15 * sc) * (s - t0)
                add(sig, s, pan_of(xb), 0.02, "twitter")

# ------------------------------------------------------------------------------------------------- train
def train_pan(s):
    return pan_of(M.train_x(s) - 0.07)


def train_gain(s):
    x = M.train_x(s)
    return float(np.clip(1 - (abs(x - 0.0) - 0.25) / 0.25, 0.15, 1.0))


for k, s in enumerate(M.train_chuffs()):
    if s < M.TRAIN_T0 - 0.8:
        continue
    d = 0.32
    n = int(d * SR)
    if k % 3:
        continue                       # three puffs a chuff
    accent = 1.0 if k % 12 == 0 else 0.7
    sig = bp(np.random.default_rng(300 + k).standard_normal(n), 250, 1900) * env_adsr(n, 0.012, 0.07, 0.15, 0.06, 0.08)
    add(sig, s, train_pan(s), 0.05 * accent * train_gain(s))
# rail joints: a pair of soft clicks per joint under each bogie
for j in range(40):
    for car in range(4):
        s = M.TRAIN_T0 + j * 0.46 + car * 0.48
        if s > DUR - 0.2:
            continue
        for k2 in range(2):
            n = int(0.06 * SR)
            u = np.arange(n) / SR
            sig = np.sin(2 * np.pi * 1800 * u) * np.exp(-u * 160) + 0.4 * bp(np.random.default_rng(j * 9 + car).standard_normal(n), 2000, 6000) * np.exp(-u * 90)
            add(sig, s + k2 * 0.11, train_pan(s), 0.028 * train_gain(s))
# whistle as it comes on to the bridge: two pipes a minor third apart, breathy, with a real release
s = M.TRAIN_T0 + 1.3
d = 1.4
n = int(d * SR)
u = np.arange(n) / SR
vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * u)
sig = sum(a * np.sin(2 * np.pi * f * vib * u) for f, a in ((740, 0.6), (880, 0.45), (1480, 0.12)))
sig = sig + 0.25 * bp(np.random.default_rng(9).standard_normal(n), 600, 2400)
sig *= env_adsr(n, 0.08, 0.3, 0.85, 0.22, 0.55) * (1 - 0.35 * ((u > 0.45) & (u < 0.55)))
add(lp(sig, 3000), s, train_pan(s), 0.045)

# ------------------------------------------------------------------------------------------------- music box
def note(f, dur=1.6):
    n = int(dur * SR)
    u = np.arange(n) / SR
    tone = np.sin(2 * np.pi * f * u) + 0.32 * np.sin(2 * np.pi * 2 * f * u) * np.exp(-u * 5) + 0.1 * np.sin(2 * np.pi * 3.01 * f * u) * np.exp(-u * 8)
    tine = 0.15 * np.sin(2 * np.pi * 5.4 * f * u) * np.exp(-u * 40)
    e = np.minimum(u / 0.003, 1) * np.exp(-u * 2.0)
    e *= np.clip((dur - u) / 0.08, 0, 1)          # an 80 ms release at the end of the buffer
    return (tone + tine) * e


scale = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66, 1318.5]
add(note(392.0), M.clip_time(0.64) + 0.02, pan_of(-0.011), 0.06)        # bridge lamp
add(note(493.88), M.clip_time(0.64) + 0.25, pan_of(0.23), 0.045)       # lantern
for gi in range(8):
    s = M.clip_time(0.72 + gi * 0.1 + 0.03)
    add(note(scale[gi]), s, 0.3 + 0.06 * gi, 0.055)

# ------------------------------------------------------------------------------------------------- church bell
church = M.clip_time(0.72 + 7 * 0.1 + 0.03)
partials = [(0.5, 1.0, 0.7), (1.0, 0.8, 1.0), (1.183, 0.5, 1.6), (1.506, 0.35, 2.0), (2.0, 0.4, 2.4), (2.514, 0.2, 3.2), (3.011, 0.15, 4.0)]
for k, s in enumerate((church - 0.1, church + 1.7)):
    d = DUR - s
    n = int(d * SR)
    u = np.arange(n) / SR
    b = sum(a * np.sin(2 * np.pi * 330 * r * u + k) * np.exp(-u * dec * 0.7) for r, a, dec in partials) * np.minimum(u / 0.004, 1)
    add(lp(b, 2200), s, pan_of(0.03), 0.022)

# ------------------------------------------------------------------------------------------------- night: crickets, owl
sunset = M.clip_time(1.0)
for pan, f0, rate, seed in ((0.2, 4550, 19, 3), (0.8, 4720, 23, 4), (0.55, 4380, 17, 5)):
    fade = np.clip((t - (sunset + 0.5 + seed * 0.6)) / 3.0, 0, 1) ** 2
    gate = lp((np.sin(2 * np.pi * 0.8 * t + seed) > 0.25).astype(float), 25, 1)
    pulse = np.clip(np.sin(2 * np.pi * rate * t), 0, None) ** 4
    add(np.sin(2 * np.pi * f0 * t) * pulse * gate * fade, 0.0, pan, 0.016)
for s in (DUR - 4.2, DUR - 3.45, DUR - 3.1):
    d = 0.55
    n = int(d * SR)
    u = np.arange(n) / SR
    f = 390 * (1.03 - 0.06 * u / d)
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.08 * bp(np.random.default_rng(int(s * 10)).standard_normal(n), 300, 900)
    add(lp(sig, 900) * env_adsr(n, 0.07, 0.2, 0.8, 0.09, 0.22), s, 0.15, 0.04)

# ------------------------------------------------------------------------------------------------- the stream
# a soft babble under the bridge: band-limited noise with a slow swell, plus small bubbles (short gliding sines with
# smooth envelopes), panned across the three arches
for ch, seed, pan in ((0, 21, 0.38), (1, 22, 0.58)):
    n = np.random.default_rng(seed).standard_normal(N)
    swell = 0.7 + 0.3 * np.sin(2 * np.pi * 0.23 * t + seed) * np.sin(2 * np.pi * 0.07 * t + 1.3 * seed)
    babble = bp(n, 350, 2600) * swell
    add(babble, 0.0, pan, 0.018, "stream bed")
srng = np.random.default_rng(23)
s = 0.3
while s < DUR - 0.3:
    d = srng.uniform(0.03, 0.08)
    m = int(d * SR)
    uu = np.arange(m) / SR / d
    f = srng.uniform(500, 1400) * (1 + 0.5 * uu)
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * uu) ** 3
    add(sig, s, srng.uniform(0.3, 0.65), 0.012 * srng.uniform(0.4, 1.0), "bubble")
    s += srng.exponential(0.11)

# ------------------------------------------------------------------------------------------------- fireflies
# each firefly's first light is a quiet celesta note, rising through a pentatonic scale as more of them wake
penta = [1046.5, 1174.66, 1318.5, 1567.98, 1760.0, 2093.0, 2349.3, 2637.0]
order = sorted(range(len(M.FIREFLIES)), key=lambda k: M.FIREFLIES[k][0])
for i, k in enumerate(order):
    t0, x0 = M.FIREFLIES[k][0], M.FIREFLIES[k][1]
    f = penta[i % len(penta)] * (0.5 if i < 4 else 1.0)
    d = 1.8
    n = int(d * SR)
    u = np.arange(n) / SR
    tone = np.sin(2 * np.pi * f * u) + 0.25 * np.sin(2 * np.pi * 4.0 * f * u) * np.exp(-u * 12)
    e = np.minimum(u / 0.004, 1) * np.exp(-u * 2.6) * np.clip((d - u) / 0.1, 0, 1)
    add(tone * e, t0 + 0.25, pan_of(x0), 0.022, "firefly")

# ------------------------------------------------------------------------------------------------- room and master
def room(x, seed, length=1.2):
    n = int(length * SR)
    u = np.arange(n) / SR
    ir = np.random.default_rng(seed).standard_normal(n) * np.exp(-u * 6.9 / length)    # -60 dB at `length`
    ir = lp(hp(ir, 180), 5200)
    ir[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))                          # pre-delay ramp
    ir /= np.sqrt(np.sum(ir ** 2))
    return fftconvolve(x, ir)[: len(x)]


wetL, wetR = room(L, 11), room(R, 12)
L2 = L + 0.32 * wetL
R2 = R + 0.32 * wetR
fade = np.minimum(np.minimum(t / 0.8, 1), np.minimum((DUR - t) / 1.2, 1))
mix = np.stack([L2 * fade, R2 * fade], 1)
mix = hp(mix.T, 30).T
mix *= 0.707 / np.max(np.abs(mix))
pcm = (mix * 32767).astype(np.int16)
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
import json
Path(sys.argv[1]).with_suffix(".events.json").write_text(json.dumps({"events": sorted(EVENTS)}))
print("wrote", sys.argv[1], "sunset", round(sunset, 2), "church", round(church, 2), "mill creaks", len(passes))
