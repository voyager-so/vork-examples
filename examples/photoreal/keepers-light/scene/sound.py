"""Sound for The Keeper's Light: storm bed, rain, sea, wave bursts on the rock, the boat's bell and bow slams,
thunder after the flash, the lighthouse horn when the beam holds the boat, the boat's engine as it turns for home,
and a low warm pad under the hold. Same clock as the picture (scene/story.py).

    python3 scene/sound.py          -> generated/mix.wav (48 kHz stereo, 16 s)
"""
import math
import os
import sys
import wave

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import story  # noqa: E402
import waves  # noqa: E402

SR = 48000
DUR = story.DURATION
N = int(SR * DUR)
T = np.arange(N) / SR
C = 343.0
rng = np.random.default_rng(4)


def bandnoise(lo, hi, n=N, order=4):
    x = rng.standard_normal(n)
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def lowpass(x, f, order=4):
    return signal.sosfilt(signal.butter(order, f, btype="low", fs=SR, output="sos"), x)


def highpass(x, f, order=4):
    return signal.sosfilt(signal.butter(order, f, btype="high", fs=SR, output="sos"), x)


def env_points(pts):
    ts, vs = zip(*pts)
    return np.interp(T, ts, vs)


def place(buf, clip, t0, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i >= N:
        return
    j0 = max(0, -i)
    i = max(i, 0)
    n = min(len(clip) - j0, N - i)
    if n <= 0:
        return
    l = math.cos((pan + 1) * math.pi / 4)
    r = math.sin((pan + 1) * math.pi / 4)
    buf[i:i + n, 0] += clip[j0:j0 + n] * gain * l
    buf[i:i + n, 1] += clip[j0:j0 + n] * gain * r


def slow_noise(rate, seed):
    r = np.random.default_rng(seed)
    k = int(DUR * rate) + 4
    pts = r.random(k)
    return np.interp(T * rate, np.arange(k), pts)


def pan_of(x, z):
    """Stereo position from the camera's view (lighthouse a little left, boat right)."""
    az = math.atan2(x - story.CAM0[0], -(z - story.CAM0[2]))
    return max(-1.0, min(1.0, az / math.radians(30)))


mix = np.zeros((N, 2))

# ---- the gale: two decorrelated bands, gusting
for ch in (0, 1):
    gust = 0.55 + 0.45 * slow_noise(0.7, 10 + ch) ** 1.5
    w = bandnoise(150, 1400) * 0.5 + bandnoise(500, 900, order=2) * 0.25 * slow_noise(0.4, 20 + ch)
    mix[:, ch] += 0.07 * w * gust
# ---- rain: bright hiss
for ch in (0, 1):
    mix[:, ch] += 0.03 * highpass(rng.standard_normal(N), 2500) * (0.85 + 0.15 * slow_noise(1.5, 30 + ch))
# ---- the sea: deep rumble and washes as crests pass the camera
rumble = lowpass(rng.standard_normal(N), 160)
rumble /= np.abs(rumble).max()
hcam = np.array([waves.surface(story.CAM0[0], story.CAM0[2], t)[1] for t in np.arange(0, DUR, 0.02)])
dh = np.gradient(hcam, 0.02)
wash = np.interp(T, np.arange(0, DUR, 0.02), np.clip(-dh, 0, None))      # falling water after a crest
wash = wash / (wash.max() + 1e-9)
for ch in (0, 1):
    mix[:, ch] += 0.17 * rumble * (0.7 + 0.3 * slow_noise(0.3, 40 + ch))
    mix[:, ch] += 0.11 * bandnoise(250, 3500) * wash ** 1.5


# ---- wave bursts on the rock (distant booms), from the same burst times as the spray
def boom(length=2.5, seed=0):
    r = np.random.default_rng(seed)
    n = int(length * SR)
    t = np.arange(n) / SR
    e = (1 - np.exp(-t / 0.04)) * np.exp(-t / 0.7)
    x = lowpass(r.standard_normal(n), 300) * e * 3
    x += bandnoise(200, 2500, n) * (1 - np.exp(-t / 0.08)) * np.exp(-t / 1.1) * 0.6
    return x


sys.path.insert(0, HERE)
import build  # noqa: E402

bursts, _ = build.burst_times()
d_rock = math.hypot(story.ROCK[0] - story.CAM0[0], story.ROCK[2] - story.CAM0[2])
for k, (t0, h) in enumerate(bursts):
    place(mix, boom(seed=k), t0 + d_rock / C, gain=0.35 * min(h / 1.4, 1.3), pan=pan_of(story.ROCK[0], story.ROCK[2]))


# ---- the boat: bow slams, the bell, the engine
def slap(seed):
    r = np.random.default_rng(seed)
    n = int(1.2 * SR)
    t = np.arange(n) / SR
    return bandnoise(300, 5000, n) * np.exp(-t / 0.25) * (1 - np.exp(-t / 0.005)) + lowpass(r.standard_normal(n), 220) * np.exp(-t / 0.15) * 2


def bell(f0=880.0, length=3.0):
    n = int(length * SR)
    t = np.arange(n) / SR
    parts = [(0.5, 1.0, 2.2), (1.0, 0.8, 1.6), (1.19, 0.5, 1.4), (1.56, 0.35, 1.0), (2.0, 0.3, 0.8), (2.74, 0.2, 0.5)]
    x = sum(a * np.sin(2 * math.pi * f0 * m * t) * np.exp(-t / d) for m, a, d in parts)
    return x * (1 - np.exp(-t / 0.002)) * 0.25


def boat_at(t):
    p = story.boat_rest(t)
    return p, math.hypot(p[0] - story.CAM0[0], p[1] - story.CAM0[2])


ts = np.arange(0, DUR, 1 / 48)
depth = []
for t in ts:
    c, M = story.boat_pose(t)
    depth.append(c)
for k, t0 in enumerate([0.1, 2.71, 5.44, 7.65, 10.25, 12.12, 13.79]):
    p, d = boat_at(t0)
    place(mix, slap(k), t0 + d / C, gain=0.22, pan=pan_of(p[0], p[1]))
# the bell rings on the roll: at the extremes of the hull's roll
rolls = []
for t in np.arange(0.2, DUR, 1 / 24):
    c, M = story.boat_pose(t)
    rolls.append(M[1, 2])
rolls = np.array(rolls)
tt = np.arange(0.2, DUR, 1 / 24)
for i in range(1, len(rolls) - 1):
    if abs(rolls[i]) > abs(rolls[i - 1]) and abs(rolls[i]) >= abs(rolls[i + 1]) and abs(rolls[i]) > 0.06:
        p, d = boat_at(tt[i])
        place(mix, bell(), tt[i] + d / C, gain=0.12, pan=pan_of(p[0], p[1]))
# engine: a slow diesel that catches as the boat turns for home
eng_t0 = story.T_TURN + 0.6
n = N - int(eng_t0 * SR)
te = np.arange(n) / SR
rate = 7.0 + 5.0 * np.clip(te / 4.0, 0, 1)
ph = 2 * math.pi * np.cumsum(rate) / SR
pulses = np.clip(np.sin(ph), 0, None) ** 6
diesel = lowpass(pulses * (0.6 + 0.4 * rng.standard_normal(n)) + 0.3 * pulses, 400)
diesel *= np.clip(te / 1.5, 0, 1) * 0.5
p, d = boat_at(14.0)
place(mix, diesel, eng_t0, gain=0.5, pan=pan_of(p[0], p[1]))

# ---- thunder: crack then a long rumble, delayed by the bolt's distance
bolt = build.BOLT_BASE + np.array([0, 150, 0])
d_bolt = math.dist(bolt, [story.CAM0[0], 3, story.CAM0[2]])
n = int(6.0 * SR)
tt2 = np.arange(n) / SR
crack = bandnoise(400, 6000, n) * np.exp(-tt2 / 0.12) * (1 - np.exp(-tt2 / 0.003)) * 1.2
roll = lowpass(rng.standard_normal(n), 120) * 4 * (1 - np.exp(-tt2 / 0.3)) * np.exp(-tt2 / 1.8)
roll *= 0.6 + 0.4 * np.interp(tt2, np.linspace(0, 6, 40), np.random.default_rng(9).random(40))
thunder = crack * 0.6 + roll + bandnoise(60, 500, n) * np.exp(-tt2 / 1.2) * 0.8
place(mix, thunder, story.T_FLASH + d_bolt / C, gain=1.25, pan=pan_of(bolt[0], bolt[2]))

# ---- the lighthouse horn: two-tone diaphone, sounded as the beam settles on the boat
def horn(length=3.2):
    n = int(length * SR)
    t = np.arange(n) / SR
    f = np.where(t < 2.0, 196.0, 147.0) * (1 + 0.002 * np.sin(2 * math.pi * 5 * t))
    ph = 2 * math.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * ph) / k ** 1.2 for k in range(1, 12))
    e = np.clip(t / 0.15, 0, 1) * np.clip((length - t) / 0.5, 0, 1)
    e *= np.where(t < 2.0, 1.0, 0.85)
    return lowpass(x, 1600) * e * 0.35


place(mix, horn(), story.T_HOLD + 0.1 + d_rock / C, gain=0.4, pan=pan_of(story.ROCK[0], story.ROCK[2]))

# ---- a low warm pad under the hold (D minor to F major), very quiet
def pad(freqs, length, seed):
    n = int(length * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    r = np.random.default_rng(seed)
    for f in freqs:
        for det in (-0.15, 0.0, 0.17):
            ph = r.random() * 2 * math.pi
            x += signal.sawtooth(2 * math.pi * f * (1 + det / 100) * t + ph)
    x = lowpass(x, 900, order=2)
    return x / len(freqs) / 3


t_pad = story.T_HOLD - 0.4
L1 = 3.2
L2 = DUR - (t_pad + L1) + 0.5
p1 = pad([73.42, 110.0, 146.83, 174.61], L1 + 0.6, 1) * np.clip(np.arange(int((L1 + 0.6) * SR)) / SR / 2.0, 0, 1)
p1 *= np.clip((L1 + 0.6 - np.arange(len(p1)) / SR) / 0.6, 0, 1)
p2 = pad([87.31, 130.81, 174.61, 220.0], L2, 2) * np.clip(np.arange(int(L2 * SR)) / SR / 0.6, 0, 1)
place(mix, p1, t_pad, gain=0.09)
place(mix, p2, t_pad + L1, gain=0.11)

# ---- master: soft limiter, fade in/out
mix *= np.clip(T / 0.6, 0, 1)[:, None] * np.clip((DUR - T) / 0.8, 0, 1)[:, None]
peak = np.abs(mix).max()
mix = np.tanh(mix / peak * 1.6) / np.tanh(1.6) * 0.89
out = os.path.join(HERE, "..", "generated")
os.makedirs(out, exist_ok=True)
with wave.open(os.path.join(out, "mix.wav"), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print("wrote generated/mix.wav", round(DUR, 2), "s; thunder at", round(story.T_FLASH + d_bolt / C, 2), "s")
