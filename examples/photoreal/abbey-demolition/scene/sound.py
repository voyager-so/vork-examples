"""Foley from the take: every stone impact in motion.npz becomes a clack/thud placed on the edit timeline.

Usage: python sound.py DIR edit.json out.wav
edit.json: {"shots":[{"cam":[x,y,z],"sim_start":s,"film_start":f,"duration":d,"gain":g}, ...], "duration": total}
Sound reaches each camera late by distance/343 m/s, so the long-lens wide hears the charges after it sees them.
"""
import json, sys, wave
from pathlib import Path
import numpy as np

SR = 48000
d, edit_path, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
edit = json.loads(Path(edit_path).read_text())
m = np.load(d / 'motion.npz')
imp = m['impacts']                       # t, id, dv, x, y, z
req = json.loads((d / 'request.json').read_text())
mass = np.array([b['mass'] for b in req['options']['body']])
ev = json.loads((d / 'events.json').read_text())
total = edit['duration']
n = int(total * SR)
L = np.zeros(n + SR * 3); R = np.zeros(n + SR * 3)
rng = np.random.default_rng(7)


def burst(length, tau, lo, hi):
    """Band-limited noise burst with exponential decay."""
    k = int(length * SR)
    x = rng.standard_normal(k)
    X = np.fft.rfft(x); f = np.fft.rfftfreq(k, 1 / SR)
    X *= (f > lo) * (f < hi) * (1 / np.maximum(f, 40.0)) ** 0.35
    x = np.fft.irfft(X, k)
    env = np.exp(-np.arange(k) / (tau * SR)) * np.minimum(1, np.arange(k) / (0.0008 * SR))
    x *= env
    return x / (np.abs(x).max() + 1e-9)


# small bank of impact grains, chosen by stone mass and hit strength
clacks = [burst(0.09, 0.012 + 0.004 * i, 700 + 150 * i, 6500 - 300 * i) for i in range(8)]
knocks = [burst(0.22, 0.035 + 0.008 * i, 140 + 20 * i, 1500 + 150 * i) for i in range(8)]
thuds = [burst(0.6, 0.11 + 0.02 * i, 28, 150 + 12 * i) for i in range(6)]
boom = burst(2.2, 0.42, 22, 110)
crack = burst(0.35, 0.03, 500, 9000)
tail = burst(2.5, 0.7, 60, 900)


def place(buf_l, buf_r, grain, t, gain, pan):
    i = int(t * SR)
    if i < 0 or i >= n: return
    k = min(len(grain), len(buf_l) - i)
    buf_l[i:i + k] += grain[:k] * gain * (1 - 0.5 * max(0, pan))
    buf_r[i:i + k] += grain[:k] * gain * (1 + 0.5 * min(0, pan))


for shot in edit['shots']:
    cam = np.array(shot['cam']); right = np.array(shot.get('right', [1, 0, 0]))
    s0, f0, dur, g = shot['sim_start'], shot['film_start'], shot['duration'], shot.get('gain', 1.0)
    sl, sr = np.zeros_like(L), np.zeros_like(R)
    # the window of sim time whose sound arrives during this shot (pre-roll so tails of earlier hits ring in)
    sel = imp[(imp[:, 0] > s0 - 2.0) & (imp[:, 0] < s0 + dur)]
    mom = mass[sel[:, 1].astype(int)] * sel[:, 2]
    if len(sel) > 14000:
        keep = np.argsort(-mom)[:14000]; sel, mom = sel[keep], mom[keep]
    for (t, bid, dv, x, y, z), p in zip(sel, mom):
        rel = np.array([x, y, z]) - cam; dist = max(2.0, np.linalg.norm(rel))
        tf = f0 + (t - s0) + dist / 343.0
        if tf < f0 or tf > f0 + dur: continue
        pan = float(np.clip(rel @ right / dist, -1, 1)) * 0.8
        a = g * (p / 600.0) ** 0.7 * (8.0 / dist) ** 0.9
        hf = np.exp(-dist / 160.0)                       # air eats the clack at distance
        j = rng.integers(0, 8)
        place(sl, sr, clacks[j], tf, 0.5 * a * hf, pan)
        place(sl, sr, knocks[j], tf, 0.6 * a, pan)
        if p > 900: place(sl, sr, thuds[rng.integers(0, 6)], tf, 0.5 * a * min(3.0, p / 2500.0), pan)
    for (t, pos, strength) in ev['events']:
        rel = np.array(pos) - cam; dist = max(2.0, np.linalg.norm(rel))
        tf = f0 + (t - s0) + dist / 343.0
        if tf < f0 - 0.0 or tf > f0 + dur: continue
        pan = float(np.clip(rel @ right / dist, -1, 1)) * 0.8
        a = g * strength * (30.0 / dist) ** 0.8
        place(sl, sr, crack, tf, 5.0 * a * np.exp(-dist / 200.0), pan)
        place(sl, sr, boom, tf, 7.0 * a, pan)
        place(sl, sr, tail, tf + 0.05, 2.0 * a, -pan)
    # hard cut at the shot boundaries with 8 ms fades, as picture cuts do
    a0, a1 = int(f0 * SR), int((f0 + dur) * SR)
    w = np.zeros_like(L); w[a0:a1] = 1
    k = int(0.008 * SR); w[a0:a0 + k] = np.linspace(0, 1, k); w[a1 - k:a1] = np.linspace(1, 0, k)
    # each shot is levelled like a dialogue editor would: the long-lens wide is 150 m away but mixed loud
    seg = np.abs(np.concatenate([sl[a0:a1], sr[a0:a1]]))
    pk = np.percentile(seg, 99.9) if seg.any() else 0.0
    lev = shot.get('level', 0.8) / pk if pk > 0 else 0.0
    L += sl * w * lev; R += sr * w * lev

# ground rumble: one continuous low bed that follows how much stone is hitting things at that moment of the story,
# so a cut changes the perspective of the detail but never drops into dead air
env = np.zeros(len(L))
mom_all = mass[imp[:, 1].astype(int)] * imp[:, 2]
for shot in edit['shots']:
    s0, f0, dur = shot['sim_start'], shot['film_start'], shot['duration']
    sel = (imp[:, 0] >= s0 - 0.3) & (imp[:, 0] < s0 + dur)
    idx = np.clip(((f0 + imp[sel, 0] - s0 + 0.15) * SR).astype(int), int(f0 * SR), int((f0 + dur) * SR) - 1)
    np.add.at(env, idx, mom_all[sel])
kern = np.exp(-np.arange(int(0.6 * SR)) / (0.18 * SR)); kern /= kern.sum()
env = np.convolve(env, kern)[:len(L)]
env = (env / (np.percentile(env, 99.5) + 1e-9)) ** 0.6
k = len(L)
rum = np.fft.irfft(np.fft.rfft(rng.standard_normal(k)) * (lambda f: (f > 24) * (f < 140) / np.maximum(f, 24) ** 0.5)(np.fft.rfftfreq(k, 1 / SR)), k)
rum /= np.abs(rum).max()
L += 0.55 * rum * env; R += 0.55 * np.roll(rum, 977) * env

# air: a quiet field bed (wind in grass), continuous under the cuts
k = len(L)
wind = np.fft.irfft(np.fft.rfft(rng.standard_normal(k)) * (lambda f: (f > 80) * (f < 1400) / np.maximum(f, 80) ** 0.9)(np.fft.rfftfreq(k, 1 / SR)), k)
wind *= 0.5 + 0.5 * np.sin(np.arange(k) / SR * 0.7) ** 2
wind = wind / np.abs(wind).max()
L += 0.012 * wind; R += 0.012 * np.roll(wind, 2311)
x = np.stack([L[:n], R[:n]], 1)
x = x / np.percentile(np.abs(x), 99.95) * 0.8
x = np.tanh(x) * 0.95
k = int(0.05 * SR); x[:k] *= np.linspace(0, 1, k)[:, None]; x[-k * 4:] *= np.linspace(1, 0, k * 4)[:, None]
with wave.open(out, 'wb') as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
    wf.writeframes((x * 32767).astype('<i2').tobytes())
print('wrote', out, 'seconds', total, 'impacts used', len(imp))
