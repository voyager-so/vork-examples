"""Step 80: the sound of the take, synthesised. No recordings, no music.

What there would be to hear on the terminator, placed by where the camera is:
  wind      one steady wind off the night side: band-limited noise with slow gusts; a low rush that
            grows with height and speed in the last act
  water     the meltwater rivulet the camera follows: a bed of small bubbles (short rising chirps,
            Minnaert-like) over a soft hiss; loudest in the notch, gone by the time we climb
  ice       sparse ticks and pings of frost working in the cold shade of the opening
  blades    dry strap leaves rattling in gusts in the garden
  fans      the sea-fan trees sing: wind across their flattened branches sheds vortices at
            f = 0.2 U / d (aeolian tones), so each stand hums at a few pitches that wander with the gusts

Writes renders/sound/mix.wav (48 kHz stereo, 24-bit) at -14 LUFS integrated, true peak under -1 dB.
Run:  python3 scene/80_sound.py
"""
import sys
import wave

import numpy as np
from scipy import signal

import campath
import world
from common import ROOT

SR = 48000
DUR = campath.DURATION
N = int(SR * DUR)
rng = np.random.default_rng(80)
t = np.arange(N) / SR


def env_from(times, values, smooth=0.4):
    e = np.interp(t, times, values)
    k = int(smooth * SR)
    if k > 1:
        e = signal.fftconvolve(np.pad(e, k, mode='edge'), np.hanning(2 * k + 1) / np.hanning(2 * k + 1).sum(), mode='same')[k:-k]
    return e


def noise(n=N):
    return rng.standard_normal(n)


def bandpass(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype='band', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def lowpass(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, btype='low', fs=SR, output='sos'), x)


def highpass(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, btype='high', fs=SR, output='sos'), x)


def slow(rate_hz, depth=1.0, seed=None):
    """A slow random curve in 0..1 (gusts)."""
    r = np.random.default_rng(seed)
    n = int(DUR * rate_hz * 4) + 8
    pts = r.random(n)
    x = np.interp(t, np.linspace(0, DUR, n), pts)
    x = lowpass(x, rate_hz * 2, 2)
    x = (x - x.min()) / (x.max() - x.min() + 1e-9)
    return 1.0 - depth + depth * x


def pink(n=N):
    w = np.fft.rfft(noise(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    w[1:] /= np.sqrt(f[1:]); w[0] = 0
    x = np.fft.irfft(w, n)
    return x / np.abs(x).max()


def stereo(mono, pan):
    """Equal-power pan; pan in -1..1 (array or scalar)."""
    p = (np.asarray(pan) + 1) * np.pi / 4
    return np.stack([mono * np.cos(p), mono * np.sin(p)], -1)


# ---------------------------------------------------------------- where the camera is
tr = campath.track(fps=campath.FPS, pad=0.0)
ct = tr['t']
h = np.interp(t, ct, tr['h'])
cx = np.interp(t, ct, tr['x'])
cz = np.interp(t, ct, tr['z'])
speed = np.interp(t, ct[:-1], np.hypot(np.diff(tr['x']), np.diff(tr['z'])) * campath.FPS)
stream_d = np.abs(cz - world.hero_stream_z(cx))                      # metres to the rivulet's centre line
yaw = np.radians(np.interp(t, ct, tr['yaw']))
gust = slow(0.22, 0.55, seed=1) * slow(0.07, 0.35, seed=2)          # shared by everything the wind moves

out = np.zeros((N, 2))

# ---------------------------------------------------------------- wind
shelter = 1.0 - 0.55 * np.exp(-((cx - 12.0) / 9.0) ** 2)           # quieter in the lee of the columns
for k, (lo, hi, g) in enumerate([(60, 220, 0.55), (220, 700, 0.55), (700, 2400, 0.5), (2400, 7000, 0.2)]):
    for ch in range(2):
        x = bandpass(pink(), lo, hi) * slow(0.3 + 0.1 * k, 0.5, seed=10 + 2 * k + ch) * gust
        out[:, ch] += g * x * shelter
# the wind is at our backs when we face the star; pan follows the turn in the opening
height_rush = env_from(ct, np.clip((tr['h'] - 3.0) / 60.0, 0, 1) ** 0.6, 1.0)
rush = lowpass(noise(), 900) * 0.5 + bandpass(noise(), 150, 500) * 0.8
rush2 = lowpass(noise(), 900) * 0.5 + bandpass(noise(), 150, 500) * 0.8
out[:, 0] += 0.11 * rush * height_rush * (0.6 + 0.4 * gust)
out[:, 1] += 0.11 * rush2 * height_rush * (0.6 + 0.4 * gust)
out *= 0.7

# whistle in the joints of the columns as we pass through the notch
notch = np.exp(-((cx - 14.0) / 6.0) ** 2)
for f0, pan in ((640, -0.6), (910, 0.5), (1370, -0.2), (1810, 0.7)):
    fm = f0 * (1.0 + 0.06 * (slow(0.5, 1.0, seed=int(f0)) - 0.5) + 0.1 * (gust - 0.6))
    ph = 2 * np.pi * np.cumsum(fm) / SR
    tone = np.sin(ph) * bandpass(noise(), 2, 14, 1) * 6.0
    out += stereo(0.012 * tone * notch * gust, pan)

# ---------------------------------------------------------------- water
def bubbles(rate_env, seed, fmin=450.0, fmax=7000.0):
    r = np.random.default_rng(seed)
    y = np.zeros(N)
    n_ev = r.poisson(rate_env.mean() * DUR)
    # sample event times from the rate envelope
    cdf = np.cumsum(rate_env); cdf /= cdf[-1]
    times = np.searchsorted(cdf, r.random(n_ev))
    for i in times:
        f = fmin * (fmax / fmin) ** (0.5 * (r.random() + r.random()))        # most bubbles are mid-sized; none pile up at a bound
        d = int(SR * (0.004 + 14.0 / f))
        if i + d >= N:
            continue
        tt = np.arange(d) / SR
        amp = r.random() ** 3 * (900.0 / f) ** 0.4
        y[i:i + d] += amp * np.sin(2 * np.pi * f * tt * (1.0 + 0.12 * tt * f / 50.0)) * np.exp(-tt * f / 9.0)
    return y

near_water = np.exp(-stream_d / 1.6) * np.exp(-np.maximum(h - 0.2, 0) / 1.4)
constrict = 1.0 + 1.6 * np.exp(-((cx - 15.0) / 5.0) ** 2)            # the stream speeds up through the notch
rate = 260.0 * near_water * constrict + 30.0 * np.exp(-np.maximum(h - 1.0, 0) / 6.0)
wl = bubbles(rate, 21); wr = bubbles(rate, 22)
hiss_l = bandpass(noise(), 1800, 9000) * 0.05; hiss_r = bandpass(noise(), 1800, 9000) * 0.05
wgain = env_from(ct, np.ones(len(ct)), 0.1) * (0.35 + 0.65 * near_water) * constrict
# the stream sits to one side of the lens: pan by its bearing
side = np.tanh((world.hero_stream_z(cx) - cz) * 0.8) * np.cos(yaw)
water = np.stack([(wl * 0.05 + hiss_l * near_water * 0.6) * wgain, (wr * 0.05 + hiss_r * near_water * 0.6) * wgain], -1)
pan_l = np.clip(1.0 - 0.5 * side, 0.3, 1.3); pan_r = np.clip(1.0 + 0.5 * side, 0.3, 1.3)
out[:, 0] += water[:, 0] * pan_l; out[:, 1] += water[:, 1] * pan_r
# distant wash of the braided river once we are high
wash = lowpass(highpass(noise(), 300), 2500) * 0.012 * env_from(ct, np.clip((tr['h'] - 6.0) / 40.0, 0, 1), 1.5)
out += stereo(wash, 0.2 * np.sin(t * 0.3))

# ---------------------------------------------------------------- ice
cold = env_from(ct, np.clip((6.0 - tr['x']) / 14.0, 0, 1) * np.clip(1.5 - tr['h'], 0, 1), 0.5)
r = np.random.default_rng(31)
for _ in range(int(r.poisson(46))):
    i = int(r.random() * N * 0.36)
    f = r.choice([2100, 2900, 3800, 5200, 6900]) * r.uniform(0.9, 1.1)
    d = int(SR * r.uniform(0.02, 0.18))
    if i + d >= N:
        continue
    tt = np.arange(d) / SR
    ping = np.sin(2 * np.pi * f * tt) * np.exp(-tt * r.uniform(30, 160)) + 0.6 * r.standard_normal(d) * np.exp(-tt * 900)
    out[i:i + d] += stereo(0.02 * r.random() ** 2 * ping * cold[i], r.uniform(-0.9, 0.9))

# ---------------------------------------------------------------- blades
garden = env_from(ct, np.clip((tr['x'] - 18.0) / 12.0, 0, 1) * np.clip(1.0 - (tr['h'] - 2.0) / 10.0, 0, 1), 0.8)
for ch in range(2):
    rattle = bandpass(noise(), 2500, 9500) * np.maximum(bandpass(noise(), 6, 40, 1), 0) * 8.0
    flut = slow(1.3, 0.9, seed=40 + ch) ** 2
    out[:, ch] += 0.16 * rattle * flut * gust * garden

# ---------------------------------------------------------------- the fans sing
# trees along the avenue: x positions and sides (see 45_scatter.py), each a small chord of aeolian tones
AVENUE = [(66.0, 1, 3.4), (69.5, -1, 4.2), (79.0, 1, 5.2), (83.0, -1, 4.4), (92.0, -1, 6.3), (95.5, 1, 5.6), (106.0, 1, 6.8), (110.0, -1, 7.4)]
U = 4.0 + 5.0 * gust                                                 # wind speed at fan height, m/s
for k, (ax, sidez, H) in enumerate(AVENUE):
    d = np.hypot(cx - ax, sidez * (0.4 * H + 1.5)) + 0.4 * np.maximum(h - H, 0)
    prox = 1.0 / (1.0 + (d / 4.0) ** 2)
    pan = np.clip(sidez * (1.2 - np.abs(cx - ax) / 12.0), -1, 1) * np.where(cx < ax, 0.7, 1.0)
    for j, dia in enumerate((0.0075, 0.0052, 0.0034)):               # branch widths shed at these scales
        f = 0.2 * U / dia * (1.0 + 0.03 * np.sin(2 * np.pi * (0.11 + 0.07 * j) * t + k))
        ph = 2 * np.pi * np.cumsum(f) / SR
        breath = np.abs(bandpass(noise(), 0.6, 5.0, 1)) * 14.0
        tone = (np.sin(ph) + 0.3 * np.sin(2 * ph + 0.7)) * breath
        out += stereo(0.03 * (0.6 ** j) * tone * prox * (0.4 + 0.6 * gust), pan)
# a far chorus of the ranks across the plain in the last act
far = env_from(ct, np.clip((tr['h'] - 4.0) / 25.0, 0, 1), 2.0)
for j, f0 in enumerate((118.0, 157.0, 176.0, 235.0, 264.0)):
    f = f0 * (0.75 + 0.5 * gust) * (1 + 0.004 * np.sin(2 * np.pi * 0.05 * (j + 1) * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    out += stereo(0.012 * np.sin(ph) * np.abs(bandpass(noise(), 0.3, 2.5, 1)) * 14.0 * far, np.sin(j * 1.7))

# ---------------------------------------------------------------- finish
out = signal.sosfilt(signal.butter(2, 28, btype='high', fs=SR, output='sos'), out, axis=0)
fade = np.minimum(1.0, t / 1.2) * np.minimum(1.0, (DUR - t) / 2.2)
out *= fade[:, None]


def lufs(x):
    """ITU-R BS.1770-4 integrated loudness of a stereo signal."""
    # pre-filter (high shelf) and RLB high-pass, coefficients for 48 kHz from the recommendation
    sh = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
    hp = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])
    y = signal.lfilter(*sh, x, axis=0); y = signal.lfilter(*hp, y, axis=0)
    blk = int(0.4 * SR); hop = int(0.1 * SR)
    pw = np.array([np.mean(y[i:i + blk] ** 2, axis=0).sum() for i in range(0, len(y) - blk, hop)])
    l = -0.691 + 10 * np.log10(np.maximum(pw, 1e-12))
    keep = l > -70
    rel = -0.691 + 10 * np.log10(pw[keep].mean()) - 10
    keep &= l > rel
    return -0.691 + 10 * np.log10(pw[keep].mean())


def true_peak(x):
    return np.abs(signal.resample_poly(x, 4, 1, axis=0)).max()


for _ in range(3):
    out *= 10 ** ((-14.0 - lufs(out)) / 20)
    # gentle limiter toward -1.2 dBTP
    ceil = 10 ** (-1.2 / 20)
    peak = np.abs(out).max(-1)
    over = np.maximum(peak / (ceil * 0.9), 1.0)
    g = 1.0 / over
    k = int(0.004 * SR)
    g = -signal.fftconvolve(np.pad(-g, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), mode='same')[k:-k]
    g = np.minimum(g, 1.0 / over)
    out *= g[:, None]
print('integrated loudness', round(float(lufs(out)), 2), 'LUFS; true peak', round(float(20 * np.log10(true_peak(out))), 2), 'dBTP')

dst = ROOT / 'renders' / 'sound'
dst.mkdir(parents=True, exist_ok=True)
pcm = np.clip(out, -1, 1)
i24 = (pcm * (2 ** 23 - 1)).astype('<i4')
raw = np.zeros((N, 2, 3), dtype=np.uint8)
for b in range(3):
    raw[..., b] = (i24 >> (8 * b)) & 0xFF
with wave.open(str(dst / 'mix.wav'), 'wb') as w:
    w.setnchannels(2); w.setsampwidth(3); w.setframerate(SR); w.writeframes(raw.tobytes())
print('wrote', dst / 'mix.wav')
sys.exit(0)
