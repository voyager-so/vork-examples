"""Sound design for "Fold": everything synthesised in numpy/scipy, timed from the shot clock.

Writes generated/mix.wav: 48 kHz stereo 16-bit, exactly DURATION seconds.

Layers
- room: very low pink/brown morning room tone.
- paper: friction rustle + grainy micro-crackle during each fold (weighted by move size), a crease snap with a
  tiny papery body resonance at the end of every fold step, dry flutter for the half-turns, airy lifts for the
  breaths and the rise off the desk, wing-unfolding rustle, a soft tap on wood when it lands.
- wings: one air model driven by the choreography's own wing angle: soft inhale on upstrokes, a "fwup" air pulse
  on every downstroke (the big desk flap, then each flight wingbeat), fading and dulling with distance.
- bowl: one soft, low singing-bowl tone when the crane is complete.
- garden: sparse synthesised birdsong (bush warbler, white-eye, great tit, sparrow) and a breeze bed, heard
  dull and faint through the window, opening up as the crane reaches it.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np
from scipy import signal
from scipy.io import wavfile

GEN = Path(__file__).resolve().parent
sys.path.insert(0, str(GEN))
from choreo import STEPS, BREATHS, WINGS, FLAP_DESK, TAKEOFF, FLIGHT_FLAP, DURATION  # noqa: E402
from shot import FLIP_TIMES, LIFT, LAND  # noqa: E402
import choreo  # noqa: E402
import shot  # noqa: E402

OUT = GEN.parent / "generated" / "mix.wav"
SR = 48000
N = int(round(DURATION * SR))
T = np.arange(N) / SR
PEAK_DBFS = -3.0
SEED = 20261204


def db(x):
    return 10.0 ** (x / 20.0)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def bump(t, t0, t1):
    """16 u^2 (1-u)^2: the speed profile of an eased move, peak 1 mid-window, 0 outside."""
    u = (t - t0) / (t1 - t0)
    inside = (u > 0) & (u < 1)
    return np.where(inside, 16 * u * u * (1 - u) ** 2, 0.0)


def bp(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def lp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "lowpass", fs=SR, output="sos"), x)


def hp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "highpass", fs=SR, output="sos"), x)


def norm_rms(x):
    r = np.sqrt(np.mean(x * x))
    return x / r if r > 0 else x


def tv_lowpass(x, fc, block=128):
    """Two cascaded one-pole lowpasses with a cutoff that follows fc (per sample), processed in blocks."""
    y = np.empty_like(x)
    z1 = np.zeros(1)
    z2 = np.zeros(1)
    for i in range(0, len(x), block):
        f = float(np.mean(fc[i:i + block]))
        a = math.exp(-2 * math.pi * min(f, 0.45 * SR) / SR)
        b, aa = [1 - a], [1, -a]
        seg, z1 = signal.lfilter(b, aa, x[i:i + block], zi=z1)
        seg, z2 = signal.lfilter(b, aa, seg, zi=z2)
        y[i:i + block] = seg
    return y


def pan_gains(p):
    """Equal-power pan, p in [-1, 1]."""
    a = (np.asarray(p) + 1) * math.pi / 4
    return np.cos(a), np.sin(a)


def add(bus, sig, t0, gain=1.0, pan=0.0):
    """Add a mono sig to the stereo bus at time t0 with a fixed pan."""
    i0 = int(round(t0 * SR))
    if i0 >= N:
        return
    s = sig
    if i0 < 0:
        s, i0 = s[-i0:], 0
    s = s[: N - i0]
    gl, gr = pan_gains(pan)
    bus[0, i0:i0 + len(s)] += gain * gl * s
    bus[1, i0:i0 + len(s)] += gain * gr * s


def damped(f, decay, dur, sr=SR, phase=0.0):
    n = int(dur * sr)
    tt = np.arange(n) / sr
    return np.sin(2 * math.pi * f * tt + phase) * np.exp(-tt / decay)


rng = np.random.default_rng(SEED)

# --- the shot clock, sampled ---------------------------------------------------------------------------------
CTRL = 2000  # control rate for the wing angle
tc = np.arange(int(DURATION * CTRL) + 1) / CTRL
wing = np.array([choreo.Choreo.wing_angle(None, float(t)) for t in tc])
dwing = np.gradient(wing, 1.0 / CTRL)


class _Probe:
    """Enough of shot.Shot for the flight path and the camera eye (neither needs the folded model)."""

    def crane_center(self, t):
        return np.zeros(3)

    def flight(self, t):
        return shot.Shot.flight(self, t)


_probe = _Probe()
dist_c = np.ones_like(tc)
for j, t in enumerate(tc):
    if t >= TAKEOFF:
        eye, _ = shot.camera(_probe, float(t))
        dist_c[j] = np.linalg.norm(_probe.flight(float(t)) - eye)
d0 = dist_c[tc >= TAKEOFF][0] if np.any(tc >= TAKEOFF) else 1.0
dist_c[tc < TAKEOFF] = d0
# when the crane crosses the window plane
_flz = np.array([_probe.flight(float(t))[2] if t >= TAKEOFF else 1.0 for t in tc])
_cross = np.nonzero(_flz <= shot.WINDOW[2])[0]
T_WINDOW = float(tc[_cross[0]]) if len(_cross) else DURATION - 1.0


def ctrl(a):
    return np.interp(T, tc, a)


DIST = ctrl(dist_c) / d0  # 1 at take-off, grows once outside
# the last ~3 s: flight sounds recede regardless of the camera's chase
RECEDE = smooth((T - (DURATION - 3.0)) / 3.0)

# --- room tone ------------------------------------------------------------------------------------------------


def coloured_noise(n, slope, rs):
    """Noise with power ~ f^-slope (slope 1 pink, 2 brown)."""
    spec = rs.standard_normal(n // 2 + 1) + 1j * rs.standard_normal(n // 2 + 1)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    spec *= f ** (-slope / 2)
    return norm_rms(np.fft.irfft(spec, n))


def room_tone():
    out = np.zeros((2, N))
    for ch in range(2):
        brown = lp(coloured_noise(N, 2.0, rng), 400)
        pink = bp(coloured_noise(N, 1.0, rng), 60, 3000)
        x = norm_rms(hp(brown, 25)) * 1.0 + norm_rms(pink) * 0.35
        out[ch] = norm_rms(x) * db(-55)
    return out


# --- paper ----------------------------------------------------------------------------------------------------

STEP_WEIGHT = {
    "valley1": 0.75, "valley2": 0.7, "squash1": 1.0, "squash2": 1.0, "petal1": 1.0, "petal2": 1.0,
    "narrow": 0.65, "tail": 0.5, "neck": 0.5, "head": 0.4,
}
CRACKLE_BANDS = [(1800, 3.0), (2700, 3.5), (3900, 4.0), (5400, 4.5), (7600, 5.0)]


def crackle(rate, rs, amp_scale=1.0):
    """Grainy micro-transients: Poisson impulses (rate per second, per sample) through papery resonances."""
    p = np.clip(rate / SR, 0, 0.5)
    hits = rs.random(N) < p
    idx = np.nonzero(hits)[0]
    amps = np.minimum(rs.pareto(2.6, len(idx)) + 0.3, 3.5) * rs.choice([-1, 1], len(idx))
    out = np.zeros(N)
    band = rs.integers(0, len(CRACKLE_BANDS), len(idx))
    for k, (f, q) in enumerate(CRACKLE_BANDS):
        imp = np.zeros(N)
        sel = band == k
        imp[idx[sel]] = amps[sel]
        b, a = signal.iirpeak(f, q, fs=SR)
        out += signal.lfilter(b, a, imp) * (f / 4000) ** 0.3
    return out * amp_scale


def friction(rs, lo=1600, hi=7500):
    """Sliding-layer rustle: band noise with a grainy, uneven amplitude."""
    x = bp(rs.standard_normal(N), lo, hi)
    g = np.abs(lp(rs.standard_normal(N), 35, order=1))
    g = (g / np.mean(g)) ** 1.6
    return norm_rms(x * g)


def crease_snap(rs, strength=1.0):
    """A crisp crease: a cluster of bright clicks over a few tens of ms plus a tiny papery body."""
    dur = 0.12
    n = int(dur * SR)
    out = np.zeros(n)
    nclick = rs.integers(3, 8)
    span = rs.uniform(0.008, 0.035)
    times = np.sort(rs.uniform(0, span, nclick))
    times[0] = 0.0
    for i, tt in enumerate(times):
        i0 = int(tt * SR)
        L = int(rs.uniform(0.0004, 0.0016) * SR)
        click = rs.standard_normal(L) * np.exp(-np.arange(L) / (L / rs.uniform(2.5, 5)))
        a = (1.0 if i == 0 else rs.uniform(0.25, 0.8)) * rs.choice([-1, 1])
        out[i0:i0 + L] += a * click
    out = hp(out, rs.uniform(1800, 2800)) + 0.25 * bp(out, 900, 2200)
    # body: three small damped modes of the folded sheet
    body = np.zeros(n)
    for lo, hi, dec in ((330, 620, 0.018), (850, 1500, 0.011), (1900, 3200, 0.006)):
        body += damped(rs.uniform(lo, hi), dec * rs.uniform(0.7, 1.4), dur, phase=rs.uniform(0, 6.28)) * rs.uniform(
            0.5, 1.0)
    body *= np.minimum(1.0, np.arange(n) / (0.0008 * SR))
    out = out / (np.max(np.abs(out)) + 1e-9) + 0.18 * body / (np.max(np.abs(body)) + 1e-9)
    # a short "crk" tail: few lower crackles while the layers settle
    tail = np.zeros(n)
    for _ in range(rs.integers(2, 6)):
        i0 = int(rs.uniform(span, span + 0.05) * SR)
        if i0 < n - 40:
            tail[i0] = rs.uniform(-0.4, 0.4)
    b, a = signal.iirpeak(rs.uniform(1300, 2600), 3.0, fs=SR)
    out += signal.lfilter(b, a, tail)
    return out * strength


def paper():
    """Mono paper foley and its pan curve."""
    rs = np.random.default_rng(SEED + 1)
    speed = np.zeros(N)  # fold motion, weighted by move size
    for name, t0, t1 in STEPS:
        speed += STEP_WEIGHT[name] * bump(T, t0, t1)
    wspeed = 0.55 * bump(T, *WINGS)
    move = speed + wspeed

    rust = friction(rs) * (move ** 1.2) * db(-33)
    body = friction(rs, 450, 1800) * np.clip(speed - 0.6, 0, None) ** 1.3 * db(-38)  # big moves have more body
    crk = crackle(160 * move ** 1.5 + 4 * (move > 0.02), rs) * db(-35)
    x = rust + body + crk

    # breaths: almost silent airy lifts of the first fold
    breath = np.zeros(N)
    for b0, b1, peak in BREATHS:
        u = (T - b0) / (b1 - b0)
        v = np.where((u > 0) & (u < 1), np.abs(np.sin(2 * math.pi * u)), 0.0) * (peak / 0.3)
        breath += v
    air = norm_rms(bp(rs.standard_normal(N), 180, 1400)) * breath ** 1.5 * db(-52)
    x += air + crackle(10 * breath, rs) * db(-48)

    # rising off the desk: a tiny peel, then a soft lift of air
    lift = bump(T, *LIFT)
    x += norm_rms(bp(rs.standard_normal(N), 220, 1600)) * lift ** 1.5 * db(-49)
    peel = friction(rs, 2500, 9000) * np.exp(-np.clip(T - LIFT[0], 0, None) / 0.05) * (T >= LIFT[0]) * db(-44)
    x += peel + crackle(80 * np.exp(-np.clip(T - LIFT[0], 0, None) / 0.06) * (T >= LIFT[0]), rs) * db(-42)

    # half-turns in the air: small dry flutter
    pan = 0.07 * np.sin(2 * math.pi * T / 7.3)
    for f0, f1 in FLIP_TIMES:
        fs_ = bump(T, f0, f1)
        rate = 22 + 10 * fs_
        ph = np.cumsum(rate) / SR
        flick = (0.5 + 0.5 * np.cos(2 * math.pi * ph)) ** 8
        flut = bp(rs.standard_normal(N), 600, 3800) * flick + 0.4 * bp(rs.standard_normal(N), 200, 900)
        x += norm_rms(flut) * fs_ ** 1.3 * db(-44)
        u = np.clip((T - f0) / (f1 - f0), 0, 1)
        pan = pan + 0.22 * np.sin(2 * math.pi * u) * (fs_ > 0)

    # crease snaps at the end of each fold
    snaps = np.zeros(N)
    for name, t0, t1 in STEPS:
        s = crease_snap(rs, STEP_WEIGHT[name] ** 0.5)
        i0 = int(round((t1 - rs.uniform(0.0, 0.02)) * SR))
        snaps[i0:i0 + len(s)] += s[: N - i0]
    x += snaps * db(-17)

    # landing: soft air cushion, then a tiny paper tap on wood
    x += norm_rms(bp(rs.standard_normal(N), 150, 900)) * bump(T, LAND[0] + 0.3, LAND[1]) ** 2 * db(-52)
    tap = np.zeros(int(0.25 * SR))
    for f, dec, a in ((185, 0.045, 1.0), (410, 0.03, 0.6), (930, 0.016, 0.35), (1750, 0.008, 0.2)):
        tap += a * damped(f * rs.uniform(0.97, 1.03), dec, 0.25, phase=rs.uniform(0, 6.28))
    tap *= np.minimum(1.0, np.arange(len(tap)) / (0.0015 * SR))
    tick = np.zeros(len(tap))
    tick[: int(0.002 * SR)] = rs.standard_normal(int(0.002 * SR)) * np.exp(-np.arange(int(0.002 * SR)) / 20)
    tap = tap / np.max(np.abs(tap)) + 0.5 * hp(tick, 2000) / (np.max(np.abs(tick)) + 1e-9)
    i0 = int(round(LAND[1] * SR))
    x[i0:i0 + len(tap)] += (tap * db(-27))[: N - i0]
    # the take-off: paper leaves the wood with a faint tick
    tk = crease_snap(rs, 0.35)
    i0 = int(round(TAKEOFF * SR))
    x[i0:i0 + len(tk)] += (tk * db(-24))[: N - i0]
    return x, pan


# --- wings: one air model for the desk flap and the flight --------------------------------------------------


def wings():
    rs = np.random.default_rng(SEED + 2)
    on = (T >= FLAP_DESK[0] - 0.02).astype(float)
    v = ctrl(dwing) * on
    vmax = max(1e-6, float(np.max(np.abs(dwing[tc >= FLAP_DESK[0]]))))
    down = np.clip(v / vmax, 0, None) ** 2.2  # downstroke: wings sweeping below level
    up = np.clip(-v / vmax, 0, None) ** 2.0  # upstroke: wings rising
    # the downstroke centre frequency rises with the stroke speed: a "fwup"
    noise = rs.standard_normal(N)
    lo_band = bp(noise, 140, 650)
    mid_band = bp(noise, 500, 1600)
    fwup = norm_rms(lo_band) * down + 0.45 * norm_rms(mid_band) * down ** 1.5
    inhale = norm_rms(bp(rs.standard_normal(N), 300, 2400)) * up * 0.16
    flex = friction(rs, 2000, 7000) * (down + up) ** 1.5 * 0.10
    x = fwup + inhale + flex
    # the desk flap is the big close one; flight wingbeats are a touch smaller
    close = np.where(T < TAKEOFF + FLIGHT_FLAP * 0.25, 1.0, 0.5)
    x = x * lp(close, 20, order=1)
    # distance: inverse distance after the camera stops at the sill, plus the scripted recession
    gain = (1.0 / DIST) * (1.0 - 0.72 * RECEDE)
    fc = 9000.0 * DIST ** -1.4 * (1.0 - 0.85 * RECEDE) + 500.0
    x = tv_lowpass(x * gain, fc)
    # wing flex rustle while the wings come down (14.0-14.9) is in paper(); a soft whoosh grows into the flap
    pre = norm_rms(bp(rs.standard_normal(N), 250, 1200)) * bump(T, FLAP_DESK[0] - 0.25, TAKEOFF - 0.1) ** 2 * 0.12
    return (x + pre) * db(-22)


# --- singing bowl when the crane is complete ------------------------------------------------------------------


def bowl():
    rs = np.random.default_rng(SEED + 3)
    f0 = 196.0
    dur = DURATION - WINGS[1] + 0.5
    n = int(dur * SR)
    tt = np.arange(n) / SR
    out = np.zeros((2, n))
    for ratio, amp, dec, beat in ((1.0, 1.0, 6.5, 0.6), (2.76, 0.42, 3.8, 1.3), (5.40, 0.16, 2.1, 2.2),
                                  (8.93, 0.06, 1.2, 3.1)):
        f = f0 * ratio
        for ch, sgn in ((0, -1), (1, 1)):
            ph = rs.uniform(0, 6.28)
            out[ch] += amp * 0.5 * (np.sin(2 * math.pi * f * tt + ph) + np.sin(
                2 * math.pi * (f + sgn * beat * 0.5) * tt + ph * 0.7)) * np.exp(-tt / dec)
    att = 1 - np.exp(-tt / 0.012)
    out *= att
    out /= np.max(np.abs(out))
    bus = np.zeros((2, N))
    i0 = int(round(WINGS[1] * SR))
    m = min(n, N - i0)
    bus[:, i0:i0 + m] = out[:, :m] * db(-31)
    return bus


# --- garden -----------------------------------------------------------------------------------------------------


def tone(freq, amp, harm=(1.0, 0.12, 0.04), sr=SR):
    """Frequency-swept sine with harmonics: freq and amp are per-sample arrays."""
    ph = 2 * math.pi * np.cumsum(freq) / sr
    s = np.zeros(len(freq))
    for h, a in enumerate(harm, 1):
        s += a * np.sin(h * ph) * (h * freq < 0.45 * sr)
    return s * amp


def seg(f_a, f_b, dur, shape="lin", att=0.006, rel=0.02, vib=(0, 0)):
    n = max(8, int(dur * SR))
    u = np.linspace(0, 1, n)
    if shape == "exp":
        f = f_a * (f_b / f_a) ** u
    elif shape == "arch":
        f = f_a + (f_b - f_a) * np.sin(math.pi * u)
    else:
        f = f_a + (f_b - f_a) * u
    if vib[0]:
        f = f * (1 + vib[1] * np.sin(2 * math.pi * vib[0] * u * dur))
    tt = u * dur
    a = np.minimum(1, tt / att) * np.minimum(1, (dur - tt) / rel)
    return f, np.clip(a, 0, 1)


def concat(parts):
    """parts: list of (f, a) or ('gap', seconds)."""
    fs, as_ = [], []
    for p in parts:
        if isinstance(p[0], str):
            n = int(p[1] * SR)
            fs.append(np.full(n, 1000.0))
            as_.append(np.zeros(n))
        else:
            fs.append(p[0])
            as_.append(p[1])
    return np.concatenate(fs), np.concatenate(as_)


def uguisu(rs):
    """Japanese bush warbler: a long held whistle, then the quick 'ho-ke-kyo'."""
    k = rs.uniform(0.94, 1.06)
    parts = [
        seg(1050 * k, 1250 * k, 1.1, att=0.15, rel=0.12, vib=(5.5, 0.006)),
        ("gap", 0.09),
        seg(1500 * k, 1650 * k, 0.11, att=0.01, rel=0.03),
        ("gap", 0.05),
        seg(2700 * k, 2300 * k, 0.12, att=0.008, rel=0.03),
        ("gap", 0.05),
        seg(3300 * k, 1800 * k, 0.32, shape="exp", att=0.01, rel=0.12),
    ]
    f, a = concat(parts)
    a[: int(1.1 * SR)] *= 0.7
    return tone(f, a, (1.0, 0.18, 0.05))


def mejiro(rs):
    """White-eye: a quick high twitter of tiny sweeps."""
    parts = []
    for _ in range(rs.integers(8, 16)):
        fa = rs.uniform(3600, 5600)
        parts.append(seg(fa, fa * rs.uniform(0.75, 1.25), rs.uniform(0.025, 0.06), att=0.004, rel=0.01))
        parts.append(("gap", rs.uniform(0.01, 0.045)))
    f, a = concat(parts)
    a *= 0.6 + 0.4 * np.sin(np.linspace(0, math.pi, len(a)))
    return tone(f, a, (1.0, 0.06))


def shijukara(rs):
    """Great tit: 'tsu-pi tsu-pi tsu-pi'."""
    parts = []
    hi, lo = rs.uniform(5200, 6000), rs.uniform(3400, 3900)
    for _ in range(rs.integers(3, 5)):
        parts.append(seg(hi, hi * 0.9, 0.05, att=0.004, rel=0.015))
        parts.append(("gap", 0.04))
        parts.append(seg(lo * 1.03, lo, 0.11, att=0.006, rel=0.04))
        parts.append(("gap", rs.uniform(0.12, 0.18)))
    f, a = concat(parts)
    return tone(f, a, (1.0, 0.1, 0.03))


def suzume(rs):
    """Sparrow: a few buzzy 'chun' chirps."""
    parts = []
    for _ in range(rs.integers(2, 4)):
        fa = rs.uniform(2900, 3600)
        f, a = seg(fa * 0.85, fa * 1.15, rs.uniform(0.06, 0.1), shape="arch", att=0.004, rel=0.03)
        f = f * (1 + 0.04 * np.sin(2 * math.pi * 95 * np.arange(len(f)) / SR))
        parts.append((f, a))
        parts.append(("gap", rs.uniform(0.15, 0.35)))
    f, a = concat(parts)
    return tone(f, a, (1.0, 0.45, 0.25, 0.12))


SPECIES = {"uguisu": uguisu, "mejiro": mejiro, "shijukara": shijukara, "suzume": suzume}


def garden():
    rs = np.random.default_rng(SEED + 4)
    bus = np.zeros((2, N))
    # each bird lives somewhere in the garden: pan (wide), relative level
    birds = {"uguisu": (-0.55, 0.0), "mejiro": (0.7, -5.0), "shijukara": (-0.85, -4.0), "suzume": (0.45, -6.0)}
    calls = []
    t = 0.6
    while t < DURATION - 0.3:
        open_ = t > T_WINDOW - 2.2
        sp = rs.choice(["mejiro", "shijukara", "suzume", "suzume", "mejiro"])
        calls.append((t, sp))
        t += rs.uniform(0.7, 1.4) if open_ else rs.uniform(1.6, 3.2)
    # the warbler, the garden's signature: once far, once mid-shot, once as the crane goes out
    for tu in (3.4, 10.2, max(TAKEOFF + 0.2, T_WINDOW - 0.9)):
        calls.append((tu, "uguisu"))
    for tcall, sp in calls:
        pan, lvl = birds[sp]
        s = SPECIES[sp](rs)
        p = float(np.clip(pan + rs.uniform(-0.15, 0.15), -0.95, 0.95))
        g = db(lvl + rs.uniform(-4, 1))
        # small interaural delay for width
        dl = int(abs(p) * 0.0004 * SR)
        gl, gr = pan_gains(p)
        i0 = int(tcall * SR)
        if i0 >= N:
            continue
        m = min(len(s), N - i0 - dl)
        if m <= 0:
            continue
        if p >= 0:
            bus[0, i0 + dl:i0 + dl + m] += g * gl * s[:m]
            bus[1, i0:i0 + m] += g * gr * s[:m]
        else:
            bus[0, i0:i0 + m] += g * gl * s[:m]
            bus[1, i0 + dl:i0 + dl + m] += g * gr * s[:m]
    # outdoor space: a diffuse, softly decaying garden reverb
    ir_n = int(1.3 * SR)
    tt = np.arange(ir_n) / SR
    for ch in range(2):
        ir = lp(rs.standard_normal(ir_n), 5000) * np.exp(-tt / 0.28)
        ir[: int(0.012 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2))
        bus[ch] = bus[ch] + 0.45 * signal.fftconvolve(bus[ch], ir)[:N]
    # breeze in leaves
    breeze = np.zeros((2, N))
    gust = 0.6 + 0.4 * np.sin(2 * math.pi * T / 6.1 + 1.0) * np.sin(2 * math.pi * T / 2.3)
    for ch in range(2):
        breeze[ch] = norm_rms(bp(coloured_noise(N, 1.0, rs), 300, 6000)) * gust * 0.12
    bus = bus + breeze
    # heard through the window, then opening up as the crane reaches it
    o = smooth((T - (T_WINDOW - 2.0)) / 2.6)
    gain = db(-12 * (1 - o))
    fc = 2200 * (1 - o) + 14000 * o
    for ch in range(2):
        bus[ch] = tv_lowpass(bus[ch], fc) * gain
    return bus * db(-24)


def small_room(x, rs):
    """Close-mic foley: a short, quiet desk-and-room reflection tail, decorrelated per channel."""
    ir_n = int(0.35 * SR)
    tt = np.arange(ir_n) / SR
    out = np.zeros((2, len(x)))
    for ch in range(2):
        ir = lp(rs.standard_normal(ir_n), 6000) * np.exp(-tt / 0.06)
        ir[: int(0.003 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2))
        out[ch] = signal.fftconvolve(x, ir)[: len(x)]
    return out


def main():
    rs = np.random.default_rng(SEED + 5)
    p, pan = paper()
    w = wings()
    fol = p + w
    gl, gr = pan_gains(np.clip(pan, -1, 1))
    foley = np.stack([fol * gl, fol * gr]) * math.sqrt(2)
    foley += small_room(fol, rs) * db(-14)
    mix = foley + room_tone() + bowl() + garden()
    for ch in range(2):
        mix[ch] = hp(mix[ch], 22)
        mix[ch] -= np.mean(mix[ch])
    fade_in = np.minimum(1, T / 0.05)
    fade_out = np.minimum(1, (DURATION - T) / 0.04)
    mix *= fade_in * fade_out
    peak = np.max(np.abs(mix))
    mix *= db(PEAK_DBFS) / peak
    dither = (rng.random((2, N)) - rng.random((2, N))) / 32768.0
    pcm = np.clip(np.round((mix + dither) * 32767), -32768, 32767).astype(np.int16)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(OUT, SR, pcm.T.copy())
    print(f"wrote {OUT}: {N / SR:.3f} s, pre-normalise peak {20 * math.log10(peak):.1f} dBFS, "
          f"window crossing {T_WINDOW:.2f} s")


if __name__ == "__main__":
    main()
