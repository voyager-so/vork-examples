"""The NumPy soundtrack:   python scene/sound.py OUT.wav [duration]

A town bed (murmur and distant traffic) that thins at night, birds by day, swifts at dusk, crickets at night, the tower
bell at every hour the clock passes, and a small music-box tune that slows and drops into a lower register after
sunset.  Every note has a soft attack and a real release (no hard cuts), and everything goes through one room: a
convolution reverb from an exponentially decaying, low-passed noise impulse, mixed in low."""
import sys, wave
import numpy as np
from scipy.signal import lfilter, fftconvolve
from timeline import hours_at

SR = 48000
CUT = 8.0          # the cut from the market to the tower view


def onepole(x, cutoff):
    a = 1 - np.exp(-2 * np.pi * cutoff / SR)
    return lfilter([a], [1, a - 1], x)


def highpass(x, cutoff):
    return x - onepole(x, cutoff)


def env_adsr(m, attack, release, decay=None):
    """Envelope of m samples: raised-cosine attack, optional exponential decay, raised-cosine release at the end."""
    s = np.arange(m) / SR
    e = np.ones(m)
    a = max(1, int(attack * SR))
    e[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if decay:
        e *= np.exp(-s / decay)
    r = min(m, max(1, int(release * SR)))
    e[m - r:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
    return e


def add(buf, k, sig, pan):
    n = buf.shape[0]
    if k >= n:
        return
    e = min(n, k + len(sig))
    buf[k:e, 0] += sig[:e - k] * np.sqrt(1 - pan)
    buf[k:e, 1] += sig[:e - k] * np.sqrt(pan)


def reverb_ir(seconds, rng):
    m = int(seconds * SR)
    s = np.arange(m) / SR
    ir = np.stack([rng.normal(0, 1, m), rng.normal(0, 1, m)], 1) * np.exp(-s * 6.9 / seconds)[:, None]
    for c in range(2):
        ir[:, c] = onepole(onepole(ir[:, c], 3200), 5000)
    ir[: int(0.012 * SR)] = 0.0                      # pre-delay
    return ir / np.sqrt((ir ** 2).sum(0, keepdims=True))


def main(out, dur=22.0):
    rng = np.random.default_rng(4)
    n = int(dur * SR)
    t = np.arange(n) / SR
    hours = np.interp(t, np.linspace(0, dur, 177), [hours_at(x) for x in np.linspace(0, dur, 177)])
    day = np.clip((19.2 - hours) / 1.2, 0, 1)
    dusk = np.clip(1 - np.abs(hours - 19.6) / 0.8, 0, 1)
    night = np.clip((hours - 19.8) / 1.0, 0, 1)
    dry = np.zeros((n, 2))
    wet_send = np.zeros((n, 2))

    # town bed: murmur of voices (band-limited noise with slow swells) and a distant traffic hum, quieter at night;
    # the market shot is a little busier than the tower view
    for c in range(2):
        w = rng.normal(0, 1, n)
        mur = highpass(onepole(onepole(w, 900), 900), 180)
        swell = onepole(rng.normal(0, 1, n), 1.5)
        swell = 0.6 + 0.4 * swell / (np.abs(swell).max() + 1e-9)
        mur = mur / (np.abs(mur).max() + 1e-9) * swell
        hum = onepole(onepole(rng.normal(0, 1, n), 120), 120)
        hum /= np.abs(hum).max() + 1e-9
        busy = np.where(t < CUT, 1.0, 0.8)
        dry[:, c] += mur * 0.05 * (0.25 + 0.75 * day) * busy + hum * 0.05 * (0.3 + 0.7 * day)

    # birds by day: FM chirps with soft envelopes
    tt = 0.0
    while tt < dur:
        tt += rng.exponential(0.16)
        k = int(tt * SR)
        if k >= n or rng.random() > day[k] ** 1.5:
            continue
        ln = rng.uniform(0.05, 0.14)
        m = int(ln * SR)
        s = np.arange(m) / SR
        f0 = rng.uniform(2600, 4600)
        sweep = f0 * (1 + rng.uniform(-0.3, 0.3) * s / ln) + 260 * np.sin(2 * np.pi * rng.uniform(18, 55) * s)
        sig = 0.035 * rng.uniform(0.4, 1.0) * env_adsr(m, 0.012, 0.03) * np.sin(2 * np.pi * np.cumsum(sweep) / SR)
        pan = rng.uniform(0.15, 0.85)
        add(dry, k, sig, pan)
        add(wet_send, k, sig * 0.6, pan)

    # swifts at dusk: thin high screams sweeping past
    tt = 0.0
    while tt < dur:
        tt += rng.exponential(0.5)
        k = int(tt * SR)
        if k >= n or rng.random() > dusk[k]:
            continue
        ln = rng.uniform(0.25, 0.5)
        m = int(ln * SR)
        s = np.arange(m) / SR
        f = 6200 + 900 * np.sin(np.pi * s / ln) + 400 * rng.normal()
        trem = 0.6 + 0.4 * np.sin(2 * np.pi * 45 * s)
        sig = 0.012 * env_adsr(m, 0.05, 0.12) * trem * np.sin(2 * np.pi * np.cumsum(f) / SR)
        add(dry, k, sig, rng.uniform(0.1, 0.9))
        add(wet_send, k, sig, 0.5)

    # crickets at night: soft-gated 4.7 kHz chirps (raised-cosine gates, no clicks)
    for side, ph0 in ((0, 0.0), (1, 0.37)):
        car = np.sin(2 * np.pi * (4700 + 90 * side) * t)
        g = 0.5 + 0.5 * np.sin(2 * np.pi * 28 * t + ph0 * 6)
        pulse = np.clip((g - 0.45) / 0.55, 0, 1) ** 2
        burst = onepole((np.sin(2 * np.pi * 0.9 * t + side) > -0.2).astype(float), 25)
        dry[:, side] += 0.012 * car * pulse * burst * night
        wet_send[:, side] += 0.008 * car * pulse * burst * night

    # the tower bell at every hour crossed; strokes ring on through the cut
    f = 392.0
    partials = [(0.5, 1.0, 3.5), (1.0, 0.8, 2.6), (1.19, 0.5, 2.0), (1.5, 0.35, 1.6), (2.0, 0.6, 1.3), (2.51, 0.25, 0.9), (3.0, 0.2, 0.7)]
    for h in range(int(np.ceil(hours[0])), int(hours[-1]) + 1):
        idx = int(np.searchsorted(hours, h))
        if idx <= 0 or idx >= n:
            continue
        m = min(n - idx, int(4.0 * SR))
        s = np.arange(m) / SR
        b = np.zeros(m)
        for ratio, amp, dec in partials:
            b += amp * np.exp(-s / dec * 1.6) * np.sin(2 * np.pi * f * ratio * s + rng.uniform(0, 6))
        b *= 0.05 * env_adsr(m, 0.004, 0.08)
        add(dry, idx, b, 0.55)
        add(wet_send, idx, b * 1.4, 0.5)

    # music box: a little D-major pentatonic tune; slower and lower after sunset
    deg = {0: 0, 1: 2, 2: 4, 3: 7, 4: 9}
    def midi(d, octave):
        return 62 + 12 * octave + deg[d % 5] + 12 * (d // 5)
    phrase_day = [(0, 1), (2, 1), (4, 1), (3, 2), (2, 1), (1, 1), (2, 2), (0, 1), (1, 1), (3, 1), (5, 2), (4, 1), (2, 1), (3, 3),
                  (4, 1), (5, 1), (7, 1), (6, 2), (5, 1), (4, 1), (3, 2), (2, 1), (1, 1), (0, 1), (2, 3)]
    beat_day, beat_night = 0.24, 0.36
    tt = 0.35
    i = 0
    while tt < dur - 1.2:
        k = int(tt * SR)
        h = hours[min(k, n - 1)]
        nightness = float(np.clip((h - 19.3) / 1.2, 0, 1))
        d, ln = phrase_day[i % len(phrase_day)]
        octv = 1 if nightness < 0.5 else 0
        fr = 440.0 * 2 ** ((midi(d, octv) - 69) / 12)
        beat = beat_day + (beat_night - beat_day) * nightness
        hold = min(1.6, 0.9 + 0.25 * ln)
        m = int(hold * SR)
        s = np.arange(m) / SR
        tone = (np.sin(2 * np.pi * fr * s) + 0.32 * np.sin(2 * np.pi * fr * 2.0 * s) * np.exp(-s * 6)
                + 0.12 * np.sin(2 * np.pi * fr * 3.01 * s) * np.exp(-s * 9) + 0.05 * np.sin(2 * np.pi * fr * 4.2 * s) * np.exp(-s * 14))
        amp = 0.03 * (0.85 + 0.15 * rng.random()) * (1.0 - 0.3 * nightness)
        sig = amp * tone * env_adsr(m, 0.004, 0.07, decay=0.55)
        pan = 0.35 + 0.3 * ((d % 5) / 4)
        add(dry, k, sig, pan)
        add(wet_send, k, sig * 1.2, pan)
        tt += beat * ln
        i += 1
        if i % len(phrase_day) == 0:
            tt += beat * 2

    # one room for everything
    ir = reverb_ir(1.2, rng)
    wet = np.stack([fftconvolve(wet_send[:, c] + 0.25 * dry[:, c], ir[:, c])[:n] for c in range(2)], 1)
    mix = dry + 0.32 * wet
    fade = np.clip(np.minimum(t / 0.8, (dur - t) / 1.2), 0, 1)
    fade = 0.5 - 0.5 * np.cos(np.pi * fade)
    mix *= fade[:, None]
    mix *= 0.8 / max(np.abs(mix).max(), 1e-9)
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(out, "wb") as wv:
        wv.setnchannels(2)
        wv.setsampwidth(2)
        wv.setframerate(SR)
        wv.writeframes(pcm.tobytes())


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 22.0)
