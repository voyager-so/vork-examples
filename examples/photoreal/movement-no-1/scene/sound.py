"""Sound for the shot, synthesised in numpy from the picture's own events (48 kHz stereo WAV).

- every pluck is a tooth released by a pin in the animation (generated/<scene>.events.json): a clamped steel bar, so its
  partials sit at the cantilever ratios 1 : 6.27 : 17.55 : 34.39, each with its own decay; bass teeth ring longer.
  Every note ends with a release, never a cut: it is damped when its pin comes round to lift the same tooth again
  (60 ms), and otherwise fades out over 1.5 s after 3 s of ringing;
- a faint governor whirr while the train runs (air brake noise, blades passing at 2 x fly speed);
- soft screw ticks as the screws back out and seat again, small brass 'tink's as parts leave and land, a wooden
  'tock' as the bedplate settles back on the desk;
- the study: a quiet room tone that dims with the room light, and a small warm room reverb (convolution with a
  filtered, exponentially decaying noise impulse, RT60 about 0.9 s, early reflections off the desk and walls).
    python scene/sound.py [SCENE] [OUT.wav]      (defaults: film, generated/film.wav)"""
import os, sys, json, math, wave
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import animate as an
import score

SR = 48000
BUILD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'generated')
RATIOS = [1.0, 6.267, 17.55, 34.39]


def release(y, ms):
    """Raised-cosine fade over the last `ms` of y (in place) so nothing ends on a step."""
    n = min(len(y), int(ms * SR / 1000))
    if n > 1:
        y[-n:] *= 0.5 * (1 + np.cos(np.linspace(0, math.pi, n)))
    return y


def pluck(f, amp, dur, seed=0):
    """A steel tooth: partials with their own decays; `dur` seconds then a release (60 ms if damped early, 1.5 s
    natural fade starting at 3 s otherwise)."""
    ring = min(dur, 4.5)
    t = np.arange(int(ring * SR)) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros_like(t)
    tau0 = np.interp(f, [190, 1400], [2.6, 0.9])
    for i, r in enumerate(RATIOS):
        fr = f * r
        if fr > 16000:
            break
        a = [1.0, 0.22, 0.07, 0.03][i]
        tau = tau0 / (1 + 2.2 * i)
        ph = rng.uniform(0, 2 * math.pi)
        y += a * np.exp(-t / tau) * np.sin(2 * math.pi * fr * t + ph)
    # the pin's release: a 2 ms tick
    n = int(0.002 * SR)
    y[:n] += 0.25 * rng.standard_normal(n) * np.linspace(1, 0, n)
    y *= np.minimum(1, t / 0.0015)
    # natural fade after 3 s
    fade = np.clip((t - 3.0) / 1.5, 0, 1)
    y *= 0.5 * (1 + np.cos(math.pi * fade))
    release(y, 60 if dur < 4.5 else 20)
    return amp * y


def tick(amp, f=3800, dur=0.06, seed=1):
    t = np.arange(int(dur * SR)) / SR
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(len(t)) * np.exp(-t / 0.004) * 0.6 + np.sin(2 * math.pi * f * t) * np.exp(-t / 0.012)
    return release(amp * y, 15)


def tink(amp, f=2600, dur=0.7, seed=2):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.exp(-t / d) * np.sin(2 * math.pi * f * r * t) for a, r, d in ((1, 1, 0.12), (0.5, 2.76, 0.05), (0.3, 5.4, 0.03)))
    return release(amp * y * np.minimum(1, t / 0.001), 40)


def tock(amp, seed=3):
    """A small brass plate set down on a walnut desk: the desk's low thump and the plate's short ring."""
    t = np.arange(int(0.5 * SR)) / SR
    rng = np.random.default_rng(seed)
    y = sum(a * np.exp(-t / d) * np.sin(2 * math.pi * f * t + rng.uniform(0, 6)) for a, f, d in
            ((1.0, 165, 0.045), (0.6, 410, 0.03), (0.35, 1150, 0.018), (0.12, 3100, 0.05), (0.06, 5200, 0.04)))
    n = int(0.004 * SR)
    y[:n] += 0.3 * rng.standard_normal(n) * np.linspace(1, 0, n)
    return release(amp * y * np.minimum(1, t / 0.0008), 60)


def add(buf, sig, t, pan=0.0):
    i = int(t * SR)
    if i >= buf.shape[0]:
        return
    n = min(len(sig), buf.shape[0] - i)
    l = math.cos((pan + 1) * math.pi / 4); r = math.sin((pan + 1) * math.pi / 4)
    buf[i:i + n, 0] += sig[:n] * l; buf[i:i + n, 1] += sig[:n] * r


def room_ir(rng, rt60=0.9):
    """Stereo impulse response of a small furnished study: pre-delay, a few early reflections (desk, walls, shelves),
    then a diffuse tail of decorrelated noise in three bands, highs dying first."""
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    bands = [(butter(2, 400, 'low', fs=SR, output='sos'), rt60 * 1.15),
             (butter(2, [400, 3500], 'band', fs=SR, output='sos'), rt60),
             (butter(2, 3500, 'high', fs=SR, output='sos'), rt60 * 0.5)]
    onset = 0.012
    for c in range(2):
        for sos, rt in bands:
            nz = sosfilt(sos, rng.standard_normal(n))
            env = np.exp(-6.91 * np.maximum(t - onset, 0) / rt) * np.clip((t - onset) / 0.015, 0, 1)
            ir[:, c] += nz * env
    ir /= np.sqrt((ir ** 2).sum(0))
    # early reflections (seconds, gain): desk top, back wall, side wall, ceiling
    for dt, g in ((0.0016, 0.45), (0.0062, 0.32), (0.0094, 0.25), (0.0131, 0.2), (0.0175, 0.14)):
        for c in range(2):
            ir[int((dt + 0.0007 * c * (1 if g > 0.3 else -1)) * SR), c] += g
    return ir


def main(scene, out):
    ev = json.load(open(os.path.join(BUILD, '%s.events.json' % scene)))['events']
    N = int(an.DURATION * SR) + SR
    buf = np.zeros((N, 2))
    # plucks: each rings until its tooth is lifted again (its pin touches it about 0.05 s before the next release)
    nxt = {}
    for t, tooth, _ in sorted(ev, reverse=True):
        nxt[(t, tooth)] = None
    by_tooth = {}
    for t, tooth, _ in sorted(ev):
        by_tooth.setdefault(tooth, []).append(t)
    for k, (t, tooth, a0) in enumerate(ev):
        f = score.freq(score.COMB[tooth])
        later = [u for u in by_tooth[tooth] if u > t + 1e-6]
        dur = (later[0] - t - 0.05) if later else 10.0
        pan = -0.5 + tooth / 17.0
        add(buf, pluck(f, 0.22 * (0.85 + 0.15 * (tooth < 6)), dur, seed=k), t, pan * 0.6)
    t = np.arange(N) / SR
    rng = np.random.default_rng(5)
    # governor whirr: low-passed noise, level follows the running speed
    spd = an.run_speed(np.minimum(t, an.DURATION))
    lp = sosfilt(butter(2, 500, 'low', fs=SR, output='sos'), rng.standard_normal(N))
    lp = sosfilt(butter(1, 120, 'high', fs=SR, output='sos'), lp)
    blade = 1 + 0.5 * np.sin(2 * math.pi * 2 * (54 / score.TURN) * t)
    whirr = lp * spd * blade * 0.02
    buf[:, 0] += whirr; buf[:, 1] += whirr
    # explode and reassembly: ticks for screws, tinks for parts
    span = an.E_END - an.E0
    for sel, a_, b_, d in an.EXPLODE:
        names = sel if isinstance(sel, tuple) else (sel,)
        is_screw = all(n.startswith('screw') for n in names)
        for when, kind in ((an.E0 + a_, 'out'), (an.R0 + (span - a_), 'in')):
            if is_screw:
                for q in range(3):
                    add(buf, tick(0.05, seed=q + int(when * 100)), when + q * 0.035 + (0.1 if kind == 'out' else -0.1), 0.0)
            else:
                f = 1800 + (sum(map(ord, names[0])) % 7) * 180
                add(buf, tink(0.035 if kind == 'out' else 0.05, f), when, 0.0)
    # the bedplate settles back on the desk
    add(buf, tock(0.16), an.LIFT_DOWN[1] - 0.02, -0.05)
    # room tone: quiet low-passed noise that dims with the room light
    tone = sosfilt(butter(2, 900, 'low', fs=SR, output='sos'), rng.standard_normal((N, 2)), axis=0)
    lvl = np.array([an.light_levels(min(x, an.DURATION))[0] for x in t[::480]])
    lvl = np.repeat(lvl, 480)[:N]
    buf += tone * 0.0035 * (0.45 + 0.55 * lvl)[:, None]
    # the study's reverb, mixed low
    ir = room_ir(np.random.default_rng(8))
    wet = np.stack([fftconvolve(buf[:, c], ir[:, c])[:N] for c in range(2)], 1)
    mix = buf + 0.22 * wet
    mix = mix[:int(an.DURATION * SR)]
    # a 30 ms fade-in at the first frame; fade the last 1.2 s, normalise to -16 dBFS RMS on the sounding parts, limit peaks at -1 dBFS
    n0 = int(0.03 * SR)
    mix[:n0] *= np.linspace(0, 1, n0)[:, None]
    n = int(1.2 * SR)
    mix[-n:] *= (0.5 * (1 + np.cos(np.linspace(0, math.pi, n))))[:, None]
    loud = mix[np.abs(mix).max(1) > 1e-3]
    rms = np.sqrt((loud ** 2).mean()) if len(loud) else 1.0
    mix *= 10 ** (-16 / 20) / rms
    peak = np.abs(mix).max()
    lim = 10 ** (-1 / 20)
    if peak > lim:
        mix = np.tanh(mix / lim) * lim
    pcm = (np.clip(mix, -1, 1) * 32767).astype('<i2')
    with wave.open(out, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    print(out, '%.2fs' % (len(mix) / SR), 'plucks', len(ev), 'peak before limit %.2f dBFS' % (20 * math.log10(peak + 1e-12)))


if __name__ == '__main__':
    scene = sys.argv[1] if len(sys.argv) > 1 else 'film'
    main(scene, sys.argv[2] if len(sys.argv) > 2 else os.path.join(BUILD, scene + '.wav'))
