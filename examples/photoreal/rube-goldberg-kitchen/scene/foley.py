"""Foley from the take: every sound is placed by a velocity jump of a recorded body (48 kHz, stereo).
Voices are small modal synths (damped partials + a shaped noise burst) chosen per prop; rolling fruit and
the marble pin get a speed-following rumble; pan and level follow the camera path."""
import json, math, sys, wave
from pathlib import Path
import numpy as np
from read_take import read_take

SR = 48000
G = 9.81

# voice: (partials Hz, decay s, noise band (lo, hi) Hz, noise decay s, tone/noise mix, gain)
VOICES = {
    'book':   ([95, 148, 230], 0.07, (300, 2600), 0.035, 0.45, 0.9),
    'board':  ([310, 742, 1260, 2150], 0.085, (900, 5000), 0.012, 0.75, 1.4),
    'box':    ([210, 480], 0.03, (700, 4200), 0.02, 0.25, 0.5),
    'small':  ([900, 1700], 0.02, (1500, 7000), 0.008, 0.4, 0.35),
    'fruit':  ([82, 131], 0.06, (150, 900), 0.03, 0.6, 0.8),
    'melon':  ([52, 88, 140], 0.11, (90, 600), 0.05, 0.7, 1.6),
    'tray':   ([540, 1318, 2390, 3710, 5120], 0.33, (2000, 9000), 0.01, 0.85, 0.8),
    'slate':  ([820, 1930, 3300], 0.06, (1500, 8000), 0.01, 0.6, 1.2),
    'marble': ([1450, 2890, 4300], 0.05, (1200, 6000), 0.012, 0.6, 1.3),
    'puff':   ([3100, 5200], 0.006, (2500, 11000), 0.004, 0.3, 0.10),
}


def voice_of(label):
    if label.startswith('book') or label in ('thing2', 'thing3'):
        return 'book'
    if label in ('thing0', 'thing1'):
        return 'small'
    if label in ('thing4', 'thing5', 'stepboard1', 'stepboard3'):
        return 'board'
    if label == 'stepboard2':
        return 'slate'
    if label == 'floorbox3':
        return 'tray'
    if label.startswith('floorbox'):
        return 'box'
    if label in ('apple',) or label.startswith('orange'):
        return 'fruit'
    if label.startswith('melon'):
        return 'melon'
    if label == 'pin':
        return 'marble'
    return 'puff'


def bandnoise(n, lo, hi, rng):
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X *= np.exp(-0.5 * ((np.log(np.maximum(f, 1)) - math.log(math.sqrt(lo * hi))) / (0.5 * math.log(hi / lo))) ** 2)
    y = np.fft.irfft(X, n)
    return y / (np.abs(y).max() + 1e-9)


def hit(voice, strength, rng):
    parts, dec, band, ndec, mix, gain = VOICES[voice]
    dur = max(dec, ndec) * 7
    n = int(SR * dur)
    t = np.arange(n) / SR
    tone = np.zeros(n)
    for k, f in enumerate(parts):
        ff = f * rng.uniform(0.94, 1.06)
        tone += np.sin(2 * np.pi * ff * t + rng.uniform(0, 6.28)) * np.exp(-t / (dec / (1 + 0.6 * k))) / (1 + k)
    noise = bandnoise(n, band[0], band[1], rng) * np.exp(-t / ndec)
    y = mix * tone + (1 - mix) * noise
    y[:24] *= np.linspace(0, 1, 24)
    return y * gain * min(1.0, strength) ** 0.8


def events_of(d, thresh, refractory=0.05):
    v = d['vel'].astype(float)
    dv = np.diff(v, axis=0)
    dv[:, 1] += G * np.diff(d['times'])
    s = np.linalg.norm(dv, axis=1)
    idx = np.flatnonzero(s > thresh)
    out, last = [], -1.0
    for i in idx:
        t = d['times'][i + 1]
        if t - last < refractory:
            if out and s[i] > out[-1][1]:
                out[-1] = (out[-1][0], s[i], i)
            continue
        out.append((t, s[i], i)); last = t
    return out


def mix(stem, cam=None, duration=None, out='kitchen.wav', bowl=None, seed=11):
    data, _ = read_take(stem)
    rng = np.random.default_rng(seed)
    duration = duration or float(data['apple']['times'][-1])
    n = int(SR * (duration + 1.0))
    L = np.zeros(n); R = np.zeros(n)
    tclock = np.arange(n) / SR

    def cam_at(t):
        if cam is None:
            return np.array([0, 1.4, 0.0]), 0.0
        i = min(int(round(t * 120)), len(cam['clock']) - 1)
        return cam['pos'][i], cam['yaw'][i]

    def place(sig, t, p, level=1.0):
        cp, yaw = cam_at(t)
        rel = np.asarray(p, float) - cp
        dist = max(0.5, float(np.linalg.norm(rel)))
        right = np.array([math.cos(yaw), 0, math.sin(yaw)])
        pan = float(np.clip(rel @ right / dist, -1, 1)) * 0.75
        a = level / dist
        i0 = int(t * SR)
        if i0 >= n:
            return
        m = min(len(sig), n - i0)
        L[i0:i0 + m] += sig[:m] * a * math.sqrt((1 - pan) / 2)
        R[i0:i0 + m] += sig[:m] * a * math.sqrt((1 + pan) / 2)

    log = {}
    for label, d in data.items():
        vc = voice_of(label)
        thr = 0.06 if vc != 'puff' else 0.12
        evs = events_of(d, thr, 0.05 if vc != 'puff' else 0.09)
        log[label] = [round(float(e[0]), 3) for e in evs] if vc != 'puff' else len(evs)
        for t, s, i in evs:
            if t < 0.1 or t >= duration:
                continue
            p = d['pos'][i]
            v = vc
            # cereal landing in the stoneware bowl rings a little
            if vc == 'puff' and bowl is not None and np.hypot(p[0] - bowl[0], p[2] - bowl[2]) < 0.11 and p[1] < bowl[1] + 0.03:
                place(hit('puff', s * 2, rng), t, p, 1.5)
                place(hit('marble', s, rng) * 0.04, t, p, 1.5)
                continue
            place(hit(v, s * (1.0 if vc != 'puff' else 0.6), rng), t, p)
            # heavy things landing on wood or tile wake the surface as well
            if vc in ('melon', 'board', 'tray', 'marble') and s > 0.5:
                place(hit('book', s * 0.8, rng) * 0.7, t, p)
        # rolling rumble for round things that are moving near a surface
        if vc in ('fruit', 'melon', 'marble'):
            v = d['vel'].astype(float)
            sp = np.hypot(v[:, 0], v[:, 2]) * (np.abs(v[:, 1]) < 0.25)
            env = np.interp(tclock, d['times'], np.minimum(sp, 1.5))
            if env.max() < 0.05:
                continue
            lo, hi = {'fruit': (120, 700), 'melon': (50, 320), 'marble': (300, 2400)}[vc]
            rum = bandnoise(n, lo, hi, rng) * env * {'fruit': 0.05, 'melon': 0.16, 'marble': 0.12}[vc]
            pos = np.column_stack([np.interp(tclock, d['times'], d['pos'][:, k]) for k in range(3)])
            # block-wise placement keeps pan/level tracking the move
            blk = SR // 20
            for b in range(0, n - blk, blk):
                if env[b:b + blk].max() < 0.02:
                    continue
                seg = rum[b:b + blk] * np.hanning(blk * 2)[:blk] if False else rum[b:b + blk]
                place(seg, b / SR, pos[b])
    # room: soft air, a wall clock ticking, a touch of garden through the glass
    air = bandnoise(n, 60, 900, rng) * 0.009
    L += air; R += np.roll(air, 37)
    for k in range(int(duration) + 2):
        tk = hit('small', 0.5, rng) * 0.05
        place(tk, k + 0.37, [2.39, 2.05, 1.9], 2.0)
    for k in range(int(duration * 1.3)):
        t0 = rng.uniform(0, duration)
        f0 = rng.uniform(2600, 4800)
        m = int(SR * rng.uniform(0.05, 0.12))
        tt = np.arange(m) / SR
        chirp = np.sin(2 * np.pi * (f0 * tt + rng.uniform(-6000, 9000) * tt ** 2)) * np.hanning(m) * 0.006
        place(chirp, t0, [rng.uniform(-1, 1), 1.6, -3.5], 1.0)
    # small-room tail
    m = int(SR * 0.45)
    ir = rng.standard_normal(m) * np.exp(-np.arange(m) / (SR * 0.09))
    ir[:int(SR * 0.004)] = 0
    wetL = np.convolve(L, ir)[:n] * 0.012
    wetR = np.convolve(R, np.roll(ir, 211))[:n] * 0.012
    L += wetL; R += wetR
    st = np.column_stack([L, R])[:int(SR * duration)]
    peak = np.abs(st).max()
    st = np.tanh(st / peak * 1.6) * 0.89
    fade = int(SR * 0.4)
    st[-fade:] *= np.linspace(1, 0, fade)[:, None]
    st[:int(SR * 0.15)] *= np.linspace(0, 1, int(SR * 0.15))[:, None]
    with wave.open(out, 'wb') as w:
        w.setparams((2, 2, SR, 0, 'NONE', ''))
        w.writeframes((st * 32767).astype('<i2').tobytes())
    Path(out[:-4] + '.contacts.json').write_text(json.dumps(log, indent=0))
    return log


if __name__ == '__main__':
    log = mix(sys.argv[1])
    print({k: v[:4] if isinstance(v, list) else v for k, v in list(log.items())[:12]})
