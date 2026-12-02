"""Sound for the film, all synthesised in numpy/scipy (no samples): a light score under the narration and effects
placed on the picture's own events (the solved escapement's drops, Clank's footfalls, the door, the winding ratchet,
the runaway barrel, the counter).

    python3 sound.py            # generated/score.wav (music + effects) and generated/mix.wav (with the narration)

Score: D major, 72 bpm (a beat is 0.833 s, the escapement's own tick-tock in the film), celesta and marimba
arpeggios over a soft pad and a round bass. It thins under dense narration, drops out for "Tick. Tock." and
swells into the last line. Music sits about 18 dB under the voice (measured on the voiced parts).
"""
import json, math, os, subprocess
import numpy as np
from scipy import signal
from common import BUILD
import shots as SH

SR = 48000
HERE = os.path.dirname(os.path.abspath(__file__))
VO = os.path.join(HERE, "vo", "vo_windup.flac")       # the narration, lossless; decoded with FFmpeg
rng = np.random.default_rng(11)
DUR = SH.SHOTS[-1][2] / SH.FPS + 0.0
N = int(round(DUR * SR))
BEAT = 60 / 72


def shot_t0(s):
    return SH.SHOT[s][0] / SH.FPS


def ta(n):
    return np.arange(n) / SR


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def place(buf, sig, t0, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i < 0:
        sig = sig[-i:]; i = 0
    if i >= buf.shape[1]:
        return
    j = min(buf.shape[1], i + len(sig))
    s = sig[: j - i] * gain
    l = math.cos((pan + 1) * math.pi / 4); r = math.sin((pan + 1) * math.pi / 4)
    buf[0, i:j] += s * l * 1.414; buf[1, i:j] += s * r * 1.414


def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def lp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, fs=SR, output="sos"), x)


def hp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, btype="high", fs=SR, output="sos"), x)


# ------------------------------------------------------------------ instruments
def celesta(m, dur=2.0, vel=1.0):
    f = midi(m); t = ta(int(dur * SR))
    s = sum(a * np.sin(2 * math.pi * f * k * t) * np.exp(-t * d) for k, a, d in
            [(1, 1.0, 1.8), (2.0, 0.3, 3.0), (3.0, 0.07, 4.0), (4.07, 0.1, 6.0)])
    return s * np.clip(t / 0.003, 0, 1) * vel * 0.28


def marimba(m, dur=1.2, vel=1.0):
    f = midi(m); t = ta(int(dur * SR))
    s = np.sin(2 * math.pi * f * t) * np.exp(-t * 4.5) + 0.25 * np.sin(2 * math.pi * f * 3.93 * t) * np.exp(-t * 14)
    s += 0.1 * np.sin(2 * math.pi * f * 9.2 * t) * np.exp(-t * 40)
    return s * np.clip(t / 0.002, 0, 1) * vel * 0.3


def bass(m, dur=1.6, vel=1.0):
    f = midi(m); t = ta(int(dur * SR))
    s = np.sin(2 * math.pi * f * t) + 0.25 * np.sin(4 * math.pi * f * t) * np.exp(-t * 3)
    return s * np.clip(t / 0.01, 0, 1) * np.exp(-t * 1.6) * vel * 0.32


def pad(ms, dur, vel=1.0, fc=1400, a=1.0, r=1.4):
    n = int((dur + r) * SR); t = ta(n)
    s = np.zeros(n)
    for m in ms:
        f = midi(m)
        for det in (-0.08, 0.0, 0.07):
            ph = rng.uniform(0, 1)
            s += (2 * ((f * (1 + det / 100) * t + ph) % 1.0) - 1) / 3
    s = lp(lp(s, fc), fc * 1.2)
    e = np.minimum(np.clip(t / a, 0, 1), np.clip((dur + r - t) / r, 0, 1))
    return s * e * vel * 0.07 / max(1, len(ms) ** 0.5)


def bell(m, dur=3.0, vel=1.0):
    f = midi(m); t = ta(int(dur * SR))
    s = sum(a * np.sin(2 * math.pi * f * k * t) * np.exp(-t * d) for k, a, d in
            [(1, 1.0, 1.0), (2.76, 0.4, 2.0), (5.4, 0.2, 3.5), (8.93, 0.1, 6.0)])
    return s * np.clip(t / 0.002, 0, 1) * vel * 0.2


# ------------------------------------------------------------------ effects
def tick(vel=1.0, pitch=1.0, dur=0.12):
    """A clockwork tick: a short noise click through a metal resonance."""
    n = int(dur * SR); t = ta(n)
    click = rng.standard_normal(n) * np.exp(-t * 900)
    ring = sum(a * np.sin(2 * math.pi * f * pitch * t + rng.uniform(0, 6)) * np.exp(-t * d)
               for f, a, d in [(2900, 0.5, 90), (4700, 0.35, 120), (6900, 0.2, 160), (1800, 0.25, 70)])
    s = bp(click, 1500 * pitch, 9000) * 0.6 + ring * 0.5
    return s * vel * 0.5


def thunk(vel=1.0, f=180, dur=0.35):
    n = int(dur * SR); t = ta(n)
    s = np.sin(2 * math.pi * f * t * (1 + 0.4 * np.exp(-t * 30))) * np.exp(-t * 18)
    s += bp(rng.standard_normal(n), 300, 3000) * np.exp(-t * 60) * 0.5
    return s * vel * 0.5


def foot(vel=1.0):
    n = int(0.12 * SR); t = ta(n)
    s = bp(rng.standard_normal(n), 500, 4000) * np.exp(-t * 120) + 0.6 * np.sin(2 * math.pi * 900 * t) * np.exp(-t * 80)
    return s * vel * 0.25


def creak(dur=0.5, f0=420, f1=300, vel=1.0):
    n = int(dur * SR); t = ta(n)
    f = f0 + (f1 - f0) * t / dur
    ph = 2 * math.pi * np.cumsum(f) / SR
    pulses = (np.sin(ph) > 0.97).astype(float)
    s = bp(pulses + 0.05 * rng.standard_normal(n), 400, 4000) * np.sin(math.pi * t / dur)
    return s * vel * 0.6


def whirr(dur, rate0, rate1, vel=1.0):
    """Gear whirr: tooth clicks at a rate sweeping rate0 -> rate1 (Hz), through a metal band."""
    n = int(dur * SR); t = ta(n)
    rate = rate0 + (rate1 - rate0) * (t / dur)
    ph = np.cumsum(rate) / SR
    imp = np.diff(np.floor(ph), prepend=0) > 0
    s = np.zeros(n); idx = np.nonzero(imp)[0]
    k = tick(0.6, 1.3, 0.04)
    for i in idx:
        j = min(n, i + len(k)); s[i:j] += k[: j - i] * rng.uniform(0.6, 1.0)
    return s * vel


def blip(m, vel=1.0):
    f = midi(m); t = ta(int(0.25 * SR))
    return np.sin(2 * math.pi * f * t) * np.exp(-t * 22) * np.clip(t / 0.004, 0, 1) * vel * 0.15


def whoosh(dur=0.6, vel=1.0, up=True):
    n = int(dur * SR); t = ta(n)
    x = rng.standard_normal(n)
    env = np.sin(math.pi * t / dur) ** 2
    y = np.zeros(n)
    for k in range(0, n, 2400):
        u = k / n if up else 1 - k / n
        fc = 300 + 3000 * u
        seg = x[k:k + 2400]
        y[k:k + 2400] = bp(seg, fc * 0.6, fc * 1.6)
    return y * env * vel * 0.25


# ------------------------------------------------------------------ event times from the picture
def walk_steps(t0, t, rate):
    ph = SH.integ(rate, t[1] - t[0]) * 2.0                   # half-cycles
    k = np.floor(ph)
    hits = t[1:][np.diff(k) > 0]
    return t0 + hits


def anchors(s):
    return json.load(open(os.path.join(BUILD, f"f_{s}.anchors.json")))


def build():
    mus = np.zeros((2, N)); fx = np.zeros((2, N))
    # ---------------- effects
    # s01: footfalls and the clockwork tick of the walk
    t = np.arange(0, SH.dur("s01"), 1 / 960)
    rate, amp = SH.s01_motion(t)
    for i, h in enumerate(walk_steps(0.0, t, rate)):
        place(fx, foot(0.9), h, pan=0.1 * (1 if i % 2 else -1))
        place(fx, tick(0.55, 1.0 if i % 2 else 1.12), h + 0.01, pan=0.05)
    # s01 end: the spring gives out, a last weary tick and a slump
    place(fx, thunk(0.4, 120), 7.95)
    # s02: catch flick 11.33, door creak open 11.55, inner lamp hum
    a = shot_t0("s02")
    place(fx, tick(0.9, 0.8), a + 2.85)
    place(fx, creak(0.55, 520, 330, 0.7), a + 3.05, pan=-0.3)
    place(fx, thunk(0.35, 260, 0.2), a + 3.55, pan=-0.3)
    place(fx, whoosh(1.4, 0.9), a + 3.4)                      # the push in
    # s03: winding ratchet: a click every 1/12 turn of the arbor while it turns (0.6 -> 3.4, two turns)
    a = shot_t0("s03")
    tt = np.linspace(0.6, 3.4, 2000)
    from common import ease
    turn = 2 * ease((tt - 0.6) / 2.8)
    clicks = tt[1:][np.diff(np.floor(turn * 12)) > 0]
    for c in clicks:
        place(fx, tick(0.5, 1.4, 0.06), a + c, pan=-0.2)
    place(fx, blip(86, 0.7), a + 3.75); place(fx, blip(81, 0.5), a + 4.75)
    # s04: tremble buzz, label blip, runaway whirr and a dead stop
    a = shot_t0("s04")
    n = int(1.2 * SR); tb = ta(n)
    place(fx, bp(rng.standard_normal(n), 200, 900) * np.sin(math.pi * tb / 1.2) * 0.06 * (1 + np.sin(2 * math.pi * 11 * tb)), a + 0.3)
    place(fx, blip(83, 0.6), a + 1.85)
    place(fx, whirr(1.75, 260, 40, 0.9), a + 3.55, pan=0.1)
    place(fx, whoosh(1.6, 0.6), a + 3.5)
    place(fx, thunk(0.9, 95, 0.6), a + 5.25)
    # s05: the free train's soft whirr (escape wheel teeth at 15 x rev/s), rising at the end
    a = shot_t0("s05")
    place(fx, whirr(8.5, 15 * 0.35, 15 * 0.35, 0.35), a)
    place(fx, whirr(3.0, 15 * 0.35, 15 * 2.2, 0.5), a + 8.46)
    for k in range(5):
        place(fx, blip(79 + 2 * k, 0.35), a + 2.6 + 0.42 * k)
    place(fx, blip(86, 0.5), a + 4.95); place(fx, blip(91, 0.5), a + 7.5); place(fx, blip(74, 0.6), a + 8.95)
    # s06-s09: every solved drop is a tick; the slow-motion ones are lower and longer
    for s in ("s06", "s07", "s08", "s09"):
        a = shot_t0(s)
        d = anchors(s)["extra"].get("drops", [])
        for k, x in enumerate(d):
            if x < 0 or x > SH.dur(s) - 0.02:
                continue
            slow = s == "s06" and 8.0 < x < 12.6 or s == "s07" and x < 4.2
            if s == "s06" and x < 1.62:
                place(fx, thunk(0.8, 140, 0.4), a + x)            # caught: the prisoner
                continue
            pitch = 1.0 if k % 2 == 0 else 1.18
            if slow:
                place(fx, tick(1.0, pitch * 0.55, 0.5), a + x)
                place(fx, thunk(0.4, 160, 0.4), a + x)
            else:
                place(fx, tick(0.9 if s != "s09" else 0.6, pitch), a + x, pan=-0.1 if k % 2 else 0.1)
    a = shot_t0("s06")
    place(fx, whirr(1.6, 15 * 2.2, 15 * 2.2, 0.45), a)
    place(fx, whoosh(0.5, 0.7), a + 1.25)
    for x, m in ((4.05, 84), (5.8, 81), (7.75, 88)):
        place(fx, blip(m, 0.5), a + x)
    a = shot_t0("s08"); place(fx, whoosh(0.6, 0.6), a + 3.65)
    # s09: the eight-a-second dots, then the counter rattle
    a = shot_t0("s09")
    for tt_ in np.arange(1.0, 3.5, 1 / 8):
        place(fx, tick(0.25, 1.6, 0.04), a + tt_, pan=0.4)
    for tt_ in np.arange(3.6, 5.2, 1 / 24):
        u = (tt_ - 3.6) / 1.6
        place(fx, tick(0.3 * (1 - u) + 0.05, 2.0, 0.03), a + tt_, pan=0.4)
    place(fx, bell(93, 1.5, 0.6), a + 5.2)
    # s10: door shuts, winding up, footfalls, the last blink
    a = shot_t0("s10")
    place(fx, creak(0.4, 330, 480, 0.5), a + 0.25, pan=0.2)
    place(fx, thunk(0.7, 240, 0.25), a + 0.72); place(fx, tick(0.8, 0.7), a + 0.73)
    for k, x in enumerate(np.arange(1.2, 6.7, 0.25)):
        place(fx, tick(0.3, 1.0 if k % 2 else 1.12), a + x)
    t = np.arange(0, SH.dur("s10"), 1 / 960)
    rate = SH.kv(t, [(0, 0.0), (6.7, 0.0), (7.3, 2.0), (10.75, 2.0)])
    for i, h in enumerate(walk_steps(a, t, rate)):
        place(fx, foot(0.8), h); place(fx, tick(0.45, 1.0 if i % 2 else 1.12), h + 0.01)
    place(fx, bell(88, 2.5, 0.8), a + 8.27)

    # ---------------- score
    # chords per bar (4 beats), D major: I vi IV V ...
    prog = [("D", [50, 57, 62, 66]), ("Bm", [47, 54, 59, 62]), ("G", [43, 50, 55, 59]), ("A", [45, 52, 57, 61])]
    arp_pat = [0, 2, 1, 3, 2, 1, 3, 2]
    nbars = int(DUR / (4 * BEAT)) + 2
    # density envelope: thinner under speech, out for "Tick. Tock.", up at the end
    def dens(x):
        k = [(0, 0.0), (0.4, 0.8), (1.0, 0.55), (36.5, 0.55), (37.4, 0.75), (44.4, 0.5), (50.25, 0.0), (51.8, 0.0),
             (52.6, 0.6), (77.6, 0.6), (78.2, 0.5), (85.8, 0.9), (88.4, 0.0)]
        return float(np.interp(x, [a for a, b in k], [b for a, b in k]))
    for b in range(nbars):
        t0 = b * 4 * BEAT
        if t0 > DUR:
            break
        name, ch = prog[b % 4]
        place(mus, pad([m + 12 for m in ch[1:]], 4 * BEAT, 0.9 * (0.4 + dens(t0)), fc=1200), t0)
        place(mus, bass(ch[0] - 12 if ch[0] > 45 else ch[0], 1.8, 0.8 * dens(t0)), t0)
        place(mus, bass(ch[0] - 12 if ch[0] > 45 else ch[0], 1.4, 0.5 * dens(t0 + 2 * BEAT)), t0 + 2 * BEAT)
        for k in range(8):
            tk = t0 + k * BEAT / 2
            d = dens(tk)
            if d <= 0.02:
                continue
            note = ch[arp_pat[k] % 4] + 24
            inst = celesta if (b // 4) % 2 == 0 else marimba
            place(mus, inst(note, 1.6, 0.55 * d), tk, pan=0.25 * math.sin(k))
        # a little tune on top in the second half of each 8-bar phrase
        if b % 8 >= 4 and dens(t0) > 0.4:
            mel = [ch[3] + 24, ch[2] + 24, ch[1] + 24 + 12]
            for k, mm in enumerate(mel):
                place(mus, bell(mm, 1.5, 0.35 * dens(t0)), t0 + (1 + k) * BEAT, pan=-0.2)
    # the last line: a warm resolving chord and a high celesta flourish
    place(mus, pad([62, 66, 69, 74], 2.6, 1.4, fc=1800), 85.8)
    for k, mm in enumerate([74, 78, 81, 86]):
        place(mus, celesta(mm, 2.5, 0.6), 85.9 + 0.12 * k, pan=0.3)
    return mus, fx


def limit(x, ceil, look=0.004, rel=0.08):
    from scipy.ndimage import maximum_filter1d
    env = maximum_filter1d(np.abs(x).max(0), int(look * SR) * 2 + 1)
    gain = np.minimum(1.0, ceil / np.maximum(env, 1e-9))
    # release: let the gain recover smoothly (one-pole on the inverse), never above the instant gain
    a = math.exp(-1 / (rel * SR))
    gs = signal.lfilter([1 - a], [1, -a], gain - 1.0) + 1.0
    gain = np.minimum(gain, gs)
    gain = maximum_filter1d(gain * -1, int(look * SR) * 2 + 1) * -1
    return x * gain


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def main():
    from scipy.io import wavfile
    wav = os.path.join(BUILD, "vo_windup.wav")
    if not os.path.exists(wav):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", VO, wav], check=True)
    sr, vo = wavfile.read(wav)
    vo = vo.astype(np.float64) / 32768.0
    vo = vo.T if vo.ndim == 2 else np.vstack([vo, vo])
    vo = np.pad(vo, ((0, 0), (0, max(0, N - vo.shape[1]))))[:, :N]
    mus, fx = build()
    # music level: 18 dB below the voice, measured on voiced 50 ms windows vs the music under them
    w = SR // 20
    v = vo.mean(0)[: (N // w) * w].reshape(-1, w); m = mus.mean(0)[: (N // w) * w].reshape(-1, w)
    ve = np.sqrt((v ** 2).mean(1)); me = np.sqrt((m ** 2).mean(1))
    voiced = ve > 0.1 * ve.max()
    gain_m = (np.sqrt((ve[voiced] ** 2).mean()) / np.sqrt((me[voiced] ** 2).mean() + 1e-12)) * 10 ** (-18 / 20)
    mus *= gain_m
    # effects a little below the voice
    fe = np.sqrt((fx.mean(0)[: (N // w) * w].reshape(-1, w) ** 2).mean(1))
    loud = fe > 0.05 * fe.max()
    gain_f = (np.sqrt((ve[voiced] ** 2).mean()) / np.sqrt((fe[loud] ** 2).mean() + 1e-12)) * 10 ** (-12 / 20)
    fx *= gain_f
    score = mus + fx
    mix = vo + score
    # loudness: bring the mix to about -18 dBFS RMS, a look-ahead peak limiter holding -1 dBFS
    g = 10 ** (-18 / 20) / rms(mix)
    mix = limit(mix * g, 10 ** (-1 / 20)) / g
    score = limit(score * g, 10 ** (-1 / 20)) / g
    for name, x in (("score", score * g), ("mix", mix * g)):
        wavfile.write(os.path.join(BUILD, name + ".wav"), SR, (np.clip(x.T, -1, 1) * 32767).astype(np.int16))
    print(f"music gain {20 * math.log10(gain_m):.1f} dB, fx gain {20 * math.log10(gain_f):.1f} dB, master {20 * math.log10(g):.1f} dB, "
          f"mix rms {20 * math.log10(rms(mix * g)):.1f} dBFS, peak {20 * math.log10(np.abs(mix * g).max()):.1f} dBFS")
    mv = np.sqrt((m[voiced] * gain_m) ** 2).mean()
    print(f"voice vs music on voiced windows: {20 * math.log10(np.sqrt((ve[voiced] ** 2).mean()) / np.sqrt(((me[voiced] * gain_m) ** 2).mean())):.1f} dB")


if __name__ == "__main__":
    main()
