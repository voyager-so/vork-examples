"""Score and effects for One More Turn, synthesised in numpy (no samples). 48 kHz stereo, 24-bit.

    python scene/sound.py generated/mix.wav      # reads generated/events.json, written by film.py

Score: a music-box theme in F. It walks in with Clank, climbs with each turn of Peep's key, then runs down like a
music box whose spring is spent (slower, flatter) and stops when his lamp goes out. Peep gets a small glockenspiel
figure. A held, rising pad carries the hang on the key; the theme comes back whole, with a warm pad and bass, when
Clank lights again. Effects are placed from the animation's own event times.
"""
import json, math, os, sys, wave
import numpy as np

SR = 48000
HERE = os.path.dirname(os.path.abspath(__file__)); BUILD = os.path.join(HERE, "..", "generated")
EV = json.load(open(os.path.join(BUILD, "events.json")))
TOTAL = EV["total"]; N = int((TOTAL + 1.5) * SR)
rng = np.random.default_rng(11)


class Bus:
    def __init__(self):
        self.L = np.zeros(N); self.R = np.zeros(N)

    def add(self, t0, x, gain=1.0, pan=0.0):
        i = int(t0 * SR)
        if i >= N or i < 0:
            return
        x = x[: N - i]
        a = (pan + 1) * math.pi / 4
        self.L[i:i + len(x)] += x * gain * math.cos(a); self.R[i:i + len(x)] += x * gain * math.sin(a)


def env_exp(n, tau):
    return np.exp(-np.arange(n) / (tau * SR))


def tt(d):
    return np.arange(int(d * SR)) / SR


def lowpass(x, fc):
    a = math.exp(-2 * math.pi * fc / SR); y = np.empty_like(x); s = 0.0
    for i in range(len(x)):          # one-pole; only used on short buffers
        s = a * s + (1 - a) * x[i]; y[i] = s
    return y


def fft_band(x, lo, hi):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (lo / np.maximum(f, 1e-6)) ** 4) / (1 + (f / hi) ** 4)
    return np.fft.irfft(X, len(x))


def note_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ------------------------------------------------------------------ instruments
def tine(m, dur=2.2, bright=1.0, detune=0.0):
    """Music-box comb tooth: a few inharmonic partials, bright pluck, long ring."""
    f = note_hz(m) * 2 ** (detune / 12); t = tt(dur)
    x = np.sin(2 * math.pi * f * t) * np.exp(-t / 0.9)
    x += 0.35 * bright * np.sin(2 * math.pi * f * 2.0 * t) * np.exp(-t / 0.45)
    x += 0.22 * bright * np.sin(2 * math.pi * f * 5.4 * t) * np.exp(-t / 0.09)
    x += 0.1 * bright * rng.standard_normal(len(t)) * np.exp(-t / 0.004)
    x[: int(0.002 * SR)] *= np.linspace(0, 1, int(0.002 * SR))
    return x


def glock(m, dur=1.2):
    f = note_hz(m); t = tt(dur)
    x = np.sin(2 * math.pi * f * t) * np.exp(-t / 0.35) + 0.4 * np.sin(2 * math.pi * f * 2.76 * t) * np.exp(-t / 0.12)
    x += 0.2 * np.sin(2 * math.pi * f * 5.4 * t) * np.exp(-t / 0.04)
    x[:96] *= np.linspace(0, 1, 96)
    return x


def pad(ms, dur, att=0.8, rel=1.2, bright=3):
    t = tt(dur + rel); x = np.zeros(len(t))
    for m in ms:
        f = note_hz(m)
        for d in (-0.06, 0.05):
            for h in range(1, bright + 1):
                x += np.sin(2 * math.pi * f * 2 ** (d / 12) * h * t + rng.random() * 6.28) / h ** 1.7
    e = np.minimum(t / att, 1.0) * np.where(t > dur, np.exp(-(t - dur) / (rel / 3)), 1.0)
    return x * e / (2 * len(ms)) * (1 + 0.06 * np.sin(2 * math.pi * 0.3 * t))


def bass(m, dur):
    f = note_hz(m); t = tt(dur + 0.4)
    e = np.minimum(t / 0.03, 1) * np.where(t > dur, np.exp(-(t - dur) / 0.12), 1.0) * np.exp(-t / 2.5)
    return (np.sin(2 * math.pi * f * t) + 0.3 * np.sin(4 * math.pi * f * t)) * e


# ------------------------------------------------------------------ effects
def tin_hit(f0=900, dur=0.18, noise=0.5, seed=0):
    r = np.random.default_rng(seed); t = tt(dur); x = np.zeros(len(t))
    for k, (m, tau) in enumerate(((1.0, 0.035), (1.83, 0.025), (2.71, 0.018), (4.2, 0.01))):
        x += np.sin(2 * math.pi * f0 * m * t + r.random() * 6) * np.exp(-t / tau) / (k + 1)
    x += noise * r.standard_normal(len(t)) * np.exp(-t / 0.006)
    return x


def click(f0=2400, dur=0.03, seed=0):
    r = np.random.default_rng(seed); t = tt(dur)
    return (np.sin(2 * math.pi * f0 * t) * np.exp(-t / 0.004) + 0.6 * r.standard_normal(len(t)) * np.exp(-t / 0.0015))


def ping(f0=2300, dur=0.5):
    t = tt(dur)
    return np.sin(2 * math.pi * f0 * t) * np.exp(-t / 0.09) + 0.5 * np.sin(2 * math.pi * f0 * 1.62 * t) * np.exp(-t / 0.05) + 0.3 * click(3200, dur)[: len(t)] if False else \
        np.sin(2 * math.pi * f0 * t) * np.exp(-t / 0.09) + 0.5 * np.sin(2 * math.pi * f0 * 1.62 * t) * np.exp(-t / 0.05)


def chirp(v=1.0):
    t = tt(0.16); f = 2600 + 1800 * np.clip(t / 0.06, 0, 1) - 700 * np.clip((t - 0.08) / 0.08, 0, 1)
    ph = 2 * math.pi * np.cumsum(f) / SR
    e = np.sin(math.pi * np.clip(t / 0.065, 0, 1)) ** 2 + 0.7 * np.sin(math.pi * np.clip((t - 0.08) / 0.07, 0, 1)) ** 2
    return (np.sin(ph) + 0.25 * np.sin(2 * ph)) * e * v


def boing(f0=320, dur=0.32, up=1.8):
    t = tt(dur); f = f0 * (1 + (up - 1) * np.clip(t / 0.08, 0, 1)) * (1 + 0.05 * np.sin(2 * math.pi * 28 * t))
    ph = 2 * math.pi * np.cumsum(f) / SR
    return (np.sin(ph) + 0.4 * np.sin(2.4 * ph)) * np.exp(-t / 0.09) * np.minimum(t / 0.004, 1)


def whirr(speed, teeth=9, f0=1500, seed=0):
    """Clockwork running: one small click per tooth at `speed` rev/s (array over the film, per sample)."""
    r = np.random.default_rng(seed)
    ph = np.cumsum(speed * teeth) / SR
    tick = np.flatnonzero(np.diff(np.floor(ph)) > 0)
    x = np.zeros(N); c = click(f0, 0.012, seed)
    for i in tick:
        g = 0.7 + 0.3 * r.random()
        x[i:i + len(c)] += c[: max(0, min(len(c), N - i))] * g
    return x


def curve(keys):
    t = np.arange(N) / SR
    return np.interp(t, [k[0] for k in keys], [k[1] for k in keys])


# ------------------------------------------------------------------ build
def main(out):
    fx, mu = Bus(), Bus()
    ev = [e for e in EV["events"] if not isinstance(e[2], list)]
    P1, P2, P3 = 0.0, 7.5, 18.0
    T_OUT = P2 + 4.5 + 2.3            # lamp out
    T_WAKE = P2 + 4.5 + 3.3
    T_ON = P3 + 6.05
    # ---- room tone
    room = fft_band(rng.standard_normal(N), 60, 500) * 0.004
    fx.L += room; fx.R += np.roll(room, 4001)
    # ---- Clank's key: speed over the film (rev/s), from the animation's keys
    cs = curve([(0, 2.4), (P2, 2.2), (P2 + 1.8, 1.9), (P2 + 3.9, 1.5), (P2 + 4.5, 1.3), (P2 + 5.4, 0.7), (P2 + 6.1, 0.25), (P2 + 6.6, 0.0), (T_ON + 0.1, 0.0),
                (T_ON + 0.5, 2.0), (T_ON + 1.2, 3.2), (TOTAL, 2.8), (TOTAL + 1.5, 2.8)])
    w = fft_band(whirr(cs, 9, 1300, 1), 500, 6000)
    fx.add(0, w, 0.05, 0.15)
    ps = curve([(0, 0), (T_WAKE, 0), (T_WAKE + 0.25, 1.2), (T_WAKE + 0.7, 3.4), (TOTAL + 1.5, 3.0)])
    fx.add(0, fft_band(whirr(ps, 11, 2600, 2), 1200, 9000), 0.028, -0.25)
    # ---- events
    k = 0
    for (t0, name, v) in ev:
        k += 1
        if name == "step":
            fx.add(t0, tin_hit(620 + 40 * (k % 2), 0.16, 0.5, k), 0.10 * v, 0.1)
        elif name == "tink":
            fx.add(t0, ping(2350 if v > 0.7 else 2900), 0.16 * v, -0.2); fx.add(t0, click(3000, 0.02, k), 0.1, -0.2)
        elif name == "wind":
            nc = int(v * 26)
            for j in range(nc):
                fx.add(t0 + v * (j / nc) ** 0.85, click(1700 + 25 * j, 0.02, k * 50 + j), 0.085, -0.15)
        elif name == "click":
            fx.add(t0, tin_hit(1500, 0.08, 0.8, k), 0.12, -0.15)
        elif name == "flicker":
            t = tt(0.07); fx.add(t0, np.sign(np.sin(2 * math.pi * 120 * t)) * np.exp(-t / 0.02) * fft_band(rng.standard_normal(len(t)), 800, 5000) * 3, 0.05, 0.1)
        elif name == "lamp_out":
            t = tt(0.9); f = 520 * np.exp(-t / 0.5)
            fx.add(t0, np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t / 0.3), 0.05, 0.1)
        elif name == "clunk":
            fx.add(t0, tin_hit(260, 0.3, 0.3, k), 0.2, 0.1)
        elif name == "chirp":
            fx.add(t0, chirp(), 0.11 * v, -0.3)
        elif name == "hop":
            fx.add(t0 - 0.02, boing(380, 0.26, 1.9), 0.07 * v, -0.25)
        elif name == "land":
            fx.add(t0, tin_hit(1100, 0.07, 0.6, k), 0.07 * v, -0.25); fx.add(t0, boing(520, 0.3, 0.7), 0.04 * v, -0.25)
        elif name == "flutter":
            for j in range(int(v * 15)):
                fx.add(t0 + j / 15 + 0.01 * rng.random(), fft_band(rng.standard_normal(int(0.04 * SR)) * env_exp(int(0.04 * SR), 0.012), 1500, 7000), 0.04, -0.1)
        elif name == "bite":
            fx.add(t0, click(1900, 0.03, k), 0.16, 0.0); fx.add(t0, tin_hit(800, 0.12, 0.3, k), 0.1, 0.0)
        elif name == "creak":
            t = tt(0.55); f = 90 + 40 * np.sin(2 * math.pi * 3 * t) + 60 * t
            x = np.sign(np.sin(2 * math.pi * np.cumsum(f) / SR)) * (0.5 + 0.5 * np.sin(2 * math.pi * 23 * t)) * np.sin(math.pi * t / 0.55)
            fx.add(t0, fft_band(x, 300, 2500), 0.06, 0.0)
        elif name == "ratchet":
            fx.add(t0, tin_hit(700, 0.2, 1.0, k), 0.16 + 0.08 * v, 0.0)
            for j in range(5):
                fx.add(t0 + 0.02 + 0.03 * j, click(1500 + 60 * j, 0.02, k * 9 + j), 0.09, 0.0)
        elif name == "lamp_on":
            t = tt(0.8); fx.add(t0, np.sin(2 * math.pi * np.cumsum(300 + 500 * t / 0.8) / SR) * np.sin(math.pi * t / 0.8) ** 2, 0.04, 0.1)
            fx.add(t0 + 0.55, ping(1760, 0.8), 0.07, 0.1)
        elif name == "chop":
            fx.add(t0 - 0.03, boing(180, 0.35, 2.2), 0.12, 0.1)
        elif name == "cland":
            fx.add(t0, tin_hit(420, 0.3, 0.7, k), 0.24, 0.1); fx.add(t0 + 0.02, tin_hit(900, 0.2, 0.4, k + 1), 0.1, 0.1)
        elif name == "idea":
            fx.add(t0, ping(1975, 0.6), 0.06, 0.1)
    # ---- score. F major: F4=65 G=67 A=69 Bb=70 C5=72 D=74 E=76 F5=77
    def mel(t0, notes, beat, gain=0.11, pan=0.05, rit=0.0, flat=0.0, bright=1.0):
        t = t0; n = len(notes)
        for j, (m, d) in enumerate(notes):
            u = j / max(n - 1, 1)
            if m is not None:
                mu.add(t, tine(m, 2.2, bright * (1 - 0.6 * u * (flat > 0)), -flat * u ** 2), gain * (1 - 0.5 * u * (flat > 0)), pan + 0.1 * math.sin(j))
            t += d * beat * (1 + rit * u ** 2)
        return t
    B = 0.5
    theme = [(72, 1), (77, 1), (76, 0.5), (74, 0.5), (72, 1), (69, 1), (70, 0.5), (72, 0.5), (74, 1), (72, 2)]
    # arrive: the theme, sparse, over a thin pad (he is alone on the desk)
    mu.add(0.0, pad([53, 60], 6.6, 1.5, 2.0, 2), 0.035)
    mel(0.4, theme, B, 0.085)
    mel(5.9, [(69, 1), (72, 1), (None, 1), (77, 0.5), (81, 1.5)], B, 0.08)                   # the look back, the idea (lands near 7.1)
    # winding: three rising phrases, one per turn of the key
    mu.add(P2 + 0.2, pad([53, 60, 65], 4.4, 1.0, 1.0, 3), 0.04)
    mel(P2 + 0.95, [(65, 0.5), (69, 0.5), (72, 0.5), (77, 1)], 0.36, 0.1)
    mel(P2 + 2.55, [(67, 0.5), (70, 0.5), (74, 0.5), (79, 1)], 0.5, 0.1)
    # the last turn and the wind-down: the theme again, slower and flatter each note, stopping with the lamp
    mu.add(P2 + 4.4, pad([50, 57, 65], 2.4, 0.8, 1.6, 2), 0.035)
    mel(P2 + 4.75, [(69, 1), (74, 1), (72, 0.5), (70, 0.5), (69, 1), (65, 1), (62, 1.2)], 0.3, 0.1, rit=1.6, flat=1.3)
    # Peep wakes: a small bright figure
    for j, (m, dtm) in enumerate(((89, 0.0), (93, 0.14), (96, 0.28), (93, 0.9), (96, 1.04), (101, 1.18), (96, 2.1), (100, 2.24))):
        mu.add(T_WAKE + 0.45 + dtm, glock(m), 0.05, -0.3)
    # nothing: one low held fifth, and two questioning notes
    mu.add(P3 - 0.6, pad([50, 57], 2.6, 1.2, 1.5, 2), 0.04)
    mu.add(P3 + 1.35, tine(74, 2.0), 0.06, -0.2); mu.add(P3 + 1.75, tine(73, 2.0, 1.0), 0.05, -0.2)
    # one more turn: a pad that climbs under the hang; a tine steps up at each click of the key
    for j, (ms, tq) in enumerate((([48, 55, 60], 2.3), ([48, 55, 62], 3.7), ([50, 57, 65], 4.25), ([52, 60, 67], 4.8))):
        mu.add(P3 + tq, pad(ms, 1.4 if j else 1.5, 0.5, 0.9, 3), 0.04 + 0.008 * j)
    for j, tq in enumerate((3.75, 4.3, 4.85)):
        mu.add(P3 + tq + 0.06, tine(72 + (0, 2, 5)[j], 1.6), 0.09, 0.0); mu.add(P3 + tq + 0.06, tine(60 + (0, 2, 5)[j], 1.6), 0.05, 0.0)
    # together: the theme whole, with warmth under it
    t9 = T_ON + 0.55
    mu.add(t9 - 0.3, pad([53, 60, 65, 69], 2.6, 0.8, 1.2, 4), 0.05); mu.add(t9 + 2.3, pad([58, 62, 65, 70], 1.0, 0.4, 0.8, 4), 0.05)
    mu.add(t9 + 3.3, pad([53, 60, 65, 69, 72], 2.6, 0.5, 2.5, 4), 0.06)
    for m, tq, d in ((41, 0.0, 1.9), (46, 2.3, 0.9), (48, 2.8, 0.45), (41, 3.3, 2.4)):
        mu.add(t9 + tq, bass(m, d), 0.11)
    te = mel(t9, theme[:9], 0.4, 0.12)
    for j, m in enumerate((65, 69, 72, 77, 81)):
        mu.add(te + 0.06 * j, tine(m, 3.0), 0.085, -0.2 + 0.1 * j)
    for j, (m, dtm) in enumerate(((93, 0.9), (96, 1.04), (101, 1.9), (105, 2.04), (101, 3.75), (108, 3.9))):
        mu.add(t9 + dtm, glock(m), 0.035, -0.3)
    # ---- mix: a little room on the music, soft limit, fades
    L = fx.L + mu.L; R = fx.R + mu.R
    def verb(x, seed):
        r = np.random.default_rng(seed); ir = r.standard_normal(int(1.3 * SR)) * np.exp(-np.arange(int(1.3 * SR)) / (0.35 * SR))
        ir = fft_band(ir, 300, 5000); ir /= np.sqrt((ir ** 2).sum())
        nfft = 1 << int(np.ceil(np.log2(len(x) + len(ir))))
        return np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)[: len(x)]
    L += 0.22 * verb(mu.L + 0.5 * fx.L, 1); R += 0.22 * verb(mu.R + 0.5 * fx.R, 2)
    g = 10 ** (float(os.environ.get("GAIN_DB", "6.5")) / 20)
    L *= g; R *= g
    lim = lambda x: np.tanh(x / 0.85) * 0.85
    L = lim(L); R = lim(R)
    n = int(TOTAL * SR); L = L[:n].copy(); R = R[:n].copy()
    fi = int(0.3 * SR); fo = int(0.9 * SR)
    for x in (L, R):
        x[:fi] *= np.linspace(0, 1, fi); x[-fo:] *= np.linspace(1, 0, fo) ** 2
    pk = max(np.abs(L).max(), np.abs(R).max())
    pcm = (np.stack([L, R], 1) * (2 ** 23 - 1)).astype(np.int32)
    b = bytearray()
    raw = pcm.astype("<i4").tobytes()
    a = np.frombuffer(raw, np.uint8).reshape(-1, 4)[:, :3]
    with wave.open(out, "wb") as wv:
        wv.setnchannels(2); wv.setsampwidth(3); wv.setframerate(SR); wv.writeframes(a.tobytes())
    print(f"{out}: {n / SR:.2f} s, peak {20 * math.log10(pk):.1f} dBFS")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(BUILD, "mix.wav"))
