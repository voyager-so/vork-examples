#!/usr/bin/env python3
"""Build the film's stereo soundtrack from the film's own camera data.

    python3 ../../../tools/fetch_assets.py .      # once: fetch + verify the CC0 recordings
    python3 scene/06_sound.py            # writes generated/audio/mix.wav and report.json

Nothing here is timed by hand. Every run re-reads camera.Take(), layout, terrain,
generated/stalks.npz and the hot-water map generated/film/tex/steam_heat.png, and derives
from them: where the camera is and which way it looks, how enclosed it is by stalks, when
it passes each pool, channel and puddle, when it leaves the forest at the spring line, how
high it stands over the fan's toe and how far off the steep front and the vent are. Sources
sit at their real places in the scene and are rendered to the camera's two ears: inverse
distance with a near clamp, air absorption in four bands, equal-power panning from the
direction cosine, the path difference between the ears (which is also the propagation
delay, so far events are heard late), and duller when behind.

Layers (each is a stereo buffer, measured separately in the report):
  a room      forest room tone: shaped noise, dense and close
  b canopy    the parasols: slow flap and creak of taut wet membrane from real crown
              positions, the weight of the wind in the stalks, hollow knocks and creaks
  c drips     slow, large, sparse: off the parasol rims into puddles, onto hollow stems,
              onto lower membranes, onto moss
  d pools     the hot pools of the forest floor (boil, mud plops, steam) and the runoff channels
  e fan       the travertine fan: overflowing rim pools under the camera past the forest
              edge, and the many small falls of the steep front ahead and above
  f sky       open slow wind and the steady steam roar of the vent at the fan's head
  g ecology   tick trains on stems, a low boom-purr through the stalks, pool vent "pfff"
  + scatter   what the stalk forest gives back of the short events (leaves with the forest)
  + air       faint air movement in proportion to camera speed

Recordings are CC0 (see assets.json); they are decoded by ffmpeg to WAV (never executed,
never imported) and only then read here. No music, no voices.

Exit status is non-zero if the result is not exactly world.DURATION long at 48 kHz
stereo, or misses -14.0 LUFS +/- 0.3 or the -1.0 dBTP ceiling.

Options: --stems (also write each layer), --keep-cache (keep decoded WAVs), --seed N.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # the machine is shared: one core is plenty

import argparse
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import time
import wave
from fractions import Fraction

sys.dont_write_bytecode = True

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scene"))

import camera            # noqa: E402
import layout as L       # noqa: E402
import world as W        # noqa: E402

try:
    import terrain as T  # noqa: E402
except Exception as _exc:                    # terrain needs PIL and the scanned height maps
    T = None
    print("note: terrain module unavailable (%s); using flat-ground fallbacks" % _exc)

SR = 48000
CTRL = 100                 # control rate (Hz) for geometry and gain curves
EAR = 0.09                 # half the distance between the ears (m)
OUT = ROOT / "generated" / "audio"
CACHE = OUT / "cache"
MANIFEST = ROOT / "example.json"
TARGET_LUFS = -14.0
MAX_TRUE_PEAK = -1.0
SEED = 20261

# Speed of sound in the moon's air: warm, humid N2/CO2 at four bar. c = sqrt(gamma R T / M)
# does not depend on pressure; a heavier, wetter gas than ours gives about 320 m/s.
C_SOUND = 320.0
# Air absorption per band (dB per metre) for the bands split at 350 / 1400 / 5000 Hz. Dense
# humid air: a little kinder to the top than Earth's over short paths.
ALPHA = np.array([0.0, 0.004, 0.018, 0.060])
REAR = np.array([0.0, 0.10, 0.35, 0.60])       # how much each band loses directly behind
DEPTH = np.array([0.35, 0.62, 0.86, 0.95])     # pan depth per band (the head shadows highs most)
XO = (350.0, 1400.0, 5000.0)
# The steam in the picture drifts this way (scene/04_scene.py, steam.slang): slow air
# toward +X and a little toward -Z. Gusts cross the forest in that direction.
WIND_DIR = np.array([1.0, -0.3]) / math.hypot(1.0, 0.3)
WIND_SPEED = 1.3           # m/s: how fast a gust front walks through the canopy

T0 = time.time()


def log(msg):
    sys.stdout.write("[%6.1fs] %s\n" % (time.time() - T0, msg))
    sys.stdout.flush()


# =============================================================================== small DSP
def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def undb(x):
    return 10.0 ** (np.asarray(x, float) / 20.0)


def sos_lp(f, order=2):
    return signal.butter(order, f, "lp", fs=SR, output="sos")


def sos_hp(f, order=2):
    return signal.butter(order, f, "hp", fs=SR, output="sos")


def sos_bp(f0, f1, order=2):
    return signal.butter(order, [f0, f1], "bp", fs=SR, output="sos")


def filt(sos, x):
    return signal.sosfilt(sos, x, axis=0)


_SPLIT = [sos_lp(f) for f in XO]


def split4(x):
    """Four bands that sum back to x exactly (subtractive split)."""
    b0 = signal.sosfilt(_SPLIT[0], x); r = x - b0
    b1 = signal.sosfilt(_SPLIT[1], r); r = r - b1
    b2 = signal.sosfilt(_SPLIT[2], r)
    return b0, b1, b2, r - b2


def fade_edges(x, t_in, t_out):
    x = np.array(x, dtype=np.float64, copy=True)
    a = max(1, min(int(t_in * SR), len(x) // 2)); b = max(1, min(int(t_out * SR), len(x) // 2))
    x[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return x


def norm_peak(x):
    return x / max(float(np.max(np.abs(x))), 1e-9)


def norm_rms(x):
    return x / max(float(np.sqrt(np.mean(np.square(x)))), 1e-9)


def resample(x, rate):
    """Play x at `rate` times its speed (rate < 1: slower and lower, like tape)."""
    fr = Fraction(float(rate)).limit_denominator(40)
    if fr == 1:
        return np.asarray(x, np.float64)
    return signal.resample_poly(np.asarray(x, np.float64), fr.denominator, fr.numerator)


def _hash01(i, seed):
    k = np.uint64((int(seed) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        h = np.asarray(i, np.int64).astype(np.uint64) + k
        h ^= h >> np.uint64(33); h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(33); h *= np.uint64(0xC4CEB9FE1A85EC53)
        h ^= h >> np.uint64(33)
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def vnoise1(u, seed):
    """Smooth value noise in [-1, 1] of a 1-D coordinate."""
    u = np.asarray(u, np.float64)
    i = np.floor(u); f = u - i; f = f * f * (3 - 2 * f)
    a = _hash01(i, seed) * 2 - 1; b = _hash01(i + 1, seed) * 2 - 1
    return a + (b - a) * f


def fbm1(u, seed, octaves=3):
    out = 0.0; amp = 1.0; tot = 0.0
    for k in range(octaves):
        out = out + amp * vnoise1(np.asarray(u) * (2.0 ** k) + 17.3 * k, seed + 101 * k); tot += amp; amp *= 0.5
    return out / tot


def gust(x, z, t, seed=7):
    """The slow wind as a field: 0 (still) .. 1 (the heaviest push). Fronts travel along
    WIND_DIR at WIND_SPEED, so neighbouring crowns answer one after another."""
    along = (np.asarray(x) * WIND_DIR[0] + np.asarray(z) * WIND_DIR[1])
    across = (-np.asarray(x) * WIND_DIR[1] + np.asarray(z) * WIND_DIR[0])
    u = np.asarray(t) - along / WIND_SPEED
    g = 0.5 + 0.62 * fbm1(u * 0.085 + across / 55.0, seed, 3) + 0.16 * vnoise1(u * 0.41 + across / 23.0, seed + 5)
    return np.clip(g, 0.0, 1.0)


# =============================================================================== loudness
_KW = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
                [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]])


def kweight(x):
    return signal.sosfilt(_KW, np.asarray(x, np.float64), axis=0)


def _block_ms(k, block=0.4, hop=0.1):
    """Mean square per channel-summed block of a K-weighted stereo signal."""
    p = np.concatenate([[0.0], np.cumsum(np.sum(k * k, axis=1))])
    nb = int(block * SR); nh = int(hop * SR)
    starts = np.arange(0, len(k) - nb + 1, nh)
    return (p[starts + nb] - p[starts]) / nb, starts / SR


def lufs_integrated(x, kw=None):
    """ITU-R BS.1770-4 integrated loudness of a stereo buffer."""
    k = kweight(x) if kw is None else kw
    z, _ = _block_ms(k)
    l = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    keep = l > -70.0
    if not keep.any():
        return -120.0
    rel = -0.691 + 10 * np.log10(np.mean(z[keep])) - 10.0
    keep &= l > rel
    return float(-0.691 + 10 * np.log10(np.mean(z[keep]))) if keep.any() else -120.0


def lufs_window(x, t0, t1):
    """Ungated K-weighted loudness of x between t0 and t1 seconds."""
    k = kweight(x)
    a = max(0, int(t0 * SR)); b = min(len(k), int(t1 * SR))
    if b - a < 100:
        return -120.0
    return float(-0.691 + 10 * np.log10(max(float(np.mean(np.sum(k[a:b] ** 2, axis=1))), 1e-12)))


def momentary(x, block=0.4, hop=0.1):
    z, t = _block_ms(kweight(x), block, hop)
    return -0.691 + 10 * np.log10(np.maximum(z, 1e-12)), t


def true_peak_db(x):
    up = signal.resample_poly(np.asarray(x, np.float64), 4, 1, axis=0)
    return float(db(np.max(np.abs(up))))


def limiter(x, ceiling_db, win=0.012):
    """Look-ahead peak limiter. Returns (y, gain curve). The gain is the running minimum of
    the gain each sample needs, smoothed over the same window, so it never overshoots."""
    need = np.minimum(1.0, undb(ceiling_db) / np.maximum(np.max(np.abs(x), axis=1), 1e-9))
    w = int(win * SR)
    g = ndimage.minimum_filter1d(need, size=2 * w + 1, mode="nearest")
    g = ndimage.uniform_filter1d(g, size=w, mode="nearest")
    return x * g[:, None], g


# =============================================================================== recordings
def audio_records():
    with open(MANIFEST, "r", encoding="utf-8") as f:
        assets = json.load(f)["assets"]
    return {r["file"].split("/")[1]: r for r in assets if r["file"].startswith("audio/")}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Library:
    """Decodes the recordings (ffmpeg -> float WAV in the cache) and hands out arrays."""

    MAX_SECONDS = 300          # nothing needs more than the first five minutes of a file

    def __init__(self):
        self.records = audio_records()
        self.mem = {}
        self.used = {}
        self.missing = []

    def has(self, name):
        if name in self.missing:
            return False
        rec = self.records.get(name)
        if rec is None or not (ROOT / "assets" / rec["file"]).is_file():
            self.missing.append(name)
            log("note: recording '%s' is not available; its part is synthesised or left out" % name)
            return False
        return True

    def load(self, name, ch=1):
        """(n,) mono or (n, 2) stereo float64 at 48 kHz."""
        key = (name, ch)
        if key in self.mem:
            return self.mem[key]
        rec = self.records[name]
        src = ROOT / "assets" / rec["file"]
        digest = _sha256(src)
        if digest != rec["sha256"] or src.stat().st_size != rec["bytes"]:
            raise SystemExit("recording %s does not match assets.json (run the repository asset fetcher)" % rec["file"])
        CACHE.mkdir(parents=True, exist_ok=True)
        wav = CACHE / ("%s_%s_%dch.wav" % (name, digest[:10], ch))
        if not wav.is_file():
            tmp = wav.with_suffix(".part")
            # the container and codec are pinned, only the local file is opened, and only the
            # first audio stream is taken: the download is data for a decoder, nothing more
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-protocol_whitelist", "file",
                   "-f", "ogg", "-c:a", "vorbis", "-i", str(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
                   "-map_metadata", "-1", "-ac", str(ch), "-ar", str(SR), "-t", str(self.MAX_SECONDS),
                   "-c:a", "pcm_f32le", "-f", "wav", str(tmp)]
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
            os.replace(tmp, wav)
        sr, x = wavfile.read(str(wav))
        assert sr == SR, (name, sr)
        x = np.asarray(x, np.float64)
        if ch == 1 and x.ndim == 2:
            x = x[:, 0]
        self.mem[key] = x
        self.used[name] = {"path": rec["file"], "sha256": rec["sha256"], "creator": rec.get("creator"),
                           "asset_page": rec["source"], "licence": rec["license"],
                           "seconds_decoded": round(len(x) / SR, 2)}
        return x


def tonal_seconds(x):
    """Seconds of x that hold a sustained narrow-band component between 1.5 and 9 kHz (a
    whistle, a chirp: what birdsong would look like). Used to steer excerpts away from them."""
    f, t, S = signal.stft(x, SR, nperseg=2048, noverlap=1024)
    A = db(np.abs(S))
    k = (f > 1500) & (f < 9000)
    P = (A - ndimage.median_filter(A, size=(41, 1), mode="nearest"))[k]
    hot = P > 14.0
    sus = (hot[:, 2:] & hot[:, 1:-1] & hot[:, :-2]).any(0)
    sec = np.floor(t[2:]).astype(int)
    cnt = np.bincount(sec, weights=sus.astype(float), minlength=int(len(x) / SR) + 1)
    return cnt, float(sus.mean())


def detonal(x, limit_db=7.0, fmin=900.0):
    """Clamp narrow-band peaks to `limit_db` over the local spectral floor above fmin.
    Broadband rustle passes untouched; a whistle riding on it is pushed down into it."""
    f, t, S = signal.stft(x, SR, nperseg=2048, noverlap=1024)
    A = np.abs(S)
    cap = ndimage.median_filter(A, size=(31, 1), mode="nearest") * undb(limit_db)
    G = np.ones_like(A)
    k = f >= fmin
    G[k] = np.minimum(1.0, cap[k] / np.maximum(A[k], 1e-12))
    _, y = signal.istft(S * G, SR, nperseg=2048, noverlap=1024)
    y = y[:len(x)]
    return np.pad(y, (0, len(x) - len(y)))


def best_window(x, seconds, score_per_second, prefer_low=True):
    """Start sample of the `seconds`-long window of x with the lowest (or highest) summed score."""
    n = int(seconds)
    s = np.asarray(score_per_second, float)[: int(len(x) / SR)]
    if len(s) <= n:
        return 0
    c = np.concatenate([[0], np.cumsum(s)])
    w = c[n:] - c[:-n]
    i = int(np.argmin(w) if prefer_low else np.argmax(w))
    return i * SR


def loop_bed(x, n, rng, xf=3.0):
    """n samples of x without an audible loop: one window at a random offset when x is long
    enough, otherwise random-offset stretches joined with long equal-power crossfades.
    Returns (bed, number of joins)."""
    x = np.asarray(x, np.float64)
    if len(x) >= n + SR // 2:
        o = int(rng.integers(0, len(x) - n))
        return x[o:o + n].copy(), 0
    xfn = int(min(xf * SR, len(x) // 4))
    out = np.zeros(n + len(x)); pos = 0; joins = 0
    fin = np.sin(np.linspace(0, np.pi / 2, xfn)); fout = np.cos(np.linspace(0, np.pi / 2, xfn))
    while pos < n:
        seg_len = int(rng.uniform(0.6, 0.97) * len(x))
        o = int(rng.integers(0, len(x) - seg_len + 1))
        seg = x[o:o + seg_len].copy()
        if pos > 0:
            seg[:xfn] *= fin; joins += 1
        seg[-xfn:] *= fout
        out[pos:pos + seg_len] += seg
        pos += seg_len - xfn
    return out[:n], joins


def find_events(x, hp=80.0, lp=None, thr_db=12.0, min_gap=0.25, maxlen=1.5):
    """Onsets in a recording: (peak sample, start sample, end sample, dB above background)."""
    y = filt(sos_hp(hp), x)
    if lp:
        y = filt(sos_lp(lp), y)
    hop = 240
    e = db(np.sqrt(ndimage.uniform_filter1d(y * y, size=480)[::hop] + 1e-14))
    bg = ndimage.percentile_filter(e, 30, size=int(4.0 * SR / hop))
    pk, _ = signal.find_peaks(e, height=bg + thr_db, distance=max(1, int(min_gap * SR / hop)), prominence=6)
    out = []
    for p in pk:
        s = p
        while s > 0 and p - s < 12 and e[s] > e[p] - 20:
            s -= 1
        q = p
        while q < len(e) - 1 and (q - p) * hop / SR < maxlen and e[q] > bg[q] + 3:
            q += 1
        out.append((p * hop, s * hop, q * hop, float(e[p] - bg[p])))
    return out, y


def cut_clips(y, events, pre=0.008, length=0.35, n_max=60, min_above=0.0, rng=None):
    """Cut events out of y as peak-normalised clips with short fades."""
    ev = [e for e in events if e[3] >= min_above]
    if rng is not None and len(ev) > n_max:
        ev = [ev[i] for i in sorted(rng.choice(len(ev), n_max, replace=False))]
    clips = []
    for (p, s, q, above) in ev[:n_max]:
        a = max(0, s - int(pre * SR)); b = min(len(y), a + int(length * SR))
        if b - a < 0.05 * SR:
            continue
        clips.append(norm_peak(fade_edges(y[a:b], 0.003, min(0.08, length * 0.4))))
    return clips


# =============================================================================== the film
def qrot(q, v):
    u = q[:, :3]; w = q[:, 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def ground_height(x, z):
    x = np.atleast_1d(np.asarray(x, float)); z = np.atleast_1d(np.asarray(z, float))
    if T is not None:
        try:
            return np.asarray(T.evaluate(x, z, spacing=1.0)["h"], float)
        except Exception as exc:           # keep the sound build alive if terrain changes under us
            log("note: terrain.evaluate failed (%s); flat ground assumed" % exc)
    return np.zeros_like(x)


class Film:
    """Everything the sound needs to know about the take, at control rate."""

    def __init__(self):
        take = camera.Take()
        self.dur = float(W.DURATION)
        self.fps = float(W.FPS)
        self.n = int(round(self.dur * SR))
        self.tc = np.arange(0.0, self.dur + 0.5 / CTRL, 1.0 / CTRL)
        pos, quat = take.pose(self.tc)
        self.pos = np.asarray(pos, float)
        quat = np.asarray(quat, float)
        self.fwd = qrot(quat, np.array([[0.0, 0.0, -1.0]]))
        self.right = qrot(quat, np.array([[1.0, 0.0, 0.0]]))
        self.speed = np.linalg.norm(np.gradient(self.pos, self.tc, axis=0), axis=1)
        self.spring_time = float(take.spring_time)
        self.ground = ground_height(self.pos[:, 0], self.pos[:, 2])
        self.height = self.pos[:, 1] - self.ground
        self.idx = np.arange(self.n, dtype=np.float64)
        self.tcs = self.tc * SR
        self._load_stalks()
        self._enclosure()

    # ---- stalks ------------------------------------------------------------------
    def _load_stalks(self):
        path = ROOT / "generated" / "stalks.npz"
        self.stalks_from = "generated/stalks.npz"
        try:
            d = np.load(path)
            sx = np.asarray(d["x"], float); sz = np.asarray(d["z"], float)
            scale = np.asarray(d["scale"], float) if "scale" in d.files else np.ones_like(sx)
            proto = np.asarray(d["proto"], int) if "proto" in d.files else np.zeros(len(sx), int)
            rad = np.asarray(d["r"], float) if "r" in d.files else None
        except Exception as exc:
            log("note: stalks.npz unavailable (%s); using a stand-in forest for anchors" % exc)
            self.stalks_from = "stand-in (jittered grid)"
            rng = np.random.default_rng(SEED)
            gx, gz = np.meshgrid(np.arange(-60, 60, 3.4), np.arange(L.SPRING_Z + 3, 110, 3.4))
            sx = (gx + rng.uniform(-1.4, 1.4, gx.shape)).ravel(); sz = (gz + rng.uniform(-1.4, 1.4, gz.shape)).ravel()
            scale = rng.uniform(0.8, 1.2, sx.size); proto = np.zeros(sx.size, int); rad = None
        # the forest is tens of thousands of stalks; the ear only needs those near the path
        self.stalks_total = int(len(sx))
        try:
            dtrack, _ = L.Track().distance(sx, sz)
        except Exception:
            dtrack = np.min(np.hypot(sx[:, None] - self.pos[None, ::20, 0], sz[:, None] - self.pos[None, ::20, 2]), axis=1)
        keep = dtrack < 42.0
        sx, sz, scale, proto = sx[keep], sz[keep], scale[keep], proto[keep]
        rad = rad[keep] if rad is not None else None
        H = np.full(len(sx), 30.0); r0 = np.full(len(sx), 0.15); kind = np.array(["mature"] * len(sx), dtype=object)
        crown = np.full(len(sx), 2.5)
        try:
            with open(ROOT / "generated" / "flora_protos.json") as f:
                protos = json.load(f)["stalks"]
            ph = np.array([p["H"] for p in protos]); pr = np.array([p["r0"] for p in protos])
            pk = np.array([p.get("kind", "mature") for p in protos], dtype=object)
            pc = np.array([p.get("crown_radius", 2.5) for p in protos])
            ok = proto < len(protos)
            H[ok] = ph[proto[ok]]; r0[ok] = pr[proto[ok]]; kind[ok] = pk[proto[ok]]; crown[ok] = pc[proto[ok]]
        except Exception as exc:
            log("note: flora_protos.json unavailable (%s); stalk heights assumed 30 m" % exc)
        self.sx, self.sz = sx, sz
        self.sH = H * scale
        self.sr = rad if rad is not None else r0 * scale
        self.scrown = crown * scale                 # radius of the stalk's widest parasol
        self.skind = kind
        self.sy = ground_height(sx, sz)

    def _enclosure(self):
        """How much forest stands around the camera: a soft count of stalks within ~16 m,
        relative to the deep forest (half the deep-forest count already closes the canopy
        overhead). 1 inside, 0 in the open. Read from the real scatter."""
        step = 10
        p = self.pos[::step]
        d2 = (p[:, None, 0] - self.sx[None, :]) ** 2 + (p[:, None, 2] - self.sz[None, :]) ** 2
        dens = np.exp(-d2 / (16.0 ** 2)).sum(1)
        dens = np.interp(self.tc, self.tc[::step], dens)
        ref = np.percentile(dens[self.tc < max(5.0, 0.45 * self.spring_time)], 60)
        e = np.clip(dens / max(0.5 * ref, 1e-6), 0.0, 1.0)
        e = ndimage.uniform_filter1d(e, size=int(2.0 * CTRL), mode="nearest")
        self.enclosure = e
        self.open = 1.0 - e
        below = np.nonzero(e < 0.5)[0]
        self.edge_time = float(self.tc[below[0]]) if len(below) else self.dur

    # ---- lookups -----------------------------------------------------------------
    def at(self, t, arr):
        if arr.ndim == 1:
            return float(np.interp(t, self.tc, arr))
        return np.array([np.interp(t, self.tc, arr[:, k]) for k in range(arr.shape[1])])

    def geom(self, src):
        """Control-rate distance, direction cosines (right, forward) and per-ear path lengths."""
        d = np.asarray(src, float)[None, :] - self.pos
        dist = np.maximum(np.linalg.norm(d, axis=1), 1e-3)
        pr = np.sum(d * self.right, axis=1) / dist
        pf = np.sum(d * self.fwd, axis=1) / dist
        dl = np.linalg.norm(d + EAR * self.right, axis=1)
        dr = np.linalg.norm(d - EAR * self.right, axis=1)
        return dist, pr, pf, dl, dr

    def geom_at(self, src, t):
        c = self.at(t, self.pos); r = self.at(t, self.right); f = self.at(t, self.fwd)
        r /= np.linalg.norm(r); f /= np.linalg.norm(f)
        d = np.asarray(src, float) - c
        dist = max(float(np.linalg.norm(d)), 1e-3)
        return dist, float(d @ r) / dist, float(d @ f) / dist, float(np.linalg.norm(d + EAR * r)), float(np.linalg.norm(d - EAR * r))

    def stalks_near(self, t, rmin, rmax):
        c = self.at(t, self.pos)
        d = np.hypot(self.sx - c[0], self.sz - c[2])
        i = np.nonzero((d >= rmin) & (d <= rmax))[0]
        return i, d[i]


def band_gains(dist, pr, pf, near, absorb=1.0):
    """Per-band left/right gains for a source: 1/d with a near clamp, air absorption,
    rear dulling and equal-power pan (deeper for the upper bands). Shapes (4, ...)."""
    dist = np.asarray(dist, float); pr = np.asarray(pr, float); pf = np.asarray(pf, float)
    amp = 1.0 / np.maximum(dist, near)
    rear = np.clip(-pf, 0.0, 1.0)
    gl = []; gr = []
    for b in range(4):
        g = amp * undb(-ALPHA[b] * absorb * dist) * (1.0 - REAR[b] * rear)
        th = (np.clip(pr * DEPTH[b], -1, 1) + 1.0) * (np.pi / 4)
        gl.append(g * np.cos(th)); gr.append(g * np.sin(th))
    return np.array(gl), np.array(gr)


def spat_cont(film, x, src, near, absorb=1.0, gain=None):
    """A continuous mono signal (film length) at a fixed place -> stereo (n, 2) float32."""
    dist, pr, pf, dl, dr = film.geom(src)
    gl, gr = band_gains(dist, pr, pf, near, absorb)
    if gain is not None:
        gl = gl * gain; gr = gr * gain
    bands = split4(np.asarray(x, np.float64))
    yl = np.zeros(film.n); yr = np.zeros(film.n)
    for b in range(4):
        yl += bands[b] * np.interp(film.idx, film.tcs, gl[b])
        yr += bands[b] * np.interp(film.idx, film.tcs, gr[b])
    # the path to each ear: propagation delay, the interaural delay and a whisper of Doppler
    yl = np.interp(film.idx - np.interp(film.idx, film.tcs, dl) * (SR / C_SOUND), film.idx, yl, left=0.0)
    yr = np.interp(film.idx - np.interp(film.idx, film.tcs, dr) * (SR / C_SOUND), film.idx, yr, left=0.0)
    return np.stack([yl, yr], 1).astype(np.float32)


def spat_event(film, clip, src, t, near, absorb=1.0):
    """A short clip emitted at time t from src. Returns (start_L, yL, start_R, yR, info)."""
    dist, pr, pf, dl, dr = film.geom_at(src, t)
    gl, gr = band_gains(dist, pr, pf, near, absorb)
    bands = split4(np.asarray(clip, np.float64))
    yl = sum(float(gl[b]) * bands[b] for b in range(4))
    yr = sum(float(gr[b]) * bands[b] for b in range(4))
    info = {"t": round(float(t), 3), "t_heard": round(float(t + dist / C_SOUND), 3),
            "pos": [round(float(v), 2) for v in src], "distance_m": round(dist, 2),
            "azimuth_deg": round(math.degrees(math.atan2(pr, pf)), 1), "pan": round(pr, 3),
            "behind": bool(pf < 0)}
    return int(round((t + dl / C_SOUND) * SR)), yl, int(round((t + dr / C_SOUND) * SR)), yr, info


def soft_clip(buf, knee_db=-13.0, ceil_db=-7.0):
    """Round off the tips of the sharpest transients (a drop at arm's length) so the master
    limiter does not have to duck the whole mix for them. Untouched below the knee."""
    k = float(undb(knee_db)); c = float(undb(ceil_db))
    a = np.abs(buf)
    over = a > k
    if over.any():
        buf = buf.copy()
        buf[over] = np.sign(buf[over]) * (k + (c - k) * np.tanh((a[over] - k) / (c - k)))
    return buf


def add_clip(buf, start, y, ch):
    a = max(0, start); b = min(len(buf), start + len(y))
    if b > a:
        buf[a:b, ch] += y[a - start:b - start]


class EventGroup:
    """Short sounds of one kind, each rendered at its place and time. They are kept as
    clips until the group's level is set, then go to the layer, to the forest scatter
    (each with its own send) and to the dry event stem used by the landing check."""

    def __init__(self, mixer):
        self.mixer = mixer
        self.items = []

    def add(self, clip, src, t, near, gain=1.0, send=0.0, absorb=1.0):
        sl, yl, sr_, yr, info = spat_event(self.mixer.film, clip, src, t, near, absorb)
        # the scattered field falls with distance more slowly than the direct sound: a drop
        # at arm's length is nearly dry, a knock far off is mostly forest (equal at 8 m)
        send = float(send) * float(np.clip(math.sqrt(max(info["distance_m"], near) / 8.0), 0.45, 1.3))
        self.items.append((sl, yl * gain, sr_, yr * gain, send, info))
        info["clip_s"] = round(len(clip) / SR, 3)
        info["level_db"] = round(float(db(gain / max(info["distance_m"], near))), 1)
        return info

    def render(self):
        buf = np.zeros((self.mixer.film.n, 2), np.float32)
        for sl, yl, sr_, yr, _, _ in self.items:
            add_clip(buf, sl, yl, 0); add_clip(buf, sr_, yr, 1)
        return buf

    def commit(self, g):
        for sl, yl, sr_, yr, send, info in self.items:
            peak = g * max(float(np.max(np.abs(yl))), float(np.max(np.abs(yr))))
            info["peak_dbfs_before_master"] = round(float(db(peak)), 1)
            self.mixer.heard.append((info["t_heard"], info["clip_s"], peak))
            add_clip(self.mixer.ev_stem, sl, yl * g, 0); add_clip(self.mixer.ev_stem, sr_, yr * g, 1)
            if send > 0:
                add_clip(self.mixer.rev_in, sl, yl * (g * send), 0); add_clip(self.mixer.rev_in, sr_, yr * (g * send), 1)

    def finish(self, key, target, layer, t_window=None):
        """Set the group's level by its loudest moment (optionally inside a time window)."""
        buf = self.render()
        m, tm = momentary(buf)
        if t_window is not None:
            k = (tm > t_window[0]) & (tm < t_window[1])
            if k.any() and m[k].max() > -100:
                m = m[k]
        g = self.mixer.calibrate(key, buf, target, float(m.max()) if len(self.items) else float("-inf"))
        self.commit(g)
        layer += soft_clip(buf)
        return g


def shaped_noise(film, rng, centers, base_db, corr, mods, width=1.0):
    """Stereo noise built from octave bands, each with its own slowly moving gain (control
    rate, from `mods`), so it breathes like air instead of sitting there like hiss."""
    out = np.zeros((film.n, 2))
    for k, fc in enumerate(centers):
        lo = fc / (2 ** (0.5 * width)); hi = min(fc * (2 ** (0.5 * width)), SR * 0.45)
        sos = sos_bp(lo, hi, 2)
        c = corr[k] if np.ndim(corr) else corr
        common = rng.standard_normal(film.n)
        g = np.interp(film.idx, film.tcs, mods[k]) * undb(base_db[k])
        for ch in range(2):
            x = math.sqrt(c) * common + math.sqrt(1 - c) * rng.standard_normal(film.n)
            out[:, ch] += filt(sos, x) * g
    return out


# =============================================================================== synth voices
def modal_ir(freqs, decays, gains, rng, dur=None):
    dur = dur or min(1.2, 6.0 * max(decays))
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for f, d, g in zip(freqs, decays, gains):
        y += g * np.exp(-t / d) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return y


def stalk_modes(r, kind):
    """Resonances of one hollow internode: the air column between two joints and the wall.
    Internodes are about eleven radii long; thick old stalks boom, thin poles tock."""
    r = float(np.clip(r, 0.03, 0.3))
    f_air = C_SOUND / (2.0 * 11.0 * r)
    f_wall = 48.0 / r
    ring = {"dead": 1.5, "old": 1.15}.get(str(kind), 0.85)      # dry dead stalks ring, wet live ones are damped
    freqs = [f_air, 2.03 * f_air, 3.08 * f_air, f_wall, 1.71 * f_wall]
    decays = [0.20 * ring, 0.13 * ring, 0.08 * ring, 0.06 * ring, 0.035 * ring]
    gains = [1.0, 0.6, 0.35, 0.55, 0.25]
    return freqs, decays, gains


def hollow(clip, r, kind, rng, wet=0.7, detune=1.0):
    """Strike a hollow stalk with `clip`."""
    f, d, g = stalk_modes(r, kind)
    ir = modal_ir([v * detune for v in f], d, g, rng)
    y = signal.fftconvolve(clip, ir)
    y = y / max(np.max(np.abs(y)), 1e-9)
    out = np.zeros(len(y)); out[:len(clip)] += (1 - wet) * clip
    return norm_peak(out + wet * y)


def synth_bloop(rng, f0=None):
    """A big slow drop into still water: the tick of the impact, then the bubble it leaves,
    ringing and sliding up as it shrinks (a Minnaert bubble; large here, so low)."""
    f0 = f0 or rng.uniform(380, 900)
    n = int(0.30 * SR); t = np.arange(n) / SR
    delay = rng.uniform(0.012, 0.03)
    f = f0 * (1.0 + 0.55 * (1 - np.exp(-np.maximum(t - delay, 0) / 0.035)))
    ph = 2 * np.pi * np.cumsum(f) / SR
    bub = np.where(t > delay, np.sin(ph) * np.exp(-np.maximum(t - delay, 0) / rng.uniform(0.035, 0.07)), 0.0)
    tick = filt(sos_bp(900, 3800), rng.standard_normal(n)) * np.exp(-t / 0.004) * 0.5
    return norm_peak(fade_edges(bub + tick, 0.0005, 0.05))


def synth_pat(rng):
    """A drop onto wet moss: no ring at all, a soft dull pat."""
    n = int(0.12 * SR); t = np.arange(n) / SR
    y = filt(sos_bp(120, rng.uniform(600, 1100)), rng.standard_normal(n)) * np.exp(-t / rng.uniform(0.012, 0.022))
    return norm_peak(fade_edges(y, 0.0005, 0.03))


def synth_knock(rng):
    """Stand-in knock (used only if the bamboo recording is missing)."""
    n = int(0.1 * SR); t = np.arange(n) / SR
    return norm_peak(filt(sos_bp(150, 1800), rng.standard_normal(n)) * np.exp(-t / 0.012))


def synth_creak(rng, r, kind, dur=None):
    """A stalk flexing at a joint: stick-slip. A train of tiny slips whose rate wanders
    (never a held pitch), heard through the hollow internode."""
    dur = dur or rng.uniform(0.7, 1.7)
    n = int(dur * SR); t = np.arange(n) / SR
    u = t / dur
    rate = rng.uniform(16, 30) * (1.0 + rng.uniform(0.6, 1.8) * np.sin(np.pi * u) ** 2) * (1.0 + 0.25 * fbm1(t * 9.0, int(rng.integers(1, 1 << 30)), 2))
    ph = np.cumsum(rate) / SR
    ticks = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    exc = np.zeros(n)
    for i in ticks:
        j = int(np.clip(i + rng.normal(0, 0.0015) * SR, 0, n - 1))
        exc[j] += rng.uniform(0.4, 1.0) * rng.choice([-1.0, 1.0])
    exc = signal.fftconvolve(exc, np.exp(-np.arange(int(0.004 * SR)) / (0.0007 * SR)))[:n]
    exc += 0.04 * filt(sos_bp(300, 2500), rng.standard_normal(n))          # the dry rub between slips
    exc *= np.sin(np.pi * u) ** 1.3
    f, d, g = stalk_modes(r, kind)
    ir = modal_ir([f[0], f[1], f[3] * 0.9, f[3] * 1.37, f[4]], [0.05, 0.035, 0.03, 0.02, 0.012], [0.5, 0.5, 1.0, 0.7, 0.4], rng)
    y = signal.fftconvolve(exc, ir)
    return norm_peak(fade_edges(y, 0.01, 0.08))


def synth_flap(rng, crown):
    """One slow flap of a wet membrane parasol in heavy air: a panel between two ribs going
    from slack to taut. The soft low thump of the skin (a damped drum, inharmonic, lower for
    a wider parasol) and the breath of the air it shoves aside. No snap: it is wet."""
    dur = rng.uniform(0.38, 0.7)
    n = int(dur * SR); t = np.arange(n) / SR
    f0 = rng.uniform(58, 105) * (2.5 / max(float(crown), 0.8)) ** 0.35
    thump = modal_ir(f0 * np.array([1.0, 1.59, 2.14, 2.65, 3.16]), [0.15, 0.11, 0.085, 0.065, 0.05], [1.0, 0.85, 0.7, 0.5, 0.35], rng, dur=dur)[:n]
    thump = signal.fftconvolve(thump, np.hanning(int(rng.uniform(0.012, 0.03) * SR)))[:n]
    env = (1 - np.exp(-t / rng.uniform(0.03, 0.08))) * np.exp(-t / rng.uniform(0.10, 0.22))
    breath = filt(sos_bp(110, rng.uniform(450, 800)), rng.standard_normal(n)) * env
    y = norm_peak(thump) + rng.uniform(0.8, 1.3) * norm_peak(breath)
    return norm_peak(fade_edges(y, 0.006, 0.1))


def synth_membrane_creak(rng):
    """Taut wet skin dragging on a rib: a short stick-slip rub, its rate sliding about."""
    dur = rng.uniform(0.25, 0.7)
    n = int(dur * SR); t = np.arange(n) / SR; u = t / dur
    rate = rng.uniform(45, 80) * (1.0 + rng.uniform(0.3, 1.0) * np.sin(np.pi * u) ** 2) * (1.0 + 0.2 * fbm1(t * 12.0, int(rng.integers(1, 1 << 30)), 2))
    ticks = np.nonzero(np.diff(np.floor(np.cumsum(rate) / SR)) > 0)[0]
    exc = np.zeros(n)
    for i in ticks:
        exc[int(np.clip(i + rng.normal(0, 0.001) * SR, 0, n - 1))] += rng.uniform(0.4, 1.0)
    exc = signal.fftconvolve(exc, np.hanning(int(0.003 * SR)))[:n] * np.sin(np.pi * u) ** 1.5
    f = rng.uniform(240, 420)
    y = signal.fftconvolve(exc, modal_ir([f, 1.6 * f, 2.3 * f, 3.4 * f], [0.02, 0.015, 0.01, 0.008], [1.0, 0.8, 0.5, 0.3], rng))
    return norm_peak(fade_edges(filt(sos_lp(2200), y), 0.01, 0.06))


def synth_tup(rng, crown):
    """A big slow drop landing on a parasol: a soft tap on a wet drum skin."""
    n = int(0.32 * SR); t = np.arange(n) / SR
    f0 = rng.uniform(70, 130) * (2.0 / max(float(crown), 0.6)) ** 0.3
    exc = np.zeros(n); k = int(0.004 * SR)
    exc[:k] = filt(sos_lp(1500), rng.standard_normal(k)) * np.hanning(k)
    y = signal.fftconvolve(exc, modal_ir(f0 * np.array([1.0, 1.59, 2.14, 2.3]), [0.07, 0.05, 0.035, 0.03], [1.0, 0.7, 0.45, 0.3], rng))[:n]
    y = norm_peak(y) + 0.25 * norm_peak(filt(sos_bp(300, 1400), rng.standard_normal(n)) * np.exp(-t / 0.008))
    return norm_peak(fade_edges(y, 0.0005, 0.06))


def synth_ticks(rng, r):
    """Something small on a stem: pairs of dry clicks, the pairs drawing closer together and
    then apart again, the little cavity that makes them tightening as it goes."""
    n_pairs = int(rng.integers(5, 10))
    gaps = np.interp(np.linspace(0, 1, n_pairs), [0, 0.6, 1.0], [rng.uniform(0.17, 0.22), rng.uniform(0.085, 0.11), rng.uniform(0.2, 0.3)])
    gaps *= rng.uniform(0.9, 1.1, n_pairs)
    dur = float(gaps.sum()) + 0.25
    y = np.zeros(int(dur * SR))
    f_c = rng.uniform(1350, 1900)
    tpos = 0.02
    for k in range(n_pairs):
        for j, (dt, amp) in enumerate(((0.0, 0.7), (rng.uniform(0.024, 0.034), 1.0))):
            fc = f_c * (1.0 + 0.035 * k) * (1.0 + 0.04 * j)
            ir = modal_ir([fc, fc * 2.31, fc * 3.9], [0.004, 0.0025, 0.0015], [1.0, 0.5, 0.25], rng, dur=0.03)
            burst = rng.standard_normal(int(0.0012 * SR))
            c = signal.fftconvolve(burst, ir)
            i = int((tpos + dt) * SR)
            lvl = amp * (0.55 + 0.45 * np.sin(np.pi * (k + 0.5) / n_pairs)) * rng.uniform(0.8, 1.0)
            y[i:i + len(c)] += lvl * c / np.max(np.abs(c))
        tpos += gaps[k]
    # a little of each click goes into the stalk it sits on
    f, d, g = stalk_modes(r, "mature")
    y = y + 0.18 * norm_peak(signal.fftconvolve(y, modal_ir(f[3:], [0.03, 0.02], [1.0, 0.5], rng)))[:len(y)]
    return norm_peak(fade_edges(y, 0.001, 0.05))


def synth_boom_purr(rng, r, low=1.0):
    """A low call carried through the hollow stalks: one soft boom, then a slowing purr.
    Each pulse rings a long internode (three inharmonic modes) and pushes a little breath."""
    dur = rng.uniform(1.7, 2.3)
    n = int(dur * SR); t = np.arange(n) / SR
    rate = np.interp(t, [0, 0.25, dur], [rng.uniform(19, 23), rng.uniform(15, 18), rng.uniform(9.5, 12)])
    ph = np.cumsum(rate) / SR
    ticks = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    env = np.interp(t, [0, 0.03, 0.3, dur * 0.7, dur], [0, 1.0, 0.5, 0.42, 0.0])
    exc = np.zeros(n)
    for i in ticks:
        exc[i] = env[i] * rng.uniform(0.75, 1.0)
    exc[int(0.01 * SR)] += 1.6                                     # the boom
    pulse = np.hanning(int(0.012 * SR))
    exc = signal.fftconvolve(exc, pulse)[:n]
    f1 = low * C_SOUND / (2.0 * 11.0 * float(np.clip(r, 0.12, 0.3)) * 1.25)   # a long internode: 50-95 Hz
    ir = modal_ir([f1, 1.93 * f1, 2.87 * f1, 4.1 * f1], [0.11, 0.07, 0.05, 0.03], [1.0, 0.8, 0.55, 0.3], rng, dur=0.6)
    body = signal.fftconvolve(exc, ir)[:n]
    breath = filt(sos_bp(180, 620), rng.standard_normal(n)) * np.maximum(signal.fftconvolve(exc, np.hanning(int(0.03 * SR)))[:n], 0)
    y = norm_peak(body) + 0.22 * norm_peak(breath)
    return norm_peak(fade_edges(y, 0.004, 0.25))


def synth_pfff(rng, steam=None):
    """A pocket of gas letting go at the pool's edge: a soft thump as the film bursts and a
    breath of steam that sags in pitch and dies. Steam recording if we have it, else noise."""
    dur = rng.uniform(0.9, 1.5)
    n = int(dur * SR); t = np.arange(n) / SR
    if steam is not None and len(steam) > n + 10:
        o = int(rng.integers(0, len(steam) - n))
        src = norm_rms(steam[o:o + n])
    else:
        src = rng.standard_normal(n)
    env = (1 - np.exp(-t / 0.035)) * np.exp(-t / rng.uniform(0.22, 0.4))
    lo = filt(sos_lp(1500), src); hi = filt(sos_bp(1500, 4200), src)
    hiss = lo * 0.8 + hi * np.exp(-t / 0.25)                       # the top goes first
    thump_t = np.arange(int(0.18 * SR)) / SR
    thump = np.sin(2 * np.pi * (rng.uniform(70, 95) * thump_t + 60 * thump_t * np.exp(-thump_t / 0.03) * 0.05)) * np.exp(-thump_t / 0.045)
    y = norm_peak(hiss * env)
    y[:len(thump)] += 0.8 * thump
    return norm_peak(fade_edges(y, 0.002, 0.2))


def forest_ir(rng):
    """What a forest of hollow columns gives back: a short diffuse scatter, warm, with a few
    early returns off the nearest stalks. Stereo, energy-normalised."""
    dur = 2.0
    n = int(dur * SR); t = np.arange(n) / SR
    rt60 = [1.7, 1.45, 1.0, 0.55]
    ir = np.zeros((n, 2))
    for ch in range(2):
        bands = split4(rng.standard_normal(n))
        for b in range(4):
            ir[:, ch] += bands[b] * np.exp(-6.91 * t / rt60[b]) * [0.8, 1.0, 0.8, 0.5][b]
        ir[:, ch] *= (1 - np.exp(-t / 0.02))                        # the scatter builds, it has no click
        for _ in range(7):
            k = int(rng.uniform(0.012, 0.09) * SR)
            ir[k:k + 40, ch] += rng.uniform(0.5, 1.4) * np.hanning(40) * rng.choice([-1, 1]) * 6.0
    ir = filt(sos_hp(140), ir)
    pre = int(0.012 * SR)
    ir = np.concatenate([np.zeros((pre, 2)), ir])[:n]
    return ir / np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True))


# =============================================================================== scene sources
def pool_level(px, pz, pr):
    if T is not None:
        try:
            return float(T._pool_level(px, pz, pr))
        except Exception:
            pass
    return float(ground_height([px], [pz])[0]) - 0.1


def channel_points(spacing=2.2):
    """Sub-sources along every runoff channel: (x, z, half-width, channel index, metres represented)."""
    out = []
    for ci, (pts, hw) in enumerate(L.CHANNELS):
        dense = L.catmull_rom(np.asarray(pts, float), 24)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
        m = max(2, int(round(s[-1] / spacing)))
        ss = (np.arange(m) + 0.5) * s[-1] / m
        for v in ss:
            out.append((float(np.interp(v, s, dense[:, 0])), float(np.interp(v, s, dense[:, 1])), float(hw), ci, s[-1] / m))
    return out


def heat_map():
    """generated/film/tex/steam_heat.png: where hot water stands or runs, one texel per
    metre (written by scene/04_scene.py steam_maps(): x from -250, z from -360, row 0 at
    z = -360). Returns (image 0..1, x of column 0, z of row 0) or None."""
    path = ROOT / "generated" / "film" / "tex" / "steam_heat.png"
    try:
        from PIL import Image
        im = np.asarray(Image.open(path).convert("L"), np.float64) / 255.0
    except Exception as exc:
        log("note: steam_heat.png not readable (%s); fan sources fall back to stand-ins" % exc)
        return None
    if im.shape != (420, 470):
        log("note: steam_heat.png is %s, expected (420, 470); assuming the same origin at 1 m per texel" % (im.shape,))
    return im, -250.0, -360.0


def vent():
    """The hot vent at the head of the fan: (position, where it came from)."""
    if T is not None and hasattr(T, "SOURCE"):
        return np.array([float(T.SOURCE[0]), float(getattr(T, "SOURCE_Y", 30.0)), float(T.SOURCE[1])]), "terrain.SOURCE"
    return np.array([0.0, 30.0, L.SPRING_Z - 200.0]), "stand-in (200 m up the fan from the spring line)"


def _cells(X, Z, Wt, cell):
    """Gather a weight map into square cells: [(total, x, z)] at the weighted centroid."""
    out = []
    for i in range(0, Wt.shape[0], cell):
        for j in range(0, Wt.shape[1], cell):
            w = Wt[i:i + cell, j:j + cell]
            tot = float(w.sum())
            if tot > 1e-9:
                out.append((tot, float((w * X[i:i + cell, j:j + cell]).sum() / tot), float((w * Z[i:i + cell, j:j + cell]).sum() / tot)))
    return out


def fan_near_sources(film, n_max=30):
    """Overflowing rim pools on the fan's toe, around where the camera flies once it has
    left the forest: the brightest cells of the hot-water map near the late camera track.
    Returns ([(x, y, z, weight 0..1)], how found)."""
    late = film.pos[film.tc >= max(0.0, film.spring_time - 4.0)]
    if len(late) == 0:
        late = film.pos[-200:]
    hm = heat_map()
    if hm is not None:
        im, x0, z0 = hm
        xs = x0 + np.arange(im.shape[1]) + 0.5; zs = z0 + np.arange(im.shape[0]) + 0.5
        ii = (xs >= late[:, 0].min() - 30) & (xs <= late[:, 0].max() + 30)
        jj = (zs >= late[:, 2].min() - 32) & (zs <= min(late[:, 2].max() + 30, L.SPRING_Z + 2.0))
        if ii.any() and jj.any():
            sub = im[np.ix_(jj, ii)]
            X, Z = np.meshgrid(xs[ii], zs[jj])
            lt = late[::25]
            d = np.sqrt(np.min((X[..., None] - lt[:, 0]) ** 2 + (Z[..., None] - lt[:, 2]) ** 2, axis=-1))
            wt = np.where(sub > 0.2, sub, 0.0) / (1.0 + (d / 14.0) ** 2)
            cands = sorted(_cells(X, Z, wt, 4), reverse=True)[:n_max]
            if len(cands) >= 6:
                top = cands[0][0]
                gy = ground_height([c[1] for c in cands], [c[2] for c in cands])
                return [(c[1], float(y) + 0.05, c[2], float(np.clip(math.sqrt(c[0] / top), 0.3, 1.0))) for c, y in zip(cands, gy)], "steam_heat.png (brightest cells near the late camera track)"
    # stand-in: a ring of sources ahead of the forest edge
    rng = np.random.default_rng(SEED + 5)
    cx = float(np.interp(film.spring_time, film.tc, film.pos[:, 0]))
    pts = []
    for k in range(18):
        a = rng.uniform(-1.3, 1.3); r = rng.uniform(5.0, 28.0)
        pts.append((cx + r * math.sin(a), 0.0, L.SPRING_Z - 3.0 - r * math.cos(a), float(rng.uniform(0.5, 1.0))))
    gy = ground_height([q[0] for q in pts], [q[2] for q in pts])
    return [(q[0], float(y) + 0.05, q[2], q[3]) for q, y in zip(pts, gy)], "stand-in ring ahead of the forest edge"


def fan_front_sources(film, n_max=18):
    """The steep front of the fan, where the rimstone dams are tall and the water falls:
    wet travertine (hot-water map) times slope (terrain), gathered into 16 m cells.
    Returns ([(x, y, z, weight)], how found)."""
    vpos, _ = vent()
    end = film.pos[-1]
    late = film.pos[film.tc >= max(0.0, film.spring_time - 4.0)][::25]
    hm = heat_map()
    if hm is not None and T is not None:
        try:
            im, x0, z0 = hm
            xs = np.arange(vpos[0] - 120.0, vpos[0] + 120.0, 2.0)
            zs = np.arange(min(vpos[2], L.SPRING_Z - 60.0) - 10.0, L.SPRING_Z - 20.0, 2.0)
            X, Z = np.meshgrid(xs, zs)
            ci = np.clip((X - x0).astype(int), 0, im.shape[1] - 1); cj = np.clip((Z - z0).astype(int), 0, im.shape[0] - 1)
            heat = im[cj, ci] * ((X - x0 >= 0) & (X - x0 < im.shape[1]) & (Z - z0 >= 0) & (Z - z0 < im.shape[0]))
            h = np.asarray(T.evaluate(X, Z, spacing=2.0)["h"], float)
            gz, gx = np.gradient(h, 2.0)
            slope = np.hypot(gx, gz)
            d_cam = np.sqrt(np.min((X[..., None] - late[:, 0]) ** 2 + (Z[..., None] - late[:, 2]) ** 2, axis=-1))
            power = heat * np.clip(slope - 0.05, 0.0, 0.6) * (d_cam > 32.0)
            cands = _cells(X, Z, power, 8)
            # the ear weighs the nearer part of the front more than the far head of the fan
            cands = sorted(((tot / (1.0 + (math.hypot(x - end[0], z - end[2]) / 150.0) ** 2), tot, x, z) for tot, x, z in cands), reverse=True)[:n_max]
            if len(cands) >= 6:
                top = max(c[1] for c in cands)
                gy = ground_height([c[2] for c in cands], [c[3] for c in cands])
                return [(c[2], float(y) + 0.3, c[3], float(np.clip(math.sqrt(c[1] / top), 0.35, 1.0))) for c, y in zip(cands, gy)], "steam_heat.png x terrain slope (steep wet travertine)"
        except Exception as exc:
            log("note: fan front analysis failed (%s); using a stand-in arc" % exc)
    rng = np.random.default_rng(SEED + 6)
    to = vpos - end
    bearing = math.atan2(to[0], -to[2]); far = float(np.hypot(to[0], to[2]))
    pts = []
    for k in range(n_max):
        a = bearing + rng.uniform(-0.9, 0.9); r = rng.uniform(0.3, 0.9) * far
        pts.append((end[0] + r * math.sin(a), float(vpos[1] * (r / far) ** 1.2), end[2] - r * math.cos(a), float(rng.uniform(0.5, 1.0))))
    return pts, "stand-in arc between the camera's last position and the vent"


def mounds():
    """Other spring mounds up the country, if the terrain has any (it may have none)."""
    try:
        return [np.array([float(m[0]), float(m[2]) + 2.0, float(m[1])]) for m in (getattr(T, "MOUNDS", []) or [])]
    except Exception:
        return []


def approaches(film, x, z, y=None):
    """Closest approach of the camera to a point: (time, distance, side: +1 right / -1 left)."""
    d2 = (film.pos[:, 0] - x) ** 2 + (film.pos[:, 2] - z) ** 2
    if y is not None:
        d2 = d2 + (film.pos[:, 1] - y) ** 2
    d = np.sqrt(d2)
    i = int(np.argmin(d))
    v = np.array([x - film.pos[i, 0], 0.0, z - film.pos[i, 2]])
    side = float(np.sign(v @ film.right[i]))
    return float(film.tc[i]), float(d[i]), side


# =============================================================================== the build
class Mix:
    def __init__(self, film, lib, seed):
        self.film = film
        self.lib = lib
        self.seed = seed
        self.layers = {}
        self.events = []
        self.sources = []
        self.calibration = {}
        self.notes = []
        self.beds = {}
        self.ev_stem = np.zeros((film.n, 2), np.float32)       # every placed event, dry (for the landing check)
        self.rev_in = np.zeros((film.n, 2), np.float32)        # what the forest scatters
        self.heard = []                                        # arrival time of every event, listed or not
        self.probe = {}

    def rng(self, k):
        return np.random.default_rng([self.seed, k])

    def layer(self, name):
        if name not in self.layers:
            self.layers[name] = np.zeros((self.film.n, 2), np.float32)
        return self.layers[name]

    def calibrate(self, key, buf, target, measured, extra_db=0.0):
        """Scale buf in place so that `measured` (LUFS, taken on buf) becomes `target`."""
        if not np.isfinite(measured) or measured < -100:
            self.notes.append("calibration '%s' skipped: nothing sounding in its window" % key)
            self.calibration[key] = {"target_lufs": target, "measured_lufs": None, "gain_db": 0.0}
            return 1.0
        g_db = target + extra_db - measured
        buf *= np.float32(undb(g_db))
        self.calibration[key] = {"target_lufs": round(target + extra_db, 2), "measured_lufs": round(measured, 2), "gain_db": round(g_db, 2)}
        return float(undb(g_db))

    def bed(self, key, make):
        """Prepared, RMS-normalised bed material, built once per key."""
        if key not in self.beds:
            self.beds[key] = make()
        return self.beds[key]

    def window(self, key, n, rng):
        x = self.beds[key]
        y, joins = loop_bed(x, n, rng)
        self.probe.setdefault("bed_joins", {}).setdefault(key, []).append(joins)
        return y

    # ---- (a) room tone ------------------------------------------------------------
    def build_room(self):
        f = self.film; rng = self.rng(1)
        centers = [55, 110, 220, 440, 880, 1760, 3520]
        base = [-7, -2, 0, -2.5, -8, -15, -24]                   # weight in the low mids: dense, close, damp
        mods = [undb(1.8 * fbm1(f.tc * 0.11 + 31.0 * k, 400 + k, 2)) for k in range(len(centers))]
        x = shaped_noise(f, rng, centers, base, 0.55, mods)
        # close to the moss the room is smaller and darker still; in the open it thins away
        low = np.clip(f.height / 1.5, 0, 1)
        g = (0.30 + 0.70 * f.enclosure) * (0.8 + 0.2 * low)
        x *= np.interp(f.idx, f.tcs, g)[:, None]
        buf = self.layer("a_room")
        buf += x.astype(np.float32)
        t1 = max(6.0, f.edge_time - 4.0)
        self.calibrate("room", buf, -34.0, lufs_window(buf, 1.5, t1))

    # ---- (b) canopy ---------------------------------------------------------------
    def _ripple_beds(self):
        """The fine movement of the membranes: reed-bed recordings slowed to less than half
        speed and kept below 2.4 kHz, where wind in reeds stops being reeds and becomes a
        slow wet ripple. Excerpts are chosen away from anything tonal, and what narrow-band
        peaks remain are clamped into the texture."""
        lib = self.lib; rng = self.rng(20)
        made = []
        report = {}
        if lib.has("reed_wind"):
            x = lib.load("reed_wind", 2)
            cnt, _ = tonal_seconds(x.mean(1))
            o = best_window(x, 46, cnt)
            for ch, rate in ((0, 0.45), (1, 0.525)):
                seg = filt(sos_hp(300), x[o:o + 46 * SR, ch])
                _, before = tonal_seconds(seg)
                seg = detonal(seg)
                _, after = tonal_seconds(seg)
                y = filt(sos_lp(2400), resample(seg, rate))
                key = "ripple_reed_wind_%d" % ch
                self.beds[key] = norm_rms(y); made.append(key)
                report[key] = {"excerpt_start_s": o / SR, "rate": rate, "tonal_frames_before": round(before, 5), "tonal_frames_after": round(after, 5)}
        if lib.has("reed_baltic"):
            x = lib.load("reed_baltic", 1)
            seg = filt(sos_hp(340), x[: 46 * SR])
            _, before = tonal_seconds(seg)
            seg = detonal(seg)
            _, after = tonal_seconds(seg)
            y = filt(sos_lp(2400), resample(seg, 0.5))
            self.beds["ripple_reed_baltic"] = norm_rms(y); made.append("ripple_reed_baltic")
            report["ripple_reed_baltic"] = {"rate": 0.5, "tonal_frames_before": round(before, 5), "tonal_frames_after": round(after, 5)}
        if not made:
            n = 90 * SR
            y = filt(sos_bp(250, 2000), rng.standard_normal(n)) * (0.6 + 0.4 * np.abs(filt(sos_lp(8), rng.standard_normal(n))) * 25)
            self.beds["ripple_synth"] = norm_rms(y); made.append("ripple_synth")
            self.notes.append("membrane ripple synthesised: no reed recording available")
        self.probe["ripple_beds"] = report
        return made

    def _membrane_track(self, rng, x, z, crown, density=1.0):
        """One parasol crown through the whole take: slow flaps that come with the pushes of
        the wind at that crown, now and then the rub of wet skin on a rib."""
        f = self.film
        out = np.zeros(f.n + 2 * SR)
        g_c = gust(x, z, f.tc)
        lam_max = 2.8 * density
        t = float(rng.uniform(0.0, 1.0)); count = 0
        while True:
            t += rng.exponential(1.0 / lam_max)
            if t >= f.dur:
                break
            push = float(np.interp(t, f.tc, g_c))
            if rng.uniform() > (0.3 + 2.5 * push ** 2) * density / lam_max:
                continue
            if rng.uniform() < 0.07:
                clip = 0.3 * synth_membrane_creak(rng)
            else:
                clip = synth_flap(rng, crown * rng.uniform(0.6, 1.0))
            amp = (0.25 + 0.75 * push) * float(np.clip(rng.lognormal(0.0, 0.35), 0.4, 2.0))
            i = int(t * SR)
            out[i:i + len(clip)] += amp * clip
            count += 1
        return out[: f.n], count

    def build_canopy(self):
        f = self.film; lib = self.lib; rng = self.rng(2)
        keys = self._ripple_beds()
        # anchors: real crowns beside the path, alternating sides, spread along the forest stretch
        tall = np.nonzero(f.sH > 20.0)[0]
        if len(tall) == 0:
            tall = np.arange(len(f.sx))
        anchors = []
        t_end = min(max(f.edge_time, f.spring_time) + 2.0, f.dur)
        for k, t in enumerate(np.linspace(0.0, t_end, 11)):
            c = f.at(t, f.pos); r = f.at(t, f.right)
            dx = f.sx[tall] - c[0]; dz = f.sz[tall] - c[2]
            d = np.hypot(dx, dz)
            side = np.sign(dx * r[0] + dz * r[2])
            want = 1.0 if k % 2 == 0 else -1.0
            score = np.abs(d - 7.0) + np.where(side == want, 0.0, 6.0) + np.where(np.isin(tall, anchors), 99.0, 0.0)
            if len(score):
                anchors.append(int(tall[int(np.argmin(score))]))
        flaps = np.zeros((f.n, 2), np.float32)
        ripple = np.zeros((f.n, 2), np.float32)
        n_flaps = 0
        for a_i, si in enumerate(anchors):
            # the parasols stand in whorls up the top half of the stalk: take the level where most of the skin is
            src = np.array([f.sx[si], f.sy[si] + rng.uniform(0.62, 0.82) * f.sH[si], f.sz[si]])
            track, cnt = self._membrane_track(rng, f.sx[si], f.sz[si], f.scrown[si])
            n_flaps += cnt
            flaps += spat_cont(f, track, src, near=6.0)
            g = (0.18 + 0.82 * gust(f.sx[si], f.sz[si], f.tc) ** 1.6)
            ripple += spat_cont(f, self.window(keys[a_i % len(keys)], f.n, rng), src, near=6.0, gain=g)
            self.sources.append({"layer": "b_canopy", "kind": "parasol crown (flaps + ripple)", "pos": [round(float(v), 2) for v in src],
                                 "bed": keys[a_i % len(keys)], "stalk_index": si, "crown_radius_m": round(float(f.scrown[si]), 2), "flaps": cnt})
        self.probe["membrane_flaps_at_anchors"] = n_flaps
        # the canopy as a whole, beyond the crowns we placed: diffuse, uncorrelated left and right
        gcam = gust(f.pos[:, 0], f.pos[:, 2], f.tc)
        c0 = f.pos[0]
        far_l, _ = self._membrane_track(rng, c0[0] - 30.0, c0[2], 2.5, density=3.0)
        far_r, _ = self._membrane_track(rng, c0[0] + 30.0, c0[2], 2.5, density=3.0)
        far = filt(sos_lp(700), np.stack([far_l, far_r], 1))
        # a hand above the moss, down among the ground cover and the mist, less of what goes on
        # thirty metres up arrives; it comes in as the camera stands up to head height
        lowdown = np.interp(f.idx, f.tcs, 0.55 + 0.45 * np.clip(f.height / 1.2, 0.0, 1.0)).astype(np.float32)[:, None]
        flaps *= lowdown; ripple *= lowdown
        gd = (0.25 + 0.75 * gcam ** 1.4) * (0.12 + 0.88 * f.enclosure)
        diffuse = np.stack([self.window(keys[0], f.n, rng), self.window(keys[-1], f.n, rng)], 1)
        diffuse *= np.interp(f.idx, f.tcs, gd)[:, None] * lowdown
        far *= np.interp(f.idx, f.tcs, 0.12 + 0.88 * f.enclosure)[:, None] * lowdown
        t1 = max(6.0, f.edge_time - 3.0)
        self.calibrate("canopy membrane flaps (placed crowns)", flaps, -27.5, lufs_window(flaps, 1.5, t1))
        self.calibrate("canopy membrane ripple (placed crowns)", ripple, -31.0, lufs_window(ripple, 1.5, t1))
        diffuse = diffuse.astype(np.float32); far = far.astype(np.float32)
        self.calibrate("canopy ripple (diffuse)", diffuse, -32.0, lufs_window(diffuse, 1.5, t1))
        self.calibrate("canopy flaps (diffuse, far)", far, -31.0, lufs_window(far, 1.5, t1))
        self.probe["flaps_buf"] = flaps
        buf = self.layer("b_canopy")
        buf += flaps; buf += ripple; buf += diffuse; buf += far

        # the weight of the wind itself in the stalks: low, slow, never hissy
        centers = [50, 100, 200, 400]
        mods = [(0.25 + 0.75 * gcam ** (1.0 + 0.3 * k)) * (1 + 0.2 * fbm1(f.tc * 0.2 + 9.0 * k, 520 + k, 2)) for k in range(4)]
        heavy = shaped_noise(f, self.rng(21), centers, [-5, -1, 0, -6], [0.8, 0.7, 0.5, 0.4], mods)
        heavy *= np.interp(f.idx, f.tcs, 0.2 + 0.8 * f.enclosure)[:, None] * lowdown
        heavy = heavy.astype(np.float32)
        self.calibrate("canopy_heavy_air", heavy, -32.5, lufs_window(heavy, 1.5, t1))
        buf += heavy

        # real bamboo creaking in moving air, slowed and band-limited, hung at mid height on three stalks
        if lib.has("bamboo_creak"):
            x = lib.load("bamboo_creak", 1)
            cnt, _ = tonal_seconds(x)
            o = best_window(x, 60, cnt)
            seg = detonal(filt(sos_bp(180, 2600), x[o:o + 60 * SR]))
            self.beds["creak_air"] = norm_rms(resample(seg, 0.62))
            air = np.zeros((f.n, 2), np.float32)
            mids = [anchors[i] for i in (1, len(anchors) // 2, len(anchors) - 3) if 0 <= i < len(anchors)]
            for si in mids:
                src = np.array([f.sx[si], f.sy[si] + 0.4 * f.sH[si], f.sz[si]])
                g = 0.3 + 0.7 * gust(f.sx[si], f.sz[si], f.tc) ** 2
                air += spat_cont(f, self.window("creak_air", f.n, rng), src, near=4.0, gain=g)
                self.sources.append({"layer": "b_canopy", "kind": "creaking in air (bed)", "pos": [round(float(v), 2) for v in src], "stalk_index": int(si)})
            self.calibrate("canopy_creak_air", air, -33.0, lufs_window(air, 1.5, t1))
            buf += air

        self._knocks_and_creaks()

    def _knocks_and_creaks(self):
        f = self.film; lib = self.lib; rng = self.rng(22)
        knocks = []; phrases = []
        if lib.has("bamboo_contact"):
            x = lib.load("bamboo_contact", 1)
            ev, y = find_events(x, hp=45.0)
            knocks = cut_clips(y, ev, length=0.32, n_max=70, min_above=13.0, rng=rng)
            # natural runs: three or more knocks inside 1.4 s are kept together as a phrase
            pk = np.array([e[0] for e in ev]) / SR
            for i in range(len(ev) - 2):
                if pk[i + 2] - pk[i] < 1.4 and (i == 0 or pk[i] - pk[i - 1] > 0.5):
                    a = max(0, ev[i][1] - int(0.01 * SR)); b = min(len(y), a + int(rng.uniform(1.1, 2.0) * SR))
                    phrases.append(norm_peak(fade_edges(y[a:b], 0.004, 0.25)))
            phrases = phrases[:40]
        if not knocks:
            knocks = [synth_knock(rng) for _ in range(12)]
            self.notes.append("stalk knocks synthesised: no bamboo contact recording available")
        self.probe["knock_clips"] = len(knocks); self.probe["knock_phrases"] = len(phrases)

        kgrp = EventGroup(self); cgrp = EventGroup(self)
        # knocks follow the gusts: candidate times at a steady rate, kept in proportion to the
        # push at the chosen stalk at that moment and to how much forest stands around us
        rate_max = 1.7
        t = 0.8
        while t < f.dur - 1.0:
            t += rng.exponential(1.0 / rate_max)
            if t >= f.dur - 1.0:
                break
            enc = f.at(t, f.enclosure)
            idx, d = f.stalks_near(t, 3.0, 30.0)
            if len(idx) == 0:
                continue
            w = (1.0 / (d + 4.0)) * np.where(np.isin(f.skind[idx], ("dead", "old")), 2.2, 1.0) * np.where(f.sH[idx] > 12, 1.0, 0.2)
            si = int(idx[rng.choice(len(idx), p=w / w.sum())])
            push = float(gust(f.sx[si], f.sz[si], t))
            if rng.uniform() > (0.15 + 0.85 * push ** 1.5) * (0.1 + 0.9 * enc) * min(1.0, len(idx) / 40.0 + 0.25):
                continue
            hgt = f.sH[si] * rng.uniform(0.15, 0.7)
            src = np.array([f.sx[si], f.sy[si] + hgt, f.sz[si]])
            phrase = bool(phrases) and rng.uniform() < 0.3
            clip = phrases[int(rng.integers(len(phrases)))] if phrase else knocks[int(rng.integers(len(knocks)))]
            clip = resample(clip, rng.uniform(0.55, 0.85))                # big stalks: lower and slower than bamboo
            clip = hollow(clip, f.sr[si], f.skind[si], rng, wet=0.55 if phrase else 0.7, detune=rng.uniform(0.92, 1.08))
            gain = rng.uniform(0.5, 1.0) * (0.6 + 0.4 * push)
            send = 0.5 * enc
            info = kgrp.add(clip, src, t, near=2.5, gain=gain, send=send)
            info.update({"layer": "b_canopy", "kind": "knock phrase" if phrase else "knock", "stalk_index": si,
                         "stalk_kind": str(f.skind[si]), "gust": round(push, 2)})
            self.events.append(info)
        # creaks: a stalk bending at a low joint when a push peaks over it
        t = 2.0
        while t < f.dur - 2.0:
            t += rng.exponential(1.0 / 0.42)
            if t >= f.dur - 2.0:
                break
            enc = f.at(t, f.enclosure)
            idx, d = f.stalks_near(t, 2.0, 18.0)
            if len(idx) == 0 or rng.uniform() > (0.1 + 0.9 * enc):
                continue
            w = (1.0 / (d + 2.0)) * np.where(np.isin(f.skind[idx], ("dead", "old")), 2.5, 1.0) * np.where(f.sH[idx] > 12, 1.0, 0.3)
            si = int(idx[rng.choice(len(idx), p=w / w.sum())])
            push = float(gust(f.sx[si], f.sz[si], t))
            if rng.uniform() > 0.25 + 0.75 * push:
                continue
            src = np.array([f.sx[si], f.sy[si] + rng.uniform(1.0, 6.0), f.sz[si]])
            clip = synth_creak(rng, f.sr[si], f.skind[si])
            info = cgrp.add(clip, src, t, near=2.0, gain=rng.uniform(0.5, 1.0), send=0.4 * enc)
            info.update({"layer": "b_canopy", "kind": "creak (synth stick-slip)", "stalk_index": si, "stalk_kind": str(f.skind[si]), "gust": round(push, 2)})
            self.events.append(info)
        buf = self.layer("b_canopy")
        kgrp.finish("knocks (loudest, momentary)", -17.5, buf)
        cgrp.finish("creaks (loudest, momentary)", -21.0, buf)

    # ---- (c) drips ----------------------------------------------------------------
    def _drip_clips(self):
        lib = self.lib; rng = self.rng(30)
        water = []; splash = []
        if lib.has("plate_drips"):
            x = lib.load("plate_drips", 1)
            ev, y = find_events(x, hp=200.0)
            water += cut_clips(y, ev, length=0.30, n_max=24, min_above=15.0, rng=rng)
        if lib.has("cave_drops"):
            x = lib.load("cave_drops", 2)[:, 0]                       # one channel: the pair is out of phase
            ev, y = find_events(x, hp=300.0)
            water += cut_clips(y, ev, length=0.30, n_max=12, min_above=12.0, rng=rng)
        if lib.has("water_drop"):
            x = lib.load("water_drop", 1)
            i = int(np.argmax(np.abs(x)))
            a = max(0, i - int(0.03 * SR))
            one = norm_peak(fade_edges(x[a:a + int(0.6 * SR)], 0.002, 0.15))
            water += [one] * 6
        if lib.has("stream_droplets"):
            x = lib.load("stream_droplets", 1)
            ev, y = find_events(x, hp=400.0, thr_db=10.0, min_gap=0.12)
            splash = cut_clips(y, ev, length=0.10, n_max=30, rng=rng)
        n_rec = len(water)
        water += [synth_bloop(rng) for _ in range(max(8, n_rec // 3))]
        if n_rec == 0:
            self.notes.append("drips synthesised: no drip recordings available")
        self.probe["drip_clips"] = {"recorded": n_rec, "synth_bloops": len(water) - n_rec, "splash_droplets": len(splash)}
        return water, splash

    def build_drips(self):
        """Condensation gathers on the parasols and lets go at their rims: big drops, a long
        slow fall. Where each lands decides what it sounds like."""
        f = self.film; rng = self.rng(3)
        water, splash = self._drip_clips()
        grp = EventGroup(self)
        puddles = np.asarray(L.PUDDLES, float).reshape(-1, 3)
        py = np.array([self._puddle_y(q) for q in puddles]) if len(puddles) else np.zeros(0)

        def into_water(t, pi, gain, feature=False):
            px, pz, pr = puddles[pi]
            a = rng.uniform(0, 2 * np.pi); rr = pr * 0.75 * math.sqrt(rng.uniform())
            src = np.array([px + rr * math.cos(a), py[pi], pz + rr * math.sin(a)])
            clip = resample(water[int(rng.integers(len(water)))], rng.uniform(0.5, 0.8))     # big drops: lower
            enc = f.at(t, f.enclosure)
            info = grp.add(clip, src, t, near=1.0, gain=gain, send=0.3 * enc)
            info.update({"layer": "c_drips", "kind": "drip into puddle" + (" (as the camera reaches it)" if feature else ""), "puddle_index": int(pi)})
            self.events.append(info)
            # the crown of the splash comes down late in this gravity: a few small droplets after
            for _ in range(int(rng.integers(1, 4)) if splash else 0):
                dt = rng.uniform(0.28, 0.75)                                               # ~sqrt(2h/g) for a few cm at g/5
                s2 = src + np.array([rng.normal(0, 0.12), 0.0, rng.normal(0, 0.12)])
                c2 = resample(splash[int(rng.integers(len(splash)))], rng.uniform(0.6, 0.9))
                grp.add(c2, s2, t + dt, near=1.0, gain=gain * rng.uniform(0.12, 0.3), send=0.2 * enc)

        def onto_stem(t, si):
            src = np.array([f.sx[si], f.sy[si] + rng.uniform(0.4, min(5.0, 0.5 * f.sH[si])), f.sz[si]])
            tick = resample(water[int(rng.integers(len(water)))], rng.uniform(0.7, 1.0))[: int(0.06 * SR)]
            clip = hollow(fade_edges(tick, 0.0005, 0.02), f.sr[si], f.skind[si], rng, wet=0.8, detune=rng.uniform(0.9, 1.1))
            info = grp.add(clip, src, t, near=1.0, gain=rng.uniform(0.4, 0.85), send=0.3 * f.at(t, f.enclosure))
            info.update({"layer": "c_drips", "kind": "drip onto hollow stem", "stalk_index": int(si), "stalk_radius_m": round(float(f.sr[si]), 3)})
            self.events.append(info)

        def onto_membrane(t, si):
            a = rng.uniform(0, 2 * np.pi); rr = f.scrown[si] * rng.uniform(0.3, 0.95)
            src = np.array([f.sx[si] + rr * math.cos(a), f.sy[si] + rng.uniform(0.55, 0.85) * f.sH[si], f.sz[si] + rr * math.sin(a)])
            info = grp.add(synth_tup(rng, f.scrown[si]), src, t, near=1.5, gain=rng.uniform(0.6, 1.0), send=0.3 * f.at(t, f.enclosure))
            info.update({"layer": "c_drips", "kind": "drip onto a lower parasol (synth)", "stalk_index": int(si)})
            self.events.append(info)

        def onto_moss(t, si=None):
            c = f.at(t, f.pos)
            if si is not None:                                    # under the rim of that stalk's parasol
                a = rng.uniform(0, 2 * np.pi); rr = f.scrown[si] * rng.uniform(0.85, 1.05)
                gx = f.sx[si] + rr * math.cos(a); gz = f.sz[si] + rr * math.sin(a); gy = f.sy[si]
            else:
                a = rng.uniform(0, 2 * np.pi); rr = 0.8 + 9.0 * math.sqrt(rng.uniform())
                gx = c[0] + rr * math.cos(a); gz = c[2] + rr * math.sin(a); gy = f.at(t, f.ground)
            info = grp.add(synth_pat(rng), np.array([gx, gy, gz]), t, near=1.0, gain=rng.uniform(0.25, 0.5), send=0.15 * f.at(t, f.enclosure))
            info.update({"layer": "c_drips", "kind": "drip off a parasol rim onto moss (synth)"})
            if si is not None:
                info["stalk_index"] = int(si)
            self.events.append(info)

        # each puddle the camera comes close to gets one drop just before it arrives there
        for pi, (px, pz, pr) in enumerate(puddles):
            ta, da, _ = approaches(f, px, pz)
            if da < 3.2 and ta > 1.5:
                into_water(max(0.7, ta - rng.uniform(1.1, 2.4)), pi, rng.uniform(0.75, 1.0), feature=True)
        # the rest fall where they fall, more of them when a push of wind shakes the rims
        rate_max = 1.0
        t = 0.9
        pending = []
        while t < f.dur - 0.5:
            t += rng.exponential(1.0 / rate_max)
            if t >= f.dur - 0.5:
                break
            enc = f.at(t, f.enclosure); hgt = f.at(t, f.height)
            c = f.at(t, f.pos); fw = f.at(t, f.fwd)
            push = float(gust(c[0], c[2], t))
            if rng.uniform() > enc * (1.0 - 0.3 * np.clip(hgt / 1.6, 0, 1)) * (0.45 + 0.55 * push):
                continue
            kind = rng.uniform()
            if kind < 0.26 and len(puddles):
                d = np.hypot(puddles[:, 0] - c[0], puddles[:, 1] - c[2])
                ok = np.nonzero(d < 13.0)[0]
                if len(ok):
                    ahead = ((puddles[ok, 0] - c[0]) * fw[0] + (puddles[ok, 1] - c[2]) * fw[2]) > 0
                    w = puddles[ok, 2] / (d[ok] + 1.0) * np.where(ahead, 2.0, 1.0)
                    into_water(t, int(ok[rng.choice(len(ok), p=w / w.sum())]), rng.uniform(0.45, 0.9))
                    continue
            idx, d = f.stalks_near(t, 1.2, 14.0)
            if len(idx) == 0:
                onto_moss(t)
                continue
            w = 1.0 / (d + 1.0)
            si = int(idx[rng.choice(len(idx), p=w / w.sum())])
            if kind < 0.46:
                onto_stem(t, si)
            elif kind < 0.70:
                low = idx[f.sH[idx] < 20.0]                           # a parasol low enough to be struck from above
                onto_membrane(t, int(low[int(rng.integers(len(low)))]) if len(low) else si)
            else:
                onto_moss(t, si)
                # a shaken rim sheds more than one: one or two more from the same parasol, unhurried
                for _ in range(int(rng.integers(0, 3))):
                    pending.append((t + rng.uniform(0.5, 1.6), si))
        for tt, si in pending:
            if tt < f.dur - 0.5:
                onto_moss(tt, si)
        grp.finish("drips (loudest, momentary)", -18.5, self.layer("c_drips"))

    def _puddle_y(self, p):
        if T is not None:
            try:
                return float(T.puddle_level(p[0], p[1]))
            except Exception:
                pass
        return float(ground_height([p[0]], [p[1]])[0])

    # ---- (d) pools and channels ---------------------------------------------------
    def _water_beds(self):
        lib = self.lib
        if lib.has("hot_spring") and "boil" not in self.beds:
            x = lib.load("hot_spring", 1)
            sec = np.sqrt(np.mean(x[: (len(x) // SR) * SR].reshape(-1, SR) ** 2, axis=1))
            o = best_window(x, 110, db(sec), prefer_low=False)         # the liveliest stretch
            seg = filt(sos_hp(70), x[o:o + 110 * SR])
            self.beds["boil"] = norm_rms(seg)
            self.beds["boil_low"] = norm_rms(resample(seg[: 80 * SR], 0.78))
            self.beds["boil_high"] = norm_rms(resample(seg, 1.22))
        if lib.has("hot_pot") and "burble" not in self.beds:
            x = filt(sos_hp(60), lib.load("hot_pot", 1))
            self.beds["burble"] = norm_rms(resample(x, 0.74))
            self.beds["burble_low"] = norm_rms(resample(x, 0.6))
            self.beds["burble_high"] = norm_rms(x)
        if lib.has("steam_hose") and "steam" not in self.beds:
            x = lib.load("steam_hose", 1)
            hop = 2400
            e = db(np.sqrt(ndimage.uniform_filter1d(x * x, size=4800)[::hop] + 1e-14))
            live = e > e.max() - 22.0
            parts = []
            lab, nlab = ndimage.label(live)
            for k in range(1, nlab + 1):
                ii = np.nonzero(lab == k)[0]
                if len(ii) * hop > 0.4 * SR:
                    parts.append(fade_edges(x[ii[0] * hop:(ii[-1] + 1) * hop], 0.08, 0.08))
            if parts:
                steam = np.concatenate(parts)
                self.beds["steam_raw"] = norm_rms(steam)
                self.beds["steam"] = norm_rms(filt(sos_lp(4200), filt(sos_hp(450), resample(steam, 0.5))))
        if lib.has("stream_bubbling") and "trickle_a" not in self.beds:
            x = lib.load("stream_bubbling", 1)
            self.beds["trickle_a"] = norm_rms(filt(sos_hp(420), resample(x, 1.18)))
            self.beds["trickle_b"] = norm_rms(filt(sos_hp(500), resample(x, 1.42)))
            self.beds["stream_low"] = norm_rms(filt(sos_hp(120), resample(x, 0.72)))
            self.beds["stream_mid"] = norm_rms(filt(sos_hp(150), resample(x, 0.9)))
        if lib.has("stream_droplets") and "droplets" not in self.beds:
            x = lib.load("stream_droplets", 2)
            self.beds["droplets"] = norm_rms(filt(sos_hp(350), resample(x[:, 0], 0.8)))
            self.beds["droplets_b"] = norm_rms(filt(sos_hp(350), resample(x[:, 1], 0.92)))
        if lib.has("fall_small_close") and "fall_a" not in self.beds:
            x = lib.load("fall_small_close", 2)
            self.beds["fall_a"] = norm_rms(resample(x[:, 0], 0.7))
            self.beds["fall_a2"] = norm_rms(resample(x[:, 1], 0.86))
        if lib.has("fall_tree_root") and "fall_b" not in self.beds:
            x = lib.load("fall_tree_root", 2)
            self.beds["fall_b"] = norm_rms(resample(x[:, 0], 0.66))
            self.beds["fall_b2"] = norm_rms(resample(x[:, 1], 0.8))

    def _noise_water(self, key, rng, lo, hi):
        """Stand-in water bed if a recording is missing: band noise with a lumpy envelope."""
        n = 70 * SR
        y = filt(sos_bp(lo, hi), rng.standard_normal(n)) * (0.5 + np.abs(filt(sos_lp(9), rng.standard_normal(n))) * 30)
        self.beds[key] = norm_rms(y)
        self.notes.append("water bed '%s' synthesised: recording not available" % key)

    def build_pools(self):
        f = self.film; lib = self.lib; rng = self.rng(4)
        self._water_beds()
        for key, lo, hi in (("boil", 150, 1200), ("burble", 200, 1800), ("steam", 1200, 4000), ("trickle_a", 600, 4000)):
            if key not in self.beds:
                self._noise_water(key, rng, lo, hi)
        plops = []
        if lib.has("mud_gryphons"):
            x = lib.load("mud_gryphons", 1)
            ev, y = find_events(x, hp=60.0, lp=3000.0)
            plops = cut_clips(y, ev, length=0.3, n_max=90, min_above=16.0, rng=rng)
        if not plops:
            plops = [synth_bloop(rng, f0=rng.uniform(120, 260)) for _ in range(20)]
            self.notes.append("mud-pot plops synthesised: no recording available")
        self.probe["plop_clips"] = len(plops)

        pools = [tuple(map(float, p)) for p in L.POOLS]
        beats = []
        bed_buf = np.zeros((f.n, 2), np.float32)
        pgrp = EventGroup(self)
        first_bed = None
        for pi, (px, pz, pr, pd) in enumerate(pools):
            ly = pool_level(px, pz, pr)
            ta, da, side = approaches(f, px, pz)
            beats.append({"pool": pi, "t_closest": round(ta, 2), "distance_m": round(da, 2), "side": "right" if side > 0 else "left",
                          "pos": [px, round(ly, 2), pz], "radius_m": pr})
            size = (pr / pools[0][2])                                  # bigger pool: more of it, and lower
            variant = "_low" if size > 1.15 else ("_high" if size < 0.8 else "")
            this = np.zeros((f.n, 2), np.float32)
            a0 = rng.uniform(0, 2 * np.pi)
            parts = [("boil" + (variant if ("boil" + variant) in self.beds else ""), 0.0, 0.0, 1.0),
                     ("burble" + (variant if ("burble" + variant) in self.beds else ""), 0.55, a0, 0.8),
                     ("boil" + (variant if ("boil" + variant) in self.beds else ""), 0.6, a0 + 2.4, 0.6),
                     ("steam", 0.95, a0 + 4.0, 0.22)]
            for key, rr, ang, lvl in parts:
                src = np.array([px + rr * pr * math.cos(ang), ly + 0.05, pz + rr * pr * math.sin(ang)])
                x = self.window(key, f.n, rng)
                slow = 0.75 + 0.25 * fbm1(f.tc * 0.23 + 13.0 * pi + 7.0 * rr, 800 + pi, 2)       # the boil comes and goes
                this += spat_cont(f, x, src, near=max(1.2, pr * 0.8), gain=lvl * size * slow)
                self.sources.append({"layer": "d_pools", "kind": "pool %d %s" % (pi, key), "pos": [round(float(v), 2) for v in src]})
            bed_buf += this
            if pi == 0:
                first_bed = this.copy()
            # mud-pot plops: only worth rendering while the pool is within earshot
            d_c = np.hypot(f.pos[:, 0] - px, f.pos[:, 2] - pz)
            t = 0.5
            rate = 1.1 * size ** 2
            while t < f.dur - 0.5:
                t += rng.exponential(1.0 / rate)
                if t >= f.dur - 0.5:
                    break
                if np.interp(t, f.tc, d_c) > 32.0:
                    continue
                a = rng.uniform(0, 2 * np.pi); rr = 0.8 * pr * math.sqrt(rng.uniform())
                src = np.array([px + rr * math.cos(a), ly, pz + rr * math.sin(a)])
                clip = resample(plops[int(rng.integers(len(plops)))], rng.uniform(0.55, 0.85) / size ** 0.3)
                gain = float(np.clip(rng.lognormal(-0.7, 0.55), 0.1, 1.0)) * size
                info = pgrp.add(clip, src, t, near=1.5, gain=gain, send=0.2 * f.at(t, f.enclosure))
                if gain / max(info["distance_m"], 1.5) > 0.045:        # list the ones that stand out
                    info.update({"layer": "d_pools", "kind": "mud-pot plop (pool %d)" % pi})
                    self.events.append(info)
        self.probe["pool_beats"] = beats
        # one gain for all pools, set on the first (the one the film passes): what it should be
        # at six metres, so that a path that swings wider leaves it honestly quieter
        ta, da = beats[0]["t_closest"], beats[0]["distance_m"]
        corr = -20.0 * math.log10(max(da, pools[0][2]) / 6.0)
        g = self.calibrate("pools (first pool at closest approach, referred to 6 m)", bed_buf, -21.5, lufs_window(first_bed, ta - 2.5, ta + 2.5), extra_db=corr)
        first_bed *= np.float32(g)
        self.probe["pool0_bed"] = first_bed
        buf = self.layer("d_pools")
        buf += bed_buf
        pgrp.finish("plops (loudest near the first pool, momentary, referred to 6 m)", -22.5 + corr, buf, t_window=(ta - 4.0, ta + 4.0))

        # runoff channels: a line of small sources along each one
        pts = channel_points()
        chan = np.zeros((f.n, 2), np.float32)
        keys = [k for k in ("trickle_a", "trickle_b") if k in self.beds]
        dmin_all = 1e9; t_all = 0.0
        crossings = []
        per_channel = {}
        for (cx, cz, hw, ci, seg_len) in pts:
            cy = float(ground_height([cx], [cz])[0]) - 0.05
            ta_, da_, side_ = approaches(f, cx, cz, y=cy)
            if da_ > 34.0:
                continue
            src = np.array([cx, cy, cz])
            x = self.window(keys[int(rng.integers(len(keys)))], f.n, rng)
            if "droplets" in self.beds:
                x = x + 0.55 * self.window("droplets" if rng.uniform() < 0.5 else "droplets_b", f.n, rng)
            lvl = math.sqrt(seg_len / 2.2) * (hw / 0.5) ** 0.7 * rng.uniform(0.75, 1.25)
            chan += spat_cont(f, x, src, near=0.7, gain=lvl)
            self.sources.append({"layer": "d_pools", "kind": "channel %d trickle" % ci, "pos": [round(float(v), 2) for v in src]})
            if da_ < dmin_all:
                dmin_all, t_all = da_, ta_
            best = per_channel.get(ci)
            if best is None or da_ < best[1]:
                per_channel[ci] = (ta_, da_, side_)
        for ci, (ta_, da_, side_) in sorted(per_channel.items()):
            crossings.append({"channel": ci, "t_closest": round(ta_, 2), "distance_m": round(da_, 2), "side": "right" if side_ > 0 else "left"})
        self.probe["channel_beats"] = crossings
        if dmin_all < 1e8:
            corr = -20.0 * math.log10(max(dmin_all, 0.7) / 1.5) * 0.5       # a line source falls off half as fast
            self.calibrate("channels (closest pass, referred to 1.5 m)", chan, -22.0, lufs_window(chan, t_all - 1.5, t_all + 1.5), extra_db=corr)
        self.probe["channel_buf"] = chan
        buf += chan

    # ---- (e) the travertine fan --------------------------------------------------------
    def build_fan(self):
        """Past the forest edge the fan climbs away to the vent. Two things sound on it:
        the wide shallow rim pools of its toe, overflowing right under and around the
        camera (close, soft, wide), and the many small falls of the steep front, ahead and
        above (far, diffuse, and more open the higher the camera stands)."""
        f = self.film; rng = self.rng(5)
        self._water_beds()
        for key, lo, hi in (("fall_a", 300, 3500), ("fall_b", 250, 2500), ("stream_low", 200, 2200), ("stream_mid", 250, 2600),
                            ("trickle_a", 600, 4000), ("trickle_b", 700, 4500)):
            if key not in self.beds:
                self._noise_water(key, rng, lo, hi)
        rise = np.clip(f.height / 9.0, 0.0, 1.0)
        occl = 0.35 + 0.65 * f.open                                   # the stalks stand between us and the water until we are out
        ts = f.spring_time

        # near: overflow over low rims, sheet flow and trickle
        near_src, how_near = fan_near_sources(f)
        near = np.zeros((f.n, 2), np.float32)
        near_keys = [k for k in ("trickle_a", "stream_mid", "fall_b2", "trickle_b", "fall_b", "stream_mid") if k in self.beds]
        for k, (sx_, sy_, sz_, w) in enumerate(near_src):
            src = np.array([sx_, sy_, sz_])
            x = self.window(near_keys[k % len(near_keys)], f.n, rng)
            if k % 2 == 0 and "droplets" in self.beds:
                x = x + 0.4 * self.window("droplets" if k % 4 == 0 else "droplets_b", f.n, rng)
            x = filt(sos_lp(8000), x)                                 # thin water over a smooth lip: soft
            near += spat_cont(f, x, src, near=1.5, gain=occl * w * (0.9 + 0.1 * fbm1(f.tc * 0.21 + 3.0 * k, 930 + k, 2)))
            self.sources.append({"layer": "e_fan", "kind": "rim pool overflow (near)", "pos": [round(float(v), 2) for v in src], "weight": round(w, 2)})
        t_a = min(ts + 0.5, f.dur - 6.0); t_b = min(ts + 5.5, f.dur - 1.5)
        self.calibrate("fan toe overflow (first seconds past the forest edge)", near, -15.5, lufs_window(near, t_a, t_b))

        # the steep front: placed clusters of small falls
        front_src, how_front = fan_front_sources(f)
        self.probe["fan_sources_from"] = {"near": how_near, "front": how_front}
        front = np.zeros((f.n, 2), np.float32)
        fall_keys = [k for k in ("fall_a", "fall_b", "fall_a2", "stream_low", "fall_b2", "fall_a") if k in self.beds]
        lift = (0.25 + 0.75 * f.open) * (0.75 + 0.25 * rise)          # out of the stalks, then up over the low rims of the toe
        cen = np.zeros(3); wsum = 0.0
        for k, (fx, fy, fz, w) in enumerate(front_src):
            src = np.array([fx, fy, fz])
            x = self.window(fall_keys[k % len(fall_keys)], f.n, rng)
            front += spat_cont(f, x, src, near=12.0, gain=lift * w * 40.0)
            cen += w * src; wsum += w
            self.sources.append({"layer": "e_fan", "kind": "falls of the steep front (cluster)", "pos": [round(float(v), 1) for v in src], "weight": round(w, 2),
                                 "distance_at_end_m": round(float(np.linalg.norm(src - f.pos[-1])), 1)})
        cen = cen / max(wsum, 1e-9)
        # and all the falls we did not place: one wide wash from the direction of the front
        dist, pr, pf, _, _ = f.geom(cen)
        gw = (dist[-1] / np.maximum(dist, 20.0)) ** 0.8 * lift * (0.9 + 0.1 * fbm1(f.tc * 0.17, 910, 2))
        wl = filt(sos_lp(5000), self.window("fall_b", f.n, rng) + 0.8 * self.window("fall_a", f.n, rng))
        wr = filt(sos_lp(5000), self.window("fall_a2" if "fall_a2" in self.beds else "fall_a", f.n, rng) + 0.8 * self.window("stream_low", f.n, rng))
        wash = np.stack([wl * np.interp(f.idx, f.tcs, gw * (1.0 - 0.3 * pr)), wr * np.interp(f.idx, f.tcs, gw * (1.0 + 0.3 * pr))], 1)
        wash = wash.astype(np.float32)                                # left and right share nothing: as wide as the front is
        t_c, t_d = f.dur - 9.0, f.dur - 2.0
        self.calibrate("fan front falls, placed (final hold)", front, -19.5, lufs_window(front, t_c, t_d))
        self.calibrate("fan front wash (final hold)", wash, -21.0, lufs_window(wash, t_c, t_d))
        self.probe["fan_near"] = near
        self.probe["fan_front"] = front + wash
        self.probe["fan_front_centroid"] = [round(float(v), 1) for v in cen]
        buf = self.layer("e_fan")
        buf += near; buf += front; buf += wash

    # ---- (f) open sky ---------------------------------------------------------------
    def build_sky(self):
        f = self.film; lib = self.lib; rng = self.rng(6)
        gcam = gust(f.pos[:, 0], f.pos[:, 2], f.tc, seed=7)
        # the take ends on a held view: let the wind settle to a steady push for the last seconds
        calm = np.clip((f.tc - (f.dur - 9.0)) / 5.0, 0.0, 1.0); calm = calm * calm * (3 - 2 * calm)
        gcam = gcam * (1 - 0.75 * calm) + 0.5 * 0.75 * calm
        rise = np.clip(f.height / 9.0, 0.0, 1.0)
        opening = f.open * (0.62 + 0.38 * rise)                         # out of the stalks, then up into it
        centers = [40, 80, 160, 320, 640, 1280, 2560]
        base = [-8, -3, -1, -3, -8, -15, -23]                           # slow and weighty: almost nothing up top
        mods = [(0.35 + 0.65 * gcam ** (0.8 + 0.25 * k)) * (1 + 0.22 * fbm1(f.tc * (0.13 + 0.03 * k) + 5.0 * k, 600 + k, 2)) for k in range(7)]
        wind = shaped_noise(f, rng, centers, base, [0.6, 0.45, 0.3, 0.25, 0.2, 0.2, 0.2], mods)
        if lib.has("wind_low"):
            x = filt(sos_hp(40.0), lib.load("wind_low", 2))
            y = np.stack([loop_bed(x[:, 0], f.n, rng)[0], loop_bed(x[:, 1], f.n, rng)[0]], 1)
            y /= max(float(np.sqrt(np.mean(y ** 2))), 1e-9)
            k = float(np.sqrt(np.mean(wind ** 2)))
            wind = wind + 0.6 * k * y * np.interp(f.idx, f.tcs, 0.5 + 0.5 * gcam)[:, None]
        else:
            self.notes.append("open wind fully synthesised: no wind recording available")
        wind *= np.interp(f.idx, f.tcs, 0.10 + 0.90 * opening)[:, None]
        wind = wind.astype(np.float32)
        self.calibrate("open wind (final hold)", wind, -18.5, lufs_window(wind, f.dur - 9.0, f.dur - 2.0))
        self.probe["wind_buf"] = wind
        buf = self.layer("f_sky")
        buf += wind

        # the vent at the head of the fan: a steady steam roar, far off and above, ahead
        vpos, how = vent()
        self.probe["vent_from"] = how
        self.probe["vent_pos"] = [round(float(v), 1) for v in vpos]
        fum = np.zeros((f.n, 2), np.float32)
        if lib.has("geyser_field"):
            x = lib.load("geyser_field", 2)
            self.beds["fumarole"] = norm_rms(filt(sos_lp(2400), filt(sos_hp(45), resample(x.mean(1), 0.7))))
        self._water_beds()
        for k, src in enumerate([vpos] + mounds()):
            n = f.n
            rum = filt(sos_bp(36, 110), rng.standard_normal(n)) * np.interp(f.idx, f.tcs, 0.75 + 0.25 * fbm1(f.tc * 0.19 + 3.0 * k, 700 + k, 3))
            sig = 0.7 * norm_rms(rum)
            if "fumarole" in self.beds:
                sig = sig + self.window("fumarole", n, rng)
            else:
                sig = sig + 0.6 * norm_rms(filt(sos_bp(250, 1400), rng.standard_normal(n)))
            if "steam" in self.beds:
                sig = sig + 0.9 * self.window("steam", n, rng)        # the hiss; the air between takes most of it
            # one 1/d over the whole take would bury it: keep the change of distance during the
            # take (it comes nearer as we fly up the fan), not its absolute size
            dist = np.linalg.norm(src[None, :] - f.pos, axis=1)
            g = (0.12 + 0.88 * opening) * dist.min() * (1.0 if k == 0 else 0.4)
            fum += spat_cont(f, sig, src, near=50.0, absorb=0.6, gain=g)
            self.sources.append({"layer": "f_sky", "kind": "vent steam roar" if k == 0 else "far spring mound", "pos": [round(float(v), 1) for v in src],
                                 "distance_start_m": round(float(dist[0]), 1), "distance_end_m": round(float(dist[-1]), 1)})
        self.calibrate("vent steam roar (final hold)", fum, -24.5, lufs_window(fum, f.dur - 9.0, f.dur - 2.0))
        self.probe["vent_buf"] = fum
        buf += fum

        # the air the camera itself moves through: faint, and only as fast as it flies
        vmax = max(float(f.speed.max()), 1e-6)
        mods = [(f.speed / vmax) ** 1.3 * (1 + 0.2 * fbm1(f.tc * 0.5 + 2.0 * k, 650 + k, 2)) for k in range(4)]
        air = shaped_noise(f, self.rng(61), [140, 280, 560, 1120], [-2, 0, -5, -13], 0.3, mods).astype(np.float32)
        i = int(np.argmax(ndimage.uniform_filter1d(f.speed, size=3 * CTRL)))
        tm = float(f.tc[i])
        self.calibrate("camera air (at top speed)", air, -33.0, lufs_window(air, max(0, tm - 2.0), min(f.dur, tm + 2.0)))
        self.probe["air_buf"] = air
        self.layer("air_speed")[:] += air

    # ---- (g) ecology ----------------------------------------------------------------
    def build_ecology(self):
        f = self.film; rng = self.rng(7)
        forest_end = min(f.edge_time, f.spring_time)
        tick_grp = EventGroup(self); boom_grp = EventGroup(self); pf_grp = EventGroup(self)
        # 1. tick trains: something small on a stem, a few metres off, alternating sides
        for k, frac in enumerate((0.17, 0.37, 0.60, 0.86)):
            t = float(np.clip(frac * forest_end + rng.uniform(-0.8, 0.8), 1.0, f.dur - 3.0))
            idx, d = f.stalks_near(t + 1.0, 2.5, 9.0)
            if len(idx) == 0:
                continue
            c = f.at(t + 1.0, f.pos); r = f.at(t + 1.0, f.right); fw = f.at(t + 1.0, f.fwd)
            dx = f.sx[idx] - c[0]; dz = f.sz[idx] - c[2]
            side = np.sign(dx * r[0] + dz * r[2]); ahead = (dx * fw[0] + dz * fw[2]) > -1.0
            want = 1.0 if k % 2 == 0 else -1.0
            score = np.abs(d - 5.0) + np.where(side == want, 0, 5.0) + np.where(ahead, 0, 3.0)
            si = int(idx[int(np.argmin(score))])
            src = np.array([f.sx[si], f.sy[si] + rng.uniform(1.0, 3.2), f.sz[si]])
            clip = synth_ticks(rng, f.sr[si])
            info = tick_grp.add(clip, src, t, near=1.5, gain=rng.uniform(0.7, 1.0), send=0.25 * f.at(t, f.enclosure))
            info.update({"layer": "g_ecology", "kind": "tick train on a stem (synth)", "stalk_index": si})
            self.events.append(info)
        # 2. boom-purr: a call from deep on one side, and later an answer from the other, further off
        t_call = float(np.clip(0.40 * forest_end + rng.uniform(-1, 1), 3.0, f.dur - 12.0))
        for k, (t, dwant, want, low, gain) in enumerate(((t_call, 26.0, -1.0, 1.0, 1.0), (t_call + rng.uniform(6.5, 9.0), 38.0, 1.0, 0.88, 0.8))):
            idx, d = f.stalks_near(t, 16.0, 48.0)
            ok = np.isin(f.skind[idx], ("old", "mature", "dead")) if len(idx) else np.zeros(0, bool)
            if not ok.any():
                continue
            idx, d = idx[ok], d[ok]
            c = f.at(t, f.pos); r = f.at(t, f.right)
            side = np.sign((f.sx[idx] - c[0]) * r[0] + (f.sz[idx] - c[2]) * r[2])
            score = np.abs(d - dwant) + np.where(side == want, 0, 30.0) - 20.0 * f.sr[idx]
            si = int(idx[int(np.argmin(score))])
            src = np.array([f.sx[si], f.sy[si] + rng.uniform(4.0, 9.0), f.sz[si]])
            clip = synth_boom_purr(rng, f.sr[si], low=low)
            # heard through the stalks as much as through the air: referred to a fixed 20 m so it stays a far, quiet thing
            dist = f.geom_at(src, t)[0]
            info = boom_grp.add(clip, src, t, near=8.0, gain=gain * dist / 20.0, send=0.6 * f.at(t, f.enclosure))
            info.update({"layer": "g_ecology", "kind": "boom-purr %s (synth)" % ("call" if k == 0 else "answer"), "stalk_index": si})
            self.events.append(info)
        # 3. pool vents: gas letting go at the rim as we pass
        steam = self.beds.get("steam_raw")
        if steam is not None:
            steam = resample(steam, 0.5)
        else:
            self.notes.append("pool vent 'pfff' synthesised from noise: no steam recording available")
        for b in self.probe.get("pool_beats", []):
            if b["distance_m"] > 16.0:
                continue
            offs = (-6.5, 0.6, 6.0) if b["distance_m"] < 9.0 else (-1.5,)
            for o in offs:
                t = float(np.clip(b["t_closest"] + o + rng.uniform(-0.7, 0.7), 1.0, f.dur - 2.5))
                a = rng.uniform(0, 2 * np.pi)
                src = np.array([b["pos"][0] + b["radius_m"] * 0.9 * math.cos(a), b["pos"][1] + 0.05, b["pos"][2] + b["radius_m"] * 0.9 * math.sin(a)])
                clip = synth_pfff(rng, steam)
                info = pf_grp.add(clip, src, t, near=2.0, gain=rng.uniform(0.7, 1.0), send=0.25 * f.at(t, f.enclosure))
                info.update({"layer": "g_ecology", "kind": "pool gas vent pfff (pool %d)" % b["pool"]})
                self.events.append(info)
        buf = self.layer("g_ecology")
        for key, grp, target in (("ticks", tick_grp, -25.0), ("boom-purr", boom_grp, -22.5), ("pfff", pf_grp, -22.0)):
            grp.finish("ecology %s (loudest, momentary)" % key, target, buf)

    # ---- forest scatter ---------------------------------------------------------------
    def build_reverb(self):
        """Every event sent a share of itself here (more for far, hollow things, less for a
        pat on moss; all of it in proportion to how much forest stands around the camera at
        that moment). The impulse response has unit energy and the return is fixed at
        -8 dB: the scatter sits under the events by their sends, and leaves with the forest."""
        f = self.film
        ir = forest_ir(self.rng(8))
        wet = np.stack([signal.fftconvolve(self.rev_in[:, ch].astype(np.float64), ir[:, ch])[: f.n] for ch in range(2)], 1).astype(np.float32)
        wet *= np.float32(undb(-8.0))
        self.layer("forest_scatter")[:] += wet


# =============================================================================== master + report
def master(film, layers):
    """Sum, tilt, fade, bring to -14 LUFS under a true-peak ceiling. Returns the mix, the
    per-sample gain that was applied after the linear stage, and facts for the report."""
    n = film.n
    mix = np.zeros((n, 2), np.float64)
    for b in layers.values():
        mix += b
    # dense air: everything a little closer and heavier. A gentle tilt, and nothing under 24 Hz.
    def tone(x):
        x = filt(sos_hp(24.0), x)
        lo = filt(sos_lp(220.0, 1), x); hi = x - filt(sos_lp(6500.0, 1), x)
        return x + (undb(1.5) - 1.0) * lo + (undb(-1.0) - 1.0) * hi
    fade = np.ones(n)
    a = int(0.5 * SR); b = int(1.5 * SR)
    fade[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    fade[-b:] = np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    pre = tone(mix) * fade[:, None]
    ceiling = MAX_TRUE_PEAK - 0.3
    gain_db = TARGET_LUFS - lufs_integrated(pre)
    info = {}
    for it in range(12):
        y, g = limiter(pre * undb(gain_db), ceiling)
        l = lufs_integrated(y)
        tp = true_peak_db(y)
        info = {"iterations": it + 1, "gain_db": round(gain_db, 3), "limiter_ceiling_db": round(ceiling, 2)}
        if tp > MAX_TRUE_PEAK - 0.05:
            ceiling -= (tp - (MAX_TRUE_PEAK - 0.05)) + 0.1
            continue
        if abs(l - TARGET_LUFS) < 0.02:
            break
        gain_db += TARGET_LUFS - l
    red = db(g)
    info.update({"limiter_max_reduction_db": round(float(-red.min()), 2),
                 "limiter_active_percent": round(float(100.0 * np.mean(g < 0.999)), 3),
                 "limiter_over_1db_percent": round(float(100.0 * np.mean(red < -1.0)), 3)})
    post = fade * undb(gain_db) * g
    return y, post, tone, info


def write_wav24(path, x):
    a = np.clip(x, -1.0, 1.0 - 2.0 ** -23)
    i = np.ascontiguousarray(np.round(a * 8388607.0).astype("<i4"))
    raw = i.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    path = pathlib.Path(path)
    tmp = path.with_suffix(".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(x.shape[1]); w.setsampwidth(3); w.setframerate(SR)
        w.writeframes(raw)
    os.replace(tmp, path)


def ffmpeg_ebur128(path):
    """Independent measurement with ffmpeg's EBU R128 meter (and its true-peak detector)."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-threads", "1", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    out = p.stderr
    res = {"returncode": p.returncode}
    series = []
    for m in re.finditer(r"t:\s*([\d.]+)\s+TARGET.*?M:\s*(-?[\d.]+|-?inf|nan)\s+S:\s*(-?[\d.]+|-?inf|nan)", out):
        series.append((float(m.group(1)), m.group(2), m.group(3)))
    tail = out[out.rfind("Summary:"):] if "Summary:" in out else ""
    m = re.search(r"I:\s*(-?[\d.]+) LUFS", tail); res["integrated_lufs"] = float(m.group(1)) if m else None
    m = re.search(r"LRA:\s*(-?[\d.]+) LU", tail); res["lra_lu"] = float(m.group(1)) if m else None
    m = re.search(r"Peak:\s*(-?[\d.]+) dBFS", tail); res["true_peak_dbtp"] = float(m.group(1)) if m else None
    st = []
    for sec in range(3, 10 ** 6):
        near = [s for s in series if abs(s[0] - sec) < 0.051]
        if not near:
            if series and sec > series[-1][0]:
                break
            continue
        try:
            st.append([sec, float(near[0][2])])
        except ValueError:
            pass
    res["short_term_lufs_by_second"] = st
    return res


def ffprobe(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_sample,duration,duration_ts", "-of", "json", str(path)]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        return json.loads(p.stdout)["streams"][0]
    except Exception:
        return {}


def band_table(x, seg=10.0):
    """Octave-band levels (dBFS, both channels) per time segment, the left/right correlation
    and how much of the energy sits above 6 kHz: the spectrogram in words."""
    centers = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    rows = []
    n = len(x)
    for a in range(0, n, int(seg * SR)):
        b = min(n, a + int(seg * SR))
        if b - a < SR:
            break
        s = x[a:b]
        fr, P = signal.welch(s, SR, nperseg=8192, axis=0)
        P = P.sum(1)
        row = {"t0": round(a / SR, 1), "t1": round(b / SR, 1)}
        for c in centers:
            k = (fr >= c / math.sqrt(2)) & (fr < c * math.sqrt(2))
            row["%g" % c] = round(float(10 * np.log10(P[k].sum() * (fr[1] - fr[0]) + 1e-20)), 1)
        tot = P.sum()
        row["above_6k_percent"] = round(float(100 * P[fr >= 6000].sum() / max(tot, 1e-30)), 3)
        cen = float((P * fr).sum() / max(tot, 1e-30))
        row["centroid_hz"] = round(cen, 0)
        l, r = s[:, 0], s[:, 1]
        row["lr_correlation"] = round(float(np.corrcoef(l, r)[0, 1]) if l.std() > 0 and r.std() > 0 else 0.0, 3)
        row["l_minus_r_db"] = round(float(db(np.sqrt(np.mean(l ** 2))) - db(np.sqrt(np.mean(r ** 2)))), 2)
        hp = filt(sos_hp(300.0), s)
        row["lr_correlation_above_300hz"] = round(float(np.corrcoef(hp[:, 0], hp[:, 1])[0, 1]) if hp[:, 0].std() > 0 and hp[:, 1].std() > 0 else 0.0, 3)
        g = np.exp(np.mean(np.log(P[(fr > 100) & (fr < 8000)] + 1e-30))) / np.mean(P[(fr > 100) & (fr < 8000)] + 1e-30)
        row["flatness_100_8k"] = round(float(g), 4)
        rows.append(row)
    return rows


def envelope_db(x, t0, t1):
    a = max(0, int(t0 * SR)); b = min(len(x), int(t1 * SR))
    if b <= a:
        return -200.0
    return float(db(np.sqrt(np.mean(np.square(x[a:b], dtype=np.float64)) + 1e-30)))


def checks(film, mixer, final):
    """Do things sound where and when the camera data says they should? Measured on stems."""
    f = film
    out = {}
    # 1. events: energy arrives at the computed time, on the computed side
    stem = mixer.ev_stem.astype(np.float64)
    env = ndimage.uniform_filter1d(np.sum(stem ** 2, axis=1), size=int(0.01 * SR))
    ok_t = 0; n_t = 0; ok_s = 0; n_s = 0
    ev = sorted(mixer.events, key=lambda e: e["t_heard"])
    heard = np.array(sorted(mixer.heard)).reshape(-1, 3)

    def alone(e, during=True):
        """Nothing else within 12 dB of this event's own peak (listed or not) is sounding
        from 0.1 s before it to its onset (or, with `during`, to the end of the measured window)."""
        a = e["t_heard"] - 0.1; b = e["t_heard"] + (min(e.get("clip_s", 0.2), 0.3) if during else 0.01)
        mine = undb(e.get("peak_dbfs_before_master", 0.0))
        other = (np.abs(heard[:, 0] - e["t_heard"]) > 1e-4) | (np.abs(heard[:, 1] - e.get("clip_s", -1)) > 2e-3)
        return not np.any(other & (heard[:, 2] > 0.25 * mine) & (heard[:, 0] < b) & (heard[:, 0] + heard[:, 1] > a))
    for e in ev:
        i = int(e["t_heard"] * SR)
        if i < int(0.3 * SR) or i + int(0.2 * SR) >= f.n:
            continue
        if not alone(e, during=False):        # something else is sounding: the windows would not be this event's
            continue
        before = float(np.mean(env[i - int(0.08 * SR): i - int(0.02 * SR)]))
        after = float(np.max(env[i: i + int(0.12 * SR)]))
        n_t += 1
        e_ok = after > 4.0 * before + 1e-14
        ok_t += int(e_ok)
        e["check_onset"] = bool(e_ok)
        if abs(e["pan"]) > 0.3 and alone(e):
            a = i; b = i + int(min(e.get("clip_s", 0.2), 0.3) * SR) + 64
            el = float(np.sum(stem[a:b, 0] ** 2)); er = float(np.sum(stem[a:b, 1] ** 2))
            n_s += 1
            ok_s += int((er > el) == (e["pan"] > 0))
            e["check_side"] = bool((er > el) == (e["pan"] > 0))
    out["events_onset_at_computed_time"] = {"checked": n_t, "passed": ok_t, "of_events_placed": int(len(heard)), "rule": "dry event stem: energy within 120 ms after the computed arrival exceeds 6 dB over the 60 ms before (events with nothing comparable overlapping)"}
    # the same question asked of the finished file: do the sharpest close drips show up in mix.wav when the camera data says?
    hp = filt(sos_bp(300.0, 6000.0), final)
    env_f = ndimage.uniform_filter1d(np.sum(hp ** 2, axis=1), size=int(0.008 * SR))
    drips = sorted((e for e in ev if e["layer"] == "c_drips" and alone(e, during=False)), key=lambda e: -e.get("peak_dbfs_before_master", -99))[:12]
    rows = []
    for e in drips:
        i = int(e["t_heard"] * SR)
        if i < int(0.2 * SR) or i + int(0.2 * SR) >= f.n:
            continue
        before = float(np.mean(env_f[i - int(0.08 * SR): i - int(0.015 * SR)])); after = float(np.max(env_f[i - int(0.005 * SR): i + int(0.06 * SR)]))
        rows.append({"t_heard": e["t_heard"], "kind": e["kind"], "rise_db": round(10 * math.log10(max(after, 1e-20) / max(before, 1e-20)), 1)})
    out["loudest_isolated_drips_in_final_mix"] = {"rule": "300-6000 Hz energy of mix.wav (everything playing) in the 60 ms after the computed arrival, over the 65 ms before",
                                                  "rows": rows, "passed_over_6db": int(sum(r_["rise_db"] > 6.0 for r_ in rows)), "checked": len(rows)}
    out["events_on_computed_side"] = {"checked": n_s, "passed": ok_s, "rule": "louder ear matches the sign of the pan for |pan| > 0.3"}
    # 2. the first pool: loudest when nearest, and on its side
    beats = mixer.probe.get("pool_beats", [])
    if beats and "pool0_bed" in mixer.probe:
        b0 = beats[0]
        p = mixer.probe["pool0_bed"].astype(np.float64)
        e = ndimage.uniform_filter1d(np.sum(p ** 2, axis=1), size=int(2.0 * SR))
        t_peak = float(np.argmax(e) / SR)
        lr = envelope_db(p[:, 0], b0["t_closest"] - 1.5, b0["t_closest"] + 1.5) - envelope_db(p[:, 1], b0["t_closest"] - 1.5, b0["t_closest"] + 1.5)
        out["pool0_peak_vs_closest_approach"] = {"t_closest_s": b0["t_closest"], "t_loudest_s": round(t_peak, 2), "side": b0["side"],
                                                 "left_minus_right_db_at_closest": round(lr, 2),
                                                 "passed": bool(abs(t_peak - b0["t_closest"]) < 2.0 and ((lr < 0) == (b0["side"] == "right")))}
    # 3. the fan: the toe pools swell as the camera leaves the forest over them and sink as it
    #    climbs; the front does not fade with the climb, and it lies ahead
    if "fan_near" in mixer.probe:
        q = mixer.probe["fan_near"].astype(np.float64)
        e = ndimage.uniform_filter1d(np.sum(q ** 2, axis=1), size=int(2.0 * SR))
        t_peak = float(np.argmax(e) / SR)
        l_peak = envelope_db(q, t_peak - 1.0, t_peak + 1.0)
        l_end = envelope_db(q, f.dur - 6.0, f.dur - 2.0)
        l_start = envelope_db(q, 1.0, 5.0)
        out["fan_toe_pools_follow_the_camera"] = {"spring_time_s": round(f.spring_time, 2), "t_loudest_s": round(t_peak, 2),
                                                  "level_start_db": round(l_start, 1), "level_loudest_db": round(l_peak, 1), "level_at_end_db": round(l_end, 1),
                                                  "height_at_end_m": round(float(f.height[-1]), 1),
                                                  "passed": bool(l_peak > l_end + 1.5 and l_peak > l_start + 10.0 and -3.0 < t_peak - f.spring_time < 12.0)}
    if "fan_front" in mixer.probe:
        q = mixer.probe["fan_front"].astype(np.float64)
        l_cross = envelope_db(q, f.spring_time - 1.5, f.spring_time + 1.5)
        l_end = envelope_db(q, f.dur - 6.0, f.dur - 2.0)
        l_start = envelope_db(q, 1.0, 5.0)
        cen = np.array(mixer.probe.get("fan_front_centroid", [0, 0, 0]), float)
        dist, pr, pf, _, _ = f.geom_at(cen, f.dur - 4.0)
        lr = envelope_db(q[:, 0], f.dur - 6.0, f.dur - 2.0) - envelope_db(q[:, 1], f.dur - 6.0, f.dur - 2.0)
        out["fan_front_opens_and_lies_ahead"] = {"level_start_db": round(l_start, 1), "level_at_crossing_db": round(l_cross, 1), "level_at_end_db": round(l_end, 1),
                                                 "centroid": [float(v) for v in cen], "centroid_distance_at_end_m": round(dist, 1),
                                                 "centroid_azimuth_at_end_deg": round(math.degrees(math.atan2(pr, pf)), 1),
                                                 "left_minus_right_db_at_end": round(lr, 2),
                                                 "passed": bool(l_end >= l_cross and l_end > l_start + 6.0 and pf > 0.5 and abs(lr) < 4.0)}
    if "vent_buf" in mixer.probe:
        q = mixer.probe["vent_buf"].astype(np.float64)
        vp = np.array(mixer.probe.get("vent_pos", [0, 0, 0]), float)
        dist, pr, pf, _, _ = f.geom_at(vp, f.dur - 4.0)
        lr = envelope_db(q[:, 0], f.dur - 6.0, f.dur - 2.0) - envelope_db(q[:, 1], f.dur - 6.0, f.dur - 2.0)
        out["vent_direction"] = {"distance_at_end_m": round(dist, 1), "azimuth_at_end_deg": round(math.degrees(math.atan2(pr, pf)), 1),
                                 "left_minus_right_db_at_end": round(lr, 2),
                                 "level_in_forest_db": round(envelope_db(q, 2.0, max(6.0, f.edge_time - 4.0)), 1), "level_at_end_db": round(envelope_db(q, f.dur - 6.0, f.dur - 2.0), 1),
                                 "passed": bool(abs(pr) < 0.1 or (lr < 0) == (pr > 0))}
    # 4. wind opens with the sky
    if "wind_buf" in mixer.probe:
        w = mixer.probe["wind_buf"].astype(np.float64)
        e = np.sqrt(ndimage.uniform_filter1d(np.sum(w ** 2, axis=1), size=int(3.0 * SR))[:: SR // 2] + 1e-20)
        o = np.interp(np.arange(len(e)) * 0.5, f.tc, f.open * (0.62 + 0.38 * np.clip(f.height / 9.0, 0, 1)))
        c = float(np.corrcoef(e, o)[0, 1])
        out["wind_follows_openness"] = {"correlation_of_wind_level_with_openness": round(c, 3),
                                        "level_in_forest_db": round(envelope_db(w, 2.0, max(6.0, f.edge_time - 4.0)), 1),
                                        "level_at_end_db": round(envelope_db(w, f.dur - 8.0, f.dur - 2.0), 1), "passed": bool(c > 0.8)}
    # 5. camera air follows speed
    if "air_buf" in mixer.probe:
        w = mixer.probe["air_buf"].astype(np.float64)
        e = np.sqrt(ndimage.uniform_filter1d(np.sum(w ** 2, axis=1), size=int(2.0 * SR))[:: SR // 2] + 1e-20)
        s = np.interp(np.arange(len(e)) * 0.5, f.tc, f.speed)
        c = float(np.corrcoef(e, s)[0, 1])
        out["camera_air_follows_speed"] = {"correlation": round(c, 3), "passed": bool(c > 0.8)}
    # 6. fades and length
    out["fade_in_out"] = {"first_10ms_peak_db": round(float(db(np.max(np.abs(final[: SR // 100])))), 1),
                          "last_10ms_peak_db": round(float(db(np.max(np.abs(final[-SR // 100:])))), 1),
                          "level_0_to_0.25s_db": round(envelope_db(final, 0, 0.25), 1), "level_1_to_2s_db": round(envelope_db(final, 1, 2), 1),
                          "level_last_0.4s_db": round(envelope_db(final, f.dur - 0.4, f.dur), 1), "level_3_to_2s_before_end_db": round(envelope_db(final, f.dur - 3, f.dur - 2), 1)}
    out["length"] = {"samples": int(len(final)), "expected": int(f.n), "passed": bool(len(final) == f.n)}
    return out


def main():
    ap = argparse.ArgumentParser(description="Build the soundtrack from the film's camera data.")
    ap.add_argument("--stems", action="store_true", help="also write each layer to generated/audio/stems/")
    ap.add_argument("--keep-cache", action="store_true", help="keep the decoded WAVs in generated/audio/cache/")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    try:
        os.nice(5)
    except OSError:
        pass
    OUT.mkdir(parents=True, exist_ok=True)

    film = Film()
    log("take: %.1f s at %g fps, spring line at %.2f s, forest edge (enclosure < 0.5) at %.2f s, %d of %d stalks (near the track) from %s"
        % (film.dur, film.fps, film.spring_time, film.edge_time, len(film.sx), film.stalks_total, film.stalks_from))
    lib = Library()
    mixer = Mix(film, lib, args.seed)
    for name, fn in (("room tone", mixer.build_room), ("canopy", mixer.build_canopy), ("drips", mixer.build_drips),
                     ("pools and channels", mixer.build_pools), ("travertine fan", mixer.build_fan),
                     ("open sky", mixer.build_sky), ("ecology", mixer.build_ecology), ("forest scatter", mixer.build_reverb)):
        fn()
        log("built %s" % name)

    final, post, tone, minfo = master(film, mixer.layers)
    mix_path = OUT / "mix.wav"
    write_wav24(mix_path, final)
    log("wrote %s" % mix_path.relative_to(ROOT))

    # ---- measurements -------------------------------------------------------------
    sr_chk, written = wavfile.read(str(mix_path))
    written = written.astype(np.float64) / (2.0 ** 31)               # scipy returns 24-bit left-justified in int32
    own = {"integrated_lufs": round(lufs_integrated(written), 2), "true_peak_dbtp": round(true_peak_db(written), 2),
           "sample_peak_dbfs": round(float(db(np.max(np.abs(written)))), 2)}
    ff = ffmpeg_ebur128(mix_path)
    probe = ffprobe(mix_path)
    layer_levels = {}
    for name, buf in sorted(mixer.layers.items()):
        y = tone(buf.astype(np.float64)) * post[:, None]
        m, tm = momentary(y)
        layer_levels[name] = {
            "integrated_lufs_gated": round(lufs_integrated(y), 2),
            "loudness_whole_film_ungated": round(lufs_window(y, 0, film.dur), 2),
            "loudness_forest": round(lufs_window(y, 1.5, max(6.0, film.edge_time - 3.0)), 2),
            "loudness_at_crossing": round(lufs_window(y, film.spring_time - 2.0, film.spring_time + 2.0), 2),
            "loudness_final_hold": round(lufs_window(y, film.dur - 9.0, film.dur - 2.0), 2),
            "momentary_max_lufs": round(float(m.max()), 2), "momentary_max_at_s": round(float(tm[int(np.argmax(m))]) + 0.2, 2),
            "peak_dbfs": round(float(db(np.max(np.abs(y)))), 2)}
        if args.stems:
            (OUT / "stems").mkdir(exist_ok=True)
            write_wav24(OUT / "stems" / (name + ".wav"), y)
    chk = checks(film, mixer, written)
    events = sorted(mixer.events, key=lambda e: e["t"])
    sample_t = np.arange(0.0, film.dur + 0.01, 2.5)
    cam_rows = [{"t": float(t), "pos": [round(float(v), 2) for v in film.at(t, film.pos)], "height_m": round(film.at(t, film.height), 2),
                 "speed_mps": round(film.at(t, film.speed), 2), "enclosure": round(film.at(t, film.enclosure), 3)} for t in sample_t]
    report = {
        "file": "generated/audio/mix.wav",
        "format": {"sample_rate": SR, "channels": 2, "bit_depth": 24, "samples": int(film.n), "seconds": film.n / SR, "ffprobe": probe},
        "loudness": {"target_lufs": TARGET_LUFS, "max_true_peak_dbtp": MAX_TRUE_PEAK,
                     "ffmpeg_ebur128": {k: v for k, v in ff.items() if k != "short_term_lufs_by_second"},
                     "own_bs1770": own, "master": minfo,
                     "short_term_lufs_by_second_ffmpeg": ff.get("short_term_lufs_by_second", [])},
        "film": {"duration_s": film.dur, "fps": film.fps, "spring_time_s": round(film.spring_time, 3), "forest_edge_time_s": round(film.edge_time, 3),
                 "stalks": int(len(film.sx)), "stalks_from": film.stalks_from, "speed_of_sound_mps": C_SOUND,
                 "gravity_ms2": float(getattr(W, "GRAVITY", float("nan"))), "air_density_kgm3": float(getattr(W, "AIR_DENSITY", float("nan"))),
                 "pools": mixer.probe.get("pool_beats", []), "channels": mixer.probe.get("channel_beats", []),
                 "fan_sources_from": mixer.probe.get("fan_sources_from"), "fan_front_centroid": mixer.probe.get("fan_front_centroid"),
                 "vent_from": mixer.probe.get("vent_from"), "vent_pos": mixer.probe.get("vent_pos"),
                 "stalks_in_file": getattr(film, "stalks_total", None),
                 "camera": cam_rows},
        "layers": layer_levels,
        "calibration": mixer.calibration,
        "events": events,
        "event_counts": {},
        "events_placed_including_unlisted": int(len(mixer.heard)),
        "sources": mixer.sources,
        "checks": chk,
        "spectrum_by_10s": band_table(written),
        "recordings_used": lib.used,
        "recordings_missing": lib.missing,
        "material": {k: v for k, v in mixer.probe.items() if k in ("ripple_beds", "membrane_flaps_at_anchors", "knock_clips", "knock_phrases", "drip_clips", "plop_clips", "bed_joins")},
        "notes": mixer.notes,
        "seed": args.seed,
    }
    for e in events:
        key = "%s / %s" % (e["layer"], re.sub(r" \(.*", "", e["kind"]))
        report["event_counts"][key] = report["event_counts"].get(key, 0) + 1
    with open(OUT / "report.json", "w") as fjson:
        json.dump(report, fjson, indent=1)
    log("wrote generated/audio/report.json")
    if not args.keep_cache and CACHE.is_dir():
        shutil.rmtree(CACHE)

    log("integrated %.2f LUFS (ffmpeg ebur128: %s), true peak %.2f dBTP (ffmpeg: %s), %d samples = %.3f s, %d events listed"
        % (own["integrated_lufs"], ff.get("integrated_lufs"), own["true_peak_dbtp"], ff.get("true_peak_dbtp"), film.n, film.n / SR, len(events)))
    bad = [k for k, v in chk.items() if isinstance(v, dict) and v.get("passed") is False]
    ok = (abs(own["integrated_lufs"] - TARGET_LUFS) <= 0.3 and own["true_peak_dbtp"] <= MAX_TRUE_PEAK
          and (ff.get("integrated_lufs") is None or abs(ff["integrated_lufs"] - TARGET_LUFS) <= 0.3)
          and (ff.get("true_peak_dbtp") is None or ff["true_peak_dbtp"] <= MAX_TRUE_PEAK))
    shape_ok = (sr_chk == SR and written.ndim == 2 and written.shape[1] == 2 and written.shape[0] == int(round(float(W.DURATION) * SR)))
    if bad:
        log("checks not passed (the mix is still written; see report.json): %s" % ", ".join(bad))
    if not ok:
        log("FAILED: loudness or true peak out of tolerance")
    if not shape_ok:
        log("FAILED: mix.wav is %s at %d Hz, expected (%d, 2) at %d Hz" % (written.shape, sr_chk, int(round(float(W.DURATION) * SR)), SR))
    return 0 if (ok and shape_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
