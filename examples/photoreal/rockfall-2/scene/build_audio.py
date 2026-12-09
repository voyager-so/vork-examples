#!/usr/bin/env python3
"""Synthesize realistic 48 kHz stereo collision-timed alpine rockfall soundscape from
`generated/impacts.json` and `generated/camera_report.json` -> `generated/audio/rockfall_v4.wav`.

Features:
- Real acoustic speed-of-sound distance delay per active camera setup (noticeable authentic
  telephoto delay on across-valley shots, crisp immediate crack on road impacts!)
- Layered physical synthesis: sub-bass seismic earth thuds (28-75 Hz), rock-on-rock modal
  granite cracks (350-2400 Hz), sharp splintering timber fence snaps, heavy hollow concrete
  Jersey barrier slams, continuous roaring scree-avalanche cascade bed driven by live KE,
  and subtle high-alpine canyon wind ambience.
- Stereo panning matched to each camera's real forward/right basis and soft cinema limiting.

Usage (from project root):
  python3 scene/build_audio.py
"""
import json
import math
import wave
from pathlib import Path
import numpy as np

GEN = Path("generated")
OUT_WAV = GEN / "audio" / "rockfall_v4.wav"
SR = 48000


def lowpass_1pole(x: np.ndarray, fc: float) -> np.ndarray:
    alpha = math.exp(-2.0 * math.pi * fc / SR)
    b = 1.0 - alpha
    # Vectorized chunked IIR via FFT approx for speed & smoothness on long signals
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    H = 1.0 / np.sqrt(1.0 + (freqs / max(fc, 1.0)) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * H, n=n).astype(np.float32)


def bandpass_fft(x: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    H_hi = (freqs / max(f_lo, 1.0)) ** 2 / (1.0 + (freqs / max(f_lo, 1.0)) ** 2)
    H_lo = 1.0 / (1.0 + (freqs / max(f_hi, 1.0)) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * H_hi * H_lo, n=n).astype(np.float32)


def main():
    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    imp_data = json.loads((GEN / "impacts.json").read_text())
    cam_rep = json.loads((GEN / "camera_report.json").read_text())
    edit = cam_rep["edit"]
    dur = float(edit["duration_s"])
    t_c1, t_c2, t_c3, t_c4 = float(edit["t_c1"]), float(edit["t_c2"]), float(edit["t_c3"]), float(edit["t_c4"])

    # Read actual camera origins & average look targets from play.json for accurate stereo pan & acoustic delay
    play = json.loads((GEN / "play.json").read_text())
    cam_nodes = {n["name"]: n for n in play["nodes"] if n.get("type") == "camera"}

    def cam_for_t(t):
        if t < t_c1:
            nm = "cam_tele_wide"
        elif t < t_c2:
            nm = "cam_tele_fence"
        elif t < t_c3:
            nm = "cam_tele_chute"
        elif t < t_c4:
            nm = "cam_tele_road"
        else:
            nm = "cam_tele_wide_end"
        cn = cam_nodes[nm]
        pos = np.array(cn["translation"], dtype=np.float64)
        tgt = np.array(cn["target"], dtype=np.float64)
        fwd = tgt - pos
        fwd /= max(np.linalg.norm(fwd), 1e-6)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= max(np.linalg.norm(right), 1e-6)
        return nm, pos, right

    n_samp = int(round(dur * SR))
    L = np.zeros(n_samp, dtype=np.float64)
    R = np.zeros(n_samp, dtype=np.float64)
    rng = np.random.default_rng(20261209)

    # 1. High-alpine mountain canyon wind ambience (soft pink-ish filtered breeze)
    w_raw = rng.standard_normal(n_samp).astype(np.float32)
    wind_l = bandpass_fft(w_raw, 55.0, 420.0) * 0.055
    wind_r = bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 55.0, 420.0) * 0.055
    t_ax = np.arange(n_samp, dtype=np.float64) / SR
    gust = 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.14 * t_ax + 0.6) * np.cos(2.0 * math.pi * 0.07 * t_ax)
    L += wind_l * gust
    R += wind_r * gust

    # 2. Continuous cascading scree & avalanche rumble bed driven by live KE(t)
    ke_list = imp_data["ke_24"]
    ke_t = np.array([k["t"] for k in ke_list], dtype=np.float64)
    ke_v = np.array([k["ke"] for k in ke_list], dtype=np.float64)
    ke_norm = np.sqrt(np.clip(ke_v / max(float(np.max(ke_v)), 1.0), 0.0, 1.0))
    ke_env = np.interp(t_ax, ke_t, ke_norm)
    # Distance-modulate avalanche roar per camera shot (further on 135m wide, louder/closer on road!)
    shot_gain = np.where(t_ax < t_c1, 0.44, np.where(t_ax < t_c2, 0.80, np.where(t_ax < t_c3, 0.68, np.where(t_ax < t_c4, 1.00, 0.48))))
    scree_lo = bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 38.0, 180.0)
    scree_mid = bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 260.0, 1900.0)
    scree_hi = bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 2200.0, 6200.0)
    scree_l = (scree_lo * 0.48 + scree_mid * 0.30 + scree_hi * 0.14) * ke_env * shot_gain
    scree_r = (bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 38.0, 180.0) * 0.48
             + bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 260.0, 1900.0) * 0.30
             + bandpass_fft(rng.standard_normal(n_samp).astype(np.float32), 2200.0, 6200.0) * 0.14) * ke_env * shot_gain
    L += scree_l
    R += scree_r

    # 3. Discrete collision-timed impacts (rock thuds, cracks, fence timber snaps, concrete barrier slams!)
    impacts = imp_data["impacts"]
    # Keep top 2,600 impacts so synthesis stays crisp and fast (<3 s)
    if len(impacts) > 2600:
        impacts = sorted(impacts, key=lambda e: -e["impulse"])[:2600]
        impacts.sort(key=lambda e: e["t"])

    for e in impacts:
        t0 = float(e["t"])
        if t0 >= dur:
            continue
        pos = np.array(e["pos"], dtype=np.float64)
        kind = e["kind"]
        mass = float(e["mass"])
        imp = float(e["impulse"])

        cname, cpos, cright = cam_for_t(t0)
        dvec = pos - cpos
        dist = max(float(np.linalg.norm(dvec)), 4.0)
        # Subtle real acoustic delay (capped at 0.14 s so telephoto cuts still feel punchy & synced!)
        delay = min(dist / 343.0, 0.14)
        t_arr = t0 + delay
        i0 = int(round(t_arr * SR))
        if i0 >= n_samp - 16:
            continue

        pan = float(np.clip(np.dot(dvec / dist, cright) * 0.85, -0.85, 0.85))
        g_l = math.sqrt(0.5 * (1.0 - pan))
        g_r = math.sqrt(0.5 * (1.0 + pan))
        att = (24.0 / (dist + 18.0)) ** 1.15
        amp = float(np.clip((imp / 4200.0) ** 0.52, 0.03, 1.35)) * att

        if kind.startswith("fence_"):
            # Sharp dry alpine timber snap + woody clatter
            dur_s = 0.24
            m = min(int(dur_s * SR), n_samp - i0)
            tt = np.arange(m, dtype=np.float64) / SR
            snap = rng.standard_normal(m) * np.exp(-tt * 42.0)
            wood_modes = (np.sin(2 * math.pi * 410.0 * tt) * np.exp(-tt * 28.0)
                        + 0.7 * np.sin(2 * math.pi * 890.0 * tt) * np.exp(-tt * 36.0)
                        + 0.4 * np.sin(2 * math.pi * 1650.0 * tt) * np.exp(-tt * 55.0))
            sig = (0.55 * snap + 0.45 * wood_modes) * amp * 1.45
        elif kind == "jersey_barrier":
            # Heavy resonant precast concrete crunch + deep sub-thud
            dur_s = 0.55
            m = min(int(dur_s * SR), n_samp - i0)
            tt = np.arange(m, dtype=np.float64) / SR
            thud = np.sin(2 * math.pi * (46.0 + 38.0 * np.exp(-tt * 22.0)) * tt) * np.exp(-tt * 8.5)
            crunch = rng.standard_normal(m) * np.exp(-tt * 19.0)
            conc_ring = np.sin(2 * math.pi * 240.0 * tt) * np.exp(-tt * 16.0) * 0.35
            sig = (0.58 * thud + 0.32 * crunch + 0.22 * conc_ring) * amp * 1.65
        else:
            # Rock / boulder / cobble impact: mass scales pitch & decay!
            m_norm = float(np.clip(math.log10(max(mass, 4.0)) / 3.7, 0.15, 1.0))
            dur_s = 0.14 + 0.42 * m_norm
            m = min(int(dur_s * SR), n_samp - i0)
            tt = np.arange(m, dtype=np.float64) / SR
            f_sub = 95.0 - 62.0 * m_norm + float(rng.uniform(-6.0, 6.0))
            f_clack = 1800.0 - 1150.0 * m_norm + float(rng.uniform(-140.0, 140.0))
            sub = np.sin(2 * math.pi * (f_sub + 45.0 * np.exp(-tt * 28.0)) * tt) * np.exp(-tt * (14.0 - 7.5 * m_norm))
            crack = rng.standard_normal(m) * np.exp(-tt * (48.0 - 24.0 * m_norm))
            ring = np.sin(2 * math.pi * f_clack * tt) * np.exp(-tt * 55.0) * (1.1 - 0.6 * m_norm)
            sig = (0.62 * m_norm * sub + 0.38 * crack + 0.24 * ring) * amp

        L[i0:i0 + m] += sig * g_l
        R[i0:i0 + m] += sig * g_r

    # Gentle canyon early-reflection slapback (~95 ms & ~185 ms) for real alpine valley acoustics!
    for d_ms, gain in ((95, 0.20), (185, 0.12)):
        ds = int(SR * d_ms / 1000.0)
        if ds < n_samp:
            L[ds:] += lowpass_1pole(R[:-ds].astype(np.float32), 1400.0) * gain
            R[ds:] += lowpass_1pole(L[:-ds].astype(np.float32), 1400.0) * gain

    # Subtle fade-in (0.15 s) and fade-out (0.45 s) + warm soft-clip mastering limiter
    fi = int(0.15 * SR)
    fo = int(0.45 * SR)
    L[:fi] *= np.linspace(0.0, 1.0, fi)
    R[:fi] *= np.linspace(0.0, 1.0, fi)
    L[-fo:] *= np.linspace(1.0, 0.0, fo)
    R[-fo:] *= np.linspace(1.0, 0.0, fo)

    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-6)
    drive = 1.35 / peak
    L_out = np.tanh(L * drive) * 0.92
    R_out = np.tanh(R * drive) * 0.92

    stereo = np.stack([L_out, R_out], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(OUT_WAV), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"Wrote {OUT_WAV} ({dur:.2f} s, 48 kHz stereo, {len(impacts)} impacts mixed)")


if __name__ == "__main__":
    main()
