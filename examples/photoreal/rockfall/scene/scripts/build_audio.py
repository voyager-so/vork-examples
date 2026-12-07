#!/usr/bin/env python3
"""Synthesize a cinematic 48 kHz stereo collision-timed soundtrack for `rockfall`.

Reads exact collision impulses and kinetic-energy curves from `work/impacts_*.json`
and active camera positions/cuts from `play.json`, generating:
- High-alpine mountain wind & valley air bed (perspective-shifted per camera cut)
- Continuous scree/gravel avalanche roar modulated by live kinetic energy & camera distance
- Mass- & impulse-scaled granite boulder slams (sub-bass thud + mid crunch + alpine slapback echo)
- Sharp stone-on-stone clacks for small & medium irregular rocks
- Authentic hollow wooden split-rail fence cracks & timber clatter timed to exact fence impacts
- Heavy damped concrete Jersey barrier thuds & asphalt scrape
- Camera-relative stereo panning, inverse-distance attenuation, air low-pass filtering,
  and subtle speed-of-sound delay for across-valley shots!
"""
import json
import math
import sys
import wave
from pathlib import Path
import numpy as np

SR = 48000


def one_pole_lp(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Fast vectorized single-pole low-pass filter via FFT (exact, zero phase jitter)."""
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    H = 1.0 / np.sqrt(1.0 + (freqs / max(cutoff_hz, 20.0)) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * H, n=n).astype(np.float32)


def bandpass_fft(x: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    H = (1.0 / np.sqrt(1.0 + (f_lo / np.maximum(freqs, 1.0)) ** 4)) * (1.0 / np.sqrt(1.0 + (freqs / max(f_hi, 20.0)) ** 4))
    H[0] = 0.0
    return np.fft.irfft(np.fft.rfft(x) * H, n=n).astype(np.float32)


def active_camera_frame(t: float, cameras: dict, cuts: list):
    """Return (cam_pos, cam_right) at time t."""
    active = cuts[0][1]
    for ct, cname in cuts:
        if t >= ct:
            active = cname
    c = cameras[active]
    pos = np.array(c["pos"], dtype=np.float64)
    tgt = np.array(c["tgt"], dtype=np.float64)
    fwd = tgt - pos
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= max(np.linalg.norm(right), 1e-9)
    return pos, right, active


def synth_audio(impacts_json: Path, play_json: Path, out_wav: Path, duration: float = None):
    rng = np.random.default_rng(777)
    data = json.loads(impacts_json.read_text())
    scene = json.loads(play_json.read_text())
    if duration is None:
        duration = float(scene.get("render", {}).get("duration", 12.0))

    # Parse camera positions & cut times from play.json
    cameras = {}
    for n in scene.get("nodes", []):
        if n.get("type") == "camera":
            cameras[n["name"]] = {"pos": n["translation"], "tgt": n.get("target", [0, 0, 0])}
    cuts = [(0.0, scene.get("render", {}).get("camera", "cam_wide"))]
    for layer in scene.get("animation", []):
        for tr in layer.get("tracks", []):
            if tr.get("path") == ["render", "camera"]:
                cuts = [(float(k[0]), str(k[1])) for k in tr["keys"]]

    nsamp = int(round(duration * SR))
    buf_l = np.zeros(nsamp, dtype=np.float64)
    buf_r = np.zeros(nsamp, dtype=np.float64)
    t_axis = np.arange(nsamp, dtype=np.float64) / SR

    # 1. Cold alpine mountain wind ambience (gentle breathing stereo bed)
    w_l = bandpass_fft(rng.standard_normal(nsamp).astype(np.float32), 65.0, 420.0)
    w_r = bandpass_fft(rng.standard_normal(nsamp).astype(np.float32), 65.0, 420.0)
    w_hi = bandpass_fft(rng.standard_normal(nsamp).astype(np.float32), 450.0, 1400.0)
    gust = 0.65 + 0.35 * np.sin(2 * np.pi * 0.14 * t_axis + 0.4) * np.sin(2 * np.pi * 0.06 * t_axis + 1.1)
    # Slightly louder wind in across-valley wide shot (0..4.5s), calmer down on road
    wind_env = np.where(t_axis < 4.5, 0.042, np.where(t_axis < 14.5, 0.032, 0.022)) * gust
    buf_l += (w_l * 0.85 + w_hi * 0.12) * wind_env
    buf_r += (w_r * 0.85 + w_hi * 0.12) * wind_env

    # 2. Continuous scree/gravel cascade bed modulated by live kinetic energy & camera distance
    ke_list = data["ke_24fps"]
    ke_ts = np.array([k["t"] for k in ke_list], dtype=np.float64)
    ke_vals = np.array([k["ke"] for k in ke_list], dtype=np.float64)
    ke_cens = np.array([k["centroid"] for k in ke_list], dtype=np.float64)
    ke_interp = np.interp(t_axis, ke_ts, ke_vals)
    # Smooth envelope over ~0.18 s
    ke_norm = np.tanh((ke_interp / max(np.percentile(ke_vals, 92), 5000.0)) * 1.4)

    # Camera-distance scaling for continuous cascade
    dist_env = np.ones(nsamp, dtype=np.float64)
    for fi in range(len(ke_ts)):
        t0 = ke_ts[fi]
        i0 = int(round(t0 * SR))
        i1 = min(nsamp, int(round((t0 + 1.0 / 24.0) * SR)))
        cpos, _, cname = active_camera_frame(t0, cameras, cuts)
        d = float(np.linalg.norm(ke_cens[fi] - cpos))
        # Closer cameras get dramatically stronger scree roar & ground rumble
        gain = 10.0 / (d + 8.0)
        if cname == "cam_wide":
            gain *= 1.6  # Valley acoustics still carry massive avalanche roar!
        dist_env[i0:i1] = gain

    roar_lo = bandpass_fft(rng.standard_normal(nsamp).astype(np.float32), 32.0, 180.0)
    roar_mid = bandpass_fft(rng.standard_normal(nsamp).astype(np.float32), 220.0, 1800.0)
    roar_gravel = bandpass_fft(rng.standard_normal(nsamp).astype(np.float32), 1800.0, 5200.0)
    # Subtle stereo width via tiny decorrelation
    roar_mid_r = np.roll(roar_mid, 140)
    roar_grv_r = np.roll(roar_gravel, 85)
    # Attenuate high gravel hiss in distant wide shot
    hi_air = np.where(t_axis < 4.5, 0.25, 0.85)
    casc_gain = (ke_norm ** 0.72) * dist_env * 0.24
    buf_l += (roar_lo * 1.35 + roar_mid * 0.65 + roar_gravel * 0.22 * hi_air) * casc_gain
    buf_r += (roar_lo * 1.35 + roar_mid_r * 0.65 + roar_grv_r * 0.22 * hi_air) * casc_gain

    # 3. Sample-accurate collision impacts!
    impacts = data["impacts"]
    print(f"Synthesizing {len(impacts)} collision events...")

    for ev in impacts:
        t_ev = float(ev["t"])
        if t_ev < 0.02 or t_ev >= duration - 0.05:
            continue
        pos = np.array(ev["pos"], dtype=np.float64)
        kind = ev["kind"]
        mass = float(ev["mass"])
        dv = float(ev["dv"])
        impulse = float(ev["impulse"])

        cpos, cright, cname = active_camera_frame(t_ev, cameras, cuts)
        rel = pos - cpos
        dist = float(np.linalg.norm(rel))
        # Subtle speed-of-sound delay (clamped to <=0.14s so visuals still feel tight & punchy!)
        t_arr = t_ev + min(0.14, dist / 343.0 * 0.45)
        s0 = int(round(t_arr * SR))
        if s0 >= nsamp - 64:
            continue

        # Stereo pan from camera right vector
        pan = float(np.clip(np.dot(rel / max(dist, 1e-6), cright) * 0.85, -0.92, 0.92))
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))

        # Distance attenuation (tuned per camera scale so wide shots still feel weighty)
        ref_d = 38.0 if cname == "cam_wide" else 11.0
        atten = ref_d / (dist + ref_d * 0.55)

        if kind.startswith("fence_"):
            # Crisp weathered wooden timber snap / hollow clack!
            amp = min(1.0, (impulse / 65.0) ** 0.65) * atten * 0.58
            if amp < 0.015:
                continue
            dur_s = 0.28
            n = min(int(dur_s * SR), nsamp - s0)
            tt = np.arange(n, dtype=np.float64) / SR
            f0 = 210.0 + rng.uniform(-35, 55)
            # Woody resonant modes + crisp splinter burst
            wood_modes = (
                0.55 * np.sin(2 * np.pi * f0 * tt) * np.exp(-tt * 28.0)
                + 0.35 * np.sin(2 * np.pi * (f0 * 2.75) * tt + 0.5) * np.exp(-tt * 42.0)
                + 0.25 * np.sin(2 * np.pi * (f0 * 5.8) * tt + 1.2) * np.exp(-tt * 65.0)
            )
            crack = rng.standard_normal(n) * np.exp(-tt * 95.0)
            sig = (wood_modes * 0.75 + crack * 0.65) * amp
            buf_l[s0:s0 + n] += sig * gl
            buf_r[s0:s0 + n] += sig * gr

        elif kind == "jersey_barrier":
            # Massive concrete Jersey barrier slam & dull precast resonance + asphalt scrape!
            amp = min(1.15, (impulse / 1800.0) ** 0.55) * atten * 0.82
            if amp < 0.02:
                continue
            dur_s = 0.65
            n = min(int(dur_s * SR), nsamp - s0)
            tt = np.arange(n, dtype=np.float64) / SR
            thud = (
                0.75 * np.sin(2 * np.pi * (58.0 * np.exp(-tt * 2.5) + 32.0) * tt) * np.exp(-tt * 9.0)
                + 0.40 * np.sin(2 * np.pi * 145.0 * tt) * np.exp(-tt * 22.0)
            )
            scrape = bandpass_fft((rng.standard_normal(n) * np.exp(-tt * 7.5)).astype(np.float32), 180.0, 1400.0)
            sig = (thud * 0.85 + scrape * 0.45) * amp
            buf_l[s0:s0 + n] += sig * gl
            buf_r[s0:s0 + n] += sig * gr

        else:
            # Irregular granite boulder / cairn stone impact!
            # Scale pitch inversely with boulder mass^(1/3) so giant boulders boom & small cobbles clack!
            size_m = max(0.22, (mass / 2650.0) ** (1.0 / 3.0))
            amp = min(1.1, (impulse / 420.0) ** 0.52) * atten * (0.48 if mass > 400 else 0.30)
            if amp < 0.012:
                continue
            dur_s = min(0.75, 0.16 + 0.35 * size_m)
            n = min(int(dur_s * SR), nsamp - s0)
            tt = np.arange(n, dtype=np.float64) / SR

            # Deep ground thud (stronger for heavy boulders)
            f_sub = np.clip(78.0 / (size_m ** 0.65), 34.0, 140.0)
            thud = np.sin(2 * np.pi * (f_sub * np.exp(-tt * 4.0) + 26.0) * tt) * np.exp(-tt * (7.0 + 6.0 / size_m))
            # Sharp rocky crunch / granite clack transient
            f_clack = np.clip(950.0 / (size_m ** 0.75), 320.0, 2600.0)
            clack_raw = rng.standard_normal(n).astype(np.float32) * np.exp(-tt * (22.0 + 35.0 / size_m))
            clack = bandpass_fft(clack_raw, f_clack * 0.45, min(6500.0, f_clack * 2.4))
            # Air low-pass attenuation for distant impacts
            air_w = 1.0 / (1.0 + dist / 45.0)
            w_sub = np.clip(mass / 600.0, 0.15, 1.0)
            sig = (thud * w_sub * 0.85 + clack * (0.35 + 0.55 * air_w)) * amp

            buf_l[s0:s0 + n] += sig * gl
            buf_r[s0:s0 + n] += sig * gr

            # Alpine valley cliff slapback echo for major impacts (155 ms delay, inverted gentle pan)
            if amp > 0.16:
                d_echo = int(round((0.155 + rng.uniform(-0.02, 0.03)) * SR))
                if s0 + d_echo < nsamp - 64:
                    ne = min(n, nsamp - (s0 + d_echo))
                    echo_sig = one_pole_lp(sig[:ne].astype(np.float32), 680.0) * 0.24
                    buf_l[s0 + d_echo:s0 + d_echo + ne] += echo_sig * gr
                    buf_r[s0 + d_echo:s0 + d_echo + ne] += echo_sig * gl

    # Subtle 40 ms fade-in at t=0 and 250 ms smooth fade-out at end
    fin = int(0.04 * SR)
    fout = int(0.25 * SR)
    buf_l[:fin] *= np.linspace(0.0, 1.0, fin)
    buf_r[:fin] *= np.linspace(0.0, 1.0, fin)
    buf_l[-fout:] *= np.linspace(1.0, 0.0, fout)
    buf_r[-fout:] *= np.linspace(1.0, 0.0, fout)

    # Gentle soft-knee mastering limiter & normalize to -1.2 dBFS (0.87) with strong punchy dynamics
    stereo = np.stack([buf_l, buf_r], axis=1)
    p99 = float(np.percentile(np.abs(stereo), 99.7))
    if p99 > 1e-6:
        stereo = stereo / (p99 * 1.15)
    stereo = np.tanh(stereo) * 0.87

    # Print per-second RMS profile so we can verify exact impact alignment
    print("Per-second RMS dBFS:")
    for sec in range(int(math.ceil(duration))):
        seg = stereo[sec * SR : min(nsamp, (sec + 1) * SR)]
        r = float(np.sqrt(np.mean(seg ** 2)))
        db = 20.0 * math.log10(max(r, 1e-6))
        bar = "#" * max(1, int((db + 45.0) * 0.8))
        print(f"  {sec:2d}-{sec+1:2d}s: {db:6.1f} dBFS  {bar}")

    # Write 48 kHz 16-bit stereo PCM WAV
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    rms = float(np.sqrt(np.mean(stereo ** 2)))
    print(f"OK wrote {out_wav} ({duration:.1f}s, 48kHz stereo, peak={np.max(np.abs(stereo)):.3f}, rms={rms:.3f})")


if __name__ == "__main__":
    synth_audio(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
