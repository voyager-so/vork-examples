"""Synthesize realistic stereo hall audio synced to exact rigid-body fall timestamps from fall_events.npz."""
import json
import math
import pathlib
import sys
import wave
import numpy as np


def make_domino_click(sr, pitch_scale=1.0, wood_mode=False, heavy=False, rng=None):
    """Synthesize a crisp physical domino click (acrylic/lacquered wood tile + concrete slap)."""
    dur = 0.042 if heavy else 0.026
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr

    # Short broadband impact transient (0.8 ms)
    noise = rng.standard_normal(n).astype(np.float32)
    trans = noise * np.exp(-t / 0.00075) * 0.65

    if wood_mode:
        # Hollow oak timber staircase knock
        f1, f2, f3 = 680.0 * pitch_scale, 1420.0 * pitch_scale, 3100.0 * pitch_scale
        body = (
            0.55 * np.sin(2.0 * np.pi * f1 * t) * np.exp(-t / 0.011)
            + 0.45 * np.sin(2.0 * np.pi * f2 * t) * np.exp(-t / 0.007)
            + 0.35 * np.sin(2.0 * np.pi * f3 * t) * np.exp(-t / 0.004)
        )
    else:
        # Crisp lacquered acrylic/wood domino clack
        f1, f2, f3 = 2350.0 * pitch_scale, 4150.0 * pitch_scale, 6900.0 * pitch_scale
        body = (
            0.48 * np.sin(2.0 * np.pi * f1 * t) * np.exp(-t / 0.0055)
            + 0.42 * np.sin(2.0 * np.pi * f2 * t) * np.exp(-t / 0.0038)
            + 0.25 * np.sin(2.0 * np.pi * f3 * t) * np.exp(-t / 0.0022)
        )

    # Low-mid concrete floor slap
    f_low = (210.0 if heavy else 360.0) * (0.85 + 0.3 * (pitch_scale - 0.9))
    thump = (0.45 if heavy else 0.16) * np.sin(2.0 * np.pi * f_low * t) * np.exp(-t / (0.016 if heavy else 0.007))

    sig = trans + body + thump
    # Crisp 0.2ms attack ramp to prevent DC step
    atk = min(n, int(sr * 0.0002))
    if atk > 1:
        sig[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return sig


def make_hall_ir(sr, rt60=1.35, rng=None):
    """Synthesize a realistic stereo brick-and-concrete warehouse hall impulse response."""
    n = int(sr * 1.65)
    t = np.arange(n, dtype=np.float32) / sr
    ir_l = np.zeros(n, dtype=np.float32)
    ir_r = np.zeros(n, dtype=np.float32)

    # Distinct early reflections from concrete floor, brick walls, and high skylight roof
    early = [
        (0.012, 0.22, 0.18), (0.019, 0.16, 0.21), (0.029, 0.14, 0.11),
        (0.041, 0.10, 0.13), (0.056, 0.09, 0.07), (0.073, 0.07, 0.08),
    ]
    for delay_s, gl, gr in early:
        idx = int(delay_s * sr)
        if idx < n:
            ir_l[idx] += gl
            ir_r[idx] += gr

    # Diffuse late reverberation tail with natural air absorption (low-pass over time)
    tau = rt60 / 6.91
    env = np.exp(-t / tau) * (1.0 - np.exp(-t / 0.025))
    tail_l = rng.standard_normal(n).astype(np.float32) * env * 0.045
    tail_r = rng.standard_normal(n).astype(np.float32) * env * 0.045

    # Simple 1-pole low-pass filter to warm the concrete hall tail (~3.2 kHz rolloff)
    alpha = 0.28
    for arr in (tail_l, tail_r):
        y = 0.0
        for i in range(n):
            y += alpha * (arr[i] - y)
            arr[i] = y

    ir_l += tail_l
    ir_r += tail_r
    return ir_l, ir_r


def fft_convolve(x, h):
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    Y = np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft)
    return np.fft.irfft(Y, nfft)[:len(x)].astype(np.float32)


def synthesize_audio(fall_npz_path, meta_json_path, out_wav_path, total_duration=21.0, sr=48000):
    rng = np.random.default_rng(42)
    data = np.load(fall_npz_path)
    fall_t = data["fall_t"]
    peak_v = data["peak_v"]
    p0 = data["p0"]
    meta = json.loads(pathlib.Path(meta_json_path).read_text())

    # Map each body index to its group tag
    N = len(fall_t)
    tags = ["mural"] * N
    for k, (i0, i1, _) in meta["groups"].items():
        for i in range(i0, i1 + 1):
            tags[i] = k

    # Pre-bake a rich bank of 24 varied click grains per category (fast & organic!)
    bank_std = [make_domino_click(sr, pitch_scale=0.88 + 0.24 * (k / 23.0), wood_mode=False, heavy=False, rng=rng) for k in range(24)]
    bank_wood = [make_domino_click(sr, pitch_scale=0.90 + 0.22 * (k / 15.0), wood_mode=True, heavy=False, rng=rng) for k in range(16)]
    bank_heavy = [make_domino_click(sr, pitch_scale=0.84 + 0.30 * (k / 15.0), wood_mode=False, heavy=True, rng=rng) for k in range(16)]

    n_samples = int(math.ceil(total_duration * sr))
    dry_l = np.zeros(n_samples, dtype=np.float32)
    dry_r = np.zeros(n_samples, dtype=np.float32)

    # Mix every fallen domino's exact collision event!
    valid = np.where(fall_t >= 0.0)[0]
    for i in valid:
        t0 = float(fall_t[i])
        if t0 >= total_duration - 0.05:
            continue
        tag = tags[i]
        x = float(p0[i, 0])
        v = float(peak_v[i])

        # Stereo pan from world X ([-2.0, +2.0] -> [-0.82, +0.82]; note camera views flip left/right slightly, subtle natural spread)
        pan = max(-0.82, min(0.82, x / 2.2))
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))

        # Slight sub-16ms micro-jitter so sampled 4-tick bins never buzz artificially at 60 Hz!
        t_jit = max(0.0, t0 + float(rng.uniform(-0.007, 0.009)))
        s0 = int(t_jit * sr)

        if tag in ("staircase", "stair_top_lead", "stair_bridge_doms"):
            grain = bank_wood[int(rng.integers(0, len(bank_wood)))]
            amp = 0.62 * (0.8 + 0.4 * min(1.5, v))
            events = [(s0, grain, amp)]
        elif tag == "wall":
            # Heavy brick collapse: primary knock + 2-3 tumbling floor rebounds!
            g0 = bank_heavy[int(rng.integers(0, len(bank_heavy)))]
            amp = 0.55 * (0.7 + 0.5 * min(2.0, v))
            events = [(s0, g0, amp)]
            # Rebounds as bricks crash to concrete floor 90..380ms later
            for reb in range(2):
                dt_reb = float(rng.uniform(0.08, 0.34)) * (reb + 1) * 0.65
                grb = bank_heavy[int(rng.integers(0, len(bank_heavy)))]
                events.append((int((t_jit + dt_reb) * sr), grb, amp * (0.65 ** (reb + 1))))
        elif tag == "mural":
            # 12,032 dominoes: crisp individual clicks whose natural superposition creates the roaring wave!
            grain = bank_std[int(rng.integers(0, len(bank_std)))]
            # Scale slightly lower per tile so 120 simultaneous tiles roar warmly without hard-clipping
            amp = 0.14 * (0.75 + 0.5 * float(rng.random()))
            events = [(s0, grain, amp)]
        else:
            # Close-miked hero set pieces (spiral, racing lines, starburst, chevron)
            grain = bank_std[int(rng.integers(0, len(bank_std)))]
            amp = 0.44 * (0.8 + 0.4 * float(rng.random()))
            events = [(s0, grain, amp)]

        for pos, grn, a in events:
            end = min(n_samples, pos + len(grn))
            if pos >= 0 and end > pos:
                seg = grn[:end - pos] * a
                dry_l[pos:end] += seg * gl
                dry_r[pos:end] += seg * gr

    # Convolve with realistic brick-and-concrete hall IR!
    ir_l, ir_r = make_hall_ir(sr, rt60=1.35, rng=rng)
    wet_l = fft_convolve(dry_l, ir_l)
    wet_r = fft_convolve(dry_r, ir_r)

    # Blend dry + warm hall reverberation
    mix_l = dry_l * 0.78 + wet_l * 0.42
    mix_r = dry_r * 0.78 + wet_r * 0.42

    # Subtle natural industrial hall air ambience (-50 dBFS warm filtered room tone)
    air = rng.standard_normal(n_samples).astype(np.float32)
    # 2-pass low-pass for gentle hall air floor
    for _ in range(3):
        air = np.convolve(air, np.ones(16, dtype=np.float32) / 16.0, mode="same")
    air *= 0.0022 / (np.std(air) + 1e-8)
    mix_l += air
    mix_r += air * 0.92

    # Gentle soft-knee mastering limiter + normalize to -1.5 dBFS peak!
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    # Soft tanh saturation above 0.70 of peak so the 12,000-domino crescendo feels HUGE & warm
    scale = 1.65 / peak
    out_l = np.tanh(mix_l * scale) * 0.86
    out_r = np.tanh(mix_r * scale) * 0.86

    # Gentle 0.15s fade-in and 0.6s fade-out at movie ends
    fi = int(0.15 * sr)
    fo = int(0.60 * sr)
    out_l[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    out_r[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    out_l[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    out_r[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    # Write 16-bit 48 kHz stereo WAV
    stereo = np.stack([out_l, out_r], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(stereo ** 2))) + 1e-9)
    peak_db = 20.0 * math.log10(float(np.max(np.abs(stereo))) + 1e-9)
    print(f"Synthesized {out_wav_path}: {total_duration:.2f}s @ {sr}Hz stereo | {len(valid)}/{N} collision events | RMS={rms_db:.1f} dBFS, Peak={peak_db:.1f} dBFS")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: synth_audio.py fall_events.npz course_meta.json out.wav [duration]")
        sys.exit(1)
    dur = float(sys.argv[4]) if len(sys.argv) > 4 else 21.0
    synthesize_audio(sys.argv[1], sys.argv[2], sys.argv[3], total_duration=dur)
