#!/usr/bin/env python3
"""Attach a fast, loop-free, impact-driven bounded volumetric alpine dust carrier to `play.json`.

Uses exact real high-impulse boulder/fence/barrier impact coordinates & timestamps from
`work/impacts_v2.json` in a provably bounded, zero-loop Slang medium shader with tight
`extinction_majorant` so `std/path` renders sunlit dust clouds fast and cleanly.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

BOX_CENTER = (9.5, 5.8, 0.0)
BOX_SIZE = (28.0, 14.0, 18.0)


def select_bursts(impacts_json: Path, max_bursts: int = 16):
    data = json.loads(impacts_json.read_text())
    cx, cy, cz = BOX_CENTER
    sx, sy, sz = BOX_SIZE
    x0, x1 = cx - sx * 0.5 + 1.0, cx + sx * 0.5 - 1.0
    y0, y1 = cy - sy * 0.5 + 0.2, cy + sy * 0.5 - 1.5
    z0, z1 = cz - sz * 0.5 + 1.0, cz + sz * 0.5 - 1.0

    cands = []
    for e in data["impacts"]:
        x, y, z = e["pos"]
        t = e["t"]
        if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1 and 3.6 <= t <= 9.2:
            boost = 2.8 if e["kind"].startswith("fence_") or e["kind"] == "jersey_barrier" else 1.0
            cands.append((e["impulse"] * boost, e))
    cands.sort(key=lambda pair: -pair[0])

    chosen = []
    for _, e in cands:
        if len(chosen) >= max_bursts:
            break
        x, y, z = e["pos"]
        t = e["t"]
        if any(abs(t - c["t"]) < 0.35 and ((x - c["pos"][0]) ** 2 + (y - c["pos"][1]) ** 2 + (z - c["pos"][2]) ** 2) ** 0.5 < 2.6 for c in chosen):
            continue
        chosen.append(e)
    chosen.sort(key=lambda e: e["t"])
    return chosen


def write_shader(bursts):
    calls = []
    for e in bursts:
        x, y, z = e["pos"]
        t = e["t"]
        imp = float(e["impulse"])
        r0 = float(np.clip(0.95 + 0.26 * np.log1p(imp / 500.0), 0.95, 1.80))
        strength = float(np.clip(0.11 + 0.06 * np.log1p(imp / 600.0), 0.11, 0.24))
        life = float(np.clip(1.9 + 0.42 * np.log1p(imp / 600.0), 1.9, 3.0))
        calls.append(f"    sum_d += puff(wp, t, float4({x:.3f}, {y + 0.30:.3f}, {z:.3f}, {t:.3f}), float3({r0:.3f}, {strength:.3f}, {life:.3f}));")

    slang = f"""// Loop-free, provably bounded impact-timed alpine rockfall dust plumes.
import vork;

struct Inputs {{
    float density_scale = 0.44;
    float3 dust_albedo = float3(0.78, 0.76, 0.72);
    float anisotropy = 0.48;
}};

float puff(float3 wp, float t, float4 pt, float3 pr) {{
    float age = t - pt.w;
    float active = step(0.0, age) * step(age, pr.z);
    float a = max(age, 0.0);
    float expand = pr.x + a * 1.20;
    float3 drift = float3(a * 0.90, min(a * 0.72, 1.85) - 0.05 * a * a, a * 0.22);
    float3 dp = wp - (pt.xyz + drift);
    float u = saturate(length(dp) / expand);
    float radial = (1.0 - u * u);
    radial = radial * radial;
    float rise = smoothstep(0.0, 0.22, a);
    float fade = 1.0 - smoothstep(0.28 * pr.z, pr.z, a);
    return active * pr.y * radial * rise * fade;
}}

// Fast loop-free 3-octave billowing turbulence in world metres
float billow_turb(float3 p, float t) {{
    float3 q = p - float3(t * 0.55, t * 0.34, t * 0.18);
    float o1 = sin(q.x * 0.85 + sin(q.z * 0.72)) * cos(q.y * 0.92 + cos(q.x * 0.61));
    float o2 = sin(q.z * 1.95 - q.y * 1.55 + o1 * 1.4) * cos(q.x * 1.80 + q.z * 1.25);
    float o3 = sin(q.x * 3.70 + q.y * 3.30 - q.z * 2.90 + o2 * 1.1);
    return 0.5 + 0.28 * o1 + 0.14 * o2 + 0.08 * o3;
}}

MediumCoefficients medium(MediumContext c, Inputs i) {{
    float3 wp = c.world_position;
    float t = c.time;

    float sum_d = 0.0;
{chr(10).join(calls)}

    float turb = billow_turb(wp, t);
    float shaped = smoothstep(0.30, 0.78, turb);
    float d = min(sum_d * shaped * i.density_scale, 0.20);

    MediumCoefficients m = {{}};
    m.scattering = d * i.dust_albedo;
    m.absorption = d * (float3(1.0) - i.dust_albedo) * 0.50;
    m.anisotropy = i.anisotropy;
    return m;
}}
"""
    (ROOT / "shaders" / "alpine_dust_plumes.slang").write_text(slang)


def main():
    bursts = select_bursts(ROOT / "work" / "impacts_v2.json", max_bursts=16)
    print(f"Selected {len(bursts)} real impact dust plumes (t={bursts[0]['t']:.2f}..{bursts[-1]['t']:.2f}s)")
    write_shader(bursts)

    play_p = ROOT / "play.json"
    scene = json.loads(play_p.read_text())

    scene.setdefault("programs", {})["alpine_dust_plumes"] = {"file": "shaders/alpine_dust_plumes.slang"}
    scene["materials"]["alpine_dust_plumes_mat"] = {
        "program": "alpine_dust_plumes",
        "extinction_majorant": 0.22,
        "inputs": {
            "density_scale": 0.44,
            "dust_albedo": [0.78, 0.76, 0.72],
            "anisotropy": 0.48,
        },
    }
    scene["geometry"]["dust_carrier_box"] = {"std": "box", "size": list(BOX_SIZE)}
    scene["nodes"] = [n for n in scene["nodes"] if n.get("name") not in ("dust_volume", "dust_carrier")]
    scene["nodes"].append({
        "type": "mesh",
        "name": "dust_carrier",
        "geometry": "dust_carrier_box",
        "translation": list(BOX_CENTER),
        "materials": ["alpine_dust_plumes_mat"],
    })
    play_p.write_text(json.dumps(scene))
    print(f"OK attached loop-free impact dust carrier to {play_p}")


if __name__ == "__main__":
    main()
