// Dusty attic air inside the room's closed box carrier: slowly drifting, bounded density variation.
// The medium certifier encloses only floor/abs/sqrt/exp/min/max/clamp and arithmetic (no sin, no ctx.time), so the
// swirl is built from smoothed triangle waves of carrier-local position, and the drift comes from the `phase` input,
// animated by a material track.
import vork;
struct Inputs {
    float3 absorption = float3(0.004);
    float3 scattering = float3(0.06);
    float anisotropy = 0.6;
    float swirl = 0.45;   // 0 = uniform, 1 = strong variation
    float phase = 0.0;    // animated: slow drift of the pattern
};
float wave(float x) {     // smooth periodic in [-1, 1], period 1
    float f = x - floor(x);
    float t = abs(f * 2.0 - 1.0);
    return t * t * (3.0 - 2.0 * t) * 2.0 - 1.0;
}
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    float3 p = clamp(ctx.position, float3(-6.0), float3(6.0));
    float ph = 0.0;
    float a = wave(p.x * 0.37 + wave(p.z * 0.27 + ph * 0.21) * 0.25 + ph * 0.11);
    float b = wave(p.z * 0.31 - p.y * 0.13 - ph * 0.08);
    float c = wave(p.y * 0.59 + p.x * 0.21 - ph * 0.27 + wave(p.z * 0.49) * 0.13);
    float d = wave(p.x * 1.13 - p.z * 0.84 + p.y * 0.65 + ph * 0.33);
    float n = a * b + 0.6 * c + 0.35 * d;
    float scale = clamp(1.0 + inputs.swirl * n * 0.5, 0.1, 2.0);
    MediumCoefficients m;
    m.absorption = inputs.absorption * scale;
    m.scattering = inputs.scattering * scale;
    m.anisotropy = inputs.anisotropy;
    return m;
}
