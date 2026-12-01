// Dust stirred up in the sunlit column: a box carrier aligned with the beam (local z along the beam), density
// falling smoothly to zero before the box faces so no carrier edge shows, with a bounded streaky modulation.
import vork;
struct Inputs {
    float3 absorption = float3(0.004);
    float3 scattering = float3(0.05);
    float anisotropy = 0.65;
    float radius = 0.7;     // metres from the axis where density reaches zero
    float half_len = 3.0;   // half the box length along local z
};
float wave(float x) { float f = x - floor(x); float t = abs(f * 2.0 - 1.0); return t * t * (3.0 - 2.0 * t) * 2.0 - 1.0; }
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    float3 p = clamp(ctx.position, float3(-4.0), float3(4.0));
    float r = sqrt(max(abs(p.x) * abs(p.x) + abs(p.y) * abs(p.y), 0.0));
    float u = clamp(1.0 - r / clamp(inputs.radius, 0.1, 2.0), 0.0, 1.0);
    float e = clamp((clamp(inputs.half_len, 0.5, 4.0) - abs(p.z)) / 0.5, 0.0, 1.0);
    float n = 0.65 * wave(p.x * 1.7 + p.z * 0.23 + wave(p.y * 1.3) * 0.3) + 0.35 * wave(p.y * 2.9 - p.z * 0.41 + p.x * 0.7);
    float scale = u * u * (3.0 - 2.0 * u) * e * e * (3.0 - 2.0 * e) * clamp(1.0 + 0.45 * n, 0.2, 1.6);
    MediumCoefficients m;
    m.absorption = inputs.absorption * scale;
    m.scattering = inputs.scattering * scale;
    m.anisotropy = inputs.anisotropy;
    return m;
}
