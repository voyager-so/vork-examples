// Alley fog inside a closed box carrier: denser near the cobbles, thinning with height, with slow soft billows.
// The drift comes from the `phase` input (animated by a material track), so the billows move without ctx.time.
import vork;
struct Inputs {
    float3 scattering = float3(0.06, 0.065, 0.075);  // per metre at the ground
    float3 absorption = float3(0.004);
    float anisotropy = 0.7;
    float falloff = 0.16;      // per metre of height
    float floor_density = 0.06; // extra ground mist, per metre, decaying fast
    float billow = 0.45;       // 0 uniform .. 1 strong
    float phase = 0.0;
    float lamp_mist = 0.0;     // extra drizzle mist hanging round the lamp, per metre at the lantern
};
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    float3 p = clamp(ctx.world_position, float3(-4.0, -1.0, -40.0), float3(4.0, 14.0, 12.0));
    float ph = clamp(inputs.phase, -100.0, 100.0);
    float y = max(p.y, 0.0);
    float a = clamp(sin(p.x * 1.7 + p.z * 0.45 + ph * 0.6) * cos(p.z * 0.83 - p.y * 0.9 + ph * 0.35), -1.0, 1.0);
    float b = clamp(sin(p.z * 1.9 + p.y * 1.3 - ph * 0.8), -1.0, 1.0) * 0.5 + clamp(sin(p.x * 3.1 - p.z * 2.3 + p.y * 1.7 + ph), -1.0, 1.0) * 0.25;
    float n = clamp(1.0 + inputs.billow * (a * 0.7 + b), 0.2, 2.0);
    float d = exp(-inputs.falloff * y) * n;
    float g = inputs.floor_density * exp(-y * 3.0) * clamp(1.0 + 0.6 * b, 0.3, 1.8);
    float lx = p.x + 1.0; float ly = (p.y - 3.2) * 0.55; float lz = p.z + 3.0;
    float lw = clamp(1.0 - (lx * lx + ly * ly + lz * lz) * 0.16, 0.0, 1.0);   // soft ball ~2.5 m across (a bounded polynomial rather than exp(-r^2))
    float lm = clamp(inputs.lamp_mist, 0.0, 1.0) * lw * lw * clamp(0.75 + 0.35 * a, 0.3, 1.5);
    g = g + lm;
    MediumCoefficients m;
    m.scattering = inputs.scattering * d + float3(g);
    m.absorption = inputs.absorption * d;
    m.anisotropy = inputs.anisotropy;
    return m;
}
