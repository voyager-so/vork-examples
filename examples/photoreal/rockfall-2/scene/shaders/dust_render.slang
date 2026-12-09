// Volumetric alpine rockfall dust shader reading the published sim/smoke FloatGrid take (v4.3c).
// Preserves Shot 2's rich golden sunlit impact puffs on the mid-slope fence (`w.x < 10`),
// while carving sharp high-contrast billowing plumes & clear-air pockets over the highway
// (`w.x > 10`) so long-lens road-shot dust has shape and contrast — never a pale flat veil!
import std.grid;

struct Inputs {
    FloatGrid density;
    float extinction = 0.026;     // per metre per unit density (set extinction_majorant = extinction * cap!)
    float cap = 3.0;
    float anisotropy = 0.28;      // golden sunlit rims without chalky forward white-out
};

float billow(float3 p) {
    float a = sin(p.x * 1.1 + 1.7 * sin(p.z * 0.7 + p.y * 0.9))
            * cos(p.y * 1.3 + 1.3 * sin(p.x * 0.8 - p.z * 0.4));
    float b = sin(p.z * 1.2 + 1.5 * sin(p.y * 0.6 + p.x * 0.5))
            * cos(p.x * 0.9 - p.y * 0.7 + 1.1 * sin(p.z * 0.9));
    return 0.5 + 0.25 * (a + b);
}

MediumCoefficients medium(MediumContext ctx, Inputs i) {
    float d_raw = max(sample_grid(i.density, ctx.position), 0.0);
    if (d_raw < 0.03) {
        MediumCoefficients empty = {};
        return empty;
    }

    float3 w = ctx.world_position;
    float t = ctx.time;
    float b_macro = billow(w * 0.24 + float3(0.06 * t, -0.10 * t, 0.12 * t));
    float b_med   = billow(w * 0.85 + float3(-0.16 * t, -0.22 * t, 0.18 * t) + b_macro * 2.0 + 7.0);
    float b_fine  = billow(w * 2.60 + float3(0.28 * t, -0.36 * t, -0.24 * t) + 19.0);

    float lobe = smoothstep(0.24, 0.78, b_macro * 0.62 + b_med * 0.38);
    float detail = saturate(0.60 * lobe + 0.26 * smoothstep(0.26, 0.80, b_med) + 0.14 * b_fine);

    // Blend smoothly from rich fence-shot puffs (w.x < 9) to sharply carved highway plumes (w.x > 13)
    float on_road = smoothstep(8.5, 13.5, w.x);
    float puff_pow = lerp(1.15, 2.05, on_road);
    float erode_k  = lerp(0.18, 0.50, on_road);
    float gain_k   = lerp(1.95, 2.70, on_road);

    float d = max(d_raw * (gain_k * pow(detail, puff_pow)) - erode_k * (1.0 - detail), 0.0);
    // Open crisp clear-air rock gaps high above the highway where long -Z sightlines stack fog
    float road_high = smoothstep(3.2, 11.0, w.y) * on_road;
    d = max(d * lerp(1.0, 0.64, road_high) - road_high * 0.30 * (1.0 - lobe), 0.0);

    // Keep foreground asphalt crisp
    float low_clear = smoothstep(-0.3, 1.3, w.y);
    d *= lerp(0.48, 1.0, low_clear);
    // Smooth carrier box wall fade
    float3 e = 1.0 - abs(ctx.position);
    d *= smoothstep(0.0, 0.24, min(e.x, e.z)) * smoothstep(0.0, 0.22, e.y);
    d = min(d, i.cap);

    MediumCoefficients m = {};
    // Warm sunlit crushed-granite dust on slope & rich shadowed smoky bellies on highway
    float3 scat = lerp(float3(0.68, 0.62, 0.53), float3(0.50, 0.45, 0.39), on_road);
    float3 absp = lerp(float3(0.26, 0.29, 0.33), float3(0.46, 0.49, 0.54), on_road);
    m.scattering = scat * (i.extinction * d);
    m.absorption = absp * (i.extinction * d);
    m.anisotropy = i.anisotropy;
    return m;
}
