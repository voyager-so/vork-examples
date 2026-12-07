import vork;

// Soft out-of-focus metropolitan night skyline shader (continuous architectural office strips,
// subtle concrete/glass facade bands, and warm/cool street-level city glow — NO isolated star dots).
struct Inputs {
    float3 wall_color = float3(0.014, 0.019, 0.032);
    float floor_freq = 24.0;
    float bay_freq = 12.0;
    float lit_floor_prob = 0.42;
    float lum = 0.55;
};

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hash11(uint n) {
    return float(hash_u32(n)) * (1.0 / 4294967296.0);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    // Soft atmospheric metropolitan depth gradient: gentle warm-slate horizon glow near base, deep midnight navy above
    float h_grad = saturate(ctx.POSITION.y / 1.35);
    float3 base_col = lerp(inputs.wall_color * float3(1.4, 1.35, 1.3), inputs.wall_color * 0.55, h_grad);

    Closure c = {};
    c.base_color = base_col;
    c.specular_roughness = 0.65;
    c.coat_weight = 0.12;
    c.coat_roughness = 0.38;

    float3 ln = world_normal_to_object(ctx, ctx.true_normal);
    if (abs(ln.z) > 0.65 && ctx.POSITION.y > 0.05) {
        // Subtle horizon ambient street-haze glow along lower third of distant towers
        float horizon_glow = (1.0 - smoothstep(0.05, 0.42, ctx.POSITION.y)) * 0.14 * inputs.lum;
        float3 emit_col = float3(0.42, 0.54, 0.72);
        float emit_lum = horizon_glow;

        // Continuous soft-edged horizontal office floor ribbons
        float y_fl = ctx.POSITION.y * inputs.floor_freq;
        int fl_id = int(floor(y_fl));
        float fl_v = frac(y_fl);

        int bldg_id = int(floor(ctx.POSITION.x * 1.9));
        float x_suite = ctx.POSITION.x * (inputs.bay_freq * 0.28);
        int suite_id = int(floor(x_suite));
        float bay_u = frac(ctx.POSITION.x * inputs.bay_freq);

        float soft_v = smoothstep(0.24, 0.40, fl_v) * smoothstep(0.76, 0.60, fl_v);
        float soft_u = smoothstep(0.08, 0.24, bay_u) * smoothstep(0.92, 0.76, bay_u);
        float win_mask = soft_v * soft_u;

        if (win_mask > 0.01) {
            uint fh = hash_u32(uint(bldg_id) * 1973u + uint(fl_id) * 668265263u + uint(suite_id) * 374761393u + 17u);
            float r = float(fh) * (1.0 / 4294967296.0);
            if (r < inputs.lit_floor_prob) {
                float temp = hash11(fh + 11u);
                float3 warm = float3(1.0, 0.74, 0.44);
                float3 cool = float3(0.56, 0.78, 1.0);
                float3 tint = lerp(warm, cool, smoothstep(0.32, 0.72, temp));
                float bright = lerp(0.35, 1.05, hash11(fh + 29u)) * lerp(1.10, 0.42, h_grad);
                float w_lum = inputs.lum * bright * win_mask;
                emit_col = (emit_col * emit_lum + tint * w_lum) / max(emit_lum + w_lum, 1e-4);
                emit_lum += w_lum;
            }
        }

        if (emit_lum > 0.001) {
            c.emission_color = emit_col;
            c.emission_luminance = emit_lum;
        }
    }

    return c;
}
