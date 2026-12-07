// Precast weathered concrete Jersey barrier with alpine road grime and subtle top reflector tabs.
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image conc_diff;
    Image conc_rough;
    Image conc_nor;
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 p = ctx.rest_position;
    float3 n = normalize(ctx.unperturbed_normal);
    float3 an = abs(n);
    float3 w = pow(max(an, float3(1e-4)), float3(4.0));
    w /= (w.x + w.y + w.z);

    float scale = 0.65;
    float4 cx = texture_sample(inputs.conc_diff, texture_footprint(p.zy * scale, ctx.rest_position_dx.zy * scale, ctx.rest_position_dy.zy * scale, ctx), ctx);
    float4 cy = texture_sample(inputs.conc_diff, texture_footprint(p.xz * scale, ctx.rest_position_dx.xz * scale, ctx.rest_position_dy.xz * scale, ctx), ctx);
    float4 cz = texture_sample(inputs.conc_diff, texture_footprint(p.xy * scale, ctx.rest_position_dx.xy * scale, ctx.rest_position_dy.xy * scale, ctx), ctx);
    float3 col = (cx.rgb * w.x + cy.rgb * w.y + cz.rgb * w.z) * 0.92;

    float4 rx = texture_sample(inputs.conc_rough, texture_footprint(p.zy * scale, ctx.rest_position_dx.zy * scale, ctx.rest_position_dy.zy * scale, ctx), ctx);
    float4 ry = texture_sample(inputs.conc_rough, texture_footprint(p.xz * scale, ctx.rest_position_dx.xz * scale, ctx.rest_position_dy.xz * scale, ctx), ctx);
    float4 rz = texture_sample(inputs.conc_rough, texture_footprint(p.xy * scale, ctx.rest_position_dx.xy * scale, ctx.rest_position_dy.xy * scale, ctx), ctx);
    float rough = clamp((rx.r * w.x + ry.r * w.y + rz.r * w.z) * 1.05, 0.58, 0.95);

    // Subtle grime near bottom (local y near -0.45) and weathered lichen/dust near top
    NoiseOptions n_opt = NoiseOptions();
    n_opt.scale = 1.8;
    n_opt.detail = 3.0;
    float grime_n = noise(p + float3(3.1, 0.7, -2.4), n_opt);
    float bottom_grime = (1.0 - smoothstep(-0.45, -0.05, p.y)) * lerp(0.5, 1.0, grime_n);
    col = lerp(col, col * float3(0.55, 0.53, 0.50), bottom_grime * 0.65);

    // Painted weathered alpine hazard band near top of roadside face (p.x < -0.08, p.y in [0.18, 0.34])
    float on_band = smoothstep(0.16, 0.19, p.y) * (1.0 - smoothstep(0.32, 0.35, p.y)) * smoothstep(0.3, 0.6, -n.x);
    float stripe_phase = frac((p.z + 1.5) * 1.35 + p.y * 1.1);
    float is_red = step(0.5, stripe_phase);
    float chip = smoothstep(0.26, 0.55, grime_n);
    float3 paint_col = lerp(float3(0.68, 0.66, 0.62), float3(0.58, 0.09, 0.06), is_red);
    col = lerp(col, paint_col, on_band * chip * 0.78);
    rough = lerp(rough, 0.52, on_band * chip * 0.5);

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.specular_weight = 0.35;
    return c;
}
