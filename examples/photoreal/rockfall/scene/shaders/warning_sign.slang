// Weathered alpine yellow diamond "FALLING ROCKS" warning sign with black border & rockfall pictogram.
import vork;
import std.procedurals;

struct Inputs {
    float grime_amount = 0.35;
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    // Sign plate is a rounded_box [0.62, 0.62, 0.025] rotated 45 deg around Z so local X,Y span [-0.31, +0.31]
    float3 p = ctx.rest_position;
    float3 n = normalize(ctx.unperturbed_normal);

    NoiseOptions n_opt = NoiseOptions();
    n_opt.scale = 9.0;
    n_opt.detail = 3.0;
    float grime = noise(p + float3(1.7, 2.3, 0.4), n_opt);

    // Front face (+Z local normal) gets painted yellow + black border + pictogram; back face gets weathered galvanized metal
    float is_front = smoothstep(0.5, 0.8, n.z);

    float2 q = p.xy / 0.31; // [-1, 1]^2 in local square sign coords
    // Rotate q by +45 deg into upright diamond-aligned world-visual coordinates (u right, v up)
    float s = 0.70710678;
    float2 uv = float2(q.x * s - q.y * s, q.x * s + q.y * s);

    // Black inner border parallel to square edges
    float edge_d = max(abs(q.x), abs(q.y));
    float border = smoothstep(0.83, 0.86, edge_d) * (1.0 - smoothstep(0.92, 0.95, edge_d));

    // Falling-rocks pictogram in upright diamond coords uv:
    // Steep dark cliff slope on left side (u < -0.05, v below sloped profile)
    float cliff_top = -0.35 - 1.25 * (uv.x + 0.15);
    float in_cliff = step(uv.x, 0.02) * step(uv.y, min(cliff_top, 0.42)) * step(-0.52, uv.y) * step(-0.62, uv.x);
    // Four tumbling black rock silhouettes falling down-right from cliff
    float r1 = 1.0 - smoothstep(0.065, 0.08, length((uv - float2(0.10, 0.16)) * float2(1.0, 1.3)));
    float r2 = 1.0 - smoothstep(0.085, 0.10, length((uv - float2(0.24, -0.06)) * float2(1.2, 0.95)));
    float r3 = 1.0 - smoothstep(0.055, 0.07, length((uv - float2(0.08, -0.22)) * float2(1.1, 1.1)));
    float r4 = 1.0 - smoothstep(0.095, 0.11, length((uv - float2(0.32, -0.30)) * float2(0.95, 1.25)));
    float ground_bar = step(abs(uv.y + 0.48), 0.04) * step(abs(uv.x), 0.56);
    float ink = saturate(border + in_cliff + r1 + r2 + r3 + r4 + ground_bar);

    float3 yellow = float3(0.74, 0.50, 0.03);
    float3 black_ink = float3(0.03, 0.03, 0.032);
    float3 front_col = lerp(yellow, black_ink, ink);
    // Weathering grime & scuffs
    front_col = lerp(front_col, float3(0.16, 0.15, 0.14), smoothstep(0.52, 0.85, grime) * inputs.grime_amount);

    float3 back_col = float3(0.28, 0.29, 0.30) * lerp(0.75, 1.15, grime);

    Closure c = {};
    c.base_color = lerp(back_col, front_col, is_front);
    c.base_metalness = lerp(0.65, 0.05, is_front);
    c.specular_roughness = lerp(0.55, 0.34 + grime * 0.22, is_front);
    c.coat_weight = is_front * 0.28;
    c.coat_roughness = 0.25;
    return c;
}
