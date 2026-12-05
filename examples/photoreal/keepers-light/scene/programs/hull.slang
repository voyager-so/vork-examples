// The fishing boat's hull: scanned paint on planks, a red antifouling bottom, a white boot top and sheer strake,
// rust streaks running down from the scuppers and fittings, green waterline growth, and rain on everything.
// UV0 is (metres along the hull, metres of girth down from the bulwark top); rest_position.y is height in the
// boat frame (waterline at 0.6).
import vork;
import std.texture;
import common;

struct Inputs
{
    Image planks;          // topsides: weathered painted planks (sRGB)
    Image planks_n;        // Non-Color normal map
    Image planks_r;        // Non-Color roughness
    Image antifoul;        // red bottom paint with streaks (sRGB)
    Image white;           // white paint with rust (sRGB)
    Image white_r;
    float3 topside_tint = float3(0.55, 0.75, 1.0);
    float boot_low = 0.50;
    float boot_high = 0.66;
    float sheer_band = 0.20;     // white sheer strake height below the bulwark top (girth metres)
    float scupper_pitch = 0.85;  // metres between scuppers along the hull
    float wet = 1.0;
};

float4 tex(Image im, float2 uv, float2 scale, ShadingContext ctx)
{
    TextureFootprint f = texture_footprint(uv * scale, ctx.duv_dx[0] * scale, ctx.duv_dy[0] * scale, ctx);
    return texture_sample(im, f, ctx);
}

// Rust streaks: one source per scupper (and a few fittings), a thin wash running down the side and fading.
float rust_streaks(float2 uv, float pitch)
{
    float cell = floor(uv.x / pitch);
    float acc = 0.0;
    for (int k = -1; k <= 1; k++)
    {
        float c = cell + float(k);
        uint h = hash2(int2(int(c), 7), 13u);
        float x0 = (c + 0.2 + 0.6 * u01(h)) * pitch;
        float width = 0.012 + 0.05 * u01(pcg(h));
        float len = 0.25 + 1.1 * u01(pcg(h + 1u));
        float top = 0.30 + 0.12 * u01(pcg(h + 2u));     // just below the scupper, under the sheer strake
        float dy = uv.y - top;
        if (dy < 0.0)
            continue;
        // streaks widen and break up as they run down
        float wob = (fbm2(float2(uv.x * 9.0, uv.y * 1.5), 17u + uint(k + 1), 3) - 0.5) * 0.03;
        float dx = abs(uv.x - x0 + wob) / (width * (1.0 + 1.5 * dy));
        float fade = exp(-dy / len);
        float grain = smoothstep(0.25, 0.75, fbm2(float2(uv.x * 30.0, uv.y * 4.0), 23u, 3));
        acc = max(acc, saturate(1.0 - dx) * fade * (0.55 + 0.45 * grain) * (0.4 + 0.6 * u01(pcg(h + 3u))));
    }
    return acc;
}

Closure surface(ShadingContext ctx, Inputs inputs)
{
    float2 uv = ctx.TEXCOORD_0;
    float y = ctx.rest_position.y;

    float3 top_c = tex(inputs.planks, uv, float2(1.0, 1.0), ctx).rgb * inputs.topside_tint;
    float top_r = tex(inputs.planks_r, uv, float2(1.0, 1.0), ctx).r;
    float3 bot_c = tex(inputs.antifoul, uv.yx, float2(0.7, 0.7), ctx).rgb * float3(0.85, 0.75, 0.75);
    float3 wraw = tex(inputs.white, uv, float2(0.8, 0.8), ctx).rgb;
    float wrust = saturate((wraw.r - wraw.b) * 4.0 - 0.15);
    float3 wht_c = lerp(float3(0.62, 0.63, 0.6) * (0.55 + 0.6 * dot(wraw, float3(0.3, 0.55, 0.15))), wraw * 0.9, wrust * 0.35);
    float wht_r = tex(inputs.white_r, uv, float2(0.8, 0.8), ctx).r;

    float bottom = 1.0 - smoothstep(inputs.boot_low - 0.005, inputs.boot_low + 0.005, y);
    float boot = smoothstep(inputs.boot_low - 0.005, inputs.boot_low + 0.005, y) * (1.0 - smoothstep(inputs.boot_high - 0.005, inputs.boot_high + 0.005, y));
    float sheer = 1.0 - smoothstep(inputs.sheer_band - 0.006, inputs.sheer_band + 0.006, uv.y);

    float3 col = top_c;
    float rough = lerp(0.45, 0.8, top_r);
    col = lerp(col, wht_c, max(boot, sheer));
    rough = lerp(rough, lerp(0.35, 0.7, wht_r), max(boot, sheer));
    col = lerp(col, bot_c, bottom);
    rough = lerp(rough, 0.6, bottom);

    // Rust weeping from the scuppers over the topsides.
    float rs = rust_streaks(uv, inputs.scupper_pitch) * (1.0 - bottom);
    float3 rust = float3(0.20, 0.075, 0.025) * (0.6 + 0.8 * fbm2(uv * float2(20.0, 3.0), 29u, 3));
    col = lerp(col, rust, saturate(rs * 0.9));

    // Green growth and grime along the waterline, where the hull is always wet.
    float wl = exp(-abs(y - 0.6) / 0.12) * smoothstep(0.3, 0.7, fbm2(uv * float2(2.0, 8.0), 37u, 4) + 0.2);
    col = lerp(col, float3(0.025, 0.04, 0.02), wl * 0.7);

    // Plank seams and grain from the scanned normal map; its filtered-out spread widens the highlight.
    float2 nv;
    TextureFootprint fn = texture_footprint(uv, ctx.duv_dx[0], ctx.duv_dy[0], ctx);
    float3 n = texture_normal(inputs.planks_n, fn, ctx, float3(1.0, 1.0, 1.0), true, nv);
    rough = filtered_ggx_roughness(rough, nv);

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.geometry_normal = n;
    // Rain: a thin water film over all of it.
    c.coat_weight = inputs.wet * 0.85;
    c.coat_roughness = 0.08;
    c.coat_ior = 1.33;
    c.coat_darkening = 1.0;
    return c;
}
