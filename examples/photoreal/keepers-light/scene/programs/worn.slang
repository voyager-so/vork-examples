// Scanned paint and metal projected in metres (triplanar on the part's own coordinates), so std-builder parts
// get real-world texture scale, with rust streaks running down from edges and a rain film.
import vork;
import std.texture;
import common;

struct Inputs
{
    Image color;           // sRGB
    Image rough;           // Non-Color
    float3 tint = float3(1.0, 1.0, 1.0);
    float scale = 1.0;     // texture repeats per metre
    float rough_lo = 0.35;
    float rough_hi = 0.8;
    float streaks = 0.0;   // rust streak amount
    float top = 1.0;       // local height where streaks start
    float wet = 1.0;
    float metal = 0.0;
    float rust = 1.0;      // how much of the scan's rust to keep (0 = repaint the orange areas)
    float3 paint = float3(0.6, 0.62, 0.6);
};

float4 tri_sample(Image im, ShadingContext ctx, float3 w, float s)
{
    float3 p = ctx.rest_position * s;
    float3 dx = ctx.rest_position_dx * s;
    float3 dy = ctx.rest_position_dy * s;
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    if (w.x > 0.01)
        acc += w.x * texture_sample(im, texture_footprint(p.zy, dx.zy, dy.zy, ctx), ctx);
    if (w.y > 0.01)
        acc += w.y * texture_sample(im, texture_footprint(p.xz, dx.xz, dy.xz, ctx), ctx);
    if (w.z > 0.01)
        acc += w.z * texture_sample(im, texture_footprint(p.xy, dx.xy, dy.xy, ctx), ctx);
    return acc;
}

Closure surface(ShadingContext ctx, Inputs inputs)
{
    float3 nl = world_normal_to_object(ctx, ctx.NORMAL);
    float3 w = pow(abs(nl), float3(4.0, 4.0, 4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    float3 raw = tri_sample(inputs.color, ctx, w, inputs.scale).rgb;
    // The scans' rust is their orange: keep `rust` of it and paint over the rest, keeping the scan's grime.
    float rusty = saturate((raw.r - raw.b) * 4.0 - 0.15);
    float lum = dot(raw, float3(0.3, 0.55, 0.15));
    float keep = inputs.rust >= 1.0 ? 1.0 : rusty * inputs.rust;
    float3 col = lerp(inputs.paint * (0.55 + 0.6 * lum), raw * inputs.tint, keep);
    float r = tri_sample(inputs.rough, ctx, w, inputs.scale).r;
    float rough = lerp(inputs.rough_lo, inputs.rough_hi, r);

    if (inputs.streaks > 0.0)
    {
        float3 p = ctx.rest_position;
        float along = abs(nl.x) > abs(nl.z) ? p.z : p.x;
        float dy = max(inputs.top - p.y, 0.0);
        float cell = floor(along / 0.35);
        float x0 = (cell + 0.5 + 0.4 * (u01(hash2(int2(int(cell), 3), 5u)) - 0.5)) * 0.35;
        float wdt = 0.015 + 0.03 * u01(hash2(int2(int(cell), 4), 5u));
        float s = saturate(1.0 - abs(along - x0) / (wdt * (1.0 + dy)));
        s *= exp(-dy / (0.3 + 0.8 * u01(hash2(int2(int(cell), 9), 5u))));
        s *= smoothstep(0.2, 0.7, fbm2(float2(along * 25.0, p.y * 3.0), 19u, 3));
        col = lerp(col, float3(0.22, 0.08, 0.025), saturate(s * inputs.streaks));
    }

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.base_metalness = inputs.metal;
    c.coat_weight = inputs.wet * 0.8;
    c.coat_roughness = 0.08;
    c.coat_ior = 1.33;
    return c;
}
