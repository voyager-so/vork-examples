// Subtle cinema lens vignette + organic fine film grain in scene-linear space before AgX view.
import vork;

struct Inputs {
    float vignette_strength = 0.24;
    float vignette_power = 2.4;
    float grain_strength = 0.014;
};

uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float4 composite(CompositeContext ctx, Inputs inputs) {
    float4 col = compositor_sample(ctx.uv);
    float2 centered = (ctx.uv - float2(0.5, 0.5)) * float2(1.0, ctx.size.y / max(ctx.size.x, 1.0));
    float r = length(centered) * 1.42;
    float vig = 1.0 - inputs.vignette_strength * pow(saturate(r), inputs.vignette_power);

    // Per-pixel, per-frame zero-mean triangular grain
    uint2 px = uint2(ctx.uv * ctx.size);
    uint seed = hash_u32(px.x + hash_u32(px.y + hash_u32(ctx.frame * 97u + 13u)));
    float u1 = float(seed & 0xffffu) / 65535.0;
    float u2 = float((seed >> 16) & 0xffffu) / 65535.0;
    float g = (u1 + u2 - 1.0); // triangular in [-1, 1]

    float3 rgb = col.rgb * vig;
    float luma = max(dot(rgb, float3(0.2126, 0.7152, 0.0722)), 0.005);
    // Film grain scales gently with sqrt(luma) so shadows aren't noisy and highlights stay crisp
    float grain_amp = inputs.grain_strength * sqrt(luma) * (1.0 / (1.0 + luma * 0.35));
    rgb = max(rgb + float3(g * grain_amp), float3(0.0));
    return float4(rgb, col.a);
}
