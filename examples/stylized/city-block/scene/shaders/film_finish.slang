import vork;

struct Inputs {
    float vignette_strength = 0.28;
    float grain_strength = 0.008;
    float frame_seed = 0.0;
};

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float4 composite(CompositeContext ctx, Inputs inputs) {
    float4 col = compositor_sample(ctx.uv);
    // Natural optical lens vignette (cos^4 falloff approximation)
    float2 d = (ctx.uv - float2(0.5, 0.5)) * float2(1.18, 1.0);
    float r2 = dot(d, d);
    float vig = 1.0 - inputs.vignette_strength * smoothstep(0.18, 0.82, r2);
    col.rgb *= vig;

    // Subtle photographic grain in linear light, scaled softly by local luminance
    uint2 px = uint2(ctx.uv * float2(ctx.size));
    uint h = hash_u32(px.x * 1973u + px.y * 9277u + uint(inputs.frame_seed * 26699.0) + 13u);
    float g = (float(h) * (1.0 / 4294967296.0) - 0.5) * 2.0;
    float luma = dot(col.rgb, float3(0.2126, 0.7152, 0.0722));
    float amp = inputs.grain_strength * (0.04 + 0.55 * sqrt(max(luma, 0.0)));
    col.rgb = max(col.rgb + g * amp, float3(0.0));
    return col;
}
