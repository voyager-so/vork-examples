// Subtle telephoto lens vignette and organic 35mm sensor grain (v4).
import vork;

struct Inputs {
    float vignette = 0.20;
    float grain = 0.009;
};

uint hash_u32(uint x) {
    x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float4 composite(CompositeContext ctx, Inputs inputs) {
    float4 col = compositor_sample(ctx.uv);
    float2 d = (ctx.uv - 0.5) * float2(1.18, 1.0);
    col.rgb *= 1.0 - inputs.vignette * smoothstep(0.18, 0.85, dot(d, d));

    uint2 px = uint2(ctx.uv * ctx.size);
    uint h = hash_u32(px.x * 1973u + px.y * 9277u + ctx.frame * 26699u + 17u);
    float g = float(h) * (1.0 / 4294967296.0) + float(hash_u32(h)) * (1.0 / 4294967296.0) - 1.0;
    float luma = dot(col.rgb, float3(0.2126, 0.7152, 0.0722));
    col.rgb = max(col.rgb + g * inputs.grain * (0.04 + 0.55 * sqrt(max(luma, 0.0))), float3(0.0));
    return col;
}
