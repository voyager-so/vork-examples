import vork;
struct Inputs { float2 dir = float2(1., 0.); float radius = 6.; };
float4 composite(CompositeContext ctx, Inputs inputs) {
    float2 px = inputs.dir / ctx.size;
    float3 s = float3(0.); float wsum = 0.;
    for (int i = -8; i <= 8; i++) {
        float x = float(i) / 8.;
        float w = exp(-3.2 * x * x);
        s += compositor_sample(ctx.uv + px * x * inputs.radius).rgb * w; wsum += w;
    }
    return float4(s / wsum, 1.);
}
