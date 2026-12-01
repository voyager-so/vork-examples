// Light-shaft source: open sky near the sun, blocked by everything with depth.
import vork;
struct Inputs { Image depth; float3 sun_dir = float3(0., .25, -1.); };
float4 composite(CompositeContext ctx, Inputs inputs) {
    float d = compositor_sample(inputs.depth, ctx.uv).x;
    float2 ndc = float2(ctx.uv.x * 2. - 1., 1. - ctx.uv.y * 2.);
    float3 rv = normalize(float3(ndc.x / ctx.projection[0][0], ndc.y / ctx.projection[1][1], -1.));
    float3 sv = normalize(mul((float3x3)ctx.view, normalize(inputs.sun_dir)));
    float cs = dot(rv, sv);
    float src = d > 1e9 ? (smoothstep(.80, .985, cs) * .12 + smoothstep(.95, .999, cs) * .5 + smoothstep(.9965, .9998, cs) * 3.) : 0.;
    return float4(src, src, src, 1.);
}
