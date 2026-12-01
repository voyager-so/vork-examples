import vork;
struct Inputs { float threshold = .9; };
float4 composite(CompositeContext ctx, Inputs inputs) {
    float2 px = 1. / compositor_size();
    float3 c = float3(0.);
    for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) c += compositor_sample(ctx.uv + (float2(x, y) - .5) * px * 2.).rgb;
    c *= .25;
    float l = dot(c, float3(.25, .6, .15));
    return float4(min(c, float3(3.)) * smoothstep(inputs.threshold, inputs.threshold + .2, l), 1.);
}
