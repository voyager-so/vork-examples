// Scene + light shafts.
import vork;
struct Inputs { Image picture; Image shafts; float3 shaft_col = float3(1., .85, .6); float shaft_gain = 1.; };
float4 composite(CompositeContext ctx, Inputs inputs) {
    float3 col = compositor_sample(inputs.picture, ctx.uv).rgb;
    // 5-tap soften of the half-resolution shaft buffer, then banded like painted light
    float2 px = 1. / compositor_size(inputs.shafts);
    float s = compositor_sample(inputs.shafts, ctx.uv).x * .4
        + (compositor_sample(inputs.shafts, ctx.uv + px * float2(1.5, .5)).x + compositor_sample(inputs.shafts, ctx.uv - px * float2(1.5, .5)).x
        + compositor_sample(inputs.shafts, ctx.uv + px * float2(-.5, 1.5)).x + compositor_sample(inputs.shafts, ctx.uv - px * float2(-.5, 1.5)).x) * .15;
    s *= inputs.shaft_gain;
    float banded = smoothstep(.04, .07, s) * .10 + smoothstep(.10, .13, s) * .10 + smoothstep(.20, .24, s) * .12 + min(s, 1.) * .30;
    col = col + inputs.shaft_col * banded * (1. - .35 * saturate(dot(col, float3(.33))));
    return float4(col, 1.);
}
