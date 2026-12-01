// Radial accumulation toward the sun's place on screen (or beyond its edge).
import vork;
struct Inputs { Image src; float3 sun_dir = float3(0., .25, -1.); float reach = .8; float decay = .972; };
float h21(float2 p) { p = frac(p * float2(.1031, .1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x); }
// what the source would be at a point outside the frame if nothing stood in front of the sky there
float open_sky(CompositeContext ctx, float2 uv, float3 sv) {
    float2 ndc = float2(uv.x * 2. - 1., 1. - uv.y * 2.);
    float cs = dot(normalize(float3(ndc.x / ctx.projection[0][0], ndc.y / ctx.projection[1][1], -1.)), sv);
    return smoothstep(.80, .985, cs) * .12 + smoothstep(.95, .999, cs) * .5 + smoothstep(.9965, .9998, cs) * 3.;
}
float4 composite(CompositeContext ctx, Inputs inputs) {
    float3 sv = normalize(mul((float3x3)ctx.view, normalize(inputs.sun_dir)));
    if (sv.z > -.05) return float4(0., 0., 0., 1.);
    float2 ndc = float2(sv.x * ctx.projection[0][0], sv.y * ctx.projection[1][1]) / (-sv.z);
    float2 sun = float2(ndc.x * .5 + .5, .5 - ndc.y * .5);
    float2 step_uv = (sun - ctx.uv) * (inputs.reach / 56.);
    float2 uv = ctx.uv + step_uv * h21(ctx.uv * ctx.size);
    float w = 1., sum = 0.;
    for (int i = 0; i < 56; i++) {
        // off screen there is no occlusion to read: use half the open-sky value, which changes
        // smoothly as the camera turns (a clamped border pixel would switch the veil on in one frame)
        bool inside = all(uv >= 0.) && all(uv <= 1.);
        sum += (inside ? compositor_sample(inputs.src, uv).x : .5 * open_sky(ctx, uv, sv)) * w;
        w *= inputs.decay;
        uv += step_uv;
    }
    float edge = saturate(1.6 - length(max(abs(sun - .5) - .5, 0.)) * 2.2);   // fade when the sun is far off screen
    float s = sum / 56. * edge * smoothstep(.05, .35, -sv.z);
    return float4(s, s, s, 1.);
}
