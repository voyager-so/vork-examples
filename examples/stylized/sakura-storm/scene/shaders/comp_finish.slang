// Film finish: gate weave, bloom and halation, faded print grade, vignette, grain.
import vork;
struct Inputs {
    Image picture; Image glow_small; Image glow_wide;
    float bloom = .10;
    float halation = .22;
    float3 halation_col = float3(1., .34, .16);
    float weave = .7;         // pixels at 1080p
    float vignette = .20;
    float grain = .030;
    float fade = .03;
};
float h31(float3 p) { p = frac(p * float3(.1031, .1030, .0973)); p += dot(p, p.yzx + 33.33); return frac((p.x + p.y) * p.z); }
float3 to_display(float3 c) { return select(c > float3(.0031308), 1.055 * pow(max(c, float3(0.)), float3(1. / 2.4)) - .055, 12.92 * c); }
float3 to_linear(float3 c) { return select(c > float3(.04045), pow((max(c, float3(0.)) + .055) / 1.055, float3(2.4)), c / 12.92); }
float4 composite(CompositeContext ctx, Inputs inputs) {
    float f = float(ctx.frame);
    float2 px = 1. / ctx.size;
    float sc = ctx.size.y / 1080.;
    // gate weave: slow wander plus a little per-frame jitter; the picture is enlarged a touch to hide the edge
    float2 wv = float2(sin(f * .53) * .6 + sin(f * 1.31 + 2.) * .3 + (h31(float3(f, 1., 7.)) - .5) * .5,
                       sin(f * .41 + 1.) * .5 + (h31(float3(f, 5., 3.)) - .5) * .7) * inputs.weave * sc;
    float2 uv = (ctx.uv - .5) * .994 + .5 + wv * px;
    float3 col = compositor_sample(inputs.picture, uv).rgb;
    float3 gs = compositor_sample(inputs.glow_small, uv).rgb;
    float3 gw = compositor_sample(inputs.glow_wide, uv).rgb;
    col += gw * inputs.bloom + gs * inputs.bloom * .6;
    col += max(gs - .0, 0.) * inputs.halation_col * inputs.halation * (1. - saturate(dot(col, float3(.3, .5, .2))) * .6);
    // print grade in display space: lifted blacks, soft shoulder, warm lights and cool-plum darks
    float3 d = to_display(col);
    d = saturate(d);
    d = lerp(d, d * d * (3. - 2. * d), .22);          // a little print contrast
    float l = dot(d, float3(.3, .55, .15));
    d = lerp(float3(l), d, 1.04);
    d = d * (1. - inputs.fade) + inputs.fade * float3(1.0, .92, .98);
    d *= lerp(float3(.95, .95, 1.05), float3(1.05, 1.0, .92), smoothstep(.2, .8, l));
    float2 v = (ctx.uv - .5) * float2(1., ctx.size.y / ctx.size.x) * 2.;
    d *= 1. - inputs.vignette * smoothstep(.35, 1.25, length(v)) ;
    // fine grain, a touch coarser in the mids, new every frame
    float2 gp = ctx.uv * ctx.size / sc;
    float g = (h31(float3(floor(gp), f)) + h31(float3(floor(gp * .5) + 31., f + 9.)) - 1.) ;
    d += g * inputs.grain * (.45 + .9 * (1. - abs(l * 2. - 1.)));
    return float4(to_linear(saturate(d)), 1.);
}
