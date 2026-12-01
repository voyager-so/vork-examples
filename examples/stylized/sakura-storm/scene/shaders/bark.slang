import vork;
struct Inputs {
    Image bark;
    float3 sun_dir = float3(0., 1., 0.);
    float sun_k = 1.;
    float3 lit_col = float3(.4, .25, .18);
    float3 shade_col = float3(.12, .07, .1);
};
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = float3(1.);
    c.specular_weight = 0.;
    return c;
}
Closure lit(ShadingContext ctx, Inputs inputs, Lighting light) {
    float ndl = dot(normalize(ctx.NORMAL), inputs.sun_dir);
    float vis = ndl > .05 ? saturate(dot(light.direct, float3(.2126, .7152, .0722)) / (2. * inputs.sun_k * ndl)) : 0.;
    float tex = dot(sample(inputs.bark, ctx.TEXCOORD_0, ctx).rgb, float3(.33));
    float3 col = (vis > .5 && ndl > .05) ? inputs.lit_col : inputs.shade_col;
    return unlit(col * (tex < .16 ? .78 : 1.));
}
