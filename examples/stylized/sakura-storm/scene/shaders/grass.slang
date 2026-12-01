// Grass tufts: the scanned blade cards, cut out by their own luminance, two flat tones that
// ripple with the gusts, and a shadow ray of their own toward the sun.
import vork;
struct Inputs {
    Image blades;
    float3 sun_dir = float3(0., 1., 0.);
    float3 lit_col = float3(.6, .7, .3);
    float3 mid_col = float3(.4, .55, .25);
    float3 shade_col = float3(.15, .3, .25);
    float3 wind = float3(1., 0., 0.);
    Attribute<float3> tint;
};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 t = sample(inputs.blades, ctx.TEXCOORD_0, ctx).rgb;
    float3 P = ctx.POSITION;
    float2 wd = normalize(inputs.wind.xz);
    float wave = sin(dot(P.xz, wd) * .35 - ctx.time * 5.5 + sin(dot(P.xz, float2(-wd.y, wd.x)) * .21) * 2.);
    TraceHit h = trace(P, inputs.sun_dir, 1.4, 3000.);     // start past the tuft itself
    float3 col = h.hit ? inputs.shade_col : (wave > .55 ? inputs.lit_col : inputs.mid_col);
    Closure c = unlit(col * read_attribute(inputs.tint, ctx).value);
    c.geometry_opacity = max(t.r, max(t.g, t.b)) > .11 ? 1. : 0.;
    return c;
}
