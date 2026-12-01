// Flying petals: two flat tones by which side faces the sun, and a shadow ray of their own.
import vork;
struct Inputs {
    float3 sun_dir = float3(0., 1., 0.);
    float3 lit_col = float3(1., .88, .9);
    float3 glow_col = float3(1., .75, .82);
    float3 shade_col = float3(.72, .5, .66);
    Attribute<float3> tint;
};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float ndl = dot(normalize(ctx.NORMAL), inputs.sun_dir);
    TraceHit h = trace(ctx.POSITION, inputs.sun_dir, .5, 3000.);
    float3 col = h.hit ? inputs.shade_col : (ndl > 0. ? inputs.lit_col : inputs.glow_col);
    return unlit(col * read_attribute(inputs.tint, ctx).value);
}
