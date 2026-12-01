// Blossom cards: the scanned five-petal flower atlas as coverage, recoloured to sakura
// tones. Tone comes from the clump normal baked on each card (cloud-like bands), with
// translucent rims toward the sun; cards flutter by wobbling their atlas lookup.
import vork;
struct Inputs {
    Image atlas;
    float3 sun_dir = float3(0., 1., 0.);
    float3 lit_col = float3(1., .8, .85);
    float3 glow_col = float3(1., .7, .8);
    float3 mid_col = float3(.9, .6, .7);
    float3 shade_col = float3(.6, .35, .5);
    float3 deep_col = float3(.4, .2, .4);
    float flutter = 1.;
    float3 wind = float3(1., 0., 0.);
    Attribute<float3> tint;
};
float h11(float n) { return frac(sin(n * 127.1) * 43758.5453); }
float ch21(float2 p) { p = frac(p * float2(.1031, .1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x); }
float cnoise(float2 p) {
    float2 i = floor(p), f = frac(p); f = f * f * (3. - 2. * f);
    return lerp(lerp(ch21(i), ch21(i + float2(1, 0)), f.x), lerp(ch21(i + float2(0, 1)), ch21(i + float2(1, 1)), f.x), f.y);
}
float cfbm(float2 p) { float a = .5, s = 0.; for (int i = 0; i < 4; i++) { s += a * cnoise(p); p = p * 2.03 + 17.; a *= .5; } return s; }
float2 card_uv(ShadingContext ctx, Inputs inputs, out float hash) {
    float2 uv = ctx.TEXCOORD_0;
    float card = float(ctx.primitive_id / 2u) + float(ctx.instance_index) * 13.;
    hash = h11(card);
    float2 tile = floor(uv * 2.) * .5 + .25;
    float a = .16 * inputs.flutter * sin(ctx.time * (2.6 + 2. * hash) + hash * 40.);
    float2 d = uv - tile;
    d = float2(d.x * cos(a) - d.y * sin(a), d.x * sin(a) + d.y * cos(a)) * (1. + .05 * sin(ctx.time * 3.7 + hash * 17.));
    return clamp(tile + d, tile - .246, tile + .246);
}
// The whole cel colour is computed here and returned as an unlit closure. A lit stage would be
// the natural home, but on these instanced cards it rendered black wherever the terrain's
// shadow fell on them, so the canopy does not read Lighting at all.
Closure surface(ShadingContext ctx, Inputs inputs) {
    float hash;
    float4 t = sample(inputs.atlas, card_uv(ctx, inputs, hash), ctx);
    float lum = dot(t.rgb, float3(.3, .5, .2));
    float3 N = normalize(ctx.NORMAL);
    float3 V = normalize(ctx.incoming);
    float3 L = inputs.sun_dir;
    float ndl = dot(N, L) + (hash - .5) * .22;
    float rim = 1. - abs(dot(N, V));
    float against = saturate(-dot(V, L));             // looking toward the sun
    float tone = ndl > .30 ? 3. : (ndl > -.08 ? 2. : (ndl > -.52 ? 1. : 0.));
    // thin edges of a clump light up when the sun is behind them
    if (tone < 2.5 && rim > .58 - .3 * against && against > .25) tone = max(tone, 2. + step(.8, rim + .35 * against));
    float2 cq = (ctx.POSITION.xz - normalize(inputs.wind.xz) * ctx.time * 22.) * .0017;
    if (cfbm(cq) + .12 * cfbm(cq * 4.3 + 5.) > .56 && tone > 2.5) tone = 2.;   // the same cloud shadows as the ground
    // loose dabs: every few cards sit one tone brighter
    if (h11(hash * 91.) > .82 && tone < 2.5) tone += 1.;
    float3 col = tone > 2.5 ? inputs.lit_col : (tone > 1.5 ? inputs.glow_col : (tone > .5 ? inputs.mid_col : inputs.shade_col));
    col = lerp(col, inputs.deep_col, step(ndl, -.8) * .6);
    // petal rims and the eye of each flower from the scan's own tones
    col *= lum < .30 ? .84 : 1.;
    col = lerp(col, col * float3(1.05, 1.0, .84) + .03, step(.80, t.g));
    Closure c = unlit(col * read_attribute(inputs.tint, ctx).value);
    c.geometry_opacity = t.a >= .5 ? 1. : 0.;
    return c;
}
