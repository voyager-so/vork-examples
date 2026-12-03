import vork;
// Window panes: dark reflective glass by day, with blinds, side curtains or net curtains behind it; each pane switches
// on when the evening clock passes its own on_at, and the fabric glows softer than the bare glass.
// curtain attribute: 0 = bare; else integer part = style (0 blind, 1 side curtains, 2 net), fraction = blind depth.
struct Inputs {
    Attribute<float> on_at;
    Attribute<float3> glow;
    Attribute<float> curtain;
    float night = 0.0;     // evening clock, 0 = before the first light, 1 = late night
    float lum = 6.0;       // luminance of a lit pane
};
Closure surface(ShadingContext ctx, Inputs i) {
    let on = read_attribute(i.on_at, ctx).value;
    let g = read_attribute(i.glow, ctx).value;
    let cu = read_attribute(i.curtain, ctx).value;
    float2 uv = ctx.TEXCOORD_0;
    float style = floor(cu);
    float depth = frac(cu);
    float fabric = 0.0;
    if (cu > 0.0) {
        if (style < 0.5 && uv.y < depth * 0.7) fabric = 1.0;
        if (style > 0.5 && style < 1.5 && (uv.x < 0.2 + 0.1 * depth || uv.x > 0.8 - 0.1 * depth)) fabric = 1.0;
        if (style > 1.5) fabric = 0.55;
    }
    float3 cloth = lerp(float3(0.82, 0.78, 0.7), float3(0.75, 0.45, 0.32), frac(depth * 7.0) < 0.3 ? 1.0 : 0.0);
    float k = saturate((i.night - on) / 0.02);
    Closure c = {};
    c.base_color = lerp(float3(0.018, 0.022, 0.028) + g * 0.02, cloth * 0.6, fabric * 0.75);
    c.specular_roughness = 0.05;
    c.specular_weight = 1.0;
    c.emission_color = lerp(g, g * float3(1.0, 0.85, 0.7), fabric);
    c.emission_luminance = k * i.lum * lerp(1.0, 0.45, fabric);
    return c;
}
