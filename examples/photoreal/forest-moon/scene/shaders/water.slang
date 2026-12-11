// Standing water: pool, puddle and terrace surfaces. A thin index-1.33 sheet over the bed
// (the bed's own shader does the colour of depth); what it adds is the reflection of the
// sky, the giant and the stalks, broken by slow wind patches and seeps.
import vork;
import gm_noise;

struct Inputs {
    Attribute<float> wd;        // bed depth under this point of the surface, metres
    float ripple = 1.0;
    float wind = 1.0;
};

float height(float2 p, float t, float wind) {
    // capillary wind ripples in drifting patches, plus a slow swell from the overflow
    float patch = smoothstep(0.05, 0.6, gm_fbm2(p * 0.13 + float2(0.05, 0.02) * t, 3, 5u) + 0.25 * wind - 0.1);
    float h = 0.0;
    float2 d1 = float2(0.86, 0.5), d2 = float2(0.5, -0.86), d3 = float2(0.97, -0.26);
    h += 0.0016 * gm_noise2(float2(dot(p, d1) * 23.0 - t * 2.2, dot(p, float2(-d1.y, d1.x)) * 5.0), 1u);
    h += 0.0010 * gm_noise2(float2(dot(p, d2) * 41.0 - t * 3.1, dot(p, float2(-d2.y, d2.x)) * 9.0), 2u);
    h += 0.0006 * gm_noise2(float2(dot(p, d3) * 77.0 - t * 4.3, dot(p, float2(-d3.y, d3.x)) * 17.0), 3u);
    h *= patch;
    h += 0.0009 * gm_noise2(p * 2.3 + float2(0.11, -0.07) * t, 4u);
    return h;
}

Closure surface(ShadingContext ctx, Inputs i) {
    float depth = read_attribute(i.wd, ctx).value;
    float3 p = ctx.POSITION;
    float t = ctx.time;
    float e = 0.004;
    float calm = saturate(depth / 0.03);            // the film thins to nothing at the shore
    float h0 = height(p.xz, t, i.wind);
    float hx = height(p.xz + float2(e, 0.0), t, i.wind);
    float hz = height(p.xz + float2(0.0, e), t, i.wind);
    float3 n = normalize(float3(-(hx - h0) / e * i.ripple * calm, 1.0, -(hz - h0) / e * i.ripple * calm));
    Closure c = {};
    c.base_weight = 0.0;
    c.specular_ior = 1.33;
    c.specular_roughness = 0.015;
    c.transmission_weight = 1.0;
    c.transmission_color = float3(1.0);
    c.geometry_thin_walled = true;
    c.geometry_normal = n;
    c.geometry_opacity = depth > -0.004 ? 1.0 : 0.0;
    return c;
}
