// Ink lines from depth, normal and object edges, then atmospheric perspective.
import vork;
struct Inputs {
    Image depth; Image normal; Image ids;
    float3 ink = float3(.04, .015, .03);
    float3 haze_warm = float3(1., .8, .6);
    float3 haze_cool = float3(.5, .6, .85);
    float3 sun_dir = float3(0., .25, -1.);
    float3 cam = float3(0., 0., 0.);
    float density = .0009;
    float haze_top = 220.;       // world height where the valley haze thins out
    float haze_base = -150.;
    float aerial = .00006;       // thin uniform term that keeps the far ranges layered
    float width = 1.;
    float petal_id = 5.;
    float blossom_id = 4.;
    float grass_id = 6.;
    float ink_near = 140.;
    float ink_far = 520.;
};
float3 view_ray(CompositeContext ctx, float2 uv) {
    float2 ndc = float2(uv.x * 2. - 1., 1. - uv.y * 2.);
    return float3(ndc.x / ctx.projection[0][0], ndc.y / ctx.projection[1][1], -1.);
}
float4 composite(CompositeContext ctx, Inputs inputs) {
    int2 p = int2(ctx.uv * ctx.size);
    float4 c = compositor_sample(ctx.uv);
    float d = compositor_load(inputs.depth, p).x;
    float3 n = compositor_load(inputs.normal, p).xyz;
    float id = compositor_load(inputs.ids, p).x;
    bool sky = d > 1e9;
    int r = int(max(1., round(inputs.width * ctx.size.y / 1080.)));
    float e = 0.;
    float soft = 0.;
    float ridge = 0.;
    float dmin = d;
    bool self_petal = abs(id - inputs.petal_id) < .5;
    bool self_bloss = abs(id - inputs.blossom_id) < .5;
    bool self_grass = abs(id - inputs.grass_id) < .5;
    for (int k = 0; k < 4; k++) {
        int2 o = (k == 0 ? int2(1, 0) : k == 1 ? int2(-1, 0) : k == 2 ? int2(0, 1) : int2(0, -1)) * r;
        float dk = compositor_load(inputs.depth, p + o).x;
        float dko = compositor_load(inputs.depth, p - o).x;
        float3 nk = compositor_load(inputs.normal, p + o).xyz;
        float idk = compositor_load(inputs.ids, p + o).x;
        dmin = min(dmin, dk);
        bool petal = self_petal || abs(idk - inputs.petal_id) < .5;
        bool bloss = self_bloss && abs(idk - inputs.blossom_id) < .5;
        if (self_grass || abs(idk - inputs.grass_id) < .5) continue;
        float near = min(d, dk);
        if (petal) { if (near < 4.) e = max(e, step(.25, abs(dk - d))); continue; }
        // a silhouette is a depth step that the opposite neighbour does not continue
        float fwd = d - dk;                      // > 0: this pixel is behind its neighbour
        float back = abs(min(dko, 3e4) - min(d, 3e4));
        float jump = (fwd - 2.5 * back) / max(dk, .05);
        if (bloss) {
            if (near < 70. && fwd > 1.1 + near * .02) e = max(e, .8);
            continue;
        }
        bool ground_pair = id < 2.5 && idk < 2.5;      // terrain against terrain or sky: ridge lines
        // land against land needs a real step: grazing slopes are full of small kinks
        float eg = ground_pair ? step(.06, (fwd - 4. * back) / max(dk, .05)) : step(.02, jump);
        if (abs(id - idk) > .5 && fwd > 0.) eg = max(eg, step(.002, fwd / max(dk, .05)));
        bool canopy = self_bloss || abs(idk - inputs.blossom_id) < .5;   // crowns lose their outline sooner than trunks and land
        if (ground_pair) ridge = max(ridge, eg); else if (canopy) soft = max(soft, eg); else e = max(e, eg);
        if (near < 60. && dot(n, n) > .1 && dot(nk, nk) > .1 && abs(id - idk) < .5) e = max(e, step(.6, 1. - dot(n, nk)));
    }
    float3 col = c.rgb;
    float fog = 0.;
    float3 rvu = view_ray(ctx, ctx.uv);
    float3 rw = normalize(mul(transpose((float3x3)ctx.view), normalize(rvu)));
    float toward = pow(saturate(dot(rw, normalize(inputs.sun_dir)) * .5 + .5), 3.);
    float3 hz = lerp(inputs.haze_cool, inputs.haze_warm, toward);
    if (!sky) {
        float dist = d * length(rvu);
        // exponential height haze integrated along the ray
        float k = 1. / (inputs.haze_top - inputs.haze_base);
        float y0 = (inputs.cam.y - inputs.haze_base) * k, y1 = (inputs.cam.y + rw.y * dist - inputs.haze_base) * k;
        float dy = y1 - y0;
        float column = abs(dy) > 1e-3 ? (exp(-3. * y0) - exp(-3. * y1)) / (3. * dy) : exp(-3. * y0);
        fog = 1. - exp(-dist * (inputs.density * column + inputs.aerial));
        col = lerp(col, hz, fog);
    }
    float near_d = min(dmin, d);
    float fade = sky ? saturate(1. - (dmin - inputs.ink_near) / (inputs.ink_far - inputs.ink_near)) : saturate(1. - (near_d - inputs.ink_near) / (inputs.ink_far - inputs.ink_near));
    float line = max(max(e * (.06 + .94 * fade), ridge * (.42 + .58 * fade)), soft * saturate(1. - (near_d - 45.) / 110.));
    col = lerp(col, lerp(inputs.ink, col, .22), line * (1. - fog * .7));
    return float4(col, 1.);
}
