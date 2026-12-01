// Cel-shaded terrain: grass, rock and painted wind waves. The surface stage hands the
// renderer a normal aimed at the sun so Lighting.direct is a pure hard shadow mask;
// the lit stage owns the toon ramp.
import vork;
struct Inputs {
    float3 sun_dir = float3(0., 1., 0.);
    float sun_k = 1.;
    float3 wind = float3(1., 0., 0.);
    float3 grass_lit = float3(.5, .6, .2);
    float3 grass_mid = float3(.3, .45, .15);
    float3 grass_shade = float3(.1, .2, .15);
    float3 rock_lit = float3(.7, .6, .4);
    float3 rock_shade = float3(.3, .25, .35);
    float3 petal_tint = float3(1., .7, .8);
    float3 grove = float3(0., 0., 300.);   // xz centre, radius of the fallen-petal carpet
    float detail = 1.;
};
float h21(float2 p) { p = frac(p * float2(.1031, .1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x); }
float vnoise(float2 p) {
    float2 i = floor(p), f = frac(p); f = f * f * (3. - 2. * f);
    return lerp(lerp(h21(i), h21(i + float2(1, 0)), f.x), lerp(h21(i + float2(0, 1)), h21(i + float2(1, 1)), f.x), f.y);
}
float fbm(float2 p) { float a = .5, s = 0.; for (int i = 0; i < 4; i++) { s += a * vnoise(p); p = p * 2.03 + 17.; a *= .5; } return s; }
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = float3(1.);
    c.specular_weight = 0.;
    c.geometry_normal = inputs.sun_dir;
    return c;
}
Closure lit(ShadingContext ctx, Inputs inputs, Lighting light) {
    float3 P = ctx.POSITION;
    float3 N = normalize(ctx.NORMAL);
    float vis = saturate(dot(light.direct, float3(.2126, .7152, .0722)) / inputs.sun_k);
    float ndl = dot(N, inputs.sun_dir);
    float slope = 1. - N.y;
    float n1 = fbm(P.xz * .035);
    float n2 = fbm(P.xz * .31 + 40.);
    float n3 = fbm(P.xz * .006 + 3.);
    // rock where steep or high; a wobbly painted boundary
    float alt = smoothstep(260., 620., P.y + (n3 - .5) * 260.);
    float rock = step(.36 - .16 * alt, slope + (n1 - .5) * .12 + (n2 - .5) * .08);
    // toon ramp: sun-facing lit, grazing mid, away or shadowed = shade
    float ramp = ndl + (n2 - .5) * .10;
    float tone = vis > .5 ? (ramp > .20 ? 2. : (ramp > .0 ? 1. : 0.)) : 0.;
    // cloud shadows drifting down the valley: pools of light that move
    float2 cq = (P.xz - normalize(inputs.wind.xz) * ctx.time * 22.) * .0017;
    float cloud = step(.56, fbm(cq) + .12 * fbm(cq * 4.3 + 5.));
    if (cloud > .5 && tone > 1.5) tone = 1.;
    // dry-brush strokes running down the slope
    float2 fall = normalize(N.xz + 1e-4);
    float2 sq = float2(dot(P.xz, fall) * .035, dot(P.xz, float2(-fall.y, fall.x)) * .42);
    float stroke = step(.60, fbm(sq + n3 * 6.)) * step(.05, slope);
    // wind waves: bright bands sweeping over the grass along the wind
    float2 wd = normalize(inputs.wind.xz);
    float2 q = P.xz - wd * ctx.time * 16.;
    float along = dot(q, wd), across = dot(q, float2(-wd.y, wd.x));
    float wave = fbm(float2(along * .012, across * .03)) + .25 * fbm(float2(along * .05, across * .1) + 9.);
    float gust = step(.66, wave) * (1. - rock);
    // brush patches: greens broken up by quantised noise, heathier and bluer with height
    float patch = step(.5, fbm(P.xz * .09 + 7.)) * .5 + step(.56, n2) * .5;
    float3 g_lit = lerp(inputs.grass_lit, inputs.grass_lit * float3(.90, 1.0, .80), patch);
    float3 g_mid = lerp(inputs.grass_mid, inputs.grass_mid * float3(.88, 1.02, .9), patch);
    float3 g_sh = lerp(inputs.grass_shade, inputs.grass_shade * float3(.9, .96, 1.08), patch);
    float heath = step(.5, alt + (n1 - .5) * .5);
    g_lit = lerp(g_lit, g_lit * float3(.86, .84, .74), heath);
    g_mid = lerp(g_mid, g_mid * float3(.78, .86, .84), heath);
    g_sh = lerp(g_sh, g_sh * float3(.82, .9, 1.0), heath);
    float3 grass = tone > 1.5 ? g_lit : (tone > .5 ? g_mid : g_sh);
    grass *= 1. - stroke * (tone > .5 ? .11 : .20);
    grass *= tone < .5 && fbm(P.xz * .012 + 51.) > .50 ? float3(.88, 1.06, 1.10) : float3(1.);
    // meadow flowers: sparse pale flecks everywhere there is grass
    float2 mc = floor((P.xz + (n2 - .5) * 2.) * 8.);
    float fl = step(.975, h21(mc + 91.)) * step(.48, fbm(P.xz * .05 + 77.));
    grass = lerp(grass, (tone > .5 ? float3(1., .95, .72) : float3(.40, .58, .62)), fl * .8);
    grass = lerp(grass, grass * float3(1.12, 1.12, 1.0) + float3(.03, .03, 0.), gust * (tone > .5 ? 1. : .45));
    // fallen petals: pink flecks, denser inside the grove
    float gd = length(P.xz - inputs.grove.xy) / inputs.grove.z;
    float carpet = saturate(1.25 - gd) * inputs.detail;
    float2 cell = floor((P.xz + (n2 - .5) * 1.4) * 7.);
    float fleck = step(1. - .22 * carpet, h21(cell)) * step(.3, vnoise(P.xz * .5 + 3.));
    float drift = step(.64, fbm(P.xz * .22 + 21.)) * step(.5, carpet);
    float3 pink = inputs.petal_tint * (tone > 1.5 ? 1. : (tone > .5 ? .86 : .62));
    grass = lerp(grass, pink, saturate(fleck + drift * .5));
    // rock: strata bands across the face
    float strata = step(.62, frac(P.y * .045 + n1 * 1.3 + n2 * .25));
    float3 rk = tone > 1.5 ? inputs.rock_lit : (tone > .5 ? lerp(inputs.rock_lit, inputs.rock_shade, .45) : inputs.rock_shade);
    rk *= 1. - .14 * strata - .08 * step(.5, n2) - .10 * stroke;
    return unlit(lerp(grass, rk, rock));
}
