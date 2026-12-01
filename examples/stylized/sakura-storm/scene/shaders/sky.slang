// Painted golden-hour sky: banded gradient, sun glow and two layers of cel clouds.
import vork;
struct Inputs {
    float3 sun_dir = float3(0., .25, -1.);
    float3 zenith = float3(.1, .25, .6);
    float3 mid = float3(.4, .6, .8);
    float3 horizon = float3(1., .8, .5);
    float3 glow = float3(1., .9, .6);
    float3 cloud_lit = float3(1., .93, .8);
    float3 cloud_mid = float3(.95, .7, .55);
    float3 cloud_shade = float3(.5, .4, .6);
    float drift = .004;
};
float h21(float2 p) { p = frac(p * float2(.1031, .1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x); }
float vnoise(float2 p) {
    float2 i = floor(p), f = frac(p); f = f * f * (3. - 2. * f);
    return lerp(lerp(h21(i), h21(i + float2(1, 0)), f.x), lerp(h21(i + float2(0, 1)), h21(i + float2(1, 1)), f.x), f.y);
}
float fbm(float2 p) { float a = .5, s = 0.; for (int i = 0; i < 5; i++) { s += a * vnoise(p); p = p * 2.02 + 13.; a *= .5; } return s; }
float3 environment(EnvironmentContext ctx, Inputs inputs) {
    float3 d = normalize(ctx.direction);
    float3 s = normalize(inputs.sun_dir);
    float h = saturate(d.y);
    float cs = dot(d, s);
    float az = saturate(dot(normalize(d.xz + 1e-5), normalize(s.xz)) * .5 + .5);
    // banded gradient, warmer and lower toward the sun's side of the sky
    float lift = .10 * pow(az, 2.);
    float3 col = lerp(inputs.horizon, inputs.mid, smoothstep(0.02, .20 + lift, h));
    col = lerp(col, inputs.zenith, smoothstep(.12 + lift, .62, h));
    col = lerp(col, inputs.glow, pow(az, 4.) * (1. - smoothstep(0., .32, h)) * .7);
    col = lerp(col, inputs.glow, smoothstep(.90, .995, cs) * .55);
    if (!ctx.camera) return col;
    float a = atan2(d.x, -d.z);
    float sa = atan2(s.x, -s.z);
    // towering cumulus: billowed, hard-edged, three tones keyed to the sun's side
    float2 q = float2(a * 2.6 + ctx.time * inputs.drift * 6., d.y * 6.5);
    float2 sunside = float2(clamp((sa - a) * 2., -1., 1.) * .10, .13);
    float lobes = fbm(q * float2(1., 1.5)) + .30 * fbm(q * 2.9 + 5.) + .12 * fbm(q * 7.3 + 11.);
    float lobes_l = fbm((q + sunside) * float2(1., 1.5)) + .30 * fbm((q + sunside) * 2.9 + 5.);
    float tower = fbm(float2(a * 1.3 + 3., 0.) + ctx.time * inputs.drift) ;
    float top = .12 + .50 * smoothstep(.30, .72, tower);
    float env = smoothstep(.005, .05, d.y) * (1. - smoothstep(top, top + .16, d.y));
    float dens = lobes * env;
    if (dens > .50) {
        float lit = lobes - lobes_l;
        float3 c = lit > .035 ? inputs.cloud_lit : (lit > -.03 ? inputs.cloud_mid : inputs.cloud_shade);
        c = lerp(c, inputs.cloud_lit * float3(1.05, 1., .9), smoothstep(.75, .98, cs) * .7);
        c = lerp(c, col, .18 + .35 * (1. - smoothstep(.0, .12, d.y)));
        col = c;
    }
    // high streaks catching the light
    float2 q2 = float2(d.x, -d.z) / (d.y + .3) * float2(.8, 2.4) + float2(ctx.time * inputs.drift * 2., 0.);
    float cirrus = fbm(q2 * 1.6) * smoothstep(.3, .55, d.y);
    col = lerp(col, lerp(inputs.cloud_mid, inputs.cloud_lit, .7), step(.54, cirrus) * .55);
    col *= .88;                                    // leave headroom so the sun reads hotter than its sky
    col = lerp(col, inputs.glow, smoothstep(.985, .9985, cs) * .7);
    float halo = smoothstep(.9950, .99986, cs);
    col = lerp(col, float3(1.5, 1.38, 1.0), halo * halo);
    col = lerp(col, float3(2.6, 2.3, 1.7), smoothstep(.99984, .99992, cs));
    return col;
}
