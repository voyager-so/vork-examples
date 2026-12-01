// Petal flight, closed form in time so any frame renders on its own.
// Most petals ride authored flows: ribbons, whirls, funnels and timed gusts, each a curve with a
// radius along it that whips sideways and carries its petals at individual speeds, often in
// spiral arms. A minority scatter loose from the trees; a few drift slowly past the camera.
import vork;
struct Inputs {
    float3 wind = float3(8., 0., 2.);
    float3 cam = float3(0., 0., 0.);
    float life = 12.;
    float px_rad = .0007;     // radians per pixel at the output size
    float min_px = 1.6;
    float3 hmap = float3(0., 0., 1.);   // world x0, z0, cell size
    float hmap_w = 2.;
    float flow_pts = 24.;     // control points per flow, one ghost point at each end included
    float far_flow = 700.;    // flows stay about a pixel wide out to this distance
    float far_loose = 45.;
};
float h1(uint n) { n = (n ^ 61u) ^ (n >> 16); n *= 9u; n ^= n >> 4; n *= 0x27d4eb2du; n ^= n >> 15; return float(n & 0xffffffu) / 16777215.; }
float ground(float2 xz, Inputs inputs) {
    float2 g = (xz - inputs.hmap.xy) / inputs.hmap.z;
    float w = inputs.hmap_w;
    g = clamp(g, float2(0.), float2(w - 1.001));
    float2 i = floor(g), f = g - i;
    uint a = uint(i.y) * uint(w) + uint(i.x);
    return lerp(lerp(height_load(a), height_load(a + 1u), f.x), lerp(height_load(a + uint(w)), height_load(a + uint(w) + 1u), f.x), f.y);
}
// Catmull-Rom through one flow's control points: centre, tangent and radius at u in [0,1]
void flow_at(uint flow, float u, Inputs inputs, out float3 centre, out float3 tangent, out float radius) {
    float n = inputs.flow_pts;
    float x = saturate(u) * (n - 3.);
    float i = min(floor(x), n - 4.);
    float t = x - i;
    uint b = flow * uint(n) + uint(i);
    float4 p0 = flow_load(b), p1 = flow_load(b + 1u), p2 = flow_load(b + 2u), p3 = flow_load(b + 3u);
    float4 a1 = p2 - p0, a2 = 2. * p0 - 5. * p1 + 4. * p2 - p3, a3 = 3. * (p1 - p2) + p3 - p0;
    float4 c = .5 * (2. * p1 + a1 * t + a2 * t * t + a3 * t * t * t);
    float4 d = .5 * (a1 + 2. * a2 * t + 3. * a3 * t * t);
    centre = c.xyz; radius = c.w; tangent = normalize(d.xyz + float3(1e-5, 0., 0.));
}
void compute(ComputeContext ctx, Inputs inputs) {
    uint i = ctx.id.x;
    float4 par = param_load(i);      // flow index, place along it, angle, radial fraction   (flows)
                                     // phase (s), lift, -, -                                  (loose)
                                     // velocity xyz, sway (m)                                 (floaters)
    float4 ext = extra_load(i);      // size, kind (0 loose, 1 flow, 2 floater), seed, spin (floaters)
    float3 home = home_load(i);
    float r0 = h1(i * 3u + 1u), r1 = h1(i * 3u + 2u), r2 = h1(i * 3u + 3u);
    float time = ctx.time;
    float3 p;
    float fade = 1.;
    float spin = 4. + 7. * r1;
    if (ext.y > .5 && ext.y < 1.5) {
        float4 fp = flowpar_load(uint(par.x));     // travel (u per second), twist along (rad), swirl (rad/s), flatness
        float4 fq = flowq_load(uint(par.x));       // speed spread, whip amplitude (m), crests along the flow, shear
        float u = frac(par.y + fp.x * time * (1. + (ext.z - .5) * fq.x));   // no two petals at quite the same speed
        float3 c, T; float R;
        flow_at(uint(par.x), u, inputs, c, T, R);
        float3 ref = abs(T.y) > .92 ? float3(1., 0., 0.) : float3(0., 1., 0.);
        float3 N = normalize(cross(ref, T)), B = cross(T, N);
        // the flow itself whips: a wave running down its length, slower than the petals, growing from the source
        float wph = 6.2832 * fq.z * (u - .55 * fp.x * time);
        c += (N * sin(wph) + B * (.2 * cos(wph * .8 + 1.3))) * (fq.y * smoothstep(0., .3, u));   // sideways far more than up and down
        float psi = fp.y * u;                               // the ribbon's own twist along the flow
        float3 N2 = N * cos(psi) + B * sin(psi), B2 = B * cos(psi) - N * sin(psi);
        float rf = sqrt(par.w);
        float th = par.z + fp.z * time * lerp(1., .75 / (.35 + rf), fq.w); // sheared: inner petals circle faster
        float rr = R * rf;
        p = c + N2 * (cos(th) * rr) + B2 * (sin(th) * rr * fp.w)
            + float3(sin(time * 3.1 + r0 * 40.), sin(time * 2.3 + r1 * 40.), sin(time * 2.7 + r2 * 40.)) * .10;
        fade = smoothstep(0., .05, u) * (1. - smoothstep(.92, 1., u));
    } else if (ext.y > 1.5) {
        // floaters and lingerers: a straight drift with a slow sway
        p = home + par.xyz * time
            + float3(sin(time * .9 + r0 * 9.), sin(time * .7 + r1 * 9.) * .6, cos(time * .8 + r2 * 9.)) * par.w;
        spin = ext.w;
    } else {
        // loose petals: torn from a crown, corkscrewing downwind, looping
        float life = inputs.life * (.8 + .4 * r0);
        float t = fmod(time + par.x + 1000. * life, life);
        float sp = length(inputs.wind);
        float3 wd = inputs.wind / sp;
        float3 side = normalize(cross(float3(0., 1., 0.), wd));
        float run = t - .6 * (1. - exp(-t * 2.2));
        float along = sp * (run + .35 * sin(t * .9 + r1 * 6.28) / .9);
        float rad = .25 + .32 * t;
        float a1 = t * (1.6 + 1.4 * r2) + r0 * 6.28, a2 = t * .55 + r1 * 6.28;
        p = home + wd * along + side * (rad * cos(a1) + 2.6 * sin(a2) * min(t, 5.) * .5)
            + float3(0., 1., 0.) * (rad * .7 * sin(a1) + par.y * (1. - exp(-t * .7)) * 6. - .55 * t
                + 1.8 * sin(t * .5 + r2 * 6.28) * min(t, 4.) * .5);
        fade = saturate(t * 2.5) * saturate((life - t) * 1.5);
    }
    float g = ground(p.xz, inputs) + .04;
    float landed = step(p.y, g);
    p.y = max(p.y, g + abs(sin(time * 5. + r0 * 9.)) * .05);
    translation_store(i, p);
    float ang = time * spin * (1. - .7 * landed) + r2 * 6.28;
    float3 ax = normalize(float3(r0 - .5, .35 * (r1 - .5), r2 - .5) + 1e-3);
    rotation_store(i, float4(ax * sin(ang * .5), cos(ang * .5)));
    float dist = length(p - inputs.cam);
    float cap = ext.y > .5 && ext.y < 1.5 ? inputs.far_flow : inputs.far_loose;
    fade *= smoothstep(.8, 1.6, dist);              // nothing right on the lens
    float sz = max(ext.x, min(dist, cap) * inputs.px_rad * inputs.min_px / .045) * fade;
    scale_store(i, float3(max(sz, 1e-4)));
}
