// Steam over the hot water, integrated along each camera ray in the world's compositor.
//
// Why here and not in the path tracer: in this vork build one finite medium carrier
// anywhere in the scene makes every frame six to nineteen times slower, and a
// world medium cannot be given a local bound. The mist that fills the forest is the real
// world medium (std/height_fog) and is path traced. The steam is this pass: a density
// field in world metres (a warm layer hugging active pools, columns tearing off it, a
// plume over the vent), marched from the lens to the depth of the first surface, lit by
// the sun with self-shadowing and by the sky, and laid over the path-traced picture in
// scene-linear light before the view transform. It casts no shadow on the ground and
// does not show in reflections; it is kept thin enough that neither is missed.
import vork;
import gm_noise;

struct Inputs {
    Image depth;
    Image ground;               // terrain height map, metres = value * height_range + height_min
    Image heat;                 // where hot water stands or runs, 0..1
    float3 cam_pos = float3(0.0);
    float3 cam_fwd = float3(0.0, 0.0, -1.0);
    float3 cam_right = float3(1.0, 0.0, 0.0);
    float3 cam_up = float3(0.0, 1.0, 0.0);
    float tan_half = 0.9;       // half the sensor width over the focal length
    float4 map_rect = float4(-250.0, -360.0, 470.0, 420.0);   // x0, z0, width, depth of the maps
    float height_min = -5.0;
    float height_range = 60.0;
    float3 sun_dir = float3(0.9, 0.5, 0.1);
    float3 sun_radiance = float3(4.0);      // sun irradiance reaching the ground, W/m2
    float3 sky_radiance = float3(0.5);      // mean sky radiance
    float3 vent = float3(-16.0, 30.8, -212.0);
    float3 wind = float3(0.55, 0.0, -0.2);  // m/s
    float density = 1.0;
    float enable = 1.0;
};

float2 map_uv(float3 p, Inputs i) { return (p.xz - i.map_rect.xy) / i.map_rect.zw; }

float steam_density(float3 p, float t, Inputs i, float ground_y, float heat) {
    float h = p.y - ground_y;
    if (h < -0.5 || h > 130.0) return 0.0;
    float d = 0.0;
    // the layer over hot water, and wisps that tear off it and rise
    if (heat > 0.01 && h < 16.0) {
        float3 q = p - i.wind * (t + h * 1.2);
        q.y -= 0.55 * t;
        float billow = gm_fbm3(q * float3(0.33, 0.24, 0.33), 4, 71u) * 0.5 + 0.5;
        float tear = gm_fbm3(q * float3(1.1, 0.8, 1.1) + 5.0, 3, 72u) * 0.5 + 0.5;
        float patch = smoothstep(0.35, 0.7, gm_fbm2((p.xz - i.wind.xz * t * 0.5) * 0.045, 3, 73u) * 0.5 + 0.5);
        float layer = exp(-max(h, 0.0) / 0.7) * (0.35 + 0.65 * billow);
        float column = saturate(billow * 1.9 - 0.55 - h / (5.0 + 9.0 * patch)) * tear;
        d += heat * (0.07 * layer + 0.10 * column * patch);
    }
    // the plume over the vent: a broad slow column that leans downwind, spreads and thins
    float3 v = p - i.vent;
    if (v.y > -3.0 && v.y < 120.0) {
        float up = max(v.y, 0.0);
        float2 lean = v.xz - i.wind.xz * (up * 0.9 + 0.012 * up * up);
        float radius = 9.0 + 0.42 * up;
        float r = length(lean) / radius;
        if (r < 1.6) {
            float3 q = p - i.wind * t * 0.6;
            q.y -= 1.3 * t;
            float billow = gm_fbm3(q * 0.055, 4, 81u) * 0.5 + 0.5;
            float tear = gm_fbm3(q * 0.19 + 3.0, 3, 82u) * 0.5 + 0.5;
            float body = saturate(1.1 - r * r * 0.8 - 1.1 * (1.0 - billow)) * (0.5 + 0.5 * tear);
            d += 0.05 * body * exp(-up / 55.0) * saturate((v.y + 3.0) / 6.0);
        }
    }
    return d * i.density;
}

float hg(float c, float g) { return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }

// Pass 1 (half size): rgb = light scattered toward the lens, a = transmittance, for the
// depth at this texel.
float4 composite(CompositeContext ctx, Inputs i) {
    if (i.enable < 0.5) return float4(0.0, 0.0, 0.0, 1.0);
    float aspect = ctx.size.y / ctx.size.x;
    float3 dir = i.cam_fwd + (2.0 * ctx.uv.x - 1.0) * i.tan_half * i.cam_right + (1.0 - 2.0 * ctx.uv.y) * i.tan_half * aspect * i.cam_up;
    float along = length(dir);
    dir /= along;
    float depth = compositor_sample(i.depth, ctx.uv).x * along;      // view-axis depth to distance
    float t_max = min(depth, 420.0);
    // skip rays that never come near anything hot: below the vent top and inside the maps
    const int STEPS = 72;
    uint2 px = uint2(ctx.uv * ctx.size);
    // ordered 4x4 offsets (plus a per-frame turn): the upsampling pass averages them out
    static const float BAYER[16] = { 0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0 };
    float jitter = frac((BAYER[(px.x % 4u) + 4u * (px.y % 4u)] + 0.5) / 16.0 + 0.618 * float(ctx.frame % 8u));
    float3 S = normalize(i.sun_dir);
    float cosine = dot(dir, S);
    float phase = 0.75 * hg(cosine, 0.62) + 0.25 * hg(cosine, -0.2);
    float T = 1.0;
    float3 L = float3(0.0);
    // steps lengthen with distance: fine near the lens, coarse far away
    float t0 = 0.4;
    float ratio = pow(t_max / t0, 1.0 / float(STEPS));
    float ta = t0;
    for (int s = 0; s < STEPS && ta < t_max; s++) {
        float tb = min(ta * ratio, t_max);
        float tm = lerp(ta, tb, jitter);
        float3 p = i.cam_pos + dir * tm;
        float2 uv = map_uv(p, i);
        if (uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0) {
            float gy = compositor_sample(i.ground, uv).x * i.height_range + i.height_min;
            float heat = compositor_sample(i.heat, uv).x;
            float sigma = steam_density(p, ctx.time, i, gy, heat);
            if (sigma > 1e-5) {
                // light reaching this point: the sun through the steam above it, and the sky
                float shade = 0.0;
                for (int k = 1; k <= 3; k++) {
                    float3 ps = p + S * (float(k) * 1.6);
                    float2 us = map_uv(ps, i);
                    float gs = compositor_sample(i.ground, us).x * i.height_range + i.height_min;
                    shade += steam_density(ps, ctx.time, i, gs, compositor_sample(i.heat, us).x) * 1.6;
                }
                float3 light = i.sun_radiance * phase * exp(-shade * 1.2) + i.sky_radiance * (0.55 + 0.45 * exp(-shade));
                float dt = tb - ta;
                float a = 1.0 - exp(-sigma * dt);
                L += T * a * light;
                T *= 1.0 - a;
            }
        }
        ta = tb;
    }
    return float4(L, T);
}
