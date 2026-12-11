// The terminator sky: the simulated air (a lat-long image from 10_sky.py), the star's real disc
// for camera rays, and the stars of the night side.
// Lighting reads only the air; the star's light comes from the sun light in the scene, so the
// disc is drawn for the camera alone and nothing is counted twice.
import vork;

struct Inputs {
    Image sky;                    // lat-long sky radiance without the disc
    Image disc;                   // 256x1: mean disc radiance vs true elevation, -1..7 degrees
    float3 sun = float3(1.0, 0.028, 0.0);   // unit vector to the disc centre (true position)
    float half_angle = 0.031;     // angular radius of the star, radians
    float pressure = 0.7;         // bar, scales refraction
    float star_gain = 0.0;        // radiance of a magnitude-0 star's pixel peak; 0 disables stars
    float disc_gain = 1.0;
    float sky_gain = 1.0;
};

uint hash3(uint x, uint y, uint z) {
    uint h = x * 0x9E3779B1u ^ y * 0x85EBCA77u ^ z * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}
float unit(uint h) { return float(h >> 8) * (1.0 / 16777216.0); }

// Bennett's refraction for apparent elevation in degrees -> lift in degrees
float refraction_deg(float e, float pressure) {
    float ee = max(e, -1.0);
    return pressure * (1.0 / tan(radians(ee + 7.31 / (ee + 4.4)))) / 60.0;
}

float3 limb(float mu) {
    // quadratic limb darkening of a 2700 K photosphere, stronger toward the blue; unit disc mean
    float3 u1 = float3(0.52, 0.68, 0.82);
    float3 u2 = float3(0.26, 0.22, 0.14);
    float a = 1.0 - mu;
    float3 I = 1.0 - u1 * a - u2 * a * a;
    return max(I, 0.0) / (1.0 - u1 / 3.0 - u2 / 6.0);
}

float spots(float3 n) {
    // a handful of starspot groups fixed on the photosphere (M dwarfs are heavily spotted)
    static const float4 S[7] = {
        float4(-0.31, 0.24, 0.92, 0.17), float4(-0.12, 0.33, 0.937, 0.075),
        float4(0.40, -0.05, 0.915, 0.21),  float4(0.58, 0.10, 0.81, 0.08),
        float4(0.05, 0.55, 0.83, 0.10),  float4(-0.60, -0.05, 0.80, 0.11),
        float4(0.20, 0.72, 0.66, 0.07) };
    float k = 1.0;
    for (int j = 0; j < 7; j++) {
        float ang = acos(clamp(dot(n, normalize(S[j].xyz)), -1.0, 1.0));
        float r = S[j].w;
        // ragged edge
        float wob = 1.0 + 0.25 * sin(atan2(n.y - S[j].y, n.x - S[j].x) * 5.0 + float(j) * 1.7);
        float umbra = smoothstep(r * 0.55 * wob, r * 0.38 * wob, ang);
        float pen = smoothstep(r * wob, r * 0.7 * wob, ang);
        k *= 1.0 - 0.42 * pen - 0.38 * umbra;
    }
    return k;
}

float3 star_field(float3 d, float gain) {
    // one star per cell of a cube-map grid; magnitudes follow the real sky's steep count law
    float3 a = abs(d);
    float m = max(a.x, max(a.y, a.z));
    float2 uv; uint face;
    if (m == a.x) { uv = d.zy / a.x; face = d.x > 0 ? 0u : 1u; }
    else if (m == a.y) { uv = d.xz / a.y; face = d.y > 0 ? 2u : 3u; }
    else { uv = d.xy / a.z; face = d.z > 0 ? 4u : 5u; }
    const float N = 90.0;
    float2 g = (uv * 0.5 + 0.5) * N;
    float2 c = floor(g);
    uint h = hash3(uint(c.x), uint(c.y), face * 7919u + 13u);
    float2 p = c + 0.15 + 0.7 * float2(unit(h), unit(hash3(h, 1u, 2u)));
    float2 q = (g - p) / N * 2.0;                       // offset in tangent units (~radians near face centre)
    float r2 = dot(q, q);
    float u = unit(hash3(h, 5u, 9u));
    float mag = 6.5 - 7.5 * pow(u, 7.0) - 1.2 * u;     // most are faint; a few reach magnitude -1
    float flux = pow(10.0, -0.4 * mag);
    float sigma = 0.00042;                              // about 0.024 degrees: one pixel at 24 mm
    float t = unit(hash3(h, 3u, 4u));                  // colour temperature class
    float3 col = lerp(float3(1.0, 0.72, 0.5), float3(0.75, 0.85, 1.0), t * t);
    return gain * flux * col * exp(-r2 / (2.0 * sigma * sigma));
}

float3 environment(EnvironmentContext ctx, Inputs i) {
    float3 d = normalize(ctx.direction);
    float u = dot(d.xz, d.xz) > 0 ? atan2(d.z, d.x) / TAU + 0.5 : 0.5;
    float2 uv = float2(u, acos(clamp(d.y, -1.0, 1.0)) / PI);
    float3 L = i.sky_gain * sample(i.sky, uv, ctx).rgb;
    if (!ctx.camera) return L;

    // the disc, seen through refraction: apparent elevation -> true elevation
    float e_app = degrees(asin(clamp(d.y, -1.0, 1.0)));
    float e_true = radians(e_app - refraction_deg(e_app, i.pressure));
    float az = atan2(d.z, d.x);
    float az_s = atan2(i.sun.z, i.sun.x);
    float e_s = asin(i.sun.y);
    float3 t = float3(cos(e_true) * cos(az), sin(e_true), cos(e_true) * sin(az));
    float cosang = dot(t, normalize(i.sun));
    float rho = acos(clamp(cosang, -1.0, 1.0)) / i.half_angle;
    if (rho < 1.0) {
        float mu = sqrt(max(1.0 - rho * rho, 0.0));
        // disc-plane coordinates for the spots
        float dx = (az - az_s) * cos(e_s) / i.half_angle;
        float dy = (e_true - e_s) / i.half_angle;
        float3 n = float3(dx, dy, mu);
        float tv = clamp((degrees(e_true) + 1.0) / 8.0, 0.0, 1.0);
        float3 through = sample(i.disc, float2(tv, 0.5), ctx).rgb;
        float edge = smoothstep(1.0, 0.985, rho);
        L += i.disc_gain * through * limb(mu) * spots(normalize(n)) * edge;
    }
    if (i.star_gain > 0.0 && d.y > -0.02) L += star_field(d, i.star_gain);
    return L;
}
