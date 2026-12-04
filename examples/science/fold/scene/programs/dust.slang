// Dust motes as pure functions of time: each point carries a random seed in [0,1); integer
// hashes of it set drift phases, rates and a slow tumble that makes a mote flash in the sun.
// Thin-walled rough dielectric spheres flare when backlit by the sun and stay dim in shade.
import vork;

struct Inputs {
    Attribute<float> seed;
    float drift = 1.0;                         // scales wander amplitude
    float3 wind = float3(0.0015, 0.0022, 0.0008); // metres per second, steady air drift
    float3 color = float3(0.92, 0.88, 0.80);
    float twinkle = 0.7;                       // 0 = steady, 1 = deep flashes
    float roughness = 0.35;
};

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float u01(uint h) { return float(h & 0xffffffu) * (1.0 / 16777216.0); }

float3 displace(DisplacementContext ctx, Inputs i) {
    uint h = pcg(uint(read_attribute(i.seed, ctx) * 16777216.0));
    float3 ph = float3(u01(h), u01(pcg(h + 1u)), u01(pcg(h + 2u))) * 6.2831853;
    float3 fr = 0.5 + float3(u01(pcg(h + 3u)), u01(pcg(h + 4u)), u01(pcg(h + 5u)));
    float t = ctx.time;
    float3 off;
    off.x = 0.012 * sin(0.23 * fr.x * t + ph.x) + 0.002 * sin(1.9 * fr.y * t + ph.z);
    off.y = 0.008 * sin(0.17 * fr.y * t + ph.y) + 0.0015 * sin(2.3 * fr.z * t + ph.x);
    off.z = 0.012 * cos(0.19 * fr.z * t + ph.z) + 0.002 * cos(1.4 * fr.x * t + ph.y);
    float3 w = i.wind * (0.6 + 0.8 * float3(u01(pcg(h + 6u)), u01(pcg(h + 7u)), u01(pcg(h + 8u))));
    return off * i.drift + w * t;
}

Closure surface(ShadingContext ctx, Inputs i) {
    uint h = pcg(uint(read_attribute(i.seed, ctx).value * 16777216.0));
    float rate = 0.6 + 2.4 * u01(pcg(h + 9u));
    float s = 0.5 + 0.5 * sin(rate * ctx.time + 6.2831853 * u01(pcg(h + 10u)));
    float flash = lerp(1.0, 0.25 + 1.5 * s * s * s, i.twinkle);
    Closure c = {};
    // A rough thin dielectric shell: a peaked forward lobe, so motes flare when they sit
    // between the camera and the sun, as real motes do, and stay faint otherwise.
    c.base_color = saturate(i.color * flash);
    c.transmission_weight = 1.0;
    c.transmission_color = saturate(i.color * flash);
    c.specular_roughness = i.roughness;
    c.geometry_thin_walled = true;
    return c;
}
