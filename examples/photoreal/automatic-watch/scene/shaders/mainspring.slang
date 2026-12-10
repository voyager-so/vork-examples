// Mainspring in its barrel. Vertices carry (arc length from the arbor, lateral offset);
// `wound` is the length coiled tight on the arbor. The rest lies against the barrel wall,
// with a loose bridge between the two packs. Same expressions as springs.mainspring_curve.
import vork;

struct Inputs {
    float wound = 100.0;          // mm of spring on the arbor
    float length = 382.3767;
    float thickness = 0.105;
    float barrel_radius = 5.35;
    float arbor_radius = 1.75;
    float bridge = 46.0;
    Attribute<float2> sl;
    float3 color = float3(0.60, 0.62, 0.66);
    float roughness = 0.24;
};

float radius_at(float s, Inputs i, out float slope) {
    float e = i.thickness, a = i.wound, b = i.wound + i.bridge;
    float ra = sqrt(i.arbor_radius * i.arbor_radius + e * a / PI);
    float rb = sqrt(i.barrel_radius * i.barrel_radius - e * (i.length - b) / PI);
    if (s <= a) {
        float r = sqrt(i.arbor_radius * i.arbor_radius + e * s / PI);
        slope = e / (2.0 * PI * r);
        return r;
    }
    if (s >= b) {
        float r = sqrt(i.barrel_radius * i.barrel_radius - e * (i.length - s) / PI);
        slope = e / (2.0 * PI * r);
        return r;
    }
    float x = (s - a) / i.bridge;
    slope = (rb - ra) * 6.0 * x * (1.0 - x) / i.bridge;
    return ra + (rb - ra) * x * x * (3.0 - 2.0 * x);
}

float3 displace(DisplacementContext ctx, Inputs inputs) {
    float2 sl = read_attribute(inputs.sl, ctx);
    float s = sl.x;
    float e = inputs.thickness, a = inputs.wound, b = inputs.wound + inputs.bridge;
    float slope;
    float r = radius_at(s, inputs, slope);
    float ra = sqrt(inputs.arbor_radius * inputs.arbor_radius + e * a / PI);
    float rb = sqrt(inputs.barrel_radius * inputs.barrel_radius - e * (inputs.length - b) / PI);
    // angle from this point out to the hook on the barrel wall (which stays at angle 0)
    float turn = (2.0 * PI / e) * (inputs.barrel_radius - max(r, rb));
    if (s < b) {
        float lo = max(s, a);
        const int steps = 48;
        float h = (b - lo) / float(steps);
        float acc = 0.0;
        for (int k = 0; k < steps; k++) {
            float sk;
            float rk = radius_at(lo + (float(k) + 0.5) * h, inputs, sk);
            acc += sqrt(max(0.0, 1.0 - sk * sk)) / rk;
        }
        turn += acc * h;
    }
    if (s < a)
        turn += (2.0 * PI / e) * (ra - r);
    float phi = -turn;
    float dphi = sqrt(max(0.0, 1.0 - slope * slope)) / r;
    float cp = cos(phi), sp = sin(phi);
    float2 tangent = normalize(float2(slope * cp - r * dphi * sp, slope * sp + r * dphi * cp));
    float2 left = float2(-tangent.y, tangent.x);
    float2 pos = float2(r * cp, r * sp) + sl.y * left;
    return float3(pos - ctx.POSITION.xy, 0.0);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = inputs.color;
    c.base_metalness = 1.0;
    c.specular_roughness = inputs.roughness;
    return c;
}
