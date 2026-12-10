// A wire spring bending as a cantilever: `u` runs 0 at the anchor to 1 at the tip.
import vork;

struct Inputs {
    float deflection = 0.0;       // tip movement, mm
    float2 direction = float2(1.0, 0.0);
    Attribute<float> u;
    float3 color = float3(0.72, 0.73, 0.75);
    float roughness = 0.18;
};

float3 displace(DisplacementContext ctx, Inputs inputs) {
    float u = read_attribute(inputs.u, ctx);
    float shape = 0.5 * u * u * (3.0 - u);
    return float3(inputs.direction * (inputs.deflection * shape), 0.0);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = inputs.color;
    c.base_metalness = 1.0;
    c.specular_roughness = inputs.roughness;
    return c;
}
