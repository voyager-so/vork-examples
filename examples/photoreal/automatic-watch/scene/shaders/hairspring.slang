// Balance spring. The strip's shape for every balance angle was solved as a clamped
// elastica (scene/watch/springs.py); each vertex carries a degree-7 polynomial of its
// radius and polar angle against the balance angle, evaluated here.
import vork;

struct Inputs {
    float theta = 0.0;            // balance angle, radians
    float theta_max = 5.4454273;  // angle the polynomials are normalised to
    Attribute<float4> r0;
    Attribute<float4> r1;
    Attribute<float4> p0;
    Attribute<float4> p1;
    float3 color = float3(0.56, 0.57, 0.58);
    float roughness = 0.16;
    float film = 1.0;
    float film_thickness = 0.068;
    float film_ior = 2.4;
};

float poly(float4 a, float4 b, float x) {
    return a.x + x * (a.y + x * (a.z + x * (a.w + x * (b.x + x * (b.y + x * (b.z + x * b.w))))));
}

float3 displace(DisplacementContext ctx, Inputs inputs) {
    float x = inputs.theta / inputs.theta_max;
    float r = poly(read_attribute(inputs.r0, ctx), read_attribute(inputs.r1, ctx), x);
    float phi = poly(read_attribute(inputs.p0, ctx), read_attribute(inputs.p1, ctx), x);
    return float3(r * cos(phi) - ctx.POSITION.x, r * sin(phi) - ctx.POSITION.y, 0.0);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = inputs.color;
    c.base_metalness = 1.0;
    c.specular_roughness = inputs.roughness;
    c.thin_film_weight = inputs.film;
    c.thin_film_thickness = inputs.film_thickness;
    c.thin_film_ior = inputs.film_ior;
    return c;
}
