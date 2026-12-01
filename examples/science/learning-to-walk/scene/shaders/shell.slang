// See-through body shell: plain alpha, a uniform tint, a little more opaque and brighter
// towards the silhouette (facing-ratio rim). No refraction, no scattering.
import vork;

struct Inputs {
    float3 tint = float3(0.80, 0.88, 0.97);
    float3 rim_tint = float3(0.96, 0.98, 1.0);
    float base_opacity = 0.05;   // facing the camera
    float rim_opacity = 0.50;    // at the silhouette
    float rim_power = 2.2;
    float back_faces = 0.35;     // opacity scale for faces seen from inside
    float brightness = 0.9;      // scene-linear radiance of the tint
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    float facing = saturate(abs(dot(normalize(ctx.NORMAL), ctx.incoming)));
    float rim = pow(1.0 - facing, inputs.rim_power);
    Closure c = unlit(lerp(inputs.tint, inputs.rim_tint, rim) * inputs.brightness);
    float side = ctx.front_facing ? 1.0 : inputs.back_faces;
    c.geometry_opacity = lerp(inputs.base_opacity, inputs.rim_opacity, rim) * side;
    return c;
}
