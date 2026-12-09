// Bounded alpine valley aerial haze & low-sun light-shaft atmosphere carrier.
// Rayleigh-biased cool blue aerial perspective blues the distant mountain ridges while
// warm Mie forward-scattering (anisotropy ~0.58) carves dramatic light shafts past crags!
import vork;

public struct Inputs {
    public float density = 0.0022;      // base extinction per metre at valley floor
    public float falloff = 0.015;       // exponential height falloff (per metre)
    public float base_height = -18.0;   // world Y reference
    public float anisotropy = 0.56;     // Mie forward scattering for raking sun shafts
    public float3 scatter_tint = float3(0.62, 0.78, 1.00);
};

public MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    float h = max(ctx.world_position.y - inputs.base_height, 0.0);
    // Soft edge fade near carrier box walls so no hard fog seam ever appears
    float3 e = 1.0 - abs(ctx.position);
    float edge = smoothstep(0.0, 0.14, min(e.x, min(e.y, e.z)));
    float d = inputs.density * exp(-h * inputs.falloff) * edge;

    MediumCoefficients m = {};
    m.scattering = inputs.scatter_tint * d;
    m.absorption = float3(0.04, 0.05, 0.06) * d;
    m.anisotropy = inputs.anisotropy;
    return m;
}
