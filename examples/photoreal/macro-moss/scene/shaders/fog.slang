// Morning ground mist inside a closed box carrier: density falls off exponentially with height.
// Uses the carrier-local position (bounded by the box) so the extinction majorant can be certified.
// local_offset = world height of the carrier's local origin minus the mist's base height.
import vork;
struct Inputs {
    float3 absorption = float3(0.002);
    float3 scattering = float3(0.05);
    float anisotropy = 0.7;
    float local_offset = 6.0;
    float falloff = 0.2;
};
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    float h = clamp(ctx.position.y + inputs.local_offset, 0.0, 20.0);
    float scale = exp(-inputs.falloff * h);
    MediumCoefficients m;
    m.absorption = inputs.absorption * scale;
    m.scattering = inputs.scattering * scale;
    m.anisotropy = inputs.anisotropy;
    return m;
}
