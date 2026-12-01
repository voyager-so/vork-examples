// Sea water body: constant absorption and scattering per metre inside a closed carrier just under the surface.
// Absorption is pure-water-like (red dies in metres, blue travels tens of metres); scattering is forward-peaked
// particle scattering, which with the absorption gives the deep blue-green upwelling colour.
import vork;
struct Inputs {
    float3 absorption = float3(0.30, 0.055, 0.03);
    float3 scattering = float3(0.05, 0.06, 0.07);
    float anisotropy = 0.8;
};
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    MediumCoefficients m;
    m.absorption = inputs.absorption;
    m.scattering = inputs.scattering;
    m.anisotropy = inputs.anisotropy;
    return m;
}
