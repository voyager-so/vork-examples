// Mist held between the stalks: humid air cooled under the canopy, thicker in drifting
// banks and in a shallow layer over the wet ground and the hot pools. Carried by a closed
// box around the forest; the density fades to nothing at the box faces so the box is
// never seen.
import vork;
import gm_noise;

struct Inputs {
    float density = 0.012;        // background extinction, per metre
    float banks = 0.03;           // extra in the drifting banks
    float ground = 0.035;         // extra in the layer hugging the ground
    float ground_height = 1.4;    // metres
    float top = 44.0;             // world height where the mist thins out
    float3 box_min = float3(-140.0, -4.0, -36.0);
    float3 box_max = float3(140.0, 52.0, 135.0);
    float edge = 18.0;            // fade width at the faces
    float3 wind = float3(0.05, 0.0, -0.03);   // m/s: the air here barely moves
    float anisotropy = 0.7;
};

MediumCoefficients medium(MediumContext ctx, Inputs i) {
    float3 p = ctx.world_position;
    float3 q = p - i.wind * ctx.time;
    float3 dlo = (p - i.box_min) / i.edge, dhi = (i.box_max - p) / i.edge;
    float fade = saturate(min(min(dlo.x, dhi.x), min(dlo.z, dhi.z))) * saturate(dhi.y * 2.0);
    float bank = saturate(gm_fbm3(q * float3(0.045, 0.11, 0.045), 4, 61u) * 1.6 + 0.25);
    float wisp = saturate(gm_fbm3(q * float3(0.33, 0.5, 0.33) + 7.0, 3, 62u) * 1.3 + 0.45);
    float canopy = saturate((i.top - p.y) / 14.0);
    float low = saturate(1.0 - (p.y - 0.2) / i.ground_height);
    float low_patch = saturate(gm_fbm3(q * float3(0.16, 0.6, 0.16) + 3.0, 3, 63u) * 1.8 + 0.3);
    float sigma = (i.density * (0.55 + 0.45 * wisp) + i.banks * bank * bank * wisp) * canopy
                + i.ground * low * low * low_patch;
    sigma = max(sigma * fade, 0.0);
    MediumCoefficients m = {};
    m.scattering = float3(sigma);
    m.absorption = float3(sigma * 0.004);
    m.anisotropy = i.anisotropy;
    return m;
}
