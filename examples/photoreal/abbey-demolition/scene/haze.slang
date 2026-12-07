import vork;

public struct Inputs { public float density = 0.012; };

// Still air inside the nave: fine dust that shows the sun shafts before anything moves.
public MediumCoefficients medium(MediumContext ctx, Inputs inputs)
{
    MediumCoefficients m;
    float d = inputs.density;
    m.scattering = float3(0.96, 0.93, 0.86) * d;
    m.absorption = float3(0.04, 0.05, 0.07) * d;
    m.anisotropy = 0.55;
    return m;
}
