// Studio light card: an emitting panel that falls off toward its edges, so its
// reflection in polished metal has the soft border of a real softbox or a lit diffuser.
// A ramp across the card (a softbox feathered off, or half covered by a flag) is what puts
// a gradient into flat polished steel instead of one even tone.
import vork;

struct Inputs {
    float luminance = 1.0;
    float3 color = float3(1.0, 1.0, 1.0);
    float edge = 0.22;          // width of the falloff, fraction of the card
    float2 hot = float2(0.5, 0.5);   // centre of the hot spot in card uv
    float hot_gain = 0.0;       // extra brightness at the hot spot
    float hot_size = 0.35;
    float3 ramp_axis = float3(0.0, 0.0, 0.0);    // world direction of the ramp; zero for none
    float3 ramp_origin = float3(0.0, 0.0, 0.0);  // world point where the ramp is half way (m)
    float ramp_width = 0.1;     // distance over which the card goes from dark to full (m)
    float ramp_floor = 0.0;     // brightness of the dark side, fraction of full
    float ramp_gamma = 1.0;
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    float2 uv = ctx.TEXCOORD_0;
    float2 d = min(uv, 1.0 - uv);
    float v = smoothstep(0.0, inputs.edge, d.x) * smoothstep(0.0, inputs.edge, d.y);
    float h = exp(-dot(uv - inputs.hot, uv - inputs.hot) / (inputs.hot_size * inputs.hot_size));
    float ramp = 1.0;
    if (dot(inputs.ramp_axis, inputs.ramp_axis) > 0.0) {
        float x = dot(ctx.POSITION - inputs.ramp_origin, normalize(inputs.ramp_axis)) / inputs.ramp_width + 0.5;
        ramp = lerp(inputs.ramp_floor, 1.0, pow(saturate(x), inputs.ramp_gamma));
    }
    Closure c = unlit(float3(0.0, 0.0, 0.0));
    c.emission_luminance = inputs.luminance * v * ramp * (1.0 + inputs.hot_gain * h);
    c.emission_color = inputs.color;
    return c;
}
