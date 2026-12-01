// Gas giant: the albedo map with an authored contrast/saturation grade, since
// the natural map is nearly featureless at shot scale. Lighting is ordinary.
import vork;
struct Inputs { Image albedo; float contrast=1.6; float saturation=1.5; float gain=1.; };
Closure surface(ShadingContext ctx,Inputs inputs) {
    var rgb=sample(inputs.albedo,ctx.TEXCOORD_0,ctx).rgb;
    let pivot=float3(.62,.52,.36);
    rgb=pivot*pow(max(rgb/pivot,1e-4),inputs.contrast);
    let grey=dot(rgb,float3(.2126,.7152,.0722));
    rgb=saturate(lerp(float3(grey),rgb,inputs.saturation)*inputs.gain);
    Closure c=Closure();
    c.base_color=rgb;c.specular_weight=.12;c.specular_roughness=.8;
    return c;
}
