import vork;
import std.view;
import blender.display_lut;
// AgX with a saturation grade in scene-linear light before the display transform.
struct Inputs {
    float exposure = 0.;
    float saturation = 1.;
    int look = 1;              // AgX look index (1 = Punchy)
    Image lut;                 // Blender's AgX view baked per look (agx.exr, copied beside the scene)
};
ViewResult view(ViewContext ctx, Inputs i) {
    float3 c = view_linear_rec709(ctx) * exp2(i.exposure);
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    ctx.color = max(lerp(float3(l), c, i.saturation), float3(0.));
    return finish_view(display_lut(ctx, i.lut, i.look, 10.), ctx, 1.);
}
