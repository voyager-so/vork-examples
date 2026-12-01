// Saturn's rings: a flat annulus whose colour and opacity come from a radial
// strip (x = radius). Thin-walled, so sunlight also diffuses through to the
// unlit face.
import vork;
struct Inputs { Image strip; float inner=45.; float outer=88.; float brightness=1.; float translucency=.35; float3 tint=float3(1.); };
float ring_t(ShadingContext ctx,float3 world,Inputs inputs) {
    let p=world_to_object(ctx,world);
    return (length(p.xz)-inputs.inner)/(inputs.outer-inputs.inner);
}
Closure surface(ShadingContext ctx,Inputs inputs) {
    let t=ring_t(ctx,ctx.POSITION,inputs);
    var filtered=ctx;
    filtered.duv_dx[0]=float2(ring_t(ctx,ctx.POSITION+ctx.position_dx,inputs)-t,0.);
    filtered.duv_dy[0]=float2(ring_t(ctx,ctx.POSITION+ctx.position_dy,inputs)-t,0.);
    let texel=sample(inputs.strip,float2(clamp(t,.001,.999),.5),filtered);
    Closure c=Closure();
    c.base_color=saturate(texel.rgb*inputs.brightness*inputs.tint);
    c.specular_weight=0.;
    c.geometry_thin_walled=true;
    c.subsurface_weight=inputs.translucency;
    c.subsurface_color=c.base_color;
    c.geometry_opacity=(t<=0. || t>=1.) ? 0. : texel.a;
    return c;
}
