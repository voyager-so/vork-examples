import vork;
struct Inputs {};
float4 composite(CompositeContext ctx, Inputs inputs) {
    return compositor_sample(ctx.uv);
}
