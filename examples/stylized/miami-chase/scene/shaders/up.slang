import vork;
struct Inputs { Image world; };
float4 composite(CompositeContext c, Inputs i) {
    int2 p = int2(floor(c.uv * c.size));
    return compositor_load(i.world, int2(p.x / 5, p.y / 5));
}
