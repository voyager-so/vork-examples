import vork;

struct Inputs { Image source; };

float4 composite(CompositeContext c, Inputs i) {
    return compositor_load(i.source, int2(c.uv * c.size));
}
