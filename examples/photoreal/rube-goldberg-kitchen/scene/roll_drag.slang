import sim;

// Rolling resistance the solver does not model: a horizontal drag on chosen bodies so that spilled cereal,
// the spent melon and the apple come to rest instead of rolling for ever.
public struct Inputs {
    public float first_puff;   // ids at or above this are cereal
    public float puff_drag;    // 1/s
    public float melon_id;
    public float melon_after;  // s
    public float melon_drag;   // 1/s
    public float apple_after;
    public float apple_drag;
};

public float3 force(Point p, Inputs i) {
    float k = 0.0;
    float id = float(p.id);
    if (id >= i.first_puff) k = i.puff_drag;
    else if (id == i.melon_id && p.time > i.melon_after) k = i.melon_drag;
    else if (id == 0.0 && p.time > i.apple_after) k = i.apple_drag;
    return float3(-k * p.velocity.x, 0.0, -k * p.velocity.z);
}
