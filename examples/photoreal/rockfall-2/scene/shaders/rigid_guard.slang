// Safety velocity guard for rigid-body avalanche solver.
// Zero force for all realistic rockfall velocities (<= 36 m/s, preserving Shot 2
// and all ballistic leaps identically); smoothly brakes any unphysical
// rigid_sweeps_exhausted spike above 36 m/s on the road deck so no cobble or
// wooden fence rail ever teleports across a frame.
import sim;

public struct Inputs {
    public float max_speed = 36.0;
    public float inv_dt = 240.0;
}

public float3 force(Point p, Inputs i) {
    float sp = length(p.velocity);
    if (sp > i.max_speed && p.position.y > -20.0) {
        float excess = sp - i.max_speed;
        return -(p.velocity / sp) * min(excess * i.inv_dt, 6000.0);
    }
    return float3(0.0);
}
