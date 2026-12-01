import vork;
// GoPro-style full-frame fisheye: equidistant mapping (angle from the axis grows linearly with image radius),
// horizontal field of view `hfov` (radians). Rolling shutter: rows are read top to bottom over `readout`
// of a frame; `rs_yaw`/`rs_pitch` are the camera's rotation per frame (radians, from the animation), so each
// row sees the head turned by the amount it moved while the sensor was being read.
struct Inputs { float hfov = 2.6; float readout = 0.55; float rs_yaw = 0.0; float rs_pitch = 0.0; float rs_roll = 0.0; };
float3 rot(float3 v, float3 k, float a) { float c = cos(a), s = sin(a); return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c); }
CameraRay camera(CameraContext c, Inputs i) {
    float2 p = (c.uv - 0.5) * c.film_size / (0.5 * c.film_size.x);
    float r = length(p);
    float theta = r * i.hfov * 0.5;
    float3 d = c.forward * cos(theta) + (c.right * p.x - c.up * p.y) * (sin(theta) / max(r, 1e-8));
    float s = (c.uv.y - 0.5) * i.readout;
    d = rot(d, c.up, i.rs_yaw * s);
    d = rot(d, c.right, i.rs_pitch * s);
    d = rot(d, c.forward, i.rs_roll * s);
    CameraRay ray; ray.origin = c.origin; ray.direction = normalize(d); ray.t_min = 0.002; ray.t_max = 400.0;
    return ray;
}
