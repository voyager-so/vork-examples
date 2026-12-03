import vork;
import vork_sampling;
// A tilt lens (Scheimpflug).  Thin-lens optics as std/camera, but the plane of focus is tilted about the camera's
// horizontal axis by `tilt` radians.  tilt = 0 is an ordinary lens (focus plane square to the view axis).
// tilt > 0 is the "miniature" reverse tilt: the plane of focus swings toward the camera's own rays, so only a band
// across the frame meets it and everything above and below that band defocuses quickly.  tilt < 0 swings it toward
// the ground (the architect's use: everything on the ground sharp).  The focus band passes through the point
// focus_distance metres along the view axis.
struct Inputs {
    float lens = 50.;           // mm
    float sensor_width = 36.;   // mm, horizontal fit
    float focus_distance = 2.;  // metres along the view axis
    float aperture_fstop = 2.8;
    uint aperture_blades = 7;
    float aperture_rotation = 0.;
    float tilt = 0.;            // radians, swing of the focus plane about the camera's right axis
    float clip_start = .01;
    float clip_end = 100.;
};

CameraRay camera(CameraContext ctx, Inputs i) {
    let aspect = ctx.film_size.x / ctx.film_size.y;
    let half_w = .5 * i.sensor_width / i.lens;
    let film = (ctx.uv * float2(2., -2.) + float2(-1., 1.)) * float2(half_w, half_w / aspect);
    let d = normalize(ctx.forward + film.x * ctx.right + film.y * ctx.up);        // chief ray through the lens centre
    let fd = ctx.focus_distance > 0. ? ctx.focus_distance : i.focus_distance;
    let n = cos(i.tilt) * ctx.forward + sin(i.tilt) * ctx.up;                    // focus-plane normal
    let F = ctx.origin + fd * ctx.forward;                                       // a point on the focus plane
    let dn = dot(d, n);
    var t = dn > 1e-4 ? dot(F - ctx.origin, n) / dn : 1e4;                       // chief ray meets the focus plane
    t = clamp(t, .02, 1e4);
    let P = ctx.origin + t * d;
    let R = i.lens * .001 / (2. * i.aperture_fstop);
    let a = aperture_point(polar_disk(ctx.lens_sample), float4(float(i.aperture_blades), i.aperture_rotation, 1., 0.)) * R;
    CameraRay r;
    r.origin = ctx.origin + a.x * ctx.right + a.y * ctx.up;
    r.direction = normalize(P - r.origin);
    let cosine = max(dot(r.direction, ctx.forward), 1e-3);
    r.t_min = i.clip_start / cosine;
    r.t_max = i.clip_end / cosine;
    return r;
}
