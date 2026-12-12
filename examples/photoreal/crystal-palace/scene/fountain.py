"""Glass and spray in metres from the basin floor."""

from math import *
from random import Random
from scipy.spatial.transform import Rotation


def build(G, obj, mat, leaf, q):
    rng = Random(9281)
    u = rng.uniform
    mat(
        "cut",
        [0.64, 0.77, 0.82],
        specular_roughness=0.017,
        transmission_weight=1.0,
    )
    mat(
        "jet",
        [0.67, 0.78, 0.79],
        specular_roughness=0.048,
        geometry_thin_walled=True,
        transmission_weight=1.0,
    )
    mat("silver",[.61,.59,.51],base_metalness=.94,specular_roughness=.15)
    mat("foam", [0.47, 0.56, 0.59], specular_roughness=0.26)

    def turn(name, profile, m="cut", n=64):
        G[name] = dict(std="revolve", profile=profile, segments=n)
        obj(m, [0, 0, -19], [1, 1, 1], name)

    def at(a, d, h):
        return [d * cos(a), h, -19 + d * sin(a)]

    def rod(a, r, y, w, h, tilt=0, m="cut"):
        rot = Rotation.from_euler("YZ", [-a, -tilt]).as_quat().tolist()
        obj(m, at(a, r, y), (w, h, w), "c", rot)

    turn(
        "rim",
        [
            [0, 0.02],
            [3.44, 0.02],
            [3.48, 0.09],
            [3.45, 0.18],
            [3.44, 0.27],
            [3.52, 0.31],
            [3.51, 0.37],
            [3.48, 0.395],
            [3.26, 0.395],
            [3.24, 0.31],
            [3.24, 0.06],
            [0, 0.06],
        ],
        "stone",
        128,
    )

    turn(
        "base",
        [
            [0, 0.26],
            [1.12, 0.26],
            [1.12, 0.43],
            [1, 0.48],
            [1, 0.65],
            [0.87, 0.76],
            [0.8, 0.86],
            [0.48, 1.1],
            [0.38, 1.13],
            [0.38, 1.19],
            [0.24, 1.29],
            [0.18, 2.57],
            [0.43, 2.78],
            [0, 2.78],
        ],
        n=12,
    )
    profile=[[0,1.013],[.048,1.013],[.061,1.071]]
    for y in (1.13,1.24,2.47,2.56):
        profile.extend([[.038,y-.041],[.072,y-.017],[.076,y+.006],[.038,y+.041]])
    profile.extend([[.091,2.63],[.091,2.71],[.062,2.72],[.058,2.81],[0,2.81]])
    G["pier"]=dict(std="revolve",profile=profile,segments=12)
    for k in range(12):
        t=k*pi/6
        obj("cut",at(t,.65,0),[1,1,1],"pier")
        rod(t,.97,.719,.084,.431,m="silver")
        obj("cut",at(t,1.028,1.042),(.124,.176,.124),"s")
        rod(t,.65,2.87,.088,.12,m="silver")
    for name, y, rad in [("lower", 2.84, 1.29), ("upper", 5.38, 0.55)]:
        turn(
            name,
            [
                [0, y + 0.47 * rad],
                [0.63 * rad, y + 0.39 * rad],
                [0.89 * rad, y + 0.24 * rad],
                [rad, y + 0.04],
                [rad, y],
                [0.97 * rad, y],
                [0.86 * rad, y + 0.19 * rad],
                [0.6 * rad, y + 0.34 * rad],
                [0, y + 0.43 * rad],
            ],
        )
        for j in range(36):
            a = 2 * pi * j / 36
            rod(a, rad * 0.87, y + 0.19 * rad, 0.019, 0.43 * rad, -0.73,"silver")
            obj("cut", at(a, rad, y - 0.091), (0.071, 0.167, 0.071), "s")
            obj("cut", at(a, rad, y - 0.227), (0.062, 0.09, 0.062), "s")
    turn(
        "basket",
        [
            [0, 3.473],
            [0.43, 3.475],
            [0.77, 3.57],
            [1, 3.87],
            [0.95, 3.93],
            [0.73, 3.62],
            [0.39, 3.52],
            [0, 3.517],
        ],
    )
    for j in range(28):
        a = 2 * pi * j / 28
        rod(a, 0.73, 3.61, 0.026, 0.77, 0.79,"silver")
        obj("cut", at(a, 1.06, 3.95), (0.115, 0.118, 0.115), "s")
    # Cut the decorative collars into the stem so no second glass surface
    # crosses the shaft. Split it at the upper saucer.
    def collars(heights,radius,outer):
        return [[radius(y)+f*(outer-radius(y)),y+dy] for y in heights
                for dy,f in [(-.045,0),(-.027,.78),(.002,1),(.031,.73),(.045,0)]]
    turn("spire",[[0,3.524],[.23,3.524],
                  *collars([4.35,4.57,4.68],lambda y:.19,.27),
                  [.19,4.84],[.32,5.05],[.29,5.21],[.18,5.34],[.17,5.586],[0,5.586]],n=12)
    turn("needle",[[0,5.647],[.17,5.647],
                   *collars([5.86,6.14,6.55,7.04,7.48,7.81],lambda y:.05+.04*(8-y),.17),
                   [.051,7.95],[0,8.1]],n=12)
    # Parabolic falls. Fine drops loop on the same paths as the continuous filaments.
    for index, (n, y0, d0, d1, rise, end) in enumerate(
        [
            (52, 2.86, 1.29, 1.51, 0.05, 0.33),
            (31, 3.87, 0.94, 2.64, 1.32, 0.33),
            (17, 5.91, 0.32, 0.81, 0.17, 3.84),
            (42, 8, 0.06, 1.18, 1.09, 3.9),
        ]
    ):
        for j in range(n):
            a = j * 2 * pi / n + index + u(-.018,.018)
            dx = (d1 - d0) * u(0.84, 1.14)
            dy = rise * u(0.42, 1.39)
            dur = (sqrt(2 * 9.81 * dy) + sqrt(2 * 9.81 * (y0 + dy - end))) / 9.81

            def pt(t):
                return at(
                    a,
                    d0 + dx * t,
                    y0 + sqrt(19.62 * dy) * dur * t - 4.905 * (dur * t) ** 2,
                )

            for k in range(rng.randint(3, 14)):
                t = (k + 0.5) / 36
                vy = sqrt(19.62 * dy) * dur - 9.81 * dur**2 * t
                rod(
                    a,
                    d0 + dx * t,
                    pt(t)[1],
                    u(0.007, 0.019) * (1 - 0.75 * t),
                    hypot(dx, vy) / 36 + 0.002,
                    atan2(dx, vy),
                    "jet",
                )
            for k in range(22):
                a += u(-0.009,0.009)
                dx *= u(.976,1.024)
                keys = [[dur * l / 24, pt(l / 24)] for l in range(25)]
                obj(
                    "foam",
                    pt(0),
                    (u(0.008, 0.021), u(0.014, 0.065), u(0.008, 0.021)),
                    "s",
                    name=f"drop{index}_{j}_{k}",
                    animation=[
                        dict(
                            loop=True,
                            offset=dur * (k + u(0, 1)) / 22,
                            tracks=[dict(path=["translation"], keys=keys)],
                        )
                    ],
                )
            if end < 1:
                for k in range(6):
                    obj(
                        "foam",
                        at(
                            a + u(-0.03, 0.03),
                            d0 + dx + u(-0.08, 0.08),
                            0.342 + u(0, 0.044),
                        ),
                        (0.029, u(0.017, 0.078), 0.024),
                        "s",
                    )


def pool(p,G,buffers,obj):
    import numpy as np
    z,x=np.mgrid[-3.25:3.25:341j,-3.25:3.25:341j]
    h=.324+.0016*np.sin(x*24+2*np.sin(13*z))+.001*np.cos(z*47+x*23)
    for j in range(11):
        a=1+j*2*pi/19
        d=np.hypot(z-2.24*sin(a),x-2.24*cos(a))
        h+=.004*np.cos(65*d+j)*np.exp(-d*3)
    dz,dx=np.gradient(h,6.5/340)
    n=np.stack([-dx,np.ones_like(h),-dz],axis=-1)
    n/=np.linalg.norm(n,axis=-1,keepdims=True)
    i=np.arange(h.size).reshape(h.shape)[:-1,:-1]
    i=i[np.hypot(x[:-1,:-1],z[:-1,:-1])<3.30]
    with (p/'pool.bin').open('wb') as f:
        for k,data,t in [('surf',np.stack([x,h,z],axis=-1),'vec3'),('norm',n,'vec3'),('tri',i[:,None]+[0,341,1,1,341,342],'u32')]:
            buffers[k]=dict(type=t,file='pool.bin',offset=f.tell(),count=data.size//(3 if t=='vec3' else 1))
            data.astype('<u4' if t=='u32' else '<f4').tofile(f)
    G['pool']=dict(attributes=dict(POSITION='surf',NORMAL='norm'),indices='tri')
    obj('water',[0,0,-19],[1,1,1],'pool')
