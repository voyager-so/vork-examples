import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io.wavfile import write

R = 48000
N = 20 * R
r = np.random.default_rng(1910)


def noise(n, l, h):
    x = sosfilt(butter(2, [l, h], fs=R, btype="bandpass", output="sos"), r.normal(size=n))
    return x / x.std()


y = np.zeros((N, 2))


def add(t, a, p):
    i = int(R * t)
    b = a[: N - i]
    y[i : i + len(b)] += b[:, None] * np.sqrt([1 - p, p])


for k in range(2):
    y[:, k] = noise(N, 35, 90) * 0.045 + noise(N, 210, 730) * 0.018 + noise(N, 1100, 3200) * 0.003
# Rail joints pass in pairs, spacing out as the arriving train slows.
time = np.arange(N) / R
near = np.exp(-((time - 11.9) / 4.3) ** 2)
for i in range(2):
    pan = .5 + (i - .5) * np.tanh((6 - time) / 3)
    y[:, i] += (noise(N, 47, 137) * .062 + noise(N, 330, 650) * .012) * (
        np.exp(-((time - 5) / 4.1) ** 2) * np.sqrt(pan)
    )
t = .35
while t < 9:
    a = np.arange(24000) / R
    for gap in (0, .106 + .009 * t):
        impact = noise(len(a), 95, 330) + .29 * noise(len(a), 830, 2400)
        add(t + gap, .119 * impact * np.exp(-21 * a) * np.sin(np.pi * t / 10), .84 - .064*t)
    t += .48 + .012 * t**2
# Brake release below the west stairs, followed by a shorter answer across the hall.
for t, duration, pan in [(7.4, 3.3, .19), (14.5, 2.2, .76)]:
    a = np.arange(int(duration * R)) / R
    hiss = noise(len(a), 820, 3900) + .42 * noise(len(a), 260, 800)
    add(t, .044*hiss*(1 - np.exp(-15*a))*np.exp(-4*a/duration), pan)
for i in range(136):
    p = r.random()
    t = r.uniform(6, 13) if i >= 85 else r.uniform(0, 18)
    dt = r.uniform(0.32, 0.49) if i >= 85 else r.uniform(0.43, 0.68)
    for j in range(r.integers(4, 18)):
        if t >= 20:
            break
        a = np.arange(9000) / R
        add(
            t,
            (
                noise(len(a), 85, 310) * np.exp(-43 * a)
                + 0.42 * noise(len(a), 1300, 4800) * np.exp(-135 * a)
            )
            * r.uniform(0.018, 0.25),
            p,
        )
        t += dt + r.normal(0, 0.012)
for i in range(760):
    t = r.random() * 19.4
    a = np.arange(int(R * r.uniform(0.09, 0.53))) / R
    f = r.uniform(87, 243)
    phase = 2 * np.pi * f * (a + r.uniform(-0.19, 0.19) * a * a)
    voice = sum(np.sin(k * phase) * np.exp(-(((k * f - 620) / 420) ** 2)) for k in range(1, 11))
    add(t, 0.014 * voice * np.sin(np.pi * a / a[-1]) ** 2, r.random())
a = np.arange(R * 6) / R
add(
    7,
    (np.sin(2 * np.pi * 350 * a) + 0.6 * np.sin(2 * np.pi * 441 * a))
    * 0.024
    * np.exp(-(((a - 2) / 0.78) ** 2)),
    0.79,
)
# The low crossing brings the platform sounds forward before the climb.
y *= (.89 + .39 * near)[:, None]
for i in range(2):
    ir = noise(len(a), 140, 3400) * np.exp(-1.81 * a)
    ir[:1500] = 0
    y[:, i] += fftconvolve(y[:, i], ir / np.linalg.norm(ir))[:N]
y *= np.minimum(1, np.minimum(np.arange(N), np.arange(N)[::-1]) / 24000)[:, None]
write("generated/station.wav", R, (y / np.max(abs(y)) * 0.85).astype("float32"))
