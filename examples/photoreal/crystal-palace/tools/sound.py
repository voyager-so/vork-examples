import numpy as np
from scipy import signal as s
from scipy.io.wavfile import write

rng = np.random.default_rng(54)
fs = 48000
n = 20 * fs
t = np.arange(n) / fs
out = np.zeros((n, 2))


def band(x, a, b):
    return s.sosfilt(s.butter(3, [a, b], fs=fs, btype="bandpass", output="sos"), x)


# Follow distance to the spray and the stream of incoming visitors.
import sys
sys.path.insert(0,"scene")
from optics import flight
xpos,height,zpos=flight(t)[:,:3].T
distance=np.sqrt(xpos**2+(height-4)**2+(zpos+19)**2)
near=(7/np.maximum(distance,7))**1.45
crowd=.76+.56*np.exp(-((t-5)/2)**2)+.93*np.exp(-((t-17)/4.3)**2)
for k in range(2):
    x = band(rng.normal(size=n), 850, 8100) * (0.018 + 0.126 * near)
    for _ in range(37):
        f = rng.uniform(95, 257)
        phase = np.cumsum(
            2 * np.pi * f / fs * (1 + 0.04 * np.sin(t * rng.uniform(2, 12)))
        )
        x += (
            band(s.sawtooth(phase), 270, 1160)
            * 0.014 * crowd
            * np.interp(t, np.arange(101) / 5, rng.uniform(0, 1, 101) ** 3)
        )
    for j in range(11):
        for at in np.arange(rng.uniform(0, 10), 19.6, rng.uniform(0.35, 0.58)):
            i = int(at * fs)
            u = t[:12000]
            x[i : i + len(u)] += crowd[i]*rng.uniform(0.045, 0.17) * (
                np.sin(2 * np.pi * 132 * u) * np.exp(-u * 39)
                + band(rng.normal(size=len(u)), 500, 4500) * np.exp(-u * 65)
            )
    ir = band(rng.normal(size=fs * 3), 90, 3800) * np.exp(-t[: 3 * fs] * 2.5) * 0.017
    out[:, k] = x + s.fftconvolve(x, ir)[:n]
# Water moves across the stereo field as the camera passes to the left.
pan = .5 - .32*near*xpos/np.maximum(distance,7)
wash = band(rng.normal(size=n), 145, 2850) * (.023+.22*near)
wash += band(rng.normal(size=n),65,455)*(.025+.15*near)
for i in rng.integers(0, n - 3600, 6200):
    u = t[:3600]
    f = rng.uniform(440, 3500)
    wash[i : i + 3600] += (
        rng.uniform(0.012, 0.065)*(.15+near[i])
        * np.sin(2 * np.pi * f * u * (1 + 2.7 * u))
        * np.exp(-u * 99)
    )
out += np.stack([wash * np.sqrt(1 - pan), wash * np.sqrt(pan)], axis=-1)
# Timber resonance from sole strikes, and a distant reciprocating pump.
for side in [0,1]:
    for centre in (3.7,5.2,13.9,16.2,18.7):
        rate=rng.uniform(.43,.65)
        for step in range(-6,7):
            onset=int((centre+step*rate+rng.uniform(-.031,.031))*fs)
            u=t[:10600]
            if onset<0 or onset+len(u)>n:
                continue
            amp=.072*np.exp(-.057*step**2)
            wood=sum(np.sin(2*np.pi*f*u)*np.exp(-u*b) for f,b in [(81,30),(149,38),(287,47)])
            out[onset:onset+len(u),side]+=amp*wood
    cycle=.5+.5*np.cos(2*np.pi*1.42*t+.23*side)
    out[:,side]+=(.006+.013*cycle**4)*band(rng.normal(size=n),48,183)
# A few descending calls, then their diffuse reflections.
for start in (1.35,1.59,3.84,6.91,7.12):
    i=int(start*fs)
    u=t[:9600]
    f=rng.uniform(3150,4200)
    call=.026*s.chirp(u,f,.2,.61*f,method="quadratic")*np.sin(np.pi*u/.2)**3
    for side in (0,1):
        gain=.63+(-1)**side*.31*np.cos(start*1.2)
        out[i:i+len(u),side]+=gain*call
        echo=s.fftconvolve(call,ir)
        out[i:i+len(echo),side]+=.34*echo
out *= np.minimum(1, np.minimum(t / 0.24, (20 - t) / 0.62))[:, None]
write("generated/hall.wav", fs, out.astype("float32"))
