"""Animation channels: the simulated escapement cycle, the train behind it, winding."""
import json
import pathlib

import numpy as np

from . import design as D, springs

TAU = 2 * np.pi


class Cycle:
    """One simulated period of the escapement, extended periodically in time."""

    def __init__(self, path):
        z = np.load(path)
        self.period = float(z['period'])
        self.t = z['t']
        self.theta, self.psi, self.phi = z['theta'], z['psi'], z['phi']
        self.phi_step = float(z['phi_step'])
        pitch = TAU / D.ESCAPE_TEETH
        rest = np.pi / 2 + D.PALLET_SPAN_TEETH * np.pi / D.ESCAPE_TEETH
        # the wheel is 20-fold symmetric: bring the cycle's start next to the reference pose
        self.phi0 = ((float(z['phi0']) - rest + pitch / 2) % pitch) - pitch / 2 + rest
        ev = json.load(open(pathlib.Path(path).with_name('events.json')))
        self.events = ev['events']

    def _wrap(self, tau):
        k = np.floor(tau / self.period)
        return tau - k * self.period, k

    def _sample(self, arr, u):
        # periodic linear interpolation
        x = u / self.period * len(arr)
        i = np.floor(x).astype(int)
        f = x - i
        return arr[i % len(arr)] * (1 - f) + arr[(i + 1) % len(arr)] * f

    def state(self, tau):
        """Balance, fork and escape wheel angles (escapement frame) at physical time tau."""
        tau = np.asarray(tau, float)
        u, k = self._wrap(tau)
        theta = self._sample(self.theta, u)
        psi = self._sample(self.psi, u)
        # phi is not periodic: handle the wrap by sampling an extended array
        ext = np.concatenate([self.phi, [self.phi_step]])
        x = u / self.period * len(self.phi)
        i = np.floor(x).astype(int)
        f = x - i
        phi = ext[i] * (1 - f) + ext[np.minimum(i + 1, len(ext) - 1)] * f
        return theta, psi, self.phi0 + phi + k * self.phi_step

    def channels(self, tau):
        theta, psi, phi = self.state(tau)
        escape = phi + D.ESCAPEMENT_ROT
        return {'balance': theta, 'fork': psi, 'escape': escape, 'train': escape - D.ESCAPE_REF}


class Winding:
    """Barrel arbor (ratchet) angle against film time, with the click riding the ratchet."""

    def __init__(self, click_phases, click_lift, tail_radius):
        self.pitch = TAU / D.WINDING['ratchet']
        self.click_phases, self.click_lift = click_phases, click_lift
        self.tail_radius = tail_radius
        a, turns = springs.mainspring_table(240)
        self.table_a, self.table_total = a, turns * TAU

    def click(self, wind):
        """Pawl lift and spring-tip deflection for a ratchet angle (wind <= 0, clockwise)."""
        phase = (-np.asarray(wind) / self.pitch) % 1.0
        lift = np.interp(phase, np.concatenate([self.click_phases, [1.0]]), np.concatenate([self.click_lift, [self.click_lift[0]]]))
        return lift, np.abs(lift) * self.tail_radius

    def wound_length(self, total_angle):
        return np.interp(total_angle, self.table_total, self.table_a)

    def total_angle(self, wound):
        return np.interp(wound, self.table_a, self.table_total)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease_in_out(x, power=2.0):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.5, 0.5 * (2 * x) ** power, 1 - 0.5 * (2 - 2 * x) ** power)
