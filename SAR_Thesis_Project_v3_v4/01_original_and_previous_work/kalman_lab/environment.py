"""
environment.py -- Simple wind and current fields (placeholders for Phase 2).

All fields are functions of position and time, so the vehicle models do not
care how the field is built. In Phase 2 you replace these classes with the
real space-time fields; the vehicle models stay the same.

Frames: NED (x = North, y = East, z = Down). Velocities in m/s.
"""
import numpy as np


class CurrentField:
    """Horizontal sea current V_c(x, y, t) in NED.

    Mean current + one slow spatial wave + one slow time oscillation.
    All values are ASSUMPTIONS (mark "must be checked" in the thesis).
    """

    def __init__(self, mean=(0.0, 0.3), amp=0.1, wavelength=2000.0,
                 period=3600.0):
        self.mean = np.asarray(mean, dtype=float)   # [Vn, Ve] m/s
        self.amp = amp                              # m/s
        self.k = 2 * np.pi / wavelength             # 1/m
        self.w = 2 * np.pi / period                 # rad/s

    def __call__(self, x, y, t):
        s = self.amp * np.sin(self.k * x + self.w * t)
        c = self.amp * np.cos(self.k * y)
        return self.mean + np.array([s, c])


class WindField:
    """Wind velocity W(p, t) in NED (3D vector, vertical part = 0).

    Mean wind at 10 m height, scaled with height by the power law
    W(h) = W10 * (h / 10)^alpha   (alpha = 1/7 over open sea is common).
    Plus a slow sinusoidal gust. Values are ASSUMPTIONS.
    """

    def __init__(self, w10=(3.0, 4.0), alpha=1 / 7, gust_amp=1.0,
                 gust_period=60.0):
        self.w10 = np.asarray(w10, dtype=float)     # [Wn, We] at 10 m
        self.alpha = alpha
        self.gust_amp = gust_amp
        self.gw = 2 * np.pi / gust_period

    def __call__(self, p, t):
        h = max(-p[2], 0.5)                         # height above sea (m)
        scale = (h / 10.0) ** self.alpha
        mean = self.w10 * scale
        direction = mean / (np.linalg.norm(mean) + 1e-9)
        gust = self.gust_amp * np.sin(self.gw * t) * direction
        w = mean + gust
        return np.array([w[0], w[1], 0.0])


def no_current(x, y, t):
    return np.zeros(2)


def no_wind(p, t):
    return np.zeros(3)
