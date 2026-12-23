"""
waves.py -- Surface waves for the boat (off by default).

Model (linear wave theory, long-crested, deep water)
    Pierson-Moskowitz spectrum (Fossen 2011, Handbook of Marine Craft Hydrodynamics, sec. 8.2):
        S(w) = 5/16 Hs^2 wp^4 w^-5 exp(-5/4 (wp/w)^4),     wp = 0.40 sqrt(g / Hs)
    cut into N components with random phases (fixed by the seed):  zeta_i = sqrt(2 S(w_i) dw) * h_i
    h_i = sin(k_i L/2) / (k_i L/2): the 2 m hull averages waves shorter than itself (L = hull length)
    horizontal orbital velocity of the water at the surface, along the wave direction d:
        u_w(x, t) = sum_i w_i zeta_i cos(w_i t - k_i d.x + phi_i),      k_i = w_i^2 / g
    and its acceleration a_w = du_w/dt.

How the boat feels it (Morison / Froude-Krylov, small body compared with the wave length)
    The water moves; the boat is pushed by
        Froude-Krylov force  = (displaced mass = m) * a_w
        added-mass force     = M_A (a_w - a_boat)
        drag                 = on the velocity relative to the moving water
    So in the 3-DOF equations the wave is a fast "current" whose acceleration is ALSO felt:
        M nu_dot = tau - C nu - D(nu_r) nu_r + (M_RB + M_A) [a_w in body]
    The accelerometer therefore sees the wave pushes, GNSS sees the wave motion.

Limits (assumptions): 3-DOF only (no heave, roll, pitch: on a real boat these also disturb the
accelerometer); no second-order wave drift force; one wave direction.
"""
import numpy as np

from usv_3dof import USV3DOF, rot2d, wrap_angle

G = 9.81

# name -> significant wave height Hs (m). "Off" = no waves (default).
SEA_STATES = {"Off": 0.0, "Calm": 0.1, "Low": 0.3, "Medium": 0.6}


class WaveField:
    def __init__(self, Hs=0.3, direction_deg=30.0, n=20, seed=1, hull_length=2.0):
        self.Hs = float(Hs)
        self.d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])
        if self.Hs <= 0:
            self.w = self.zeta = self.k = self.phi = np.zeros(0)
            return
        wp = 0.40 * np.sqrt(G / self.Hs)
        w = np.linspace(0.5 * wp, 3.0 * wp, n)
        dw = w[1] - w[0]
        S = 5 / 16 * self.Hs ** 2 * wp ** 4 * w ** -5 * np.exp(-1.25 * (wp / w) ** 4)
        rng = np.random.default_rng(77_000 + seed)
        k = w * w / G
        # the hull (about 2 m) averages waves shorter than itself: Froude-Krylov over a box of length L
        # gives the factor sin(kL/2) / (kL/2) (assumption: same factor for all headings)
        hull = np.sinc(k * hull_length / 2 / np.pi)
        self.w, self.zeta, self.k = w, np.sqrt(2 * S * dw) * hull, k
        self.phi = rng.uniform(0, 2 * np.pi, n)
        self.wp = wp

    def _arg(self, N, E, t):
        return self.w * t - self.k * (self.d[0] * N + self.d[1] * E) + self.phi

    def vel(self, N, E, t):
        """Orbital water velocity at the surface (NED, 2)."""
        if self.w.size == 0:
            return np.zeros(2)
        u = np.sum(self.w * self.zeta * np.cos(self._arg(N, E, t)))
        return u * self.d

    def acc(self, N, E, t):
        """Local water acceleration du/dt (NED, 2)."""
        if self.w.size == 0:
            return np.zeros(2)
        a = -np.sum(self.w ** 2 * self.zeta * np.sin(self._arg(N, E, t)))
        return a * self.d

    def elevation(self, N, E, t):
        if self.w.size == 0:
            return 0.0
        return float(np.sum(self.zeta * np.cos(self._arg(N, E, t))))


class WaveUSV(USV3DOF):
    """The same boat as usv_3dof.USV3DOF, plus the wave forces when self.wave is set."""

    def __init__(self, params=None, wave=None):
        super().__init__(params)
        self.wave = wave

    def water(self, N, E, t, current_fn):
        Vc = current_fn(N, E, t)
        if self.wave is None or self.wave.Hs <= 0:
            return Vc, np.zeros(2)
        return Vc + self.wave.vel(N, E, t), self.wave.acc(N, E, t)

    def deriv(self, x, T_cmd, t, current_fn):
        N, E, psi = x[0:3]
        nu = x[3:6]
        T = x[6:8]
        r = nu[2]
        R = rot2d(psi)
        Vw, Aw = self.water(N, E, t, current_fn)
        uc, vc = R.T @ Vw
        nu_c = np.array([uc, vc, 0.0])
        nu_r = nu - nu_c
        a_b = R.T @ Aw                                      # water acceleration in body axes
        nu_c_dot = np.array([r * vc + a_b[0], -r * uc + a_b[1], 0.0])
        fk = self.M_RB @ np.array([a_b[0], a_b[1], 0.0])     # Froude-Krylov (displaced mass = m)
        tau = self.tau_from_thrust(T)
        rhs = (tau - self.C_RB(nu) @ nu - self.C_A(nu_r) @ nu_r - self.D(nu_r) @ nu_r
               + self.M_A @ nu_c_dot + fk)
        nu_dot = self.M_inv @ rhs
        eta_dot = np.concatenate([R @ nu[0:2], [r]])
        T_dot = (self.saturate(T_cmd) - T) / self.p.tau_thr
        return np.concatenate([eta_dot, nu_dot, T_dot])
