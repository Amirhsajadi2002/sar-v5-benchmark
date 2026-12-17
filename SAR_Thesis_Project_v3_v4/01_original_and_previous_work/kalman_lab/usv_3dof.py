"""
usv_3dof.py -- 3-DOF surface vessel model (surge, sway, yaw), after Fossen.

Reference: T. I. Fossen, "Handbook of Marine Craft Hydrodynamics and Motion
Control", Wiley (2011 / 2nd ed. 2021), chapters 3, 6, 7, 10.

State x (8 values):
    x[0:3] = eta = [N, E, psi]      position in NED (m), heading (rad)
    x[3:6] = nu  = [u, v, r]        body velocity OVER GROUND (m/s, rad/s)
    x[6:8] = [T_port, T_stbd]       actual thrust of the two propellers (N)

Input: commanded thrusts [T_port_cmd, T_stbd_cmd] (N).

Equations (Fossen, with sea current):
    eta_dot = R(psi) nu
    M_RB nu_dot + C_RB(nu) nu + M_A nu_r_dot + C_A(nu_r) nu_r
                                         + D(nu_r) nu_r = tau
    nu_r = nu - nu_c       (velocity relative to the water)

The current is assumed locally constant in NED. Then the current in the body
frame changes only because the vessel turns:
    nu_c_dot = r * [v_c, -u_c, 0]
"""
import numpy as np
from dataclasses import dataclass


def wrap_angle(a):
    """Wrap angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot2d(psi):
    """Rotation from body (x fwd, y stbd) to NED (N, E)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


@dataclass
class USVParams:
    """Small catamaran USV (about 2 m long, 55 kg).

    Values are inspired by small research USVs but are ASSUMPTIONS.
    Mark every value "must be checked" or give a reference.
    """
    m: float = 55.0          # mass (kg)
    Iz: float = 15.0         # yaw inertia (kg m^2)  ~ m (0.25 L)^2
    xg: float = 0.0          # CG position along x (m)
    # Added mass (Fossen sign convention: negative numbers)
    Xudot: float = -5.5      # ~ -0.1 m
    Yvdot: float = -82.5     # ~ -1.5 m
    Nrdot: float = -25.5     # ~ -1.7 Iz
    # Linear damping
    Xu: float = -3.0
    Yv: float = -27.5
    Nr: float = -40.5
    # Quadratic damping
    Xuu: float = -18.5       # tuned so max thrust gives about 2 m/s
    Yvv: float = -100.0
    Nrr: float = -10.0
    # Propellers
    l_thr: float = 0.4       # half distance between propellers (m)
    T_max_fwd: float = 40.0  # max forward thrust per propeller (N)
    T_max_rev: float = 20.0  # max reverse thrust per propeller (N)
    tau_thr: float = 0.2     # propeller time constant (s)
    # Munk moment = yaw terms of C_A, (Yvdot - Xudot) u_r v_r. Without hull
    # lift terms (Nv, Yr) it makes this simple model strongly unstable in yaw
    # (open-loop eigenvalue about +0.8 rad/s). Fossen's Otter USV model makes
    # the same choice and neglects it. Keep it as a sensitivity switch.
    munk_moment: bool = False


class USV3DOF:
    """3-DOF USV with two fixed propellers (differential thrust)."""

    def __init__(self, params: USVParams = None):
        self.p = params or USVParams()
        p = self.p
        self.M_RB = np.array([[p.m, 0.0, 0.0],
                              [0.0, p.m, p.m * p.xg],
                              [0.0, p.m * p.xg, p.Iz]])
        self.M_A = -np.diag([p.Xudot, p.Yvdot, p.Nrdot])
        self.M = self.M_RB + self.M_A
        self.M_inv = np.linalg.inv(self.M)

    # ---------------- matrices ----------------
    def C_RB(self, nu):
        u, v, r = nu
        m, xg = self.p.m, self.p.xg
        return np.array([[0.0, 0.0, -m * (xg * r + v)],
                         [0.0, 0.0, m * u],
                         [m * (xg * r + v), -m * u, 0.0]])

    def C_A(self, nur):
        ur, vr, r = nur
        p = self.p
        C = np.array([[0.0, 0.0, p.Yvdot * vr],
                      [0.0, 0.0, -p.Xudot * ur],
                      [-p.Yvdot * vr, p.Xudot * ur, 0.0]])
        if not p.munk_moment:
            C[2, 0] = C[2, 1] = 0.0
        return C

    def D(self, nur):
        ur, vr, r = nur
        p = self.p
        return -np.diag([p.Xu + p.Xuu * abs(ur),
                         p.Yv + p.Yvv * abs(vr),
                         p.Nr + p.Nrr * abs(r)])

    # ---------------- propellers ----------------
    def saturate(self, T_cmd):
        return np.clip(T_cmd, -self.p.T_max_rev, self.p.T_max_fwd)

    def tau_from_thrust(self, T):
        """Port propeller at y = -l, starboard at y = +l.
        Yaw moment N = -(y_port T_port + y_stbd T_stbd) = l (T_port - T_stbd).
        """
        l = self.p.l_thr
        return np.array([T[0] + T[1], 0.0, l * (T[0] - T[1])])

    def allocate(self, X, N):
        """Inverse of tau_from_thrust: surge force X and yaw moment N."""
        l = self.p.l_thr
        return np.array([X / 2 + N / (2 * l), X / 2 - N / (2 * l)])

    # ---------------- dynamics ----------------
    def deriv(self, x, T_cmd, t, current_fn):
        N, E, psi = x[0:3]
        nu = x[3:6]
        T = x[6:8]
        r = nu[2]

        R = rot2d(psi)
        Vc = current_fn(N, E, t)                  # current in NED
        uc, vc = R.T @ Vc                         # current in body
        nu_c = np.array([uc, vc, 0.0])
        nu_r = nu - nu_c
        nu_c_dot = np.array([r * vc, -r * uc, 0.0])

        tau = self.tau_from_thrust(T)
        rhs = (tau
               - self.C_RB(nu) @ nu
               - self.C_A(nu_r) @ nu_r
               - self.D(nu_r) @ nu_r
               + self.M_A @ nu_c_dot)
        nu_dot = self.M_inv @ rhs

        eta_dot = np.concatenate([R @ nu[0:2], [r]])
        T_dot = (self.saturate(T_cmd) - T) / self.p.tau_thr
        return np.concatenate([eta_dot, nu_dot, T_dot])

    def step(self, x, T_cmd, t, dt, current_fn):
        """One Runge-Kutta-4 step. Input is held constant over dt."""
        f = lambda xx, tt: self.deriv(xx, T_cmd, tt, current_fn)
        k1 = f(x, t)
        k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(x + dt * k3, t + dt)
        xn = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xn[2] = wrap_angle(xn[2])
        return xn

    # ---------------- helpers ----------------
    @staticmethod
    def initial_state(N=0.0, E=0.0, psi=0.0, u=0.0, v=0.0, r=0.0):
        return np.array([N, E, psi, u, v, r, 0.0, 0.0])

    def ground_velocity_ned(self, x):
        """Velocity over ground in NED -- this is what GNSS measures."""
        return rot2d(x[2]) @ x[3:5]

    def kinetic_energy_relative(self, x, current_fn, t):
        R = rot2d(x[2])
        uc, vc = R.T @ current_fn(x[0], x[1], t)
        nu_r = x[3:6] - np.array([uc, vc, 0.0])
        return 0.5 * nu_r @ self.M @ nu_r
