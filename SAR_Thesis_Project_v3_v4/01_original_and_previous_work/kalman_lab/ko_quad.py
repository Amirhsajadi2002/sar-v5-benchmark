"""
ko_quad.py -- The quadrotor of Ko et al. (2019) as the TRUE drone, and the same equations as the
filters' (slightly wrong) model.

Reference
    N. Y. Ko, I. H. Choi, G. Song, W. Youn (2019), "Three-Dimensional Dynamic-Model-Aided Navigation
    of Multirotor Unmanned Aerial Vehicles", IEEE Access 7, 170715-170732.

Taken from the paper
    Table 4  thrust coefficients alpha_k and torque coefficients beta_k (f_k = alpha_k r_k^2, t_k = beta_k r_k^2,
             r_k in rev/min)                                                        eq. (41), (42)
    Table 5  mass 1.605 kg, Ixx 0.0170, Iyy 0.0166, Izz 0.0218 kg m^2, arm 0.24 m
    eq. (6)  v_dot = g e3 + R(q) a_r + R(q) V(t) R(q)^T v      (V = diag(-k_l, -k_l, 0))
    eq. (7)  a_r = thrust / m along the body z axis
    eq. (9)  k_l = lambda_1 / m * sum r_k                       (rotor drag)
    eq. (10) q_dot = 1/2 q (x) omega
    eq. (11) omega_dot = Euler terms + rotor forces and torques, type-1 quadrotor (Fig. 1a)
    eq. (12)-(14) accelerometer = [-k_l v_bx, -k_l v_by, thrust/m]

NOT given in the paper (our choices, marked as assumptions)
    lambda_1: the paper gives no number. We choose lambda_1 so that k_l = 0.4 1/s at hover
              (a usual value for drones of this size).
    sign convention: the paper mixes "z up" (eq. 7, 14) and NED (eq. 6 gravity, eq. 15). We use NED for the
              world and FRD (x forward, y right, z down) for the body everywhere, so thrust is -T/m on body z
              and the accelerometer reads a_z = -T/m. The physics is the same.
    rotor places: chosen to agree with eq. (11) in FRD (see KoQuad docstring).
    motor lag 0.05 s, rpm limits.
    wind: drag uses the velocity relative to the AIR, v - w (the paper flies without wind in its model).
"""
from dataclasses import dataclass, field

import numpy as np

from quadrotor_6dof import quat_mult, quat_to_rot, euler_to_quat, quat_to_euler, cross3

G = 9.81


@dataclass
class KoParams:
    m: float = 1.605
    g: float = G
    J: np.ndarray = field(default_factory=lambda: np.diag([0.0170, 0.0166, 0.0218]))
    arm: float = 0.24
    alpha: np.ndarray = field(default_factory=lambda: np.array([1.4002e-7, 1.6673e-7, 1.6813e-7, 1.5597e-7]))
    beta: np.ndarray = field(default_factory=lambda: np.array([2.4939e-10, 3.5249e-10, 3.1486e-10, 2.7584e-10]))
    lam1: float = None                 # set in __post_init__ (assumption, see module text)
    kl_hover: float = 0.4              # 1/s, rotor-drag coefficient at hover (assumption)
    tau_m: float = 0.05                # motor time constant (s) (assumption)
    r_max: float = 8000.0              # rev/min (assumption; about 2.5 x hover thrust)

    def __post_init__(self):
        if self.lam1 is None:
            r_hover = np.sqrt(self.m * self.g / 4 / self.alpha)
            self.lam1 = self.kl_hover * self.m / r_hover.sum()


# rotor places in the body (FRD) frame, x forward, y right, chosen to agree with eq. (11):
#   omega_x_dot ~ d23 (f2 + f3) - d14 (f1 + f4)  ->  rotors 2, 3 on the left  (y < 0), 1, 4 on the right
#   omega_y_dot ~ d34 (f3 + f4) - d12 (f1 + f2)  ->  rotors 3, 4 in front     (x > 0), 1, 2 behind
#   omega_z_dot ~ -t1 + t2 - t3 + t4
ROTOR_XY = np.array([[-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
YAW_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])


class KoEquations:
    """Ko's model equations with a given set of coefficients (true ones, or the filter's wrong ones)."""

    def __init__(self, m, J, arm, alpha, beta, lam1, g=G):
        self.m, self.g = float(m), g
        self.J = np.array(J, float)
        self.Jd = np.diag(self.J).copy()
        self.d = arm / np.sqrt(2)                   # d_ij: distance from the centre to the line of rotors i, j
        self.alpha, self.beta, self.lam1 = np.array(alpha, float), np.array(beta, float), float(lam1)

    def forces(self, r):
        f = self.alpha * r * r                          # eq. (41)
        t = self.beta * r * r                           # eq. (42)
        return f, t

    def kl(self, r):
        return self.lam1 * np.sum(r) / self.m          # eq. (9)

    def specific_force(self, q, v_air, r):
        """What the accelerometer measures (body FRD): eq. (12)-(14)."""
        f, _ = self.forces(r)
        vb = quat_to_rot(q).T @ v_air
        k = self.kl(r)
        return np.array([-k * vb[0], -k * vb[1], -f.sum() / self.m])

    def vdot(self, q, v_air, r):
        """eq. (6): v_dot = g e3 + R(q) [-k_l v_bx, -k_l v_by, -T/m]."""
        return np.array([0.0, 0.0, self.g]) + quat_to_rot(q) @ self.specific_force(q, v_air, r)

    def wdot(self, w, r):
        """eq. (11), type-1 quadrotor."""
        f, t = self.forces(r)
        Ixx, Iyy, Izz = self.Jd
        d = self.d
        euler = np.array([(Iyy - Izz) / Ixx * w[1] * w[2],
                          (Izz - Ixx) / Iyy * w[0] * w[2],
                          (Ixx - Iyy) / Izz * w[0] * w[1]])
        rot = np.array([(d * (f[1] + f[2]) - d * (f[0] + f[3])) / Ixx,
                        (d * (f[2] + f[3]) - d * (f[0] + f[1])) / Iyy,
                        (-t[0] + t[1] - t[2] + t[3]) / Izz])
        return euler + rot


class KoQuad:
    """The TRUE drone: Ko's equations with the TRUE coefficients + motor lag + wind.

    State (17): p (3, NED), v (3), q (4, body->NED), omega (3, body), r (4, rotor speed in rev/min).
    The interface (p.m, p.g, p.J, mix(), initial_state(), specific_force_body()) matches Quadrotor6DOF,
    so the old waypoint controller and the old sensor code can fly it.
    """

    def __init__(self, params: KoParams = None):
        self.p = params or KoParams()
        p = self.p
        self.eq = KoEquations(p.m, p.J, p.arm, p.alpha, p.beta, p.lam1, p.g)
        d = p.arm / np.sqrt(2)
        # wrench [T, tau_x, tau_y, tau_z] = A f   (FRD: tau = sum r_k x (0, 0, -f_k))
        self.A = np.vstack([np.ones(4),
                            -d * np.sign(ROTOR_XY[:, 1]),
                            d * np.sign(ROTOR_XY[:, 0]),
                            YAW_SIGN * p.beta / p.alpha])
        self.A_inv = np.linalg.inv(self.A)
        self.f_max = p.alpha * p.r_max ** 2

    def mix(self, T_total, tau):
        """Priority motor allocation: Thrust + Roll + Pitch > Yaw [Faessler et al., IEEE RA-L 2017].

        Preserves roll/pitch attitude authority when yaw torque would saturate
        motors below 0 or above f_max (preventing yaw-induced flips).
        """
        f_base = self.A_inv[:, :3] @ np.array([float(T_total), float(tau[0]), float(tau[1])], dtype=float)
        f_yaw = self.A_inv[:, 3] * float(tau[2])
        f_full = f_base + f_yaw
        if np.all(f_full >= 0.0) and np.all(f_full <= self.f_max):
            return f_full
        if np.all(f_base >= 0.0) and np.all(f_base <= self.f_max):
            s_max = 1.0
            for i in range(4):
                dy = float(f_yaw[i])
                if dy > 1e-12:
                    s_max = min(s_max, (float(self.f_max[i]) - float(f_base[i])) / dy)
                elif dy < -1e-12:
                    s_max = min(s_max, (0.0 - float(f_base[i])) / dy)
            s_max = max(0.0, min(1.0, s_max))
            return f_base + s_max * f_yaw
        return f_base

    def rpm_cmd(self, f_cmd):
        f = np.clip(f_cmd, 0.0, self.f_max)
        return np.sqrt(f / self.p.alpha)

    def hover_rpm(self):
        return self.rpm_cmd(self.mix(self.p.m * self.p.g, np.zeros(3)))

    def deriv(self, x, r_cmd, t, wind_fn):
        pos, vel, q, w, r = x[0:3], x[3:6], x[6:10], x[10:13], x[13:17]
        v_air = vel - wind_fn(pos, t)
        return np.concatenate([vel,
                               self.eq.vdot(q, v_air, r),
                               0.5 * quat_mult(q, np.concatenate([[0.0], w])),
                               self.eq.wdot(w, r),
                               (r_cmd - r) / self.p.tau_m])

    def step(self, x, f_cmd, t, dt, wind_fn):
        """f_cmd: thrust per rotor from the controller (N) -> rotor speed command -> RK4."""
        r_cmd = self.rpm_cmd(f_cmd)
        f = lambda xx, tt: self.deriv(xx, r_cmd, tt, wind_fn)
        k1 = f(x, t)
        k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(x + dt * k3, t + dt)
        xn = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xn[6:10] /= np.linalg.norm(xn[6:10])
        return xn

    def initial_state(self, pos=(0, 0, -50), vel=(0, 0, 0), euler=(0, 0, 0)):
        return np.concatenate([np.asarray(pos, float), np.asarray(vel, float), euler_to_quat(*euler),
                               np.zeros(3), self.hover_rpm()])

    def specific_force_body(self, x, t, wind_fn):
        v_air = x[3:6] - wind_fn(x[0:3], t)
        return self.eq.specific_force(x[6:10], v_air, x[13:17])

    def rpm(self, x):
        return x[13:17].copy()


# ------------------------------------------------------------------ the filter's wrong copy
# Calibration error: ONE factor per kind of coefficient (all four thrust coefficients together, all four
# torque coefficients together, ...). Ko identified every rotor separately (Table 4), so the left-over error
# is mostly common to all rotors (air density, battery voltage, ...). A different random error on every rotor
# would invent a large torque that does not exist (10 % on opposite rotors ~ 230 deg/s^2), see the report.
KO_MODEL_PARAMS = ["alpha", "beta", "lam1", "m", "Ixx", "Iyy", "Izz"]
CAL_MASS = 0.01        # mass error after weighing
CAL_THRUST = 0.02      # thrust-coefficient error after a hover check (total thrust = m g)


def ko_error_signs(seed):
    rng = np.random.default_rng(91_000 + 37 * seed)
    return dict(zip(KO_MODEL_PARAMS, rng.choice([-1.0, 1.0], size=len(KO_MODEL_PARAMS))))


def ko_filter_model(eps, seed, true_params: KoParams = None, per_rotor=0.0):
    """Ko's equations with every kind of coefficient wrong by eps (random sign, fixed by the seed).
    per_rotor (default 0): optional extra random error of each single rotor. Never changed during a run."""
    p = true_params or KoParams()
    s = ko_error_signs(seed)
    f = {k: 1.0 + eps * s[k] for k in KO_MODEL_PARAMS}
    # What can be calibrated well before a mission is NOT given the full error eps:
    #   mass  : weighed on a scale                                    -> CAL_MASS (1 %)
    #   thrust: in a steady hover the total thrust must equal m g      -> CAL_THRUST (2 %)
    # The drag coefficient lambda_1 (not even given by Ko) and the torque / inertia terms keep eps.
    if eps > 0:
        f["m"] = 1.0 + min(eps, CAL_MASS) * s["m"]
        f["alpha"] = 1.0 + min(eps, CAL_THRUST) * s["alpha"]
    rr = np.random.default_rng(92_000 + seed).uniform(-1, 1, (2, 4)) * per_rotor
    alpha = p.alpha * f["alpha"] * (1 + rr[0])
    beta = p.beta * f["beta"] * (1 + rr[1])
    J = np.diag(np.diag(p.J) * np.array([f["Ixx"], f["Iyy"], f["Izz"]]))
    return KoEquations(p.m * f["m"], J, p.arm, alpha, beta, p.lam1 * f["lam1"], p.g)


def scaled_controller_gains(ctrl, J_new, J_old=np.array([0.03, 0.03, 0.055])):
    """The old controller was tuned for another inertia: scale the attitude gains so the loop stays the same."""
    s = np.diag(J_new) / J_old
    ctrl.K_R = ctrl.K_R * s
    ctrl.K_w = ctrl.K_w * s
    return ctrl


class CourseYawController:
    """Wraps the waypoint controller: the drone turns its nose along the active leg, as in Ko's flight
    (sec. IV-B: "every time the quadrotor turns its heading"). Yaw command slewed at yaw_rate."""

    def __init__(self, ctrl, yaw_rate_deg=30.0):
        self.c = ctrl
        self.yaw_rate = np.radians(yaw_rate_deg)
        self.yaw_cmd = None
        self.follow = True               # False: keep the yaw command of the inner controller (nose fixed)

    def __getattr__(self, name):
        return getattr(self.__dict__["c"], name)

    def __setattr__(self, name, value):
        if name in ("c", "yaw_rate", "yaw_cmd", "follow"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.c, name, value)

    def __call__(self, x, dt):
        c = self.c
        if not self.follow:
            return c(x, dt)
        k = max(c.k, 1)
        a, b = c.wp[k - 1], c.wp[min(k, len(c.wp) - 1)]
        d = b[:2] - a[:2]
        target = np.arctan2(d[1], d[0]) if np.hypot(*d) > 1e-6 else (self.yaw_cmd or 0.0)
        if self.yaw_cmd is None:
            self.yaw_cmd = target
        err = (target - self.yaw_cmd + np.pi) % (2 * np.pi) - np.pi
        self.yaw_cmd += np.clip(err, -self.yaw_rate * dt, self.yaw_rate * dt)
        c.yaw_d = self.yaw_cmd
        return c(x, dt)
