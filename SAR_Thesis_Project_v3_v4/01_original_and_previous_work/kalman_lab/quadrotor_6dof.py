"""
quadrotor_6dof.py -- 6-DOF quadrotor model (Newton-Euler, quaternion attitude).

References:
  - R. Mahony, V. Kumar, P. Corke, "Multirotor Aerial Vehicles: Modeling,
    Estimation, and Control of Quadrotor", IEEE RAM, 2012.
  - R. W. Beard, T. W. McLain, "Small Unmanned Aircraft", Princeton, 2012.
  - J. Sola, "Quaternion kinematics for the error-state Kalman filter", 2017
    (same quaternion convention as here: Hamilton, q = [w, x, y, z]).

Frames:
  NED world frame (x North, y East, z Down).
  FRD body frame (x Forward, y Right, z Down).
  q rotates body -> NED:  v_ned = R(q) v_body.

State x (17 values):
  x[0:3]   p      position NED (m)
  x[3:6]   v      velocity NED, over ground (m/s)
  x[6:10]  q      attitude quaternion [w, x, y, z]
  x[10:13] w      body angular rate [p, q, r] (rad/s)
  x[13:17] T      actual thrust of the 4 motors (N)

Input: commanded motor thrusts T_cmd (4 values, N).

Equations:
  p_dot = v
  m v_dot = m g e3 + R(q) (F_thrust_b + F_drag_b)
  q_dot = 0.5 q (x) [0, w]
  J w_dot = tau - w x (J w)
  T_dot  = (sat(T_cmd) - T) / tau_m

Drag uses the velocity RELATIVE TO THE AIR, v - wind. This is where wind
enters the model, and it is why a model-based filter can estimate wind.
"""
import numpy as np
from dataclasses import dataclass, field


# ---------------- small vector tool ----------------
def cross3(a, b):
    """Cross product a x b of two 3-vectors.
    Same result as np.cross, but much faster for single small vectors."""
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


# ---------------- quaternion tools (Hamilton, [w, x, y, z]) ----------------
def quat_mult(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler_to_quat(roll, pitch, yaw):
    """ZYX Euler angles (yaw, then pitch, then roll) -> quaternion."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy,
                     sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


def quat_to_euler(q):
    """Quaternion -> (roll, pitch, yaw) in rad, ZYX convention."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


# ---------------- parameters ----------------
@dataclass
class QuadParams:
    """Medium quadrotor, X layout, about 1.5 kg. Values are ASSUMPTIONS."""
    m: float = 1.5                    # mass (kg)
    g: float = 9.81                   # gravity (m/s^2)
    J: np.ndarray = field(default_factory=lambda: np.diag([0.03, 0.03, 0.055]))
    arm: float = 0.225                # motor-to-centre distance (m)
    T_max: float = 7.36               # max thrust per motor (N), T/W = 2
    k_q: float = 0.016                # yaw torque / thrust ratio (m)
    tau_m: float = 0.05               # motor time constant (s)
    d_lin: np.ndarray = field(default_factory=lambda: np.array([0.30, 0.30, 0.40]))
    c_quad: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.05, 0.08]))


class Quadrotor6DOF:
    """
    Motor layout (seen from above, X configuration):

          2 (FL, CW)     0 (FR, CCW)
                  \\     /
                    [ ]        x forward
                  /     \\
          1 (RL, CCW)    3 (RR, CW)

    CCW rotors push the body in +yaw (to the right), CW rotors in -yaw.
    """

    def __init__(self, params: QuadParams = None):
        self.p = params or QuadParams()
        d = self.p.arm / np.sqrt(2)
        self.pos_xy = np.array([[d, d], [-d, -d], [d, -d], [-d, d]])
        self.spin = np.array([+1.0, +1.0, -1.0, -1.0])
        # Mixer: [T_total, tau_x, tau_y, tau_z] = A @ [T0, T1, T2, T3]
        # Thrust is along -z_b, so r x F = (-y T, x T, 0).
        self.A = np.vstack([np.ones(4),
                            -self.pos_xy[:, 1],
                            self.pos_xy[:, 0],
                            self.spin * self.p.k_q])
        self.A_inv = np.linalg.inv(self.A)
        self.J_inv = np.linalg.inv(self.p.J)

    # ---------------- motors ----------------
    def saturate(self, T_cmd):
        return np.clip(T_cmd, 0.0, self.p.T_max)

    def mix(self, T_total, tau):
        """Wrench -> motor thrusts (before saturation)."""
        return self.A_inv @ np.concatenate([[T_total], tau])

    def hover_thrust(self):
        return self.p.m * self.p.g / 4 * np.ones(4)

    # ---------------- dynamics ----------------
    def deriv(self, x, T_cmd, t, wind_fn):
        p_ = self.p
        pos, vel = x[0:3], x[3:6]
        q, w = x[6:10], x[10:13]
        T = x[13:17]

        R = quat_to_rot(q)
        wrench = self.A @ T
        T_tot, tau = wrench[0], wrench[1:4]

        v_air_b = R.T @ (vel - wind_fn(pos, t))     # airspeed in body
        F_drag_b = -p_.d_lin * v_air_b - p_.c_quad * np.abs(v_air_b) * v_air_b
        F_b = np.array([0.0, 0.0, -T_tot]) + F_drag_b

        pos_dot = vel
        vel_dot = np.array([0.0, 0.0, p_.g]) + R @ F_b / p_.m
        q_dot = 0.5 * quat_mult(q, np.concatenate([[0.0], w]))
        w_dot = self.J_inv @ (tau - cross3(w, p_.J @ w))
        T_dot = (self.saturate(T_cmd) - T) / p_.tau_m
        return np.concatenate([pos_dot, vel_dot, q_dot, w_dot, T_dot])

    def step(self, x, T_cmd, t, dt, wind_fn):
        """One Runge-Kutta-4 step, then renormalise the quaternion."""
        f = lambda xx, tt: self.deriv(xx, T_cmd, tt, wind_fn)
        k1 = f(x, t)
        k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(x + dt * k3, t + dt)
        xn = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xn[6:10] /= np.linalg.norm(xn[6:10])
        return xn

    # ---------------- helpers ----------------
    def initial_state(self, pos=(0, 0, -50), vel=(0, 0, 0),
                      euler=(0, 0, 0), hover=True):
        T0 = self.hover_thrust() if hover else np.zeros(4)
        return np.concatenate([np.asarray(pos, float), np.asarray(vel, float),
                               euler_to_quat(*euler), np.zeros(3), T0])

    def specific_force_body(self, x, t, wind_fn):
        """What an ideal accelerometer measures (body frame). Used in Phase 1."""
        R = quat_to_rot(x[6:10])
        a = self.deriv(x, x[13:17], t, wind_fn)[3:6]
        return R.T @ (a - np.array([0.0, 0.0, self.p.g]))
