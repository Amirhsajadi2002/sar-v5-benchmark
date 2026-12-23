"""
controllers.py -- Simple waypoint controllers, so the models can fly / sail.

These are NOT part of the thesis contribution. They only move the vehicles
along search paths. Later, the controllers will use the ESTIMATED state from
the navigation filter, not the true state.
"""
import numpy as np
from usv_3dof import wrap_angle
from quadrotor_6dof import quat_to_rot, cross3


class USVWaypointController:
    """Line-of-sight (LOS) guidance + heading PD + surge speed PI.

    LOS (Fossen ch. 12): desired course = path angle + atan(-e / Delta),
    where e is cross-track error and Delta is the look-ahead distance.
    """

    def __init__(self, usv, waypoints, U_d=1.5, lookahead=15.0,
                 accept_radius=8.0):
        self.usv = usv
        self.wp = np.asarray(waypoints, float)
        self.k = 1                          # index of the active waypoint
        self.U_d = U_d
        self.Delta = lookahead
        self.R_acc = accept_radius
        self.Kp_psi, self.Kd_psi = 25.0, 30.0
        self.Kp_u, self.Ki_u = 40.0, 5.0
        self.int_u = 0.0
        self.done = False

    def __call__(self, x, dt):
        N, E, psi, u, v, r = x[0:6]
        p = self.usv.p
        if self.k >= len(self.wp):
            self.done = True
            return np.zeros(2)
        a, b = self.wp[self.k - 1], self.wp[self.k]
        if np.hypot(b[0] - N, b[1] - E) < self.R_acc:
            self.k += 1
            return self(x, dt)

        path_ang = np.arctan2(b[1] - a[1], b[0] - a[0])
        e = -(N - a[0]) * np.sin(path_ang) + (E - a[1]) * np.cos(path_ang)
        psi_d = path_ang + np.arctan2(-e, self.Delta)

        N_cmd = self.Kp_psi * wrap_angle(psi_d - psi) - self.Kd_psi * r
        err_u = self.U_d - u
        self.int_u = np.clip(self.int_u + err_u * dt, -10, 10)
        X_ff = -p.Xu * self.U_d - p.Xuu * self.U_d * abs(self.U_d)
        X_cmd = X_ff + self.Kp_u * err_u + self.Ki_u * self.int_u
        return self.usv.allocate(X_cmd, N_cmd)


class QuadWaypointController:
    """Cascaded controller: position -> velocity -> thrust vector ->
    attitude (geometric controller of Lee et al., 2010) -> motor mixer.
    """

    def __init__(self, quad, waypoints, v_max=8.0, accept_radius=3.0,
                 yaw_d=0.0, max_tilt_deg=35.0):
        self.quad = quad
        self.wp = np.asarray(waypoints, float)
        self.k = 0
        self.v_max = v_max
        self.R_acc = accept_radius
        self.yaw_d = yaw_d
        self.max_tilt = np.radians(max_tilt_deg)
        self.Kp_pos = np.array([0.8, 0.8, 1.0])
        self.Kv = np.array([2.0, 2.0, 3.0])
        self.Ki = np.array([0.3, 0.3, 0.5])
        self.int_v = np.zeros(3)
        self.K_R = np.array([5.0, 5.0, 1.0])
        self.K_w = np.array([0.6, 0.6, 0.38])
        self.done = False
        # smoothing of the acceleration command [s] (0 = off, the old behaviour). A real autopilot does not follow
        # a jumping navigation estimate abruptly: the studio turns this on when the pilot steers with a FILTER
        # estimate (Ko drone), so a diverging normal INS cannot make the drone tumble.
        self.cmd_tau = 0.0
        self._a_f = None
        # degraded navigation (0 = off, the old behaviour; 1 = fully degraded): the studio sets it from the steering
        # filter's OWN velocity uncertainty. The speed limit then goes from v_max down to V_SAFE and the tilt limit
        # from max_tilt down to TILT_SAFE, so a wrong velocity estimate cannot push the drone out of its envelope.
        self.nav_degrade = 0.0
        self.V_SAFE, self.TILT_SAFE = 5.0, np.radians(25.0)

    def target(self, pos):
        if self.k < len(self.wp) - 1 and \
                np.linalg.norm(self.wp[self.k] - pos) < self.R_acc:
            self.k += 1
        if self.k == len(self.wp) - 1 and \
                np.linalg.norm(self.wp[self.k] - pos) < self.R_acc:
            self.done = True
        return self.wp[self.k]

    def __call__(self, x, dt):
        q_ = self.quad.p
        pos, vel, q, w = x[0:3], x[3:6], x[6:10], x[10:13]
        R = quat_to_rot(q)

        # --- outer loop: position -> velocity command -> acceleration
        f = self.nav_degrade
        v_lim = self.v_max - f * max(self.v_max - self.V_SAFE, 0.0)
        tilt_lim = self.max_tilt - f * max(self.max_tilt - self.TILT_SAFE, 0.0)
        v_cmd = self.Kp_pos * (self.target(pos) - pos)
        sp = np.linalg.norm(v_cmd[:2])
        if sp > v_lim:
            v_cmd[:2] *= v_lim / sp
        v_cmd[2] = np.clip(v_cmd[2], -3.0, 3.0)
        e_v = v_cmd - vel
        # integral limited so its contribution is at most 5 m/s^2 per axis
        lim = 5.0 / self.Ki
        self.int_v = np.clip(self.int_v + e_v * dt, -lim, lim)
        a_des = self.Kv * e_v + self.Ki * self.int_v
        a_h = np.linalg.norm(a_des[:2])
        a_h_max = q_.g * np.tan(tilt_lim)
        if a_h > a_h_max:
            a_des[:2] *= a_h_max / a_h
        if self.cmd_tau > 0.0:
            if self._a_f is None:
                self._a_f = a_des.copy()
            self._a_f += (a_des - self._a_f) * min(dt / self.cmd_tau, 1.0)
            a_des = self._a_f.copy()
        else:
            self._a_f = None

        # --- desired force and attitude (NED: thrust acts along -z_b)
        F_des = q_.m * (a_des - np.array([0.0, 0.0, q_.g]))
        z_b_des = -F_des / np.linalg.norm(F_des)
        T_tot = -F_des @ R[:, 2]
        x_c = np.array([np.cos(self.yaw_d), np.sin(self.yaw_d), 0.0])
        y_b_des = cross3(z_b_des, x_c)
        y_b_des /= np.linalg.norm(y_b_des)
        x_b_des = cross3(y_b_des, z_b_des)
        R_d = np.column_stack([x_b_des, y_b_des, z_b_des])

        # --- inner loop: attitude error on SO(3)
        E = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = np.array([E[2, 1], E[0, 2], E[1, 0]])
        tau = -self.K_R * e_R - self.K_w * w + cross3(w, q_.J @ w)

        return self.quad.mix(max(T_tot, 0.0), tau)
