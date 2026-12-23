"""
m2_filters.py -- Model-based navigation filters for the second lab (model_lab2.py).

Two ARCHITECTURES, each with a green filter (model, no current/wind) and a purple filter (model + current/wind):

A) Hegrenaes et al. (2008), "Model-Aided Inertial Navigation for Underwater Vehicles", ICRA, + adaptive trust
   * The IMU drives the prediction (the normal INS of nav_filter.py, all its states).
   * A VIRTUAL vehicle runs beside it: the vehicle model driven by the measured propeller speeds
       boat : M nu_m_dot = tau(n) - C(nu_m) nu_m - D(nu_m) nu_m           (3 states u, v, r)
       drone: v_m_dot   = [g e3 + R(q_ins) a_r(n) + R V(n) R^T v_air]_horizontal   (Ko eq. 6 with Ko's
              coefficients; vertical velocity from the INS, as Hegrenaes does for heave)
     Its velocity is relative to the WATER / AIR.
   * Model velocity = pseudo-measurement of velocity (Hegrenaes eq. 10-14):
       green : 0 = v - R nu_m                (assumes no current)
       purple: 0 = v - c - R nu_m            (c = current / wind, a state, 1st-order Markov, Hegrenaes eq. 18)
   * Adaptive R of the model (user's rules, IAE idea of Mohamed & Schwarz 1999), per axis N and E:
       e_v(k)   = V_gps(k) - V_model(k)                 (V_model = R nu_m, purple: + c)
       C_v(k)   = (1 - beta) C_v(k-1) + beta e_v(k)^2
       R_model  = R_base + alpha C_v(k)
     GNSS off -> no new e_v -> R_model stays frozen at its last value. Model aid and compass continue.
     Optional (off by default): dead zone in the outage, sigma_b = sqrt(alpha C_v):
       |y| <= sigma_b -> no model correction on that axis;  else  y <- sign(y)(|y| - sigma_b).

B) Ko et al. (2019), "Three-Dimensional Dynamic-Model-Aided Navigation of Multirotor UAVs", IEEE Access
   * The MODEL drives the prediction, with the measured rotor speeds as input. The IMU is NOT integrated.
   * Accelerometer and gyro are MEASUREMENTS of the model (eq. 12-14, 18), roll/pitch from the
     accelerometer (eq. 15-17), barometer (eq. 19). Quaternion in the state, eq. (25) and (26).
       drone state: p, v, q, omega (13, eq. 1)
       boat  state: N, E, psi, u_r, v_r, r (the same idea in 3 DOF; accel = [u_dot - v r, v_dot + u r])
   * Purple: + current / wind (Hegrenaes eq. 18): drag acts on the velocity relative to water / air,
     GNSS sees the velocity over ground.
   * OUR ADDITIONS (not in Ko): magnetometer (heading), and GNSS (position + velocity) while it is
     available (Ko, sec. IV-B, tested this too). The sensor-error states that belong to these sensors
     (slow GNSS error c_p, compass error c_psi, baro bias) are the same as in the normal filter.
     No IMU bias states (Ko has none).

All model coefficients are wrong by a fixed percentage (random sign per coefficient) and never change.
"""
import numpy as np

from usv_3dof import rot2d, wrap_angle
from quadrotor_6dof import quat_mult, quat_to_rot, euler_to_quat, quat_to_euler
from nav_filter import (PlanarINSEKF, BoatESKF, FilterSettings, QuadQuatEKF, QuadINSEKF, QuadFilterSettings,
                        IP, IV, IPSI, ICP, ICM, QP, QV, QT, QBA, QBG, QCP, QCM, QBB,
                        drot2d, skew, quat_exp, yaw_of, EV, EQ, DEG)

# ============================================================================ settings
class M2Settings:
    """Tuning of the model-based filters (one object per vehicle, shared by green and purple)."""

    def __init__(self, vehicle):
        boat = vehicle == "usv"
        self.vehicle = vehicle
        # --- A: adaptive trust (user's rules)
        self.sigma_base = 0.10 if boat else 0.60     # m/s: sqrt(R_model_base), the calibration uncertainty
                                                     # (about 6-7 % of the cruise speed: 1.5 m/s boat, 10 m/s drone)
        self.alpha = 1.0                             # R_model = R_base + alpha C_v
        self.beta = 0.02                             # EMA weight per GNSS fix (5 Hz -> about 10 s memory)
        self.adaptive = True
        self.deadzone = False
        self.aid_rate = 1.0                          # Hz, model pseudo-measurement rate (assumption, see report)
        # --- current / wind state (Hegrenaes eq. 18): c_dot = -c / T + white noise of strength q_flow.
        # T = infinity (random walk, the limit of Hegrenaes' Markov model): the current does not fade
        # toward zero in a GNSS outage. q_flow is small = long memory (several legs of the search path):
        # the 10 % model error changes sign on opposite legs and averages out, the true current does not.
        self.flow_T = np.inf                         # s
        self.q_flow = 3e-8 if boat else 2e-6         # (m/s)^2 / s
        self.flow_p0 = 0.5 if boat else 5.0          # m/s, start uncertainty
        # --- Hegrenaes' model output error state for the PURPLE filter (on by default, switch in the lab):
        # b (body x, y), 1st-order Markov (Hegrenaes eq. 15, 17). Separates a model error (fixed to the
        # vehicle) from the current / wind (fixed to the earth) when the vehicle turns.
        # A: added to the model velocity.  B: added to the velocity in the drag / damping force.
        self.merr_state = True                       # architecture A (clearly helps, see the report)
        self.merr_ko = boat                          # architecture B: on for the boat (71 -> 11 m, see the report);
                                                     # drone: tested again with the bias states, made it worse (14 -> 28 m)
        self.merr_sigma = 0.2 if boat else 1.0       # m/s, steady standard deviation (about 10 % of speed)
        self.merr_T = 1800.0                         # s, correlation time
        # --- wind GUST state of the drone's purple filter: wind = slow mean (random walk, above) + gust g,
        # g = first-order Gauss-Markov process (the standard shaping-filter model of turbulence: Dryden form,
        # MIL-F-8785C; time-correlated process noise is handled by state augmentation: Maybeck 1979 ch. 4,
        # Simon 2006 sec. 7.2; Hegrenaes eq. 18 uses the same Markov form for the sea current).
        # Standard deviation = gust_frac x the filter's OWN estimate of the mean wind speed (turbulence
        # intensity proportional to the mean wind), correlation time gust_T. Without it the filter takes the
        # gusts for white noise and is over-confident in a GNSS outage (measured: NEES 3.6-5.2 instead of 2).
        self.gust_state = not boat
        self.gust_frac = 0.15                        # same turbulence intensity as the wind model of the world
        self.gust_T = 10.0                           # s
        # --- strong-wind scaling for quadrotor model uncertainty (above reference wind at 50 m)
        # Formula 2: s_w = max(1.0, |w_hat| / wind_ref), where wind_ref = 3.0 * (50/10)^(1/7) ~ 3.78 m/s.
        # Keeps nominal scenario (Test A, 3 m/s at 10 m) unchanged while preventing over-confidence in strong wind.
        self.wind_ref = 3.0 * (50.0 / 10.0) ** (1.0 / 7.0)
        # --- B: Ko-style filter noise (Ko gives no numbers; ours)
        # Ko uses every IMU sample (100 Hz). The gyro MUST be used at 100 Hz: the rotation of a drone is fast.
        # The measurement noise is set so that 100 samples per second do not make the filter over-confident
        # about the slow model error (about 0.3 m/s^2 per 0.1 s -> 0.95 per 0.01 s sample, same information).
        self.imu_rate = 100.0          # Hz
        self.jac_every = 5             # Ko filters: numerical Jacobians recomputed every 5 steps (speed only)
        if boat:
            self.q_pos = 0.05          # m/sqrt(s)
            self.q_nu = 0.2            # m/s^2/sqrt(Hz): model of u_r, v_r is uncertain (Ko: Q of eq. 6 large)
            self.q_r = 0.05            # rad/s^2/sqrt(Hz)
            self.r_acc = 0.95          # m/s^2, accelerometer vs model, per 100 Hz sample
            self.r_gyro = 0.2 * DEG    # rad/s (white noise + unmodelled bias)
        else:
            self.q_pos = 0.05
            self.q_v = 0.5             # m/s^2/sqrt(Hz)
            self.q_w = 1.0             # rad/s^2/sqrt(Hz) (torque model is the least certain, Ko sec. IV-A)
            self.q_q = 1e-4
            self.r_acc_xy = 1.5        # m/s^2 per 100 Hz sample (Ko gives no number; 0.5 made the filter
                                       # ignore GNSS in wind: the slow model error is not white noise)
            self.r_acc_z = 0.5         # m/s^2 (thrust)
            self.r_tilt = 3.0 * DEG    # roll / pitch from the accelerometer, eq. (15)-(16)
            self.use_tilt = True
            self.r_gyro = 0.2 * DEG


class IAETrust:
    """User's adaptive rule (per axis N, E)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.C = np.zeros(2)
        self.e_last = np.zeros(2)
        self.n = 0

    def gnss(self, e):
        b = self.cfg.beta
        self.e_last = np.asarray(e, float)
        self.C = (1 - b) * self.C + b * self.e_last ** 2
        self.n += 1

    def R(self, scale=1.0):
        r = (self.cfg.sigma_base * scale) ** 2 * np.ones(2)
        if self.cfg.adaptive:
            r = r + self.cfg.alpha * self.C
        return np.diag(r)

    def sigma_b(self):
        return np.sqrt(self.cfg.alpha * self.C)


def apply_deadzone(y, H, R, sb):
    """Dead zone per axis: small residual -> that axis is not used; big -> shrink by sigma_b."""
    keep = np.abs(y) > sb
    if not keep.any():
        return None
    y = np.sign(y) * (np.abs(y) - sb)
    return y[keep], H[keep], R[np.ix_(keep, keep)]


def numjac(fun, x, eps):
    f0 = fun(x)
    J = np.zeros((f0.size, x.size))
    for j in range(x.size):
        xp = x.copy(); xp[j] += eps[j]
        J[:, j] = (fun(xp) - f0) / eps[j]
    return f0, J


def markov_q(sigma, T, dt):
    return 2 * sigma * sigma / T * dt


# ============================================================================ A: boat
class HegBoatEKF(PlanarINSEKF):
    """Normal boat INS (11 states) + virtual boat model as velocity pseudo-measurement.
    flow=True : + current c (2, NED)                                    (Hegrenaes eq. 18)
    merr=True : + model output error b (2, BODY frame, 1st-order Markov) (Hegrenaes eq. 15, 17); option."""
    kind = "A"

    def __init__(self, fs, model, cfg, flow=False, merr=False):
        fs.model_slow_errors = True
        super().__init__(fs)
        self.flow, self.merr, self.model, self.cfg = flow, bool(merr), model, cfg
        n = 11
        self.IC = slice(n, n + 2) if flow else None
        n += 2 if flow else 0
        self.IB = slice(n, n + 2) if self.merr else None
        n += 2 if self.merr else 0
        self.nx = n
        self.x = np.zeros(self.nx); self.P = np.eye(self.nx)
        self.trust = IAETrust(cfg)
        self.nu_m = np.zeros(3)
        self.n_rpm = np.zeros(2)
        self.next_aid = 0.0
        self.t_gnss = -1e9
        self.n_upd["model"] = 0
        self.last_model = None

    def initialize(self, t, p_gnss, psi_mag):
        super().initialize(t, p_gnss, psi_mag)
        P = np.zeros((self.nx, self.nx)); P[:11, :11] = self.P[:11, :11]
        x = np.zeros(self.nx); x[:11] = self.x[:11]
        if self.flow:
            P[self.IC, self.IC] = np.eye(2) * self.cfg.flow_p0 ** 2
        if self.merr:
            P[self.IB, self.IB] = np.eye(2) * self.cfg.merr_sigma ** 2
        self.P, self.x = P, x
        self.next_aid = t

    def Q(self, dt):
        Q = np.zeros((self.nx, self.nx))
        Q[:11, :11] = super().Q(dt)[:11, :11]
        if self.flow:
            Q[self.IC, self.IC] = np.eye(2) * self.cfg.q_flow * dt
        if self.merr:
            c = self.cfg
            Q[self.IB, self.IB] = np.eye(2) * c.merr_sigma ** 2 * (1 - np.exp(-2 * dt / c.merr_T))
        return Q

    def set_rpm(self, n):
        self.n_rpm = np.asarray(n, float)

    def current(self):
        return self.x[self.IC] if self.flow else np.zeros(2)

    def merr_b(self):
        return self.x[self.IB] if self.merr else np.zeros(2)

    def gnss_ok(self):
        return self.t - self.t_gnss < 1.0

    def predict(self, gyro_z, accel_xy, dt):
        super().predict(gyro_z, accel_xy, dt)
        if self.flow and np.isfinite(self.cfg.flow_T):
            a = np.exp(-dt / self.cfg.flow_T)
            self.x[self.IC] *= a
            self.P[self.IC, :] *= a; self.P[:, self.IC] *= a
        if self.merr:
            a = np.exp(-dt / self.cfg.merr_T)
            self.x[self.IB] *= a
            self.P[self.IB, :] *= a; self.P[:, self.IB] *= a
        # virtual boat (RK2), driven by the measured propeller speeds only
        m = self.model
        k1 = m.nu_dot(self.nu_m, self.n_rpm)
        k2 = m.nu_dot(self.nu_m + dt * k1, self.n_rpm)
        self.nu_m = self.nu_m + 0.5 * dt * (k1 + k2)
        if self.t >= self.next_aid - 1e-9:
            self.next_aid += 1.0 / self.cfg.aid_rate
            self.update_model()

    def model_ground_vel(self):
        """What the model says the velocity over ground is: R(psi) (nu_m + b) + c."""
        return rot2d(self.x[IPSI]) @ (self.nu_m[:2] + self.merr_b()) + self.current()

    def update_model(self):
        x = self.x
        psi = x[IPSI]
        um = self.nu_m[:2] + self.merr_b()
        # h(x) = v - c - R(psi) (nu_m + b) = 0
        h = x[IV] - self.current() - rot2d(psi) @ um
        H = np.zeros((2, self.nx))
        H[:, IV] = np.eye(2)
        H[:, IPSI] = -drot2d(psi) @ um
        if self.flow:
            H[:, self.IC] = -np.eye(2)
        if self.merr:
            H[:, self.IB] = -rot2d(psi)
        y = -h
        R = self.trust.R()
        self.last_model = (y.copy(), np.sqrt(np.diag(R)))
        if self.cfg.deadzone and not self.gnss_ok():
            out = apply_deadzone(y, H, R, self.trust.sigma_b())
            if out is None:
                return
            y, H, R = out
        self._update(y, H, R, "model")
        self.n_upd["model"] += 1

    def update_gnss(self, pos_ne, vel_ne):
        self.trust.gnss(np.asarray(vel_ne) - self.model_ground_vel())
        self.t_gnss = self.t
        super().update_gnss(pos_ne, vel_ne)

    # read-out (same names for every filter of this lab)
    def pos(self): return self.x[IP]
    def vel(self): return self.x[IV]
    def heading(self): return self.x[IPSI]
    def pos_cov(self): return self.P[IP, IP]
    def vel_cov(self): return self.P[IV, IV]
    def flow_cov(self): return self.P[self.IC, self.IC] if self.flow else np.zeros((2, 2))
    def model_vel(self): return self.model_ground_vel()


def rot2(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


# ============================================================================ A: drone
class HegQuadEKF(QuadQuatEKF):
    """Normal drone INS (21 states) + virtual Ko drone as horizontal velocity pseudo-measurement.
    flow=True: + wind (2, NED).  merr=True: + model output error (2, body x/y, Markov), option."""
    kind = "A"

    def __init__(self, fs, model, cfg, flow=False, merr=False):
        super().__init__(fs)
        self.flow, self.merr, self.model, self.cfg = flow, bool(merr), model, cfg
        n = 21
        self.IW = slice(n, n + 2) if flow else None
        n += 2 if flow else 0
        self.IB = slice(n, n + 2) if self.merr else None
        n += 2 if self.merr else 0
        self.gust = bool(flow and getattr(cfg, "gust_state", False))
        self.IG = slice(n, n + 2) if self.gust else None      # wind gust (2, NED), Gauss-Markov
        n += 2 if self.gust else 0
        self.nx = n
        self.x = np.zeros(self.nx); self.x[6] = 1.0
        self.P = np.eye(self.nx)
        self.trust = IAETrust(cfg)
        self.v_m = np.zeros(2)
        self.r_rpm = None
        self.next_aid = 0.0
        self.t = 0.0
        self.t_gnss = -1e9
        self.n_upd["model"] = 0
        self.last_model = None

    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        super().initialize(t, p_gnss, f_acc, psi_mag, alt_baro)
        if self.flow:
            self.P[self.IW, self.IW] = np.eye(2) * self.cfg.flow_p0 ** 2
        if self.merr:
            self.P[self.IB, self.IB] = np.eye(2) * self.cfg.merr_sigma ** 2
        if self.gust:
            self.P[self.IG, self.IG] = np.eye(2) * self.gust_sigma() ** 2
        self.next_aid = t

    def gust_sigma(self):
        """Gust standard deviation per axis = gust_frac x estimated mean wind speed (at least 1 % of 1 m/s)."""
        return max(self.cfg.gust_frac * float(np.linalg.norm(self.x[self.IW])), 0.01)

    def wind_scale(self):
        """Dimensionless model-error scale factor s_w = max(1.0, |w_hat| / wind_ref) for strong wind."""
        if not self.flow:
            return 1.0
        w_ref = getattr(self.cfg, "wind_ref", 3.0 * (50.0 / 10.0) ** (1.0 / 7.0))
        if w_ref <= 0.0:
            return 1.0
        return max(1.0, float(np.linalg.norm(self.x[self.IW])) / w_ref)

    def Q(self, dt):
        Q = super().Q(dt)
        sw = self.wind_scale()
        if self.flow:
            Q[self.IW, self.IW] = np.eye(2) * self.cfg.q_flow * (sw ** 2) * dt
        if self.merr:
            c = self.cfg
            Q[self.IB, self.IB] = np.eye(2) * (c.merr_sigma * sw) ** 2 * (1 - np.exp(-2 * dt / c.merr_T))
        if self.gust:
            Q[self.IG, self.IG] = np.eye(2) * self.gust_sigma() ** 2 * (1 - np.exp(-2 * dt / self.cfg.gust_T))
        return Q

    def set_rpm(self, r):
        self.r_rpm = np.asarray(r, float)

    def wind(self):
        """Estimated MEAN wind (the slow state)."""
        return self.x[self.IW] if self.flow else np.zeros(2)

    def wind_now(self):
        """Estimated wind at this moment = mean + gust."""
        return self.wind() + (self.x[self.IG] if self.gust else 0.0)

    def merr_b(self):
        return self.x[self.IB] if self.merr else np.zeros(2)

    def gnss_ok(self):
        return self.t - self.t_gnss < 1.0

    def predict(self, gyro, accel, dt):
        super().predict(gyro, accel, dt)
        self.t += dt
        if self.flow and np.isfinite(self.cfg.flow_T):
            a = np.exp(-dt / self.cfg.flow_T)
            self.x[self.IW] *= a
            self.P[self.IW, :] *= a; self.P[:, self.IW] *= a
        if self.merr:
            a = np.exp(-dt / self.cfg.merr_T)
            self.x[self.IB] *= a
            self.P[self.IB, :] *= a; self.P[:, self.IB] *= a
        if self.gust:
            a = np.exp(-dt / self.cfg.gust_T)
            self.x[self.IG] *= a
            self.P[self.IG, :] *= a; self.P[:, self.IG] *= a
        if self.r_rpm is not None:
            # virtual Ko drone (Ko eq. 6), horizontal; attitude from the INS; vertical from the INS
            def vd(vm):
                v_air = np.array([vm[0], vm[1], self.v[2]])
                return self.model.vdot(self.q, v_air, self.r_rpm)[:2]
            k1 = vd(self.v_m)
            k2 = vd(self.v_m + dt * k1)
            self.v_m = self.v_m + 0.5 * dt * (k1 + k2)
        if self.t >= self.next_aid - 1e-9:
            self.next_aid += 1.0 / self.cfg.aid_rate
            self.update_model()

    def model_ground_vel(self):
        return self.v_m + rot2(yaw_of(self.q)) @ self.merr_b() + self.wind_now()

    def update_model(self):
        psi = yaw_of(self.q)
        h = self.v[:2] - self.wind_now() - self.v_m - rot2(psi) @ self.merr_b()
        H = np.zeros((2, self.nx))
        H[:, 3:5] = np.eye(2)
        if self.flow:
            H[:, self.IW] = -np.eye(2)
        if self.gust:
            H[:, self.IG] = -np.eye(2)
        if self.merr:
            b = self.merr_b()
            c, s = np.cos(psi), np.sin(psi)
            dR = np.array([[-s, -c], [c, -s]])
            H[:, self.IB] = -rot2(psi)
            H[:, EQ] = -np.outer(dR @ b, self.yaw_dq())
        y = -h
        R = self.trust.R(scale=self.wind_scale())
        self.last_model = (y.copy(), np.sqrt(np.diag(R)))
        if self.cfg.deadzone and not self.gnss_ok():
            out = apply_deadzone(y, H, R, self.trust.sigma_b())
            if out is None:
                return
            y, H, R = out
        self._update(y, H, R, "model")
        self.n_upd["model"] += 1

    def update_gnss(self, pos, vel):
        self.trust.gnss(np.asarray(vel)[:2] - self.model_ground_vel())
        self.t_gnss = self.t
        super().update_gnss(pos, vel)

    def pos(self): return self.p
    def vel(self): return self.v
    def heading(self): return yaw_of(self.q)
    def pos_cov(self): return self.P[0:3, 0:3]
    def vel_cov(self): return self.P[3:6, 3:6]
    def flow_cov(self): return self.P[self.IW, self.IW] if self.flow else np.zeros((2, 2))
    def model_vel(self): return self.model_ground_vel()


# ============================================================================ B: drone (Ko)
# state: p 0:3, v 3:6, q 6:10, omega 10:13, c_p 13:16, c_psi 16, b_baro 17, (wind 18:20)
KP, KV, KQ, KW, KCP, KCM, KBB, KWIND = (slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 16),
                                       16, 17, slice(18, 20))


def tilt_from_q(q):
    """Ko eq. (17): roll and pitch from the quaternion."""
    qw, qx, qy, qz = q
    qs = 2 * (qw * qx + qy * qz)
    qc = 1 - 2 * (qx * qx + qy * qy)
    qt = np.clip(2 * (qw * qy - qx * qz), -1, 1)
    return np.array([np.arctan2(qs, qc), np.arcsin(qt)])


def tilt_from_acc(a):
    """Ko eq. (15), (16): roll and pitch from the accelerometer."""
    return np.array([np.arctan2(-a[1], -a[2]), np.arctan2(a[0], np.hypot(a[1], a[2]))])


class KoQuadEKF:
    kind = "B"

    def __init__(self, fs, model, cfg, flow=False, merr=False):
        self.s, self.model, self.cfg, self.flow, self.merr = fs, model, cfg, flow, bool(merr)
        n = 18 + (2 if flow else 0)
        self.KB = slice(n, n + 2) if self.merr else None          # model-error state b (body x, y)
        n += 2 if self.merr else 0
        # IMU biases (body frame, random walk as in the normal filter): accelerometer 3, gyro 3
        self.KBA, self.KBG = slice(n, n + 3), slice(n + 3, n + 6)
        self.nx = n + 6
        self.x = np.zeros(self.nx); self.x[6] = 1.0
        self.P = np.eye(self.nx)
        self.ready = False
        self.t = 0.0
        self.r_rpm = None
        self.last_innov = {}
        self.n_upd = {"imu": 0, "gnss": 0, "mag": 0, "baro": 0}
        self.eps = np.r_[np.full(3, 1e-3), np.full(3, 1e-4), np.full(4, 1e-6), np.full(3, 1e-5),
                         np.full(3, 1e-3), 1e-5, 1e-3, np.full(4, 1e-4)][:n]
        self.eps = np.r_[self.eps, np.full(3, 1e-4), np.full(3, 1e-6)]
        self.last_model = None
        self.trust = IAETrust(cfg)
        self.t_gnss = -1e9

    p = property(lambda s: s.x[KP])
    v = property(lambda s: s.x[KV])
    q = property(lambda s: s.x[KQ])
    w = property(lambda s: s.x[KW])
    bg = property(lambda s: s.x[s.KBG])
    ba = property(lambda s: s.x[s.KBA])

    def wind(self):
        return self.x[KWIND] if self.flow else np.zeros(2)

    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro, gyro=None):
        s = self.s
        roll, pitch = tilt_from_acc(f_acc)
        self.x = np.zeros(self.nx)
        self.x[KP] = p_gnss
        self.x[KQ] = euler_to_quat(roll, pitch, psi_mag)
        if gyro is not None:
            self.x[KW] = gyro
        self.x[KBB] = alt_baro + p_gnss[2]
        sc = s.gnss_axis_scale
        d = np.r_[(s.p0_pos * sc) ** 2, [s.p0_vel ** 2] * 3, [(0.5 * s.p0_tilt) ** 2] * 4, [(0.5 * DEG) ** 2] * 3,
                  (s.gnss_slow_sigma * sc) ** 2, s.mag_b0 ** 2 + s.mag_slow_sigma ** 2, s.baro_b0 ** 2]
        if self.flow:
            d = np.r_[d, [self.cfg.flow_p0 ** 2] * 2]
        if self.merr:
            d = np.r_[d, [self.cfg.merr_sigma ** 2] * 2]
        d = np.r_[d, [s.accel_b0 ** 2] * 3, [s.gyro_b0 ** 2] * 3]
        self.P = np.diag(d)
        self.t = t
        for k in ("_jc", "_imu_acc", "_acc_sum", "_acc_n"):
            self.__dict__.pop(k, None)
        self.ready = True

    def set_rpm(self, r):
        self.r_rpm = np.asarray(r, float)

    def _v_air(self, x, q):
        """Velocity through the air used by the drag model: v - wind (+ model error b, body frame)."""
        v_air = x[KV] - (np.r_[x[KWIND], 0.0] if self.flow else 0.0)
        if self.merr:
            v_air = v_air + quat_to_rot(q) @ np.r_[x[self.KB], 0.0]
        return v_air

    # ------------------------------------------------------------------ process model (Ko eq. 3, 6, 10, 11, 25)
    def _phi(self, x, dt):
        xn = x.copy()
        q = x[KQ] / np.linalg.norm(x[KQ])
        v_air = self._v_air(x, q)
        xn[KP] = x[KP] + x[KV] * dt
        xn[KV] = x[KV] + self.model.vdot(q, v_air, self.r_rpm) * dt
        xn[KQ] = quat_mult(x[KQ], quat_exp(x[KW] * dt))           # eq. (25)
        xn[KW] = x[KW] + self.model.wdot(x[KW], self.r_rpm) * dt
        xn[KCP] = x[KCP] * np.exp(-dt / self.s.gnss_slow_T)
        if self.flow:
            xn[KWIND] = x[KWIND] * np.exp(-dt / self.cfg.flow_T)
        if self.merr:
            xn[self.KB] = x[self.KB] * np.exp(-dt / self.cfg.merr_T)
        return xn

    def Qd(self, dt):
        s, c = self.s, self.cfg
        q = np.r_[[c.q_pos ** 2] * 3, [c.q_v ** 2] * 3, [c.q_q ** 2] * 4, [c.q_w ** 2] * 3,
                  (s.gnss_slow_sigma * s.gnss_axis_scale) ** 2 * (1 - np.exp(-2 * dt / s.gnss_slow_T)) / dt,
                  2 * s.mag_slow_sigma ** 2 / s.mag_slow_T, s.baro_rw ** 2]
        if self.flow:
            q = np.r_[q, [c.q_flow] * 2]
        if self.merr:
            q = np.r_[q, [2 * c.merr_sigma ** 2 / c.merr_T] * 2]
        q = np.r_[q, [2 * s.accel_bsig ** 2 / s.accel_bT] * 3, [2 * s.gyro_bsig ** 2 / s.gyro_bT] * 3]
        return np.diag(q * dt)

    def _jac(self, key, fun):
        """Numerical Jacobian, recomputed every cfg.jac_every calls (it changes slowly; speed only)."""
        c = self.__dict__.setdefault("_jc", {})
        n, J = c.get(key, (0, None))
        if J is None or n >= self.cfg.jac_every:
            f0, J = numjac(fun, self.x, self.eps)
            c[key] = (1, J)
            return f0, J
        c[key] = (n + 1, J)
        return fun(self.x), J

    def predict(self, dt):
        if self.r_rpm is None:
            return
        _, F = self._jac("F", lambda xx: self._phi(xx, dt))
        self.x = self._phi(self.x, dt)
        self.P = F @ self.P @ F.T + self.Qd(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self.t += dt
        # GNSS outage: the drag-model velocity has a slow error of size sigma_b = sqrt(alpha C_v) (learned with
        # GNSS, frozen now). A constant velocity error gives a position variance (sigma_b tau)^2, tau = time
        # since the last fix: add its growth 2 sigma_b^2 tau dt. Changes only the claimed uncertainty.
        tau = self.t - self.t_gnss
        if self.cfg.adaptive and 1.0 < tau < 1e8:
            g = 2.0 * self.cfg.alpha * self.trust.C * tau * dt
            self.P[0, 0] += g[0]; self.P[1, 1] += g[1]

    # ------------------------------------------------------------------ measurements
    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        q = self.x[KQ]
        self.x[KQ] = q + 0.5 * (1.0 - q @ q) * q                 # eq. (26)
        if abs(1.0 - float(self.x[KQ] @ self.x[KQ])) > 1e-2:
            self.x[KQ] = self.x[KQ] / np.linalg.norm(self.x[KQ])
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), float(y @ np.linalg.solve(S, y)))
        self.n_upd[name] = self.n_upd.get(name, 0) + 1

    def _h_imu(self, x):
        q = x[KQ] / np.linalg.norm(x[KQ])
        v_air = self._v_air(x, q)
        a = self.model.specific_force(q, v_air, self.r_rpm)     # eq. (12)-(14)
        return np.r_[a + x[self.KBA], tilt_from_q(q), x[KW] + x[self.KBG]]   # eq. (17), (18) + IMU biases

    def update_imu(self, accel, gyro):
        """Accelerometer (3), roll/pitch from the accelerometer (2), gyro (3): Ko eq. (20) without the baro."""
        if self.r_rpm is None:
            return
        c = self.cfg
        z = np.r_[accel, tilt_from_acc(np.asarray(accel) - self.x[self.KBA]), gyro]   # tilt from bias-corrected accel
        h, H = self._jac("H", self._h_imu)
        y = z - h
        y[3:5] = wrap_angle(y[3:5])
        # user's adaptive rule on the horizontal accelerometer-vs-model measurement:
        # R_acc = R_base + alpha k_l^2 C_v   (C_v from GNSS velocity - drag-model velocity, frozen in an outage)
        kl = self.model.kl(self.r_rpm)
        r_xy = c.r_acc_xy ** 2 + (c.alpha * kl * kl * float(np.mean(self.trust.C)) if c.adaptive else 0.0)
        self._acc_sum = getattr(self, "_acc_sum", np.zeros(3)) + np.asarray(accel); self._acc_n = getattr(self, "_acc_n", 0) + 1
        R = np.diag(np.r_[[r_xy] * 2, c.r_acc_z ** 2, [c.r_tilt ** 2] * 2, [c.r_gyro ** 2] * 3])
        if not c.use_tilt:                       # without Ko eq. (15)-(17)
            keep = [0, 1, 2, 5, 6, 7]
            y, H, R = y[keep], H[keep], R[np.ix_(keep, keep)]
        self.last_model = (y[0:2].copy(), np.array([np.sqrt(r_xy)] * 2))
        self._update(y, H, R, "imu")

    def drag_model_vel(self):
        """Velocity over ground that the drag model alone gives from the accelerometer: v_b = -a / k_l (+ wind)."""
        if getattr(self, "_acc_n", 0) == 0 or self.r_rpm is None:
            return None
        a = self._acc_sum / self._acc_n - self.x[self.KBA]
        self._acc_sum, self._acc_n = np.zeros(3), 0
        q = self.x[KQ] / np.linalg.norm(self.x[KQ]); Rm = quat_to_rot(q)
        vb = Rm.T @ self._v_air(self.x, q)
        vb[0:2] = -a[0:2] / self.model.kl(self.r_rpm)
        return (Rm @ vb)[:2] + self.wind()

    def update_baro(self, alt):
        H = np.zeros((1, self.nx)); H[0, 2] = -1.0; H[0, KBB] = 1.0
        y = np.array([alt - (-self.x[2] + self.x[KBB])])
        self._update(y, H, np.array([[self.s.baro_sigma ** 2]]), "baro")

    def yaw_dq(self):
        w, x, y, z = self.x[KQ]
        a, b = 2 * (w * z + x * y), 1 - 2 * (y * y + z * z)
        den = a * a + b * b
        da = np.array([2 * z, 2 * y, 2 * x, 2 * w]); db = np.array([0.0, 0.0, -4 * y, -4 * z])
        return (b * da - a * db) / den

    def update_mag(self, psi):
        H = np.zeros((1, self.nx)); H[0, KQ] = self.yaw_dq(); H[0, KCM] = 1.0
        y = np.array([wrap_angle(psi - (yaw_of(self.x[KQ]) + self.x[KCM]))])
        self._update(y, H, np.array([[self.s.mag_sigma ** 2]]), "mag")

    def update_gnss(self, pos, vel):
        s = self.s; sc = s.gnss_axis_scale
        H = np.zeros((6, self.nx)); H[0:3, KP] = np.eye(3); H[0:3, KCP] = np.eye(3); H[3:6, KV] = np.eye(3)
        y = np.r_[np.asarray(pos) - (self.x[KP] + self.x[KCP]), np.asarray(vel) - self.x[KV]]
        R = np.diag(np.r_[(s.gnss_pos_sigma * sc) ** 2, (s.gnss_vel_sigma * sc) ** 2])
        vm = self.drag_model_vel()
        if vm is not None:
            self.trust.gnss(np.asarray(vel)[:2] - vm)
        self.t_gnss = self.t
        self._update(y, H, R, "gnss")

    def pos(self): return self.x[KP]
    def vel(self): return self.x[KV]
    def heading(self): return yaw_of(self.x[KQ])
    def pos_cov(self): return self.P[0:3, 0:3]
    def vel_cov(self): return self.P[3:6, 3:6]
    def flow_cov(self): return self.P[KWIND, KWIND] if self.flow else np.zeros((2, 2))
    def model_vel(self):
        return self.x[KV][:2]


# ============================================================================ B: boat (Ko idea in 3 DOF)
# state: N, E, psi, u_r, v_r, r, c_N, c_E, c_psi, (current N, E)
BP, BPSI, BNU, BCP, BCM, BCUR = slice(0, 2), 2, slice(3, 6), slice(6, 8), 8, slice(9, 11)


class KoBoatEKF:
    kind = "B"

    def __init__(self, fs, model, cfg, flow=False, merr=False):
        self.s, self.model, self.cfg, self.flow, self.merr = fs, model, cfg, flow, bool(merr)
        n = 11 if flow else 9
        self.BB = slice(n, n + 2) if self.merr else None           # model-error state b (body u, v)
        n += 2 if self.merr else 0
        # IMU biases (same random-walk model as the normal filter): gyro z, accelerometer x, y.
        # Without them the 0.1 deg/s gyro bias and the 0.05 m/s^2 accelerometer bias went into the heading
        # (13-17 deg heading error before the outage, see the report).
        self.BG, self.BA = n, slice(n + 1, n + 3)
        self.nx = n + 3
        self.x = np.zeros(self.nx)
        self.P = np.eye(self.nx)
        self.ready = False
        self.t = 0.0
        self.n_rpm = np.zeros(2)
        self.last_innov = {}
        self.n_upd = {"imu": 0, "gnss": 0, "mag": 0}
        self.eps = np.r_[np.r_[1e-3, 1e-3, 1e-5, 1e-4, 1e-4, 1e-5, 1e-3, 1e-3, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4][:n],
                         1e-6, 1e-4, 1e-4]
        self.last_model = None
        self.trust = IAETrust(cfg)
        self.t_gnss = -1e9

    def current(self):
        return self.x[BCUR] if self.flow else np.zeros(2)

    def initialize(self, t, p_gnss, psi_mag):
        s = self.s
        self.x = np.zeros(self.nx)
        self.x[BP] = p_gnss
        self.x[BPSI] = psi_mag
        d = [s.p0_pos ** 2] * 2 + [s.p0_psi ** 2] + [s.p0_vel ** 2] * 2 + [(1 * DEG) ** 2] + \
            [s.gnss_slow_sigma ** 2] * 2 + [s.mag_b0 ** 2 + s.mag_slow_sigma ** 2]
        if self.flow:
            d += [self.cfg.flow_p0 ** 2] * 2
        if self.merr:
            d += [self.cfg.merr_sigma ** 2] * 2
        d += [s.gyro_b0 ** 2] + [s.accel_b0 ** 2] * 2
        self.P = np.diag(d)
        self.t = t
        for k in ("_jc", "_imu_acc", "_acc_sum", "_acc_n"):
            self.__dict__.pop(k, None)
        self.ready = True

    def set_rpm(self, n):
        self.n_rpm = np.asarray(n, float)

    def _nu_model(self, x):
        """Water-relative velocity used by the force model (+ model error b, body frame)."""
        nu = x[BNU]
        return nu + np.r_[x[self.BB], 0.0] if self.merr else nu

    def _phi(self, x, dt):
        xn = x.copy()
        psi, nu = x[BPSI], x[BNU]
        xn[BP] = x[BP] + (rot2d(psi) @ nu[:2] + (x[BCUR] if self.flow else 0.0)) * dt
        xn[BPSI] = psi + nu[2] * dt
        xn[BNU] = nu + self.model.nu_dot(self._nu_model(x), self.n_rpm) * dt
        xn[BCP] = x[BCP] * np.exp(-dt / self.s.gnss_slow_T)
        if self.flow:
            xn[BCUR] = x[BCUR] * np.exp(-dt / self.cfg.flow_T)
        if self.merr:
            xn[self.BB] = x[self.BB] * np.exp(-dt / self.cfg.merr_T)
        return xn

    def Qd(self, dt):
        s, c = self.s, self.cfg
        q = [c.q_pos ** 2] * 2 + [(0.01 * DEG) ** 2] + [c.q_nu ** 2] * 2 + [c.q_r ** 2] + \
            [s.gnss_slow_sigma ** 2 * (1 - np.exp(-2 * dt / s.gnss_slow_T)) / dt] * 2 + \
            [2 * s.mag_slow_sigma ** 2 / s.mag_slow_T]
        if self.flow:
            q += [c.q_flow] * 2
        if self.merr:
            q += [2 * c.merr_sigma ** 2 / c.merr_T] * 2
        q += [2 * s.gyro_bsig ** 2 / s.gyro_bT] + [2 * s.accel_bsig ** 2 / s.accel_bT] * 2
        return np.diag(np.array(q) * dt)

    _jac = KoQuadEKF._jac

    def predict(self, dt):
        _, F = self._jac("F", lambda xx: self._phi(xx, dt))
        self.x = self._phi(self.x, dt)
        self.x[BPSI] = wrap_angle(self.x[BPSI])
        self.P = F @ self.P @ F.T + self.Qd(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self.t += dt

    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[BPSI] = wrap_angle(self.x[BPSI])
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), float(y @ np.linalg.solve(S, y)))
        self.n_upd[name] = self.n_upd.get(name, 0) + 1

    def _h_imu(self, x):
        nu = x[BNU]
        nd = self.model.nu_dot(self._nu_model(x), self.n_rpm)
        u, v, r = nu
        ba, bg = x[self.BA], x[self.BG]
        return np.array([nd[0] - v * r + ba[0], nd[1] + u * r + ba[1], r + bg])   # accel x, y + gyro z

    def update_imu(self, accel_xy, gyro_z):
        c = self.cfg
        z = np.r_[accel_xy, gyro_z]
        h, H = self._jac("H", self._h_imu)
        y = z - h
        R = np.diag([c.r_acc ** 2, c.r_acc ** 2, c.r_gyro ** 2])
        self.last_model = (y[0:2].copy(), np.array([c.r_acc] * 2))
        self._update(y, H, R, "imu")

    def update_mag(self, psi):
        H = np.zeros((1, self.nx)); H[0, BPSI] = 1.0; H[0, BCM] = 1.0
        y = np.array([wrap_angle(psi - self.x[BPSI] - self.x[BCM])])
        self._update(y, H, np.array([[self.s.mag_sigma ** 2]]), "mag")

    def ground_vel(self, x=None):
        x = self.x if x is None else x
        return rot2d(x[BPSI]) @ x[BNU][:2] + (x[BCUR] if self.flow else 0.0)

    def update_gnss(self, pos, vel):
        s = self.s
        def h(x):
            return np.r_[x[BP] + x[BCP], self.ground_vel(x)]
        hx, H = numjac(h, self.x, self.eps)
        y = np.r_[pos, vel] - hx
        R = np.diag([s.gnss_pos_sigma ** 2] * 2 + [s.gnss_vel_sigma ** 2] * 2)
        self._update(y, H, R, "gnss")

    def pos(self): return self.x[BP]
    def vel(self): return self.ground_vel()
    def heading(self): return self.x[BPSI]
    def pos_cov(self): return self.P[BP, BP]
    def vel_cov(self):
        _, J = numjac(lambda xx: self.ground_vel(xx), self.x, self.eps)
        return J @ self.P @ J.T
    def flow_cov(self): return self.P[BCUR, BCUR] if self.flow else np.zeros((2, 2))
    def model_vel(self): return self.ground_vel()


# ============================================================================ A-ESKF: Error-State variants
class HegBoatESKF(HegBoatEKF):
    """Error-state form (ESKF) of HegBoatEKF (Shin 2001, Sec. 3.5; Sola 2017, Sec. 5).

    All 2-D planar states (INS + current + model error b) have additive error states
    dx = x_true - x, so the reset Jacobian is G = I. Injection x <- x + dx with heading
    wrapping is performed explicitly in _update, followed by error-state reset dx <- 0.
    """

    def _update(self, y, H, R, name):
        return BoatESKF._update(self, y, H, R, name)


class HegQuadESKF(QuadINSEKF):
    """Error-state form (ESKF) of HegQuadEKF (Sola 2017, arXiv:1711.02508, Sec. 5-6).

    Base INS error state has 20 components:
        dp (3), dv (3), dtheta (3, body frame), dba (3), dbg (3), dc_p (3), dc_psi (1), db_b (1).
    Augmented Euclidean error/nominal states appended at index >= 20:
        wind (IW, 2), model error b (IB, 2), wind gust (IG, 2).
    Attitude is stored as a unit quaternion `self.q` and updated multiplicatively via
    q <- q (x) exp(dtheta), with covariance reset P <- G P G^T where G_tt = I - 0.5 [dtheta]_x.
    `self.x` (length nx) mirrors Euclidean states so shared mixins (Studio, Coop) can read
    augmented slices directly by index.
    """
    kind = "A"

    def __init__(self, fs, model, cfg, flow=False, merr=False):
        super().__init__(fs)
        self.flow, self.merr, self.model, self.cfg = flow, bool(merr), model, cfg
        n = 20
        self.IW = slice(n, n + 2) if flow else None
        n += 2 if flow else 0
        self.IB = slice(n, n + 2) if self.merr else None
        n += 2 if self.merr else 0
        self.gust = bool(flow and getattr(cfg, "gust_state", False))
        self.IG = slice(n, n + 2) if self.gust else None
        n += 2 if self.gust else 0
        self.nx = n
        self.x = np.zeros(self.nx)
        self.P = np.eye(self.nx)
        self.trust = IAETrust(cfg)
        self.v_m = np.zeros(2)
        self.r_rpm = None
        self.next_aid = 0.0
        self.t = 0.0
        self.t_gnss = -1e9
        self.n_upd["model"] = 0
        self.last_model = None

    def _sync_x(self):
        """Mirror nominal Euclidean base states into self.x[0:20] (attitude stays in self.q)."""
        self.x[QP] = self.p
        self.x[QV] = self.v
        self.x[QT] = 0.0
        self.x[QBA] = self.ba
        self.x[QBG] = self.bg
        self.x[QCP] = self.cp
        self.x[QCM] = self.cpsi
        self.x[QBB] = self.bb

    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        super().initialize(t, p_gnss, f_acc, psi_mag, alt_baro)
        P_full = np.zeros((self.nx, self.nx))
        P_full[:20, :20] = self.P
        self.P = P_full
        self.x = np.zeros(self.nx)
        self._sync_x()
        if self.flow:
            self.P[self.IW, self.IW] = np.eye(2) * self.cfg.flow_p0 ** 2
        if self.merr:
            self.P[self.IB, self.IB] = np.eye(2) * self.cfg.merr_sigma ** 2
        if self.gust:
            self.P[self.IG, self.IG] = np.eye(2) * self.gust_sigma() ** 2
        self.next_aid = t

    def gust_sigma(self):
        return max(self.cfg.gust_frac * float(np.linalg.norm(self.x[self.IW])), 0.01)

    def wind_scale(self):
        if not self.flow:
            return 1.0
        w_ref = getattr(self.cfg, "wind_ref", 3.0 * (50.0 / 10.0) ** (1.0 / 7.0))
        if w_ref <= 0.0:
            return 1.0
        return max(1.0, float(np.linalg.norm(self.x[self.IW])) / w_ref)

    def Q(self, dt):
        Q = super().Q(dt)
        sw = self.wind_scale()
        if self.flow:
            Q[self.IW, self.IW] = np.eye(2) * self.cfg.q_flow * (sw ** 2) * dt
        if self.merr:
            c = self.cfg
            Q[self.IB, self.IB] = np.eye(2) * (c.merr_sigma * sw) ** 2 * (1 - np.exp(-2 * dt / c.merr_T))
        if self.gust:
            Q[self.IG, self.IG] = np.eye(2) * self.gust_sigma() ** 2 * (1 - np.exp(-2 * dt / self.cfg.gust_T))
        return Q

    def set_rpm(self, r):
        self.r_rpm = np.asarray(r, float)

    def wind(self):
        return self.x[self.IW] if self.flow else np.zeros(2)

    def wind_now(self):
        return self.wind() + (self.x[self.IG] if self.gust else 0.0)

    def merr_b(self):
        return self.x[self.IB] if self.merr else np.zeros(2)

    def gnss_ok(self):
        return self.t - self.t_gnss < 1.0

    def _inject_and_reset(self, dx, P_upd):
        """Inject error state dx into nominal state and apply ESKF reset Jacobian (Sola 2017, Sec. 6.2-6.3)."""
        self.p = self.p + dx[QP]
        self.v = self.v + dx[QV]
        q = quat_mult(self.q, quat_exp(dx[QT]))
        self.q = q / np.linalg.norm(q)
        self.ba = self.ba + dx[QBA]
        self.bg = self.bg + dx[QBG]
        self.cp = self.cp + dx[QCP]
        self.cpsi = float(self.cpsi + dx[QCM])
        self.bb = float(self.bb + dx[QBB])
        if self.nx > 20:
            self.x[20:] = self.x[20:] + dx[20:]
        self._sync_x()
        Gm = np.eye(self.nx)
        Gm[QT, QT] = np.eye(3) - skew(0.5 * dx[QT])
        P_new = Gm @ P_upd @ Gm.T
        self.P = 0.5 * (P_new + P_new.T)

    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        IKH = np.eye(self.nx) - K @ H
        P_upd = IKH @ P @ IKH.T + K @ R @ K.T
        self._inject_and_reset(dx, P_upd)
        nis = float(y @ np.linalg.solve(S, y))
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), nis)

    def predict(self, gyro, accel, dt):
        super().predict(gyro, accel, dt)
        self.t += dt
        if self.flow and np.isfinite(self.cfg.flow_T):
            a = np.exp(-dt / self.cfg.flow_T)
            self.x[self.IW] *= a
            self.P[self.IW, :] *= a; self.P[:, self.IW] *= a
        if self.merr:
            a = np.exp(-dt / self.cfg.merr_T)
            self.x[self.IB] *= a
            self.P[self.IB, :] *= a; self.P[:, self.IB] *= a
        if self.gust:
            a = np.exp(-dt / self.cfg.gust_T)
            self.x[self.IG] *= a
            self.P[self.IG, :] *= a; self.P[:, self.IG] *= a
        self._sync_x()
        if self.r_rpm is not None:
            def vd(vm):
                v_air = np.array([vm[0], vm[1], self.v[2]])
                return self.model.vdot(self.q, v_air, self.r_rpm)[:2]
            k1 = vd(self.v_m)
            k2 = vd(self.v_m + dt * k1)
            self.v_m = self.v_m + 0.5 * dt * (k1 + k2)
        if self.t >= self.next_aid - 1e-9:
            self.next_aid += 1.0 / self.cfg.aid_rate
            self.update_model()

    def model_ground_vel(self):
        return self.v_m + rot2(yaw_of(self.q)) @ self.merr_b() + self.wind_now()

    def update_model(self):
        psi = yaw_of(self.q)
        h = self.v[:2] - self.wind_now() - self.v_m - rot2(psi) @ self.merr_b()
        H = np.zeros((2, self.nx))
        H[:, 3:5] = np.eye(2)
        if self.flow:
            H[:, self.IW] = -np.eye(2)
        if self.gust:
            H[:, self.IG] = -np.eye(2)
        if self.merr:
            b = self.merr_b()
            c, s = np.cos(psi), np.sin(psi)
            dR = np.array([[-s, -c], [c, -s]])
            H[:, self.IB] = -rot2(psi)
            H[:, QT] = -np.outer(dR @ b, self.yaw_jacobian())
        y = -h
        R = self.trust.R(scale=self.wind_scale())
        self.last_model = (y.copy(), np.sqrt(np.diag(R)))
        if self.cfg.deadzone and not self.gnss_ok():
            out = apply_deadzone(y, H, R, self.trust.sigma_b())
            if out is None:
                return
            y, H, R = out
        self._update(y, H, R, "model")
        self.n_upd["model"] += 1

    def update_gnss(self, pos, vel):
        self.trust.gnss(np.asarray(vel)[:2] - self.model_ground_vel())
        self.t_gnss = self.t
        super().update_gnss(pos, vel)

    def pos(self): return self.p
    def vel(self): return self.v
    def heading(self): return yaw_of(self.q)
    def pos_cov(self): return self.P[0:3, 0:3]
    def vel_cov(self): return self.P[3:6, 3:6]
    def flow_cov(self): return self.P[self.IW, self.IW] if self.flow else np.zeros((2, 2))
    def model_vel(self): return self.model_ground_vel()
