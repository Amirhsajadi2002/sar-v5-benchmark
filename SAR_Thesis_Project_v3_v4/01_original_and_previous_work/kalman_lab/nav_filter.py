"""
nav_filter.py -- A simple GNSS/INS Kalman filter for the boat (Phase 1).

What it is
    A loosely coupled, planar Extended Kalman Filter (EKF).
    * The IMU (gyro z + accelerometer x, y) DRIVES the prediction, 100 times a second.
    * GNSS position + velocity (5 Hz) and the magnetometer heading (20 Hz) CORRECT it.
    * No dynamic model of the boat, no current, no wind. Those come later.

State (11 numbers)
    x = [N, E, vN, vE, psi, b_g, b_ax, b_ay, c_N, c_E, c_psi]
        N, E      position in the local North-East frame        [m]
        vN, vE    velocity over ground, North-East              [m/s]
        psi       heading                                        [rad]
        b_g       gyro bias (z axis)                             [rad/s]
        b_ax,b_ay accelerometer bias (body x = forward, y = right) [m/s^2]
        c_N, c_E  slow (correlated) GNSS position error          [m]
        c_psi     slow compass error (hard iron + drift)         [rad]

    Why c_N, c_E, c_psi? Part of the GNSS and compass error changes slowly (it
    is "coloured", not white). A Kalman filter assumes white measurement noise.
    If the slow part is simply put into R, the filter averages it away and
    becomes over-confident (its 2-sigma band is much smaller than its real
    error). The standard cure is to make the slow error a state of its own
    (state augmentation). Set FilterSettings.model_slow_errors = False to see
    the 8-state version without these three states.

Prediction (one IMU sample, step dt)
    omega = gyro_z - b_g                    true yaw rate, as far as the filter knows
    a_b   = accel_xy - b_a                  true acceleration in the body frame
    a_n   = R(psi) a_b                      the same acceleration in North-East
    p   <- p + v dt + 1/2 a_n dt^2
    v   <- v + a_n dt
    psi <- psi + omega dt
    biases stay the same (they only change through process noise)
    P   <- F P F^T + Q

Correction (when a measurement z arrives)
    y = z - h(x)              innovation (what we did not expect)
    S = H P H^T + R           how big y should be
    K = P H^T S^-1            Kalman gain
    x <- x + K y
    P <- (I - K H) P (I - K H)^T + K R K^T      (Joseph form: stays symmetric, positive)

All noise numbers are taken from the sensor "datasheet" in sensors.py. The filter
does NOT read the true biases; it estimates them.

References
    R. E. Kalman (1960), J. Basic Eng. 82(1), 35-45.
    P. D. Groves (2013), Principles of GNSS, Inertial, and Multisensor Integrated
        Navigation Systems, 2nd ed., Artech House, ch. 3, 14.
    J. Sola (2017), Quaternion kinematics for the error-state Kalman filter, arXiv:1711.02508.
"""
import numpy as np

from usv_3dof import rot2d, wrap_angle

DEG = np.pi / 180
IP, IV, IPSI, IBG, IBA = slice(0, 2), slice(2, 4), 4, 5, slice(6, 8)
ICP, ICM = slice(8, 10), 10
STATE_NAMES = ["N", "E", "vN", "vE", "psi", "b_g", "b_ax", "b_ay", "c_N", "c_E", "c_psi"]


def drot2d(psi):
    """d R(psi) / d psi."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[-s, -c], [c, -s]])


class FilterSettings:
    """What the filter designer assumes about the sensors (from the datasheet).

    Bias instability is given as a first-order Gauss-Markov process in the
    datasheet (sigma, T). For a SIMPLE filter we model the bias as a random walk
    with the same long-term strength:  q = 2 sigma^2 / T.
    """

    def __init__(self):
        # IMU white noise densities
        self.gyro_density = 0.005 * DEG          # rad/s/sqrt(Hz)
        self.accel_density = 0.0008              # m/s^2/sqrt(Hz)
        # bias: start uncertainty (turn-on) and drift strength
        self.gyro_b0 = 0.1 * DEG                 # rad/s
        self.gyro_bsig, self.gyro_bT = 0.01 * DEG, 300.0
        self.accel_b0 = 0.05                     # m/s^2
        self.accel_bsig, self.accel_bT = 0.005, 300.0
        # GNSS position: white part + slow part (Gauss-Markov, sigma and T)
        self.gnss_pos_sigma = 0.3                         # m, white
        self.gnss_slow_sigma, self.gnss_slow_T = 1.5, 60.0
        self.gnss_vel_sigma = 0.05                        # m/s, white
        # magnetometer: white 1 deg; hard iron 3 deg (unknown constant); slow 0.5 deg, T = 120 s
        self.mag_sigma = 1.0 * DEG
        self.mag_b0 = 3.0 * DEG
        self.mag_slow_sigma, self.mag_slow_T = 0.5 * DEG, 120.0
        # True : slow errors are states (11-state filter, default)
        # False: slow errors are lumped into R as if they were white (8-state filter)
        self.model_slow_errors = True
        # initial uncertainty of position, velocity, heading
        self.p0_pos, self.p0_vel, self.p0_psi = 2.0, 0.5, 5 * DEG
        # How the IMU samples are integrated over one step (see predict):
        #   "trapezoid": mean of the previous and the current sample (2nd order, like IMU increments
        #                with Shin 2001, eq. 2.38-2.40). Default since the check against Shin (2001).
        #   "euler":     only the current sample (1st order; used before that check)
        self.imu_integration = "trapezoid"
        # tuning knobs (1 = datasheet values)
        self.q_scale = 1.0
        self.r_scale = 1.0


class PlanarINSEKF:
    """The simple GNSS/INS Kalman filter for the boat."""

    def __init__(self, settings=None):
        self.s = settings or FilterSettings()
        self.nx = 11 if self.s.model_slow_errors else 8
        self.ready = False
        self.x = np.zeros(self.nx)
        self.P = np.eye(self.nx)
        self.t = 0.0
        self.last_innov = {}              # last innovation and its expected size, per sensor
        self.n_pred = 0
        self.n_upd = {"gnss": 0, "mag": 0}

    # ----------------------------------------------------------- start
    def initialize(self, t, p_gnss, psi_mag):
        """Start from the first GNSS fix and the first compass reading. Velocity 0, biases 0."""
        s = self.s
        self.x = np.zeros(self.nx)
        self.x[IP] = p_gnss
        self.x[IPSI] = psi_mag
        p0 = [s.p0_pos ** 2, s.p0_pos ** 2, s.p0_vel ** 2, s.p0_vel ** 2, s.p0_psi ** 2,
              s.gyro_b0 ** 2, s.accel_b0 ** 2, s.accel_b0 ** 2]
        if s.model_slow_errors:
            p0 += [s.gnss_slow_sigma ** 2] * 2 + [s.mag_b0 ** 2 + s.mag_slow_sigma ** 2]
        self.P = np.diag(p0)
        self.t = t
        self.__dict__.pop("_imu_prev", None)
        self.ready = True

    # ----------------------------------------------------------- noise
    def Q(self, dt):
        """Process noise added in one prediction step (discrete, first order in dt)."""
        s = self.s
        qg_rw = 2 * s.gyro_bsig ** 2 / s.gyro_bT        # rad^2/s^3
        qa_rw = 2 * s.accel_bsig ** 2 / s.accel_bT      # (m/s^2)^2/s
        q = np.zeros(self.nx)
        q[IV] = s.accel_density ** 2 * dt               # accel white noise -> velocity
        q[IPSI] = s.gyro_density ** 2 * dt              # gyro white noise  -> heading
        q[IBG] = qg_rw * dt
        q[IBA] = qa_rw * dt
        if s.model_slow_errors:
            a = np.exp(-dt / s.gnss_slow_T)
            q[ICP] = s.gnss_slow_sigma ** 2 * (1 - a * a)   # keeps the GNSS slow error at its sigma
            q[ICM] = 2 * s.mag_slow_sigma ** 2 / s.mag_slow_T * dt
        return np.diag(q) * s.q_scale

    # ----------------------------------------------------------- predict
    def predict(self, gyro_z, accel_xy, dt):
        """Move the estimate forward with one IMU sample."""
        x = self.x
        psi, bg, ba = x[IPSI], x[IBG], x[IBA]
        accel_xy = np.asarray(accel_xy, float)
        g_prev, a_prev = getattr(self, "_imu_prev", (gyro_z, accel_xy))
        self._imu_prev = (gyro_z, accel_xy)
        a_b = accel_xy - ba
        R, dR = rot2d(psi), drot2d(psi)
        if self.s.imu_integration == "trapezoid":
            # mean over the step: rate = mean of two gyro samples; acceleration = mean of the
            # two samples, each rotated with the heading at its own time
            omega = 0.5 * (gyro_z + g_prev) - bg
            a_n = 0.5 * (R @ (a_prev - ba) + rot2d(psi + omega * dt) @ a_b)
        else:
            omega = gyro_z - bg
            a_n = R @ a_b

        # Jacobian F = d f / d x, evaluated at the old estimate
        F = np.eye(self.nx)
        F[IP, IV] = np.eye(2) * dt
        F[IP, IPSI] = 0.5 * dt * dt * (dR @ a_b)
        F[IP, IBA] = -0.5 * dt * dt * R
        F[IV, IPSI] = dt * (dR @ a_b)
        F[IV, IBA] = -dt * R
        F[IPSI, IBG] = -dt
        if self.s.model_slow_errors:
            F[ICP, ICP] = np.eye(2) * np.exp(-dt / self.s.gnss_slow_T)

        # nonlinear state propagation
        xn = x.copy()
        xn[IP] = x[IP] + x[IV] * dt + 0.5 * a_n * dt * dt
        xn[IV] = x[IV] + a_n * dt
        xn[IPSI] = wrap_angle(psi + omega * dt)
        if self.s.model_slow_errors:
            xn[ICP] = x[ICP] * np.exp(-dt / self.s.gnss_slow_T)
        self.x = xn
        self.P = F @ self.P @ F.T + self.Q(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self.t += dt
        self.n_pred += 1

    # ----------------------------------------------------------- correct
    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        if getattr(self, "consider", None) is not None:     # Schmidt-Kalman: these states are never estimated
            K[self.consider] = 0.0
        self.x = self.x + K @ y
        self.x[IPSI] = wrap_angle(self.x[IPSI])
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        nis = float(y @ np.linalg.solve(S, y))          # normalised innovation squared
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), nis)

    def update_gnss(self, pos_ne, vel_ne):
        """GNSS fix: measures position (+ its slow error) and velocity directly."""
        s = self.s
        H = np.zeros((4, self.nx))
        H[0:2, IP] = np.eye(2)
        H[2:4, IV] = np.eye(2)
        if s.model_slow_errors:
            H[0:2, ICP] = np.eye(2)                       # z_pos = p + c_p + white noise
            r_pos = s.gnss_pos_sigma ** 2
        else:
            r_pos = s.gnss_pos_sigma ** 2 + s.gnss_slow_sigma ** 2   # slow part lumped into R
        z = np.r_[pos_ne, vel_ne]
        y = z - H @ self.x
        R = np.diag([r_pos] * 2 + [s.gnss_vel_sigma ** 2] * 2) * s.r_scale
        self._update(y, H, R, "gnss")
        self.n_upd["gnss"] += 1

    def update_mag(self, psi_meas):
        """Compass: measures heading. The innovation is wrapped to +-180 deg."""
        s = self.s
        H = np.zeros((1, self.nx))
        H[0, IPSI] = 1.0
        if s.model_slow_errors:
            H[0, ICM] = 1.0                               # z = psi + c_psi + white noise
            r = s.mag_sigma ** 2
        else:
            r = s.mag_sigma ** 2 + s.mag_b0 ** 2 + s.mag_slow_sigma ** 2
        y = np.array([wrap_angle(psi_meas - H[0] @ self.x)])
        R = np.array([[r]]) * s.r_scale
        self._update(y, H, R, "mag")
        self.n_upd["mag"] += 1

    # ----------------------------------------------------------- read-out
    def sigma(self):
        return np.sqrt(np.maximum(np.diag(self.P), 0.0))

    def pos_ellipse(self, k=2.0):
        """Semi-axes and angle of the k-sigma position ellipse (in the East-North plot plane)."""
        Pp = self.P[IP, IP]
        vals, vecs = np.linalg.eigh(Pp)
        vals = np.maximum(vals, 0)
        a, b = k * np.sqrt(vals[1]), k * np.sqrt(vals[0])
        vN, vE = vecs[:, 1]
        ang = np.degrees(np.arctan2(vN, vE))     # angle measured from East toward North
        return a, b, ang


# =====================================================================================
#  Drone: 3-D GNSS/INS Extended Kalman Filter (error-state form)
# =====================================================================================
from quadrotor_6dof import quat_mult, quat_to_rot, quat_to_euler, euler_to_quat

G_NED = np.array([0.0, 0.0, 9.81])          # gravity in NED (z down)
# error-state indices (20): dp, dv, dtheta, dba, dbg, dcp, dcpsi, dbb
QP, QV, QT, QBA, QBG, QCP, QCM, QBB = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12),
                                       slice(12, 15), slice(15, 18), 18, 19)
QUAD_STATE_NAMES = ["dN", "dE", "dD", "dvN", "dvE", "dvD", "dth_x", "dth_y", "dth_z",
                    "dba_x", "dba_y", "dba_z", "dbg_x", "dbg_y", "dbg_z", "dc_N", "dc_E", "dc_D", "dc_psi", "db_baro"]


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def quat_exp(th):
    """q{theta}: unit quaternion of the rotation vector theta (Hamilton, [w, x, y, z])."""
    a = float(np.sqrt(th @ th))
    if a < 1e-12:
        return np.array([1.0, 0.5 * th[0], 0.5 * th[1], 0.5 * th[2]])
    s = np.sin(a / 2) / a
    return np.array([np.cos(a / 2), th[0] * s, th[1] * s, th[2] * s])


def yaw_of(q):
    return quat_to_euler(q)[2]


class QuadFilterSettings(FilterSettings):
    """Same sensor datasheet as the boat, plus the barometer and the vertical axis of GNSS."""

    def __init__(self):
        super().__init__()
        self.gnss_axis_scale = np.array([1.0, 1.0, 2.0])     # GNSS is worse vertically
        self.baro_sigma = 0.3                                # m, white
        self.baro_rw = 0.02                                  # m/sqrt(s), random-walk bias
        self.baro_b0 = 1.0                                   # m, start uncertainty of baro bias
        self.p0_tilt = 2 * DEG                               # start uncertainty roll/pitch
        self.p0_psi = 5 * DEG


class QuadINSEKF:
    """3-D GNSS/INS EKF for the drone, written in error-state form (ESKF, Sola 2017).

    Nominal state:  p (3, NED), v (3, NED), q (4, body->NED), b_a (3), b_g (3),
                    c_p (3, GNSS slow error), c_psi (compass slow error), b_b (baro bias)
    Error state (20 numbers, what the Kalman filter estimates):
                    dp, dv, dtheta (3, small rotation in the BODY frame), dba, dbg, dc_p, dc_psi, db_b
    Prediction (each IMU sample):
        a_n = R(q)(f - b_a) + g ;  p += v dt + a_n dt^2/2 ;  v += a_n dt ;  q = q * q{(w - b_g) dt}
    Error Jacobian (F = I + A dt):
        d(dp)/d(dv) = I dt,  d(dv)/d(dth) = -R [f - b_a]x dt,  d(dv)/d(dba) = -R dt,
        d(dth)/d(dth) = I - [(w - b_g) dt]x,  d(dth)/d(dbg) = -I dt,  d(dc_p)/d(dc_p) = exp(-dt/T) I
    Measurements: GNSS position (p + c_p) and velocity, compass yaw (+ c_psi), baro altitude (-p_D + b_b).
    After each correction the error is injected into the nominal state and reset to zero.
    """
    nx = 20

    def __init__(self, settings=None):
        self.s = settings or QuadFilterSettings()
        self.ready = False
        self.p = np.zeros(3); self.v = np.zeros(3); self.q = np.array([1.0, 0, 0, 0])
        self.ba = np.zeros(3); self.bg = np.zeros(3); self.cp = np.zeros(3); self.cpsi = 0.0; self.bb = 0.0
        self.P = np.eye(self.nx)
        self.last_innov = {}
        self.n_pred = 0
        self.n_upd = {"gnss": 0, "mag": 0, "baro": 0}
        self.w_last = np.zeros(3)

    # ------------------------------------------------------------ start
    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        """Position from GNSS, roll/pitch from the accelerometer (gravity), yaw from the compass."""
        s = self.s
        roll = np.arctan2(-f_acc[1], -f_acc[2])
        pitch = np.arctan2(f_acc[0], np.hypot(f_acc[1], f_acc[2]))
        self.q = euler_to_quat(roll, pitch, psi_mag)
        self.p = np.array(p_gnss, float); self.v = np.zeros(3)
        self.ba = np.zeros(3); self.bg = np.zeros(3); self.cp = np.zeros(3); self.cpsi = 0.0
        self.bb = alt_baro - (-self.p[2])
        sc = s.gnss_axis_scale
        d = np.r_[(s.p0_pos * sc) ** 2, [s.p0_vel ** 2] * 3, s.p0_tilt ** 2, s.p0_tilt ** 2, s.p0_psi ** 2,
                  [s.accel_b0 ** 2] * 3, [s.gyro_b0 ** 2] * 3, (s.gnss_slow_sigma * sc) ** 2,
                  s.mag_b0 ** 2 + s.mag_slow_sigma ** 2, s.baro_b0 ** 2]
        self.P = np.diag(d)
        self.t = t
        self.__dict__.pop("_imu_prev", None)
        self.ready = True

    # ------------------------------------------------------------ predict
    def Q(self, dt):
        s = self.s
        q = np.zeros(self.nx)
        q[QV] = s.accel_density ** 2 * dt
        q[QT] = s.gyro_density ** 2 * dt
        q[QBA] = 2 * s.accel_bsig ** 2 / s.accel_bT * dt
        q[QBG] = 2 * s.gyro_bsig ** 2 / s.gyro_bT * dt
        a = np.exp(-dt / s.gnss_slow_T)
        q[QCP] = (s.gnss_slow_sigma * s.gnss_axis_scale) ** 2 * (1 - a * a)
        q[QCM] = 2 * s.mag_slow_sigma ** 2 / s.mag_slow_T * dt
        q[QBB] = s.baro_rw ** 2 * dt
        return np.diag(q) * s.q_scale

    def predict(self, gyro, accel, dt):
        gyro, accel = np.asarray(gyro, float), np.asarray(accel, float)
        g_prev, a_prev = getattr(self, "_imu_prev", (gyro, accel))
        self._imu_prev = (gyro, accel)
        f = accel - self.ba
        R = quat_to_rot(self.q)
        if self.s.imu_integration == "trapezoid":
            # 2nd order: mean rate over the step; each accel sample rotated with its own attitude
            w = 0.5 * (gyro + g_prev) - self.bg
            q1 = quat_mult(self.q, quat_exp(w * dt))
            a_n = 0.5 * (R @ (a_prev - self.ba) + quat_to_rot(q1 / np.linalg.norm(q1)) @ f) + G_NED
        else:
            w = gyro - self.bg
            a_n = R @ f + G_NED
        F = np.eye(self.nx)
        F[QP, QV] = np.eye(3) * dt
        F[QV, QT] = -R @ skew(f) * dt
        F[QV, QBA] = -R * dt
        F[QT, QT] = np.eye(3) - skew(w * dt)
        F[QT, QBG] = -np.eye(3) * dt
        F[QCP, QCP] = np.eye(3) * np.exp(-dt / self.s.gnss_slow_T)
        self.p = self.p + self.v * dt + 0.5 * a_n * dt * dt
        self.v = self.v + a_n * dt
        q = quat_mult(self.q, quat_exp(w * dt))
        self.q = q / np.linalg.norm(q)
        self.cp = self.cp * np.exp(-dt / self.s.gnss_slow_T)
        self.P = F @ self.P @ F.T + self.Q(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self.w_last = w
        self.n_pred += 1

    # ------------------------------------------------------------ correct
    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        # inject the estimated error into the nominal state ...
        self.p += dx[QP]; self.v += dx[QV]
        q = quat_mult(self.q, quat_exp(dx[QT])); self.q = q / np.linalg.norm(q)
        self.ba += dx[QBA]; self.bg += dx[QBG]; self.cp += dx[QCP]
        self.cpsi += dx[QCM]; self.bb += dx[QBB]
        # ... and reset it to zero:  P <- G P G^T,  G = I except I - [dtheta/2]x for the angle block
        Gm = np.eye(self.nx)
        Gm[QT, QT] = np.eye(3) - skew(0.5 * dx[QT])
        self.P = Gm @ self.P @ Gm.T
        self.P = 0.5 * (self.P + self.P.T)
        nis = float(y @ np.linalg.solve(S, y))
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), nis)

    def update_gnss(self, pos, vel):
        s = self.s
        sc = s.gnss_axis_scale
        H = np.zeros((6, self.nx))
        H[0:3, QP] = np.eye(3); H[0:3, QCP] = np.eye(3); H[3:6, QV] = np.eye(3)
        y = np.r_[np.asarray(pos) - (self.p + self.cp), np.asarray(vel) - self.v]
        R = np.diag(np.r_[(s.gnss_pos_sigma * sc) ** 2, (s.gnss_vel_sigma * sc) ** 2]) * s.r_scale
        self._update(y, H, R, "gnss")
        self.n_upd["gnss"] += 1

    def yaw_jacobian(self):
        """d yaw / d dtheta, by small numerical rotations (yaw is a nonlinear function of q)."""
        y0 = yaw_of(self.q)
        J = np.zeros(3)
        for i in range(3):
            e = np.zeros(3); e[i] = 1e-6
            J[i] = wrap_angle(yaw_of(quat_mult(self.q, quat_exp(e))) - y0) / 1e-6
        return J

    def update_mag(self, psi_meas):
        s = self.s
        H = np.zeros((1, self.nx))
        H[0, QT] = self.yaw_jacobian(); H[0, QCM] = 1.0
        y = np.array([wrap_angle(psi_meas - (yaw_of(self.q) + self.cpsi))])
        self._update(y, H, np.array([[s.mag_sigma ** 2]]) * s.r_scale, "mag")
        self.n_upd["mag"] += 1

    def update_baro(self, alt):
        s = self.s
        H = np.zeros((1, self.nx))
        H[0, 2] = -1.0; H[0, QBB] = 1.0                     # altitude = -p_D + baro bias
        y = np.array([alt - (-self.p[2] + self.bb)])
        self._update(y, H, np.array([[s.baro_sigma ** 2]]) * s.r_scale, "baro")
        self.n_upd["baro"] += 1

    # ------------------------------------------------------------ read-out
    def sigma(self):
        return np.sqrt(np.maximum(np.diag(self.P), 0.0))

    def yaw_sigma(self):
        J = self.yaw_jacobian()
        return float(np.sqrt(max(J @ self.P[QT, QT] @ J, 0.0)))

    def pos_ellipse(self, k=2.0):
        vals, vecs = np.linalg.eigh(self.P[0:2, 0:2])
        vals = np.maximum(vals, 0)
        vN, vE = vecs[:, 1]
        return k * np.sqrt(vals[1]), k * np.sqrt(vals[0]), np.degrees(np.arctan2(vN, vE))


# =====================================================================================
#  Boat: the same filter written as an error-state Kalman filter (ESKF)
# =====================================================================================
class BoatESKF(PlanarINSEKF):
    """Error-state form of the boat filter (Shin 2001, sec. 3.5 'feedback method'; Sola 2017).

    Nominal state x (11 numbers, same layout as PlanarINSEKF) is moved by the IMU equations.
    The Kalman filter only estimates the ERROR dx = x_true - x (11 numbers, mean 0) with covariance P.
    After each correction:  x <- x + dx  (injection), then dx <- 0 (reset).
    For the boat all errors are additive (also the heading error, a single angle), so the reset
    Jacobian is the identity and this filter gives the SAME numbers as the EKF: a useful check.
    """

    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ y                                   # estimated error state
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        # injection into the nominal state
        self.x = self.x + dx
        self.x[IPSI] = wrap_angle(self.x[IPSI])
        # reset: dx = 0; G = d(dx_new)/d(dx) = I for additive errors, so P is unchanged
        self.P = 0.5 * (self.P + self.P.T)
        nis = float(y @ np.linalg.solve(S, y))
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), nis)


# =====================================================================================
#  Drone: total-state EKF with the quaternion IN the state (as Ko et al., 2019)
# =====================================================================================
def quat_xi(q):
    """Xi(q): q (x) [0, v] = Xi(q) v   (4 x 3)."""
    w, x, y, z = q
    return np.array([[-x, -y, -z], [w, -z, y], [z, w, -x], [-y, x, w]])


def quat_right(p):
    """M_R(p): q (x) p = M_R(p) q   (4 x 4)."""
    w, x, y, z = p
    return np.array([[w, -x, -y, -z], [x, w, z, -y], [y, -z, w, x], [z, y, -x, w]])


def dRv_dq(q, v):
    """d/dq of R(q) v (3 x 4) for the rotation formula used everywhere (quat_to_rot):
    R(q) v = v + 2 w (u x v) + 2 u x (u x v),  q = [w, u]."""
    w, u = q[0], q[1:]
    dw = 2 * cross3(u, v)
    du = -2 * w * skew(v) + 2 * ((u @ v) * np.eye(3) + np.outer(u, v) - 2 * np.outer(v, u))
    return np.column_stack([dw, du])


def dRTv_dq(q, v):
    """d/dq of R(q)^T v (3 x 4): the same with u -> -u."""
    w, u = q[0], q[1:]
    dw = -2 * cross3(u, v)
    du = 2 * w * skew(v) + 2 * ((u @ v) * np.eye(3) + np.outer(u, v) - 2 * np.outer(v, u))
    return np.column_stack([dw, du])


from quadrotor_6dof import cross3  # noqa: E402

# total-state indices (21)
EP, EV, EQ, EBA, EBG, ECP, ECM, EBB = (slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 16),
                                       slice(16, 19), 19, 20)
QUAD_EKF_STATE_NAMES = ["N", "E", "D", "vN", "vE", "vD", "qw", "qx", "qy", "qz", "ba_x", "ba_y", "ba_z",
                        "bg_x", "bg_y", "bg_z", "c_N", "c_E", "c_D", "c_psi", "b_baro"]


class QuadQuatEKF:
    """3-D GNSS/INS EKF for the drone with the attitude quaternion as 4 states (total-state EKF).

    State (21): p (3), v (3), q (4, body->NED), b_a (3), b_g (3), c_p (3), c_psi, b_baro.
    Prediction: the same INS equations as the ESKF; the quaternion is propagated with the exact
        rotation  q <- q (x) [cos(|w|dt/2), sin(|w|dt/2) w/|w|]   (Ko et al. 2019, eq. 25).
    Jacobian: F = I + A dt with the derivative of R(q) f with respect to the 4 numbers of q.
    Correction: the usual EKF  x <- x + K y. The 4 numbers of q are then no longer of unit length,
        so q is normalised:  q <- q + 1/2 (1 - |q|^2) q   (Ko et al. 2019, eq. 26).
    Interface (p, v, q, ba, bg, cp, cpsi, bb, sigma(), yaw_sigma(), pos_ellipse()) is the same as QuadINSEKF,
    so the simulation, the labs and the studio can use either filter.
    """
    nx = 21

    def __init__(self, settings=None):
        self.s = settings or QuadFilterSettings()
        self.ready = False
        self.x = np.zeros(self.nx); self.x[6] = 1.0
        self.P = np.eye(self.nx)
        self.last_innov = {}
        self.n_pred = 0
        self.n_upd = {"gnss": 0, "mag": 0, "baro": 0}
        self.w_last = np.zeros(3)

    # --------------------------------------------------- named views into the state vector
    p = property(lambda s: s.x[EP], lambda s, v: s.x.__setitem__(EP, v))
    v = property(lambda s: s.x[EV], lambda s, v: s.x.__setitem__(EV, v))
    q = property(lambda s: s.x[EQ], lambda s, v: s.x.__setitem__(EQ, v))
    ba = property(lambda s: s.x[EBA], lambda s, v: s.x.__setitem__(EBA, v))
    bg = property(lambda s: s.x[EBG], lambda s, v: s.x.__setitem__(EBG, v))
    cp = property(lambda s: s.x[ECP], lambda s, v: s.x.__setitem__(ECP, v))
    cpsi = property(lambda s: float(s.x[ECM]), lambda s, v: s.x.__setitem__(ECM, v))
    bb = property(lambda s: float(s.x[EBB]), lambda s, v: s.x.__setitem__(EBB, v))

    # --------------------------------------------------- start
    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        s = self.s
        roll = np.arctan2(-f_acc[1], -f_acc[2])
        pitch = np.arctan2(f_acc[0], np.hypot(f_acc[1], f_acc[2]))
        self.x = np.zeros(self.nx)
        self.p = np.array(p_gnss, float)
        self.q = euler_to_quat(roll, pitch, psi_mag)
        self.x[EBB] = alt_baro - (-self.p[2])
        sc = s.gnss_axis_scale
        P = np.zeros((self.nx, self.nx))
        P[EP, EP] = np.diag((s.p0_pos * sc) ** 2)
        P[EV, EV] = np.eye(3) * s.p0_vel ** 2
        Xi = quat_xi(self.q)          # small rotation dth (body) -> dq = 1/2 Xi dth
        P[EQ, EQ] = 0.25 * Xi @ np.diag([s.p0_tilt ** 2, s.p0_tilt ** 2, s.p0_psi ** 2]) @ Xi.T + 1e-10 * np.eye(4)
        P[EBA, EBA] = np.eye(3) * s.accel_b0 ** 2
        P[EBG, EBG] = np.eye(3) * s.gyro_b0 ** 2
        P[ECP, ECP] = np.diag((s.gnss_slow_sigma * sc) ** 2)
        P[ECM, ECM] = s.mag_b0 ** 2 + s.mag_slow_sigma ** 2
        P[EBB, EBB] = s.baro_b0 ** 2
        self.P = P
        self.t = t
        self.__dict__.pop("_imu_prev", None)
        self.ready = True

    # --------------------------------------------------- predict
    def Q(self, dt):
        s = self.s
        Q = np.zeros((self.nx, self.nx))
        Q[EV, EV] = np.eye(3) * s.accel_density ** 2 * dt
        Xi = quat_xi(self.q)
        Q[EQ, EQ] = 0.25 * Xi @ Xi.T * s.gyro_density ** 2 * dt + 1e-12 * dt * np.eye(4)
        Q[EBA, EBA] = np.eye(3) * 2 * s.accel_bsig ** 2 / s.accel_bT * dt
        Q[EBG, EBG] = np.eye(3) * 2 * s.gyro_bsig ** 2 / s.gyro_bT * dt
        a = np.exp(-dt / s.gnss_slow_T)
        Q[ECP, ECP] = np.diag((s.gnss_slow_sigma * s.gnss_axis_scale) ** 2 * (1 - a * a))
        Q[ECM, ECM] = 2 * s.mag_slow_sigma ** 2 / s.mag_slow_T * dt
        Q[EBB, EBB] = s.baro_rw ** 2 * dt
        return Q * s.q_scale

    def _F(self, q0, f, w, dt):
        """Jacobian of one prediction step at the old state (first order, as Shin eq. 3.38)."""
        F = np.eye(self.nx)
        F[EP, EV] = np.eye(3) * dt
        F[EV, EQ] = dRv_dq(q0, f) * dt
        F[EV, EBA] = -quat_to_rot(q0) * dt
        F[EQ, EQ] = quat_right(quat_exp(w * dt))
        F[EQ, EBG] = -0.5 * quat_xi(q0) * dt
        F[ECP, ECP] = np.eye(3) * np.exp(-dt / self.s.gnss_slow_T)
        return F

    def predict(self, gyro, accel, dt):
        gyro, accel = np.asarray(gyro, float), np.asarray(accel, float)
        g_prev, a_prev = getattr(self, "_imu_prev", (gyro, accel))
        self._imu_prev = (gyro, accel)
        q0 = self.q.copy()
        f = accel - self.ba
        if self.s.imu_integration == "trapezoid":
            w = 0.5 * (gyro + g_prev) - self.bg
            q1 = quat_mult(q0, quat_exp(w * dt))
            a_n = 0.5 * (quat_to_rot(q0) @ (a_prev - self.ba) + quat_to_rot(q1) @ f) + G_NED
        else:
            w = gyro - self.bg
            q1 = quat_mult(q0, quat_exp(w * dt))
            a_n = quat_to_rot(q0) @ f + G_NED
        F = self._F(q0, f, w, dt)
        self.F_last = F
        self.p = self.p + self.v * dt + 0.5 * a_n * dt * dt
        self.v = self.v + a_n * dt
        self.q = q1
        self.cp = self.cp * np.exp(-dt / self.s.gnss_slow_T)
        self.P = F @ self.P @ F.T + self.Q(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self.w_last = w
        self.n_pred += 1

    # --------------------------------------------------- correct
    def _update(self, y, H, R, name):
        P = self.P
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        if getattr(self, "consider", None) is not None:     # Schmidt-Kalman: these states are never estimated
            K[self.consider] = 0.0
        self.x = self.x + K @ y
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        q = self.q
        self.q = q + 0.5 * (1.0 - q @ q) * q          # Ko et al. (2019), eq. 26
        if abs(1.0 - float(self.q @ self.q)) > 1e-2:
            self.q = self.q / np.linalg.norm(self.q)
        nis = float(y @ np.linalg.solve(S, y))
        self.last_innov[name] = (y.copy(), np.sqrt(np.diag(S)), nis)

    def update_gnss(self, pos, vel):
        s = self.s; sc = s.gnss_axis_scale
        H = np.zeros((6, self.nx)); H[0:3, EP] = np.eye(3); H[0:3, ECP] = np.eye(3); H[3:6, EV] = np.eye(3)
        y = np.r_[np.asarray(pos) - (self.p + self.cp), np.asarray(vel) - self.v]
        R = np.diag(np.r_[(s.gnss_pos_sigma * sc) ** 2, (s.gnss_vel_sigma * sc) ** 2]) * s.r_scale
        self._update(y, H, R, "gnss"); self.n_upd["gnss"] += 1

    def yaw_dq(self):
        """d yaw / d q (4 numbers), yaw = atan2(2(wz + xy), 1 - 2(y^2 + z^2))."""
        w, x, y, z = self.q
        a, b = 2 * (w * z + x * y), 1 - 2 * (y * y + z * z)
        den = a * a + b * b
        da = np.array([2 * z, 2 * y, 2 * x, 2 * w]); db = np.array([0.0, 0.0, -4 * y, -4 * z])
        return (b * da - a * db) / den

    def update_mag(self, psi_meas):
        s = self.s
        H = np.zeros((1, self.nx)); H[0, EQ] = self.yaw_dq(); H[0, ECM] = 1.0
        y = np.array([wrap_angle(psi_meas - (yaw_of(self.q) + self.cpsi))])
        self._update(y, H, np.array([[s.mag_sigma ** 2]]) * s.r_scale, "mag"); self.n_upd["mag"] += 1

    def update_baro(self, alt):
        s = self.s
        H = np.zeros((1, self.nx)); H[0, 2] = -1.0; H[0, EBB] = 1.0
        y = np.array([alt - (-self.p[2] + self.bb)])
        self._update(y, H, np.array([[s.baro_sigma ** 2]]) * s.r_scale, "baro"); self.n_upd["baro"] += 1

    # --------------------------------------------------- read-out (same layout as the ESKF)
    def att_cov(self):
        """Covariance of the small body rotation dth = 2 Xi(q)^T dq (3 x 3)."""
        T = 2 * quat_xi(self.q).T
        return T @ self.P[EQ, EQ] @ T.T

    def sigma(self):
        """Standard deviations in the ESKF order (20): p, v, attitude angles, ba, bg, cp, c_psi, b_baro."""
        d = np.diag(self.P)
        att = np.diag(self.att_cov())
        return np.sqrt(np.maximum(np.r_[d[EP], d[EV], att, d[EBA], d[EBG], d[ECP], d[ECM], d[EBB]], 0.0))

    def yaw_sigma(self):
        J = self.yaw_dq()
        return float(np.sqrt(max(J @ self.P[EQ, EQ] @ J, 0.0)))

    def pos_ellipse(self, k=2.0):
        vals, vecs = np.linalg.eigh(self.P[0:2, 0:2])
        vals = np.maximum(vals, 0)
        vN, vE = vecs[:, 1]
        return k * np.sqrt(vals[1]), k * np.sqrt(vals[0]), np.degrees(np.arctan2(vN, vE))


# which class is "EKF" and which is "ESKF" for each vehicle
FILTER_CLASSES = {("usv", "ekf"): PlanarINSEKF, ("usv", "eskf"): BoatESKF,
                  ("quad", "ekf"): QuadQuatEKF, ("quad", "eskf"): QuadINSEKF}
