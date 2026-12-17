"""
model_nav.py -- Model-based (model-aided) navigation filters for the boat and the drone.

Idea in one sentence
    The IMU still drives the prediction, exactly as in the normal filter (nav_filter.py).
    NEXT to it a small copy of the vehicle ("virtual vehicle") is simulated inside the
    filter: propeller speed (rpm) -> thrust -> forces -> velocity. The velocity of the
    virtual vehicle is then used as an extra measurement ("second opinion") for the INS.

    Architecture as in Ji et al. (2023, Ocean Eng. 276:114091), Hegrenaes et al. (2008,
    ICRA) and Ko et al. (2019, IEEE Access 7:170715): the vehicle model aids the INS with
    velocity. The virtual vehicle's velocity is part of the Kalman filter state.

The model is FIXED (assumption of the thesis: healthy motors, healthy vehicle, model
calibrated before the mission, as in Ko et al. 2019). Nothing in the model equations is
changed in flight. Two things express that the model is not perfect:

  1) Calibration uncertainty (set by the user, e.g. 10 %): the model velocity may differ
     from the truth by about this fraction of the speed. It sets the NOMINAL noise of the
     model check:   r_nom = r_0^2 + (calib * max(|v_m|, v_ref))^2.
  2) Adaptive trust (innovation-based adaptive estimation, IAE, Mohamed & Schwarz 1999,
     J. Geodesy 73:193-203): if the model check keeps disagreeing more than expected,
     the filter trusts the model LESS. Over a window of the last N model checks
         C_hat = mean(y y^T)                     (y = innovation of the model check)
         R_hat = max(r_nom, diag(C_hat) - diag(H P H^T))     (one number per component)
     i.e. the standard IAE estimate R = C - H P H^T, kept diagonal and never below the
     nominal value. The window is filled only while GNSS is on (then the INS velocity is
     anchored, so a disagreement means the MODEL is wrong). Without GNSS the last R_hat is
     kept (frozen): there is no reference to judge the model then.

Optional (flow=True): the water current (boat) or the horizontal wind (drone) as 2 more
states (random walk). The virtual vehicle moves through the water/air; the INS gives the
velocity over ground; they differ by the current/wind.

Boat (BoatModelEKF): normal 11 states + [u_m, v_m, r_m] = 14   (+ [c_N, c_E] = 16)
    model:   M nu_m_dot = tau(n) - C(nu_m) nu_m - D(nu_m) nu_m,   T_i = k_T n_i |n_i|
    check:   0 = R(psi)^T ([vN, vE] - c) - [u_m, v_m]     10 Hz
             0 = (gyro_z - b_g) - r_m                     10 Hz
Drone (QuadModelEKF): normal 21 states (quaternion) + [v_m (3), w_m (3)] = 27  (+ [w_N, w_E] = 29)
    model:   v_m_dot = g e3 + R(q) (F_thrust + F_drag(R^T v_m)) / m,   T_i = k_T n_i^2
             w_m_dot = J^-1 (tau(n) - w_m x J w_m)        (attitude q from the INS)
    check:   0 = v - v_m - [w_N, w_E, 0]    and    0 = (gyro - b_g) - w_m

The filter's model parameters are taken from the true vehicle and then made WRONG on
purpose by a chosen percentage ("model error", random sign per parameter): a calibration
is never exact. The filter does not know these errors.
"""
from collections import deque

import numpy as np
from dataclasses import replace

from usv_3dof import USVParams, rot2d, wrap_angle
from quadrotor_6dof import QuadParams, Quadrotor6DOF, quat_to_rot, cross3, quat_mult
from nav_filter import (QuadQuatEKF, dRv_dq, dRTv_dq, EV, EQ, EBG)
from nav_filter import (PlanarINSEKF, FilterSettings, QuadFilterSettings, drot2d, skew,
                        yaw_of, IP, IV, IPSI, IBG)

# ----------------------------------------------------------------------------- propellers
# Thrust of a propeller grows with the square of its speed:  T = k n|n|   (n in rev/s)
BOAT_N_MAX = 50.0                                   # rev/s (3000 rpm) at full forward thrust
BOAT_KT_FWD = USVParams().T_max_fwd / BOAT_N_MAX ** 2   # 0.016 N/(rev/s)^2
BOAT_KT_REV = USVParams().T_max_rev / BOAT_N_MAX ** 2   # reverse: half the thrust at the same speed
QUAD_N_MAX = 150.0                                  # rev/s (9000 rpm) at full thrust
QUAD_KT = QuadParams().T_max / QUAD_N_MAX ** 2      # 3.27e-4 N/(rev/s)^2


def boat_rpm_from_thrust(T):
    """True propeller speed [rev/s] that gives the (true) thrust T [N] of each boat propeller."""
    T = np.asarray(T, float)
    return np.where(T >= 0, np.sqrt(np.maximum(T, 0) / BOAT_KT_FWD), -np.sqrt(np.maximum(-T, 0) / BOAT_KT_REV))


def boat_thrust_from_rpm(n, k_fwd=BOAT_KT_FWD, k_rev=BOAT_KT_REV):
    n = np.asarray(n, float)
    return np.where(n >= 0, k_fwd * n * n, -k_rev * n * n)


def quad_rpm_from_thrust(T):
    return np.sqrt(np.maximum(np.asarray(T, float), 0) / QUAD_KT)


# ----------------------------------------------------------------------------- wrong models
BOAT_MODEL_PARAMS = ["m", "Iz", "Xudot", "Yvdot", "Nrdot", "Xu", "Yv", "Nr", "Xuu", "Yvv", "Nrr", "kT"]
# The quadrotor is symmetric: x and y have the same true inertia and drag, and a modeller would use one
# number for both. So x and y share one error sign ("J_xy", "d_xy", "c_xy").
QUAD_MODEL_PARAMS = ["m", "J_xy", "Jzz", "d_xy", "d_z", "c_xy", "c_z", "kT", "k_q"]


def model_error_signs(vehicle, seed):
    """One random sign (+1 or -1) per model parameter, fixed by the seed."""
    names = BOAT_MODEL_PARAMS if vehicle == "usv" else QUAD_MODEL_PARAMS
    rng = np.random.default_rng(90_000 + 37 * seed + (0 if vehicle == "usv" else 7))
    return dict(zip(names, rng.choice([-1.0, 1.0], size=len(names))))


class BoatModel:
    """The filter's belief about the boat: parameters = truth x (1 + eps * sign). Fixed in flight."""

    def __init__(self, eps=0.0, signs=None, base=None):
        p = base or USVParams()                 # the TRUE boat (its parameters are then made wrong by eps)
        signs = signs or {k: 0.0 for k in BOAT_MODEL_PARAMS}
        f = {k: 1.0 + eps * signs[k] for k in BOAT_MODEL_PARAMS}
        self.eps, self.factors = eps, f
        self.m, self.Iz = p.m * f["m"], p.Iz * f["Iz"]
        self.Xudot, self.Yvdot, self.Nrdot = p.Xudot * f["Xudot"], p.Yvdot * f["Yvdot"], p.Nrdot * f["Nrdot"]
        self.Xu, self.Yv, self.Nr = p.Xu * f["Xu"], p.Yv * f["Yv"], p.Nr * f["Nr"]
        self.Xuu, self.Yvv, self.Nrr = p.Xuu * f["Xuu"], p.Yvv * f["Yvv"], p.Nrr * f["Nrr"]
        self.l = p.l_thr                                   # geometry is measured, assumed exact
        self.kf, self.kr = BOAT_KT_FWD * f["kT"], BOAT_KT_REV * f["kT"]
        self.M = np.diag([self.m - self.Xudot, self.m - self.Yvdot, self.Iz - self.Nrdot])
        self.Minv = np.linalg.inv(self.M)

    def thrust(self, n):
        return boat_thrust_from_rpm(n, self.kf, self.kr)

    def tau(self, n):
        T = self.thrust(n)
        return np.array([T[0] + T[1], 0.0, self.l * (T[0] - T[1])])

    def damping(self, nu):
        """Damping force D(nu) nu (positive = against the motion)."""
        u, v, r = nu
        return -np.array([(self.Xu + self.Xuu * abs(u)) * u, (self.Yv + self.Yvv * abs(v)) * v,
                          (self.Nr + self.Nrr * abs(r)) * r])

    def coriolis(self, nu):
        """C_RB(nu) nu + C_A(nu) nu (centripetal/Coriolis forces, no Munk moment, as the true model)."""
        u, v, r = nu
        return np.array([-(self.m - self.Yvdot) * v * r, (self.m - self.Xudot) * u * r, 0.0])

    def nu_dot(self, nu, n):
        return self.Minv @ (self.tau(n) - self.coriolis(nu) - self.damping(nu))

    def jacobian(self, nu):
        """d nu_dot / d nu (3x3)."""
        u, v, r = nu
        a, b = self.m - self.Yvdot, self.m - self.Xudot
        dC = np.array([[0.0, -a * r, -a * v], [b * r, 0.0, b * u], [0.0, 0.0, 0.0]])
        dD = -np.diag([self.Xu + 2 * self.Xuu * abs(u), self.Yv + 2 * self.Yvv * abs(v), self.Nr + 2 * self.Nrr * abs(r)])
        return -self.Minv @ (dC + dD)


class QuadModel:
    """The filter's belief about the drone. Fixed in flight."""

    def __init__(self, eps=0.0, signs=None, base=None):
        p = base or QuadParams()                # the TRUE drone (its parameters are then made wrong by eps)
        signs = signs or {k: 0.0 for k in QUAD_MODEL_PARAMS}
        f = {k: 1.0 + eps * signs[k] for k in QUAD_MODEL_PARAMS}
        self.eps, self.factors = eps, f
        self.m, self.g = p.m * f["m"], p.g
        self.J = np.diag(np.diag(p.J) * np.array([f["J_xy"], f["J_xy"], f["Jzz"]]))
        self.Jinv = np.linalg.inv(self.J)
        self.d = p.d_lin * np.array([f["d_xy"], f["d_xy"], f["d_z"]])
        self.c = p.c_quad * np.array([f["c_xy"], f["c_xy"], f["c_z"]])
        self.kT = QUAD_KT * f["kT"]
        q = Quadrotor6DOF(replace(p, k_q=p.k_q * f["k_q"]))   # geometry (arm) exact, yaw torque ratio wrong
        self.A = q.A

    def wrench(self, n):
        T = self.kT * np.asarray(n, float) ** 2
        return self.A @ T                                     # [T_total, tau_x, tau_y, tau_z]

    def drag_b(self, vb):
        return -(self.d * vb + self.c * np.abs(vb) * vb)

    def derivs(self, R, vm, wm, n):
        wr = self.wrench(n)
        vb = R.T @ vm
        Fb = np.array([0.0, 0.0, -wr[0]]) + self.drag_b(vb)
        vdot = np.array([0.0, 0.0, self.g]) + R @ Fb / self.m
        wdot = self.Jinv @ (wr[1:] - cross3(wm, self.J @ wm))
        return vdot, wdot, Fb, vb, wr

    def jacobians(self, R, vm, wm, n):
        vdot, wdot, Fb, vb, wr = self.derivs(R, vm, wm, n)
        JD = -np.diag(self.d + 2 * self.c * np.abs(vb))                 # d drag_b / d vb
        A_vv = R @ JD @ R.T / self.m
        A_vth = R @ (-skew(Fb) + JD @ skew(vb)) / self.m                 # attitude error (body frame)
        A_ww = -self.Jinv @ (skew(wm) @ self.J - skew(self.J @ wm))
        return vdot, wdot, A_vv, A_vth, A_ww


# ----------------------------------------------------------------------------- settings
class ModelAidSettings:
    """Noise numbers of the model part. All are ASSUMPTIONS (tuning), see the report."""

    def __init__(self, vehicle="usv"):
        self.aid_rate = 10.0                  # how often the model check is made [Hz]
        if vehicle == "usv":
            self.q_model_acc = np.array([0.03, 0.03])   # model force error as acceleration [m/s^2/sqrt(Hz)] (u, v)
            self.q_model_rdot = 0.01                     # yaw model error [rad/s^2/sqrt(Hz)]
            self.r_vel = 0.05                            # velocity check noise when the model is perfect [m/s]
            self.r_rate = 0.01                           # turn-rate check noise [rad/s]
            self.p0_vel = 0.3
            self.v_ref, self.w_ref = 1.0, 0.1            # speeds below these count as these (calibration term)
            self.q_flow, self.p0_flow = 0.003, 0.5       # current: random walk [m/s/sqrt(s)], start sigma [m/s]
        else:
            self.q_model_acc = np.array([0.15, 0.15, 0.15])  # [m/s^2/sqrt(Hz)]
            self.q_model_wdot = 0.5                          # [rad/s^2/sqrt(Hz)]
            self.r_vel = 0.1
            self.r_rate = 0.02
            self.p0_vel = 0.5
            self.v_ref, self.w_ref = 3.0, 0.3
            self.q_flow, self.p0_flow = 0.05, 5.0            # wind: changes faster (gusts)
        self.calib = 0.10                     # calibration uncertainty of the model (fraction of the speed)
        self.adaptive = True                  # adaptive model trust on/off
        self.window_s = 10.0                  # window of the mismatch average [s] (100 model checks at 10 Hz)
        self.settle_s = 5.0                   # after GNSS returns, wait this long before the window is filled again
        self.tau_b = 60.0                     # correlation time of the model error [s]


class AdaptiveTrust:
    """How much the filter trusts its (fixed) model.

    The model check  y = (INS velocity) - (model velocity)  has two kinds of error:
      * small white noise (r_vel, r_rate), and
      * a SLOW model error b (wrong calibration, wind, current ...), the same for many seconds.
    A slow error must not be treated as white noise: averaged over many checks it would look
    tiny and the filter would trust the model far too much. So b is kept as extra states that
    are NEVER estimated ("consider states", Schmidt-Kalman filter, Schmidt 1966): b stays 0,
    the model equations stay as they are, only the covariance says "the model may be off
    by about sigma_b". b is a first-order Gauss-Markov process (correlation time tau_b).

    sigma_b (per check component) =
        max( calib * max(|model speed|, v_ref) ,   |mean of y over the last window_s| )
    (for the + current/wind filter the standard deviation of y instead of its mean: a steady
    mismatch is explained by its current/wind states, only the changing part is a model error)
    i.e. at least the calibration uncertainty; larger if the model really disagrees with the
    GNSS-anchored INS (innovation-based adaptive estimation, after Mohamed & Schwarz 1999,
    J. Geodesy 73:193-203). The window is filled only while GNSS is on; without GNSS the last
    sigma_b is kept (frozen), because then nothing can tell whether the model is right."""

    def _trust_init(self, nb):
        n = int(round(self.aid.window_s * self.aid.aid_rate))
        self.win = deque(maxlen=n)           # innovations y of the last n model checks (GNSS on only)
        self.sb = None                       # sigma_b per component
        self.sb_cal = None
        self.nis_win = deque(maxlen=n)
        self.t_since_gnss, self.t_gnss_on = 1e9, 0.0

    def _trust_time(self, dt):
        self.t_since_gnss += dt
        if self.t_since_gnss > 1.0:
            self.t_gnss_on = 0.0
        else:
            self.t_gnss_on += dt

    def update_gnss(self, *a):
        self.t_since_gnss = 0.0
        return super().update_gnss(*a)

    def gnss_ok(self):
        return self.t_since_gnss < 1.0 and self.t_gnss_on >= self.aid.settle_s

    def _bias_FQ(self, dt):
        """Transition factor and process noise of the model-error states."""
        e = np.exp(-dt / self.aid.tau_b)
        return e, (self.sb ** 2) * (1.0 - e * e)

    def _model_update(self, y, H, r_nom, sb_cal):
        """One model check. r_nom: white-noise variances; sb_cal: calibration sigma of the model error."""
        a = self.aid
        self.sb_cal = sb_cal
        ok = self.gnss_ok()
        if self.sb is None:
            self.sb = sb_cal.copy()
        if ok:                                       # GNSS on: the mismatch can be measured
            sb = sb_cal.copy()
            if a.adaptive and len(self.win) >= 20:
                Y = np.asarray(self.win)
                # model-based filter: the STEADY part of the mismatch (mean) is the model error.
                # + current/wind filter: a steady mismatch is what its current/wind states are for, so only
                # the part they cannot explain (the changing part: standard deviation) lowers the trust.
                stat = np.std(Y, axis=0) if self.flow else np.abs(np.mean(Y, axis=0))
                sb = np.maximum(sb_cal, stat)
            self.sb = sb
        else:                                        # no GNSS: keep the last value (never below calibration)
            self.sb = np.maximum(self.sb, sb_cal)
        ib = self.ib
        d = np.diag(self.P)[ib]
        bump = np.maximum(self.sb ** 2 - d, 0.0)     # a larger sigma_b is applied at once (P stays positive)
        self.P[ib, ib] += np.diag(bump)
        S_diag = np.einsum("ij,jk,ik->i", H, self.P, H) + r_nom
        if ok:
            self.win.append(y.copy())
            self.nis_win.append(float(np.sum(y * y / S_diag)) / len(y))
        self._update(y, H, np.diag(r_nom) * self.s.r_scale, "model")
        self.n_upd["model"] += 1

    def trust_state(self, nv):
        sb = self.sb if self.sb is not None else np.full(nv, np.nan)
        return dict(sb=float(np.linalg.norm(sb[:nv])),
                    sb_cal=float(np.linalg.norm(self.sb_cal[:nv])) if self.sb_cal is not None else np.nan,
                    nis=float(np.mean(self.nis_win)) if self.nis_win else np.nan)


# ============================================================================= boat
JM = slice(11, 14)        # u_m, v_m, r_m
JF = slice(14, 16)        # current North, East (flow=True only)
# the last 3 states: model errors b_u, b_v, b_r (consider states, never estimated)


class BoatModelEKF(AdaptiveTrust, PlanarINSEKF):
    """Normal boat EKF + virtual boat + 3 model-error (consider) states = 17; flow=True: + current = 19."""

    def __init__(self, settings=None, model=None, aid=None, flow=False):
        s = settings or FilterSettings()
        s.model_slow_errors = True
        super().__init__(s)
        self.flow = flow
        self.nx = 11 + 3 + (2 if flow else 0) + 3
        self.ib = slice(self.nx - 3, self.nx)
        self.consider = list(range(self.nx - 3, self.nx))
        self.iflow = JF
        self.model = model or BoatModel()
        self.aid = aid or ModelAidSettings("usv")
        self.n_rpm = np.zeros(2)
        self.next_aid = 0.0
        self.n_upd["model"] = 0
        self._trust_init(3)

    def initialize(self, t, p_gnss, psi_mag):
        nx = self.nx
        self.nx = 11
        super().initialize(t, p_gnss, psi_mag)                 # builds an 11x11 P
        P11 = self.P
        self.x = np.r_[self.x[:11], np.zeros(nx - 11)]
        a = self.aid
        self.P = np.zeros((nx, nx))
        self.P[:11, :11] = P11
        self.P[JM, JM] = np.diag([a.p0_vel ** 2, a.p0_vel ** 2, 0.1 ** 2])
        if self.flow:
            self.P[JF, JF] = np.eye(2) * a.p0_flow ** 2
        self.nx = nx
        self.next_aid = t
        self._trust_init(3)
        self.sb = a.calib * np.array([a.v_ref, a.v_ref, a.w_ref])
        self.P[self.ib, self.ib] = np.diag(self.sb ** 2)

    def set_rpm(self, n):
        self.n_rpm = np.asarray(n, float)

    def Q(self, dt):
        if self.nx == 11:                                   # called by the INS part of predict()
            return PlanarINSEKF.Q(self, dt)
        nx = self.nx
        self.nx = 11
        Q11 = PlanarINSEKF.Q(self, dt) / self.s.q_scale
        self.nx = nx
        Q = np.zeros((nx, nx))
        Q[:11, :11] = Q11
        a = self.aid
        Q[JM, JM] = np.diag([a.q_model_acc[0] ** 2 * dt, a.q_model_acc[1] ** 2 * dt, a.q_model_rdot ** 2 * dt])
        if self.flow:
            Q[JF, JF] = np.eye(2) * a.q_flow ** 2 * dt
        Q = Q * self.s.q_scale
        if self.sb is not None:
            Q[self.ib, self.ib] = np.diag(self._bias_FQ(dt)[1])      # model error: not scaled by q_scale
        return Q

    def predict(self, gyro_z, accel_xy, dt):
        nx = self.nx
        # 1) the INS part, exactly as in the normal filter (11 states)
        x_old, P_old = self.x.copy(), self.P.copy()
        self.x, self.P = x_old[:11].copy(), P_old[:11, :11].copy()
        self.nx = 11
        F11 = self._F11(gyro_z, accel_xy, dt)              # Jacobian of the INS part at the old state
        super().predict(gyro_z, accel_xy, dt)              # moves x[:11] (P part is recomputed below)
        self.nx = nx
        # 2) the virtual boat: one Euler step of its (fixed) equations of motion; the current stays
        nu = x_old[JM]
        xn = x_old.copy()
        xn[:11] = self.x
        xn[JM] = nu + self.model.nu_dot(nu, self.n_rpm) * dt
        self.x = xn
        # 3) covariance with the full transition matrix  F = I + A dt  (Shin 2001, eq. 3.38)
        F = np.eye(nx)
        F[:11, :11] = F11
        F[JM, JM] = np.eye(3) + self.model.jacobian(nu) * dt
        if self.sb is not None:
            F[self.ib, self.ib] = np.eye(3) * self._bias_FQ(dt)[0]
        self.P = F @ P_old @ F.T + self.Q(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self._trust_time(dt)

    def _F11(self, gyro_z, accel_xy, dt):
        """The INS Jacobian of the normal filter, at the current state (same formulas as nav_filter)."""
        x = self.x
        psi, ba = x[IPSI], x[6:8]
        a_b = np.asarray(accel_xy) - ba
        R, dR = rot2d(psi), drot2d(psi)
        F = np.eye(11)
        F[IP, IV] = np.eye(2) * dt
        F[IP, IPSI] = 0.5 * dt * dt * (dR @ a_b)
        F[IP, 6:8] = -0.5 * dt * dt * R
        F[IV, IPSI] = dt * (dR @ a_b)
        F[IV, 6:8] = -dt * R
        F[IPSI, IBG] = -dt
        F[8:10, 8:10] = np.eye(2) * np.exp(-dt / self.s.gnss_slow_T)
        return F

    def aid_due(self, t):
        return t >= self.next_aid - 1e-9

    def update_model(self, t, gyro_z):
        """Model check: the INS velocity through the water (body frame) must equal the virtual boat's."""
        self.next_aid = t + 1.0 / self.aid.aid_rate
        x, a, nx = self.x, self.aid, self.nx
        R, dR = rot2d(x[IPSI]), drot2d(x[IPSI])
        c = x[JF] if self.flow else np.zeros(2)
        vrel = x[IV] - c                                     # velocity over ground - current
        H = np.zeros((2, nx))
        H[:, IV] = R.T
        H[:, IPSI] = dR.T @ vrel
        H[:, 11:13] = -np.eye(2)
        if self.flow:
            H[:, JF] = -R.T
        b0 = self.ib.start
        H[:, b0:b0 + 2] = -np.eye(2)                         # + model error b_u, b_v
        rows, ys = [H], [-(R.T @ vrel - x[11:13])]
        sv = a.calib * max(np.hypot(x[11], x[12]), a.v_ref)
        H2 = np.zeros((1, nx)); H2[0, IBG] = -1.0; H2[0, 13] = -1.0; H2[0, b0 + 2] = -1.0    # turn-rate check
        rows.append(H2); ys.append(np.array([-((gyro_z - x[IBG]) - x[13])]))
        r_nom = np.array([a.r_vel ** 2, a.r_vel ** 2, a.r_rate ** 2])
        sb_cal = np.array([sv, sv, a.calib * max(abs(x[13]), a.w_ref)])
        self._model_update(np.concatenate(ys), np.vstack(rows), r_nom, sb_cal)

    def model_state(self):
        d = dict(u_m=self.x[11], v_m=self.x[12], r_m=self.x[13], **self.trust_state(2))
        if self.flow:
            d.update(fN=self.x[14], fE=self.x[15], s_fN=np.sqrt(self.P[14, 14]), s_fE=np.sqrt(self.P[15, 15]))
        return d


class BoatCurrentEKF(BoatModelEKF):
    """Model-based boat EKF that ALSO estimates the water current (16 states)."""

    def __init__(self, settings=None, model=None, aid=None):
        super().__init__(settings, model, aid, flow=True)


# ============================================================================= drone
MVM, MWM = slice(21, 24), slice(24, 27)
MWD = slice(27, 29)       # wind North, East (flow=True only)
# the last 6 states: model errors of the velocity (3) and turn-rate (3) checks (consider states)


class QuadModelEKF(AdaptiveTrust, QuadQuatEKF):
    """Normal drone EKF (quaternion, 21) + virtual drone (6) + 6 model-error (consider) states = 33;
    flow=True: + wind = 35."""

    def __init__(self, settings=None, model=None, aid=None, flow=False):
        super().__init__(settings or QuadFilterSettings())
        self.flow = flow
        self.nx = 21 + 6 + (2 if flow else 0) + 6
        self.ib = slice(self.nx - 6, self.nx)
        self.consider = list(range(self.nx - 6, self.nx))
        self.iflow = MWD
        self.x = np.zeros(self.nx); self.x[6] = 1.0
        self.P = np.eye(self.nx)
        self.model = model or QuadModel()
        self.aid = aid or ModelAidSettings("quad")
        self.n_rpm = np.zeros(4)
        self.next_aid = 0.0
        self.n_upd["model"] = 0
        self._trust_init(3)

    vm = property(lambda s: s.x[MVM], lambda s, v: s.x.__setitem__(MVM, v))
    wm = property(lambda s: s.x[MWM], lambda s, v: s.x.__setitem__(MWM, v))

    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        super().initialize(t, p_gnss, f_acc, psi_mag, alt_baro)      # x and P of size nx, model part zero
        a = self.aid
        self.P[MVM, MVM] = np.eye(3) * a.p0_vel ** 2
        self.P[MWM, MWM] = np.eye(3) * 0.1 ** 2
        if self.flow:
            self.P[MWD, MWD] = np.eye(2) * a.p0_flow ** 2
        self.next_aid = t
        self._trust_init(6)
        self.sb = a.calib * np.r_[[a.v_ref] * 3, [a.w_ref] * 3]
        self.P[self.ib, self.ib] = np.diag(self.sb ** 2)

    def set_rpm(self, n):
        self.n_rpm = np.asarray(n, float)

    def Q(self, dt):
        if self.nx == 21:
            return QuadQuatEKF.Q(self, dt)
        nx = self.nx
        self.nx = 21
        Q21 = QuadQuatEKF.Q(self, dt) / self.s.q_scale
        self.nx = nx
        Q = np.zeros((nx, nx)); Q[:21, :21] = Q21
        a = self.aid
        Q[MVM, MVM] = np.diag(a.q_model_acc ** 2 * dt)
        Q[MWM, MWM] = np.eye(3) * a.q_model_wdot ** 2 * dt
        if self.flow:
            Q[MWD, MWD] = np.eye(2) * a.q_flow ** 2 * dt
        Q = Q * self.s.q_scale
        if self.sb is not None:
            Q[self.ib, self.ib] = np.diag(self._bias_FQ(dt)[1])
        return Q

    def predict(self, gyro, accel, dt):
        nx = self.nx
        x_old, P_old = self.x.copy(), self.P.copy()
        q0 = x_old[EQ]
        R0 = quat_to_rot(q0)
        mdl = self.model
        vm, wm = x_old[MVM], x_old[MWM]
        vdot, wdot, Fb, vb, wr = mdl.derivs(R0, vm, wm, self.n_rpm)
        _, _, A_vv, _, A_ww = mdl.jacobians(R0, vm, wm, self.n_rpm)
        JD = -np.diag(mdl.d + 2 * mdl.c * np.abs(vb))
        A_vq = (dRv_dq(q0, Fb) + R0 @ JD @ dRTv_dq(q0, vm)) / mdl.m
        # 1) INS part with the normal EKF (21 states)
        self.nx = 21
        self.x, self.P = x_old[:21].copy(), P_old[:21, :21].copy()
        super().predict(gyro, accel, dt)
        x21, F21 = self.x, self.F_last
        self.nx = nx
        # 2) virtual drone (attitude taken from the INS); the wind stays
        xn = x_old.copy(); xn[:21] = x21
        xn[MVM] = vm + vdot * dt
        xn[MWM] = wm + wdot * dt
        self.x = xn
        F = np.eye(nx); F[:21, :21] = F21
        F[MVM, MVM] = np.eye(3) + A_vv * dt
        F[MVM, EQ] = A_vq * dt
        F[MWM, MWM] = np.eye(3) + A_ww * dt
        if self.sb is not None:
            F[self.ib, self.ib] = np.eye(6) * self._bias_FQ(dt)[0]
        self.P = F @ P_old @ F.T + self.Q(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self._trust_time(dt)

    def aid_due(self, t):
        return t >= self.next_aid - 1e-9

    def update_model(self, t, gyro):
        self.next_aid = t + 1.0 / self.aid.aid_rate
        a, nx = self.aid, self.nx
        w3 = np.r_[self.x[MWD], 0.0] if self.flow else np.zeros(3)
        H = np.zeros((3, nx)); H[:, EV] = np.eye(3); H[:, MVM] = -np.eye(3)
        if self.flow:
            H[0, 27] = H[1, 28] = -1.0
        b0 = self.ib.start
        H[:, b0:b0 + 3] = -np.eye(3)
        rows, ys = [H], [-(self.v - self.vm - w3)]
        sv = a.calib * max(np.linalg.norm(self.vm), a.v_ref)
        sw = a.calib * max(np.linalg.norm(self.wm), a.w_ref)
        H = np.zeros((3, nx)); H[:, EBG] = -np.eye(3); H[:, MWM] = -np.eye(3); H[:, b0 + 3:b0 + 6] = -np.eye(3)
        rows.append(H); ys.append(-((np.asarray(gyro) - self.bg) - self.wm))             # turn-rate check
        self._model_update(np.concatenate(ys), np.vstack(rows), np.array([a.r_vel ** 2] * 3 + [a.r_rate ** 2] * 3),
                           np.r_[[sv] * 3, [sw] * 3])

    def model_state(self):
        d = dict(vm=self.vm.copy(), wm=self.wm.copy(), **self.trust_state(3))
        if self.flow:
            d.update(fN=self.x[27], fE=self.x[28], s_fN=np.sqrt(self.P[27, 27]), s_fE=np.sqrt(self.P[28, 28]))
        return d


class QuadWindEKF(QuadModelEKF):
    """Model-based drone EKF that ALSO estimates the horizontal wind (29 states)."""

    def __init__(self, settings=None, model=None, aid=None):
        super().__init__(settings, model, aid, flow=True)
