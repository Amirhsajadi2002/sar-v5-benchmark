#!/usr/bin/env python3
"""observability_guidance.py -- Guidance-Layer Active Observability for Cooperative Range-Only SAR.

Decouples active navigation observability from the Bayesian search planner:
  - Planner layer (`MV` / `CMV`): 100% pure V3 covariance-aware search (`use_gnav = False`).
  - Guidance layer (`ObservabilityQuadWaypointController`): active ONLY when
    `filter == "coop"` AND `GNSS == OFF`, using strictly estimated filter states
    (`p_uav_est`, `p_usv_est`, 2x2 horizontal `P_pos`, and receiver GNSS lock flag).

Filter Physics Grounding (`01_original_and_previous_work/kalman_lab/coop_filters.py`):
  - `CoopQuadESKF` runs 1 Hz radio range updates with radial-only Kalman gain projection
    (`Pi = u_los @ u_los.T`, L251-L255) and always-on Schmidt-Kalman consider updates
    (`schmidt_all = True`, `K[vel] = K[wind] = K[b] = 0`, Joseph-form covariance, L258-L275).
  - Therefore each range measurement observes ONLY the component of UAV position along the
    instantaneous line-of-sight (LOS) unit vector `u_los`. Reducing the worst-axis (tangential)
    eigenvalue `lambda_max(P_pos)` requires rotating `u_los` toward the major eigenvector
    `e_max` of `P_pos`.

Coordinate Frame Convention:
  - Internal guidance kinematics operate exclusively in 2D/3D NED `[North, East, Down]` [m],
    matching `controllers.QuadWaypointController`, `ko_quad.KoQuad`, and `coop_filters.CoopQuadESKF`
    (`x[0] = N = y_enu`, `x[1] = E = x_enu`, `x[2] = D = -alt`).

Scientific References (verified):
  [R1] Coleman, D., Bopardikar, S. D., & Tan, X. (2021). "Observability-Aware Target Tracking
       with Range Only Measurement." Proc. 2021 IEEE American Control Conference (ACC),
       pp. 4217-4224. (Proves collinear/radial motion loses observability rank in O_p;
       optimizes trajectory via det(O_p), inverse condition number, and tr(P_pos), analyzing
       the mission-tracking vs. observability trade-off.)
  [R2] Arrichiello, F., Antonelli, G., Aguiar, A. P., & Pascoal, A. (2013). "An Observability
       Metric for Underwater Vehicle Localization Using Range Measurements." Sensors (MDPI),
       13(12), 16191-16215. DOI: 10.3390/s131216191 (PMCID: PMC3892862). (Unified nonlinear
       observability framework and quantitative observability metric for single-beacon and
       relative range-only marine localization.)
  [R3] Boyinine, R., Ammapalli, J., Chakraborty, A., Sharma, R., Brink, K., & Taylor, C. (2025).
       "Navigating Together: The CoNaV Testbed and Framework for Benchmarking Cooperative
       Localization." NAVIGATION: Journal of the Institute of Navigation, 72(4). (Range-only
       UAS cooperative localization observability and trajectory geometry analysis.)
  [R4] Marchel, L. (2026). "Observability and Information Bounds in UUV Relative Navigation
       from Range-Rate." Applied Sciences (MDPI), 16(8), 3758. DOI: 10.3390/app16083758.
       (Contrasts radial ill-conditioning vs. transverse excitation via FIM and CRLB.)
  [R5] Pryor, J. (2021). "Evaluation of Cooperative Navigation Strategies with Maneuvering UAVs."
       Master's Thesis [Tier 3, not peer-reviewed], Dept. of Mechanical Engineering, Auburn
       University. (Demonstrates observability Gramian condition-number reduction via curved
       and spiraling UAV maneuvers in GPS-denied cooperative flight.)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from controllers import QuadWaypointController
from quadrotor_6dof import quat_to_rot, cross3


@dataclass(frozen=True)
class GuidanceConfig:
    """Validated parameters for Guidance-Layer Active Observability (all units SI).

    Parameter Provenance:
      - w_max: 0.45 [1] [USER] max lateral bias ratio (max deflection atan(0.45) = 24.2 deg).
      - sigma_on_m: 20.0 [m] [USER] lower smoothstep threshold on sigma_max = sqrt(lam_max(P_pos)).
      - sigma_full_m: 80.0 [m] [USER] upper smoothstep threshold on sigma_max.
      - d_capture_m: 25.0 [m] [USER] goal capture distance below which transit bias is zero.
      - d_taper_m: 75.0 [m] [USER] distance above which arrival taper h(d_goal) equals 1.0.
      - lookahead_s: 10.0 [s] [DERIVED: 10 radio range ticks at 1.0 Hz from coop_filters.CoopSettings.rate]
                     finite horizon used to evaluate predicted LOS rotation toward e_max.
      - loiter_sigma_min_m: 25.0 [m] [USER] minimum sigma_max to activate micro-loiter dwell.
      - loiter_max_range_m: 350.0 [m] [USER] maximum UAV-USV range for micro-loiter dwell
                            (18 m / 350 m = 2.95 deg; beyond 350 m angular shift < 3 deg).
      - loiter_radius_m: 18.0 [m] [USER] gentle circular dwell orbit radius (inside 45 m sensorSigma).
      - loiter_speed_mps: 6.0 [m/s] [USER] tangential orbit speed (centripetal accel 2.0 m/s^2 -> 11.5 deg tilt).
      - workspace_north_m: 5000.0 [m] [REF: SAR_V6_Bayes_Scaled.py Ly = 5000.0 m].
      - workspace_east_m: 5000.0 [m] [REF: SAR_V6_Bayes_Scaled.py Lx = 5000.0 m].
      - boundary_margin_m: 150.0 [m] [DERIVED: > UAV sensorRadius = 120.0 m] geofence clearance for arc sign.
    """

    w_max: float = 0.45
    sigma_on_m: float = 20.0
    sigma_full_m: float = 80.0
    d_capture_m: float = 25.0
    d_taper_m: float = 75.0
    lookahead_s: float = 10.0
    loiter_sigma_min_m: float = 25.0
    loiter_max_range_m: float = 350.0
    loiter_radius_m: float = 18.0
    loiter_speed_mps: float = 6.0
    workspace_north_m: float = 5000.0
    workspace_east_m: float = 5000.0
    boundary_margin_m: float = 150.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.w_max <= 1.0):
            raise ValueError(f"w_max must lie in [0, 1], got {self.w_max!r}")
        if not (0.0 <= self.sigma_on_m < self.sigma_full_m):
            raise ValueError(f"Require 0 <= sigma_on_m < sigma_full_m, got {self.sigma_on_m}, {self.sigma_full_m}")
        if not (0.0 < self.d_capture_m < self.d_taper_m):
            raise ValueError(f"Require 0 < d_capture_m < d_taper_m, got {self.d_capture_m}, {self.d_taper_m}")
        if not (self.loiter_radius_m > 0.0 and self.loiter_speed_mps > 0.0 and self.loiter_max_range_m > 0.0):
            raise ValueError("Loiter parameters must be strictly positive")


def smoothstep(x: float, x0: float, x1: float) -> float:
    """C1 cubic Hermite smoothstep mapping (-inf, x0] -> 0 and [x1, +inf) -> 1 [MATH]."""
    if x1 <= x0:
        return 1.0 if x >= x1 else 0.0
    u = min(1.0, max(0.0, (float(x) - float(x0)) / (float(x1) - float(x0))))
    return float(u * u * (3.0 - 2.0 * u))


def pos_cov_major_axis(P_pos_ned: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return (sigma_max_m, e_max_ned) for a 2x2 NED horizontal covariance matrix [m^2].

    Uses symmetric eigen-decomposition so `sigma_max_m = sqrt(max(0, lambda_max))`
    and `e_max_ned` is a unit vector along the principal uncertainty axis.
    """
    cov = np.asarray(P_pos_ned, dtype=float)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return 0.0, np.array([1.0, 0.0], dtype=float)
    cov_sym = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov_sym)
    lam_max = max(float(vals[1]), 0.0)
    e_max = vecs[:, 1].astype(float)
    nrm = float(np.linalg.norm(e_max))
    if nrm > 1e-12:
        e_max = e_max / nrm
    else:
        e_max = np.array([1.0, 0.0], dtype=float)
    return math.sqrt(lam_max), e_max


def select_arc_sign(
    p_uav_ne: np.ndarray,
    p_usv_ne: np.ndarray,
    u_goal: np.ndarray,
    n_los: np.ndarray,
    e_max: np.ndarray,
    d_goal: float,
    v_lim: float,
    gcfg: GuidanceConfig,
) -> int:
    """Select principled transverse arc sign s in {+1, -1} [REF:R1, R2, R4].

    Evaluates a finite look-ahead displacement along `normalize(u_goal + s * w_max * n_los)`
    and chooses the sign producing larger predicted squared projection `(u_los_next . e_max)^2`
    (maximal Fisher Information along the worst-uncertainty axis `e_max`), while rejecting any
    side that would breach the workspace boundary margin if the opposite side stays clear.
    """
    step_len = min(0.5 * float(d_goal), max(20.0, float(v_lim) * float(gcfg.lookahead_s)))
    scores = {}
    clearances = {}
    for s in (1, -1):
        v_cand = u_goal + (float(s) * float(gcfg.w_max)) * n_los
        vn = float(np.linalg.norm(v_cand))
        v_dir = v_cand / vn if vn > 1e-12 else u_goal
        p_next = p_uav_ne + step_len * v_dir
        r_next = p_next - p_usv_ne
        rn = float(np.linalg.norm(r_next))
        if rn > 1e-6:
            u_next = r_next / rn
            proj = float(np.dot(u_next, e_max))
            scores[s] = proj * proj
        else:
            scores[s] = 0.0
        clearances[s] = min(
            float(p_next[0]),
            float(gcfg.workspace_north_m) - float(p_next[0]),
            float(p_next[1]),
            float(gcfg.workspace_east_m) - float(p_next[1]),
        )

    m_wall = float(gcfg.boundary_margin_m)
    in_pos = clearances[1] >= m_wall
    in_neg = clearances[-1] >= m_wall
    if in_pos and not in_neg:
        return 1
    if in_neg and not in_pos:
        return -1
    if (not in_pos) and (not in_neg):
        return 1 if clearances[1] >= clearances[-1] else -1

    if abs(scores[1] - scores[-1]) < 1e-9:
        return 1
    return 1 if scores[1] > scores[-1] else -1


class ObservabilityQuadWaypointController(QuadWaypointController):
    """Drop-in replacement for `QuadWaypointController` adding Guidance-Layer Active Observability.

    Preserves 100% of the inner cascaded dynamics, speed limits, tilt limits, acceleration LPF
    (`cmd_tau`), `nav_degrade` safety envelope, SO(3) attitude loop, and `KoQuad.mix` motor mixer.

    Zero Ground-Truth Leakage:
      All guidance inputs (`p_uav_est`, `p_usv_est`, `P_pos_ned`, `gnss_on`) come exclusively
      from the UAV's own cooperative navigation filter (`CoopQuadESKF`) and GNSS lock status.
    """

    def __init__(self, quad, waypoints, gcfg: Optional[GuidanceConfig] = None, **kwargs):
        super().__init__(quad, waypoints, **kwargs)
        self.gcfg: GuidanceConfig = gcfg if gcfg is not None else GuidanceConfig()
        self.guidance_enabled: bool = True
        self.gnss_on: bool = True
        self.is_dwelling: bool = False
        self.dwell_center_ned: Optional[np.ndarray] = None
        self.usv_est_ne: Optional[np.ndarray] = None
        self.p_pos_ned: np.ndarray = np.zeros((2, 2), dtype=float)
        # Per-leg locked signs to prevent mid-leg zig-zagging
        self._locked_arc_sign: Optional[int] = None
        self._locked_loiter_sign: int = 1
        # Live telemetry flags (strictly diagnostic)
        self.last_transit_active: bool = False
        self.last_loiter_active: bool = False
        self.last_sigma_max_m: float = 0.0
        self.last_g_sigma: float = 0.0
        self.last_w_lat: float = 0.0

    @classmethod
    def from_existing(
        cls,
        base_ctrl: QuadWaypointController,
        gcfg: Optional[GuidanceConfig] = None,
        guidance_enabled: bool = True,
    ) -> "ObservabilityQuadWaypointController":
        """Wrap/clone an already-tuned `QuadWaypointController` preserving all gains and state."""
        obj = cls(
            quad=base_ctrl.quad,
            waypoints=base_ctrl.wp.copy(),
            gcfg=gcfg,
            v_max=float(base_ctrl.v_max),
            accept_radius=float(base_ctrl.R_acc),
            yaw_d=float(base_ctrl.yaw_d),
            max_tilt_deg=float(np.degrees(base_ctrl.max_tilt)),
        )
        obj.k = int(base_ctrl.k)
        obj.Kp_pos = base_ctrl.Kp_pos.copy()
        obj.Kv = base_ctrl.Kv.copy()
        obj.Ki = base_ctrl.Ki.copy()
        obj.int_v = base_ctrl.int_v.copy()
        obj.K_R = base_ctrl.K_R.copy()
        obj.K_w = base_ctrl.K_w.copy()
        obj.done = bool(base_ctrl.done)
        obj.cmd_tau = float(base_ctrl.cmd_tau)
        obj._a_f = None if base_ctrl._a_f is None else base_ctrl._a_f.copy()
        obj.nav_degrade = float(base_ctrl.nav_degrade)
        obj.V_SAFE = float(base_ctrl.V_SAFE)
        obj.TILT_SAFE = float(base_ctrl.TILT_SAFE)
        obj.guidance_enabled = bool(guidance_enabled)
        return obj

    def notify_new_transit_leg(self) -> None:
        """Unlock arc sign whenever the search planner assigns a new transit waypoint."""
        self.is_dwelling = False
        self.dwell_center_ned = None
        self._locked_arc_sign = None

    def notify_enter_dwell(self, center_ned: np.ndarray, vel_ne: Optional[np.ndarray] = None, pos_ne: Optional[np.ndarray] = None) -> None:
        """Activate dwell mode centered at `center_ned` [N, E, D] and lock gentle orbit sense."""
        self.is_dwelling = True
        self.dwell_center_ned = np.asarray(center_ned, dtype=float).copy()
        self._locked_arc_sign = None
        # Lock loiter rotation sense (+1 or -1) to match entry angular momentum for minimal jerk
        if vel_ne is not None and pos_ne is not None:
            er = np.asarray(pos_ne, dtype=float) - self.dwell_center_ned[:2]
            cross_z = float(er[0] * float(vel_ne[1]) - er[1] * float(vel_ne[0]))
            self._locked_loiter_sign = -1 if cross_z < 0.0 else 1
        else:
            self._locked_loiter_sign = 1

    def update_nav_context(
        self,
        usv_est_ne: Optional[np.ndarray],
        p_pos_ned: np.ndarray,
        gnss_on: bool,
    ) -> None:
        """Update guidance filter context strictly from estimated states (NO ground truth)."""
        self.usv_est_ne = None if usv_est_ne is None else np.asarray(usv_est_ne, dtype=float)[:2].copy()
        self.p_pos_ned = np.asarray(p_pos_ned, dtype=float)[:2, :2].copy()
        self.gnss_on = bool(gnss_on)

    def _compute_horizontal_v_cmd(
        self,
        pos: np.ndarray,
        goal: np.ndarray,
        v_lim: float,
    ) -> np.ndarray:
        """Compute desired 2D NED horizontal velocity command [m/s] with Mechanisms A & B."""
        self.last_transit_active = False
        self.last_loiter_active = False
        self.last_w_lat = 0.0

        # Baseline proportional velocity command (identical to QuadWaypointController)
        v_std_xy = self.Kp_pos[:2] * (goal[:2] - pos[:2])
        sp_std = float(np.linalg.norm(v_std_xy))
        if sp_std > v_lim:
            v_std_xy = v_std_xy * (v_lim / sp_std)
            sp_std = float(v_lim)

        sigma_max, e_max = pos_cov_major_axis(self.p_pos_ned)
        self.last_sigma_max_m = sigma_max
        g_sig = smoothstep(sigma_max, self.gcfg.sigma_on_m, self.gcfg.sigma_full_m)
        self.last_g_sigma = g_sig

        if (not self.guidance_enabled) or self.gnss_on or (self.usv_est_ne is None):
            return v_std_xy

        p_uav_ne = pos[:2]
        r_los = p_uav_ne - self.usv_est_ne
        R_los = float(np.linalg.norm(r_los))
        if R_los < 1.0:
            return v_std_xy
        u_los = r_los / R_los
        n_los = np.array([-u_los[1], u_los[0]], dtype=float)

        # --- Mechanism B: Range-Gated Micro-Loiter Dwell ---
        if self.is_dwelling and self.dwell_center_ned is not None:
            if sigma_max > self.gcfg.loiter_sigma_min_m and R_los <= self.gcfg.loiter_max_range_m:
                self.last_loiter_active = True
                c_ne = self.dwell_center_ned[:2]
                er = p_uav_ne - c_ne
                r_c = float(np.linalg.norm(er))
                if r_c < 1.0:
                    e_r = n_los
                else:
                    e_r = er / r_c
                s_loit = float(self._locked_loiter_sign)
                e_t = np.array([-s_loit * e_r[1], s_loit * e_r[0]], dtype=float)
                v_rad = float(self.Kp_pos[0]) * (float(self.gcfg.loiter_radius_m) - r_c) * e_r
                v_tan = min(float(self.gcfg.loiter_speed_mps), float(v_lim)) * e_t
                v_loit = v_rad + v_tan
                sp_l = float(np.linalg.norm(v_loit))
                if sp_l > v_lim:
                    v_loit = v_loit * (v_lim / sp_l)
                return v_loit
            return v_std_xy

        # --- Mechanism A: Eigenvector-Aligned, LOS-Aware Transverse Arc Guidance ---
        d_vec = goal[:2] - p_uav_ne
        d_goal = float(np.linalg.norm(d_vec))
        if d_goal <= self.gcfg.d_capture_m or g_sig <= 1e-12 or sp_std <= 1e-9:
            return v_std_xy

        u_goal = d_vec / d_goal
        cos_phi = abs(float(np.dot(u_goal, u_los)))
        h_dist = smoothstep(d_goal, self.gcfg.d_capture_m, self.gcfg.d_taper_m)
        w = float(self.gcfg.w_max) * g_sig * cos_phi * h_dist
        if w <= 1e-9:
            return v_std_xy

        # Lock arc sign once per waypoint leg; only re-evaluate if heading into workspace wall
        if self._locked_arc_sign is None:
            self._locked_arc_sign = select_arc_sign(
                p_uav_ne, self.usv_est_ne, u_goal, n_los, e_max, d_goal, v_lim, self.gcfg
            )
        else:
            s_cur = float(self._locked_arc_sign)
            v_chk = u_goal + (s_cur * w) * n_los
            v_chk /= max(float(np.linalg.norm(v_chk)), 1e-12)
            p_chk = p_uav_ne + min(0.5 * d_goal, 100.0) * v_chk
            clr = min(
                float(p_chk[0]),
                float(self.gcfg.workspace_north_m) - float(p_chk[0]),
                float(p_chk[1]),
                float(self.gcfg.workspace_east_m) - float(p_chk[1]),
            )
            if clr < float(self.gcfg.boundary_margin_m):
                self._locked_arc_sign = select_arc_sign(
                    p_uav_ne, self.usv_est_ne, u_goal, n_los, e_max, d_goal, v_lim, self.gcfg
                )

        s_sign = float(self._locked_arc_sign)
        v_raw = u_goal + (s_sign * w) * n_los
        v_dir = v_raw / max(float(np.linalg.norm(v_raw)), 1e-12)
        self.last_transit_active = True
        self.last_w_lat = w
        return sp_std * v_dir

    def __call__(self, x, dt):
        q_ = self.quad.p
        pos, vel, q, w_body = x[0:3], x[3:6], x[6:10], x[10:13]
        R = quat_to_rot(q)

        # --- outer loop: position -> velocity command -> acceleration (exact QuadWaypointController envelope)
        f = self.nav_degrade
        v_lim = self.v_max - f * max(self.v_max - self.V_SAFE, 0.0)
        tilt_lim = self.max_tilt - f * max(self.max_tilt - self.TILT_SAFE, 0.0)

        if self.is_dwelling and self.dwell_center_ned is not None:
            goal = self.dwell_center_ned
        else:
            goal = self.target(pos)

        v_cmd = np.empty(3, dtype=float)
        v_cmd[:2] = self._compute_horizontal_v_cmd(pos, goal, v_lim)
        v_cmd[2] = float(np.clip(self.Kp_pos[2] * (goal[2] - pos[2]), -3.0, 3.0))

        e_v = v_cmd - vel
        lim = 5.0 / self.Ki
        self.int_v = np.clip(self.int_v + e_v * dt, -lim, lim)
        a_des = self.Kv * e_v + self.Ki * self.int_v
        a_h = float(np.linalg.norm(a_des[:2]))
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

        # --- inner loop: attitude error on SO(3) [Lee et al., 2010]
        E_mat = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = np.array([E_mat[2, 1], E_mat[0, 2], E_mat[1, 0]])
        tau = -self.K_R * e_R - self.K_w * w_body + cross3(w_body, q_.J @ w_body)

        return self.quad.mix(max(T_tot, 0.0), tau)
