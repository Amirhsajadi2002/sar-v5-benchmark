"""planners_v5.py -- Clean, Physics-Consistent Maritime SAR Planners for Factorial Ablation V5.

Purpose
-------
Implements two strictly decoupled point-based planning algorithms (following Wen et al. 2026)
plus an optional cooperative range-only navigation geometry factor (`G_nav`) for heterogeneous
UAV + USV maritime Search and Rescue (SAR) under periodic GNSS outages:

  1. MV  : Travel-time value-per-second target selection (baseline / [REF:R1 Eqs. (26)-(27)]).
  2. CMV : Centralized 1-to-1 competitive assignment with dynamic reassignment ([REF:R1 Eqs. (28)-(29), Alg. B3]).
  + Optional G_nav : Active belief-space predicted-precision factor (`BSP-PredCov`) ONLY for cooperative
                     range-aided navigation (`filter_key == "coop"`), comparing closed-form 2x2 Information-Filter
                     posterior V3 detection precision along `[p_uav -> c]` against trace-matched radial flight,
                     strictly forbidden on non-cooperative filters.

Coordinate Frame & Units
------------------------
- Horizontal search plane: local East-North (ENU) grid `X, Y` in metres [m], cell spacing `dx, dy` [m].
- Velocities in [m/s], times in [s], belief `P` in [0, 1] (dimensionless cell probability),
  coverage `C` in [0, 1] (dimensionless), position covariance `Sigma_pos` in [m^2] (2x2 ENU).

Assumptions & Validity Domain
-----------------------------
- [ASSUMPTION] Exponential Koopman detection hazard with Gaussian spatial kernel truncated at `sensorRadius`
  (`sensorModel == "gaussian"`).
- `G_nav` is physically valid ONLY when the UAV receives inter-agent scalar range measurements to the USV
  (`is_cooperative=True`, i.e., `filter_key == "coop"`). Calling with `use_gnav=True` and
  `is_cooperative=False` raises `ValueError`.

References
----------
- [REF:R1] H. Wen, S. Wang, X. Luo, X. Liang, Y. Shi, X. Liang, and L. Yang,
  "Cooperative mission planning for heterogeneous unmanned swarms based on probabilistic
  field evolution in maritime search and rescue," Expert Systems With Applications,
  vol. 325, 132699, 2026. DOI: 10.1016/j.eswa.2026.132699.
- [REF:R2] B. O. Koopman, "The Theory of Search, II. Target Detection,"
  Operations Research, vol. 4, no. 5, pp. 503-531, 1956. DOI: 10.1287/opre.4.5.503.
- [REF:R3] L. D. Stone, R. L. Streit, T. L. Corwin, and K. L. Bell,
  Bayesian Multiple Target Tracking, 2nd ed., Artech House, 2014 (Ch. 2, exponential detection).
- [REF:R4] A. Bahr, J. J. Leonard, and M. F. Fallon, "Cooperative Localization for Autonomous
  Underwater Vehicles," Int. J. Robotics Research, vol. 28, no. 6, pp. 714-728, 2009.
  DOI: 10.1177/0278364908100561 (range-only observability perpendicular to baseline).
- [REF:R5] V. Indelman, L. Carlone, and F. Dellaert, "Planning in the continuous domain:
  A generalized belief space approach for autonomous navigation in unknown environments,"
  Int. J. Robotics Research, vol. 34, no. 7, pp. 849-882, 2015. DOI: 10.1177/0278364914561102.
- [REF:R6] G. P. Huang, N. Trawny, A. I. Mourikis, and S. I. Roumeliotis, "Observability-based
  consistent EKF estimators for multi-robot cooperative localization," Autonomous Robots,
  vol. 30, no. 1, pp. 99-122, 2011. DOI: 10.1007/s10514-010-9207-y.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import convolve2d


@dataclass(frozen=True)
class PlannerV5Config:
    """Validated numerical settings for V5 planners (every parameter documented in PARAMETERS.md).

    Attributes:
        beta_nav: Dimensionless weight on |sin(theta)| in G_nav (`[USER]`, 03_update_v3_cov_aware/PARAMETERS.md).
        sigma_low_ratio: Legacy lower uncertainty ratio (`[DERIVED]`, retained for config compatibility).
        sigma_high_ratio: Legacy upper uncertainty ratio (`[DERIVED]`, retained for config compatibility).
        miss_risk_full: Rayleigh miss-risk upper threshold r1 in (0, 1] where G_nav gate reaches 1.0 (`[USER]`).
        top_k_candidates: Number of spatially diverse top candidates evaluated per agent (`[USER]`).
        nms_radius_cells: Non-maximum suppression radius in grid cells, strictly > sqrt(2) (`[DERIVED]`).
        cmv_sep_factor: Minimum UAV-USV target separation multiplier on `cfg.overlapPenaltySigma` (`[DERIVED]`).
    """

    beta_nav: float = 0.25           # [DERIVED] gentle D-optimal FIM geometric bias (limits SAR peak diversion <= 25%)
    sigma_low_ratio: float = 0.25    # [DERIVED] isotropic precision alpha ~= 0.94 -> negligible nav error
    sigma_high_ratio: float = 1.00   # [DERIVED] isotropic precision alpha = 0.50 -> severe nav uncertainty
    miss_risk_full: float = 0.5      # [USER] Rayleigh miss-risk threshold r1 where w_unc reaches 1.0
    top_k_candidates: int = 24       # [USER] 03_update_v3_cov_aware/PARAMETERS.md (range [20, 30])
    nms_radius_cells: float = 1.5    # [DERIVED] > sqrt(2) cells to suppress 8-connected duplicates
    cmv_sep_factor: float = 1.5      # [DERIVED] multiplier on cfg.overlapPenaltySigma (140 m -> 210 m)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.beta_nav) and self.beta_nav >= 0.0):
            raise ValueError(f"beta_nav must be finite and >= 0, got {self.beta_nav!r}")
        if not (math.isfinite(self.sigma_low_ratio) and self.sigma_low_ratio >= 0.0):
            raise ValueError(f"sigma_low_ratio must be finite and >= 0, got {self.sigma_low_ratio!r}")
        if not (math.isfinite(self.sigma_high_ratio) and self.sigma_high_ratio > self.sigma_low_ratio):
            raise ValueError(
                f"sigma_high_ratio must exceed sigma_low_ratio, got {self.sigma_high_ratio!r} <= {self.sigma_low_ratio!r}"
            )
        if not (math.isfinite(self.miss_risk_full) and 0.0 < self.miss_risk_full <= 1.0):
            raise ValueError(f"miss_risk_full must be finite and in (0, 1], got {self.miss_risk_full!r}")
        if int(self.top_k_candidates) < 1:
            raise ValueError(f"top_k_candidates must be >= 1, got {self.top_k_candidates!r}")
        if not (math.isfinite(self.nms_radius_cells) and self.nms_radius_cells >= 1.0):
            raise ValueError(f"nms_radius_cells must be >= 1.0, got {self.nms_radius_cells!r}")
        if not (math.isfinite(self.cmv_sep_factor) and self.cmv_sep_factor >= 0.0):
            raise ValueError(f"cmv_sep_factor must be >= 0, got {self.cmv_sep_factor!r}")


# Sourced physical constants from kalman_lab (zero magic numbers):
RADIO_RATE_HZ: float = 1.0       # [REF: 01/.../coop_filters.py L44, CoopSettings.rate = 1.0 Hz]
RADIO_SIGMA_R_M: float = 3.0     # [REF: 01/.../studio_engine.py L70, CONFIG_DEFAULTS["radio"]["sigma_r"] = 3.0 m]
QUAD_SIGMA_V_MPS: float = 0.60   # [REF: 01/.../m2_filters.py L55, M2Settings("quad").sigma_base = 0.60 m/s]
USV_SIGMA_V_MPS: float = 0.08    # [REF: 01/.../m2_filters.py L68, M2Settings("usv").sigma_base = 0.08 m/s]
AID_PERIOD_S: float = 1.0        # [REF: 01/.../m2_filters.py L61, 1.0 / M2Settings("quad").aid_rate = 1.0 s]

Q_UAV_POS_M2PS: float = (QUAD_SIGMA_V_MPS ** 2) * AID_PERIOD_S          # 0.3600 m^2/s [DERIVED]
Q_USV_POS_M2PS: float = (USV_SIGMA_V_MPS ** 2) * AID_PERIOD_S           # 0.0064 m^2/s [DERIVED]
USV_DRIFT_SHARE: float = Q_USV_POS_M2PS / (Q_UAV_POS_M2PS + Q_USV_POS_M2PS)  # 0.017467 [DERIVED]
RADIO_VAR_M2: float = RADIO_SIGMA_R_M ** 2                              # 9.0 m^2 [DERIVED]


def _validate_gnav_guard(use_gnav: bool, is_cooperative: bool) -> None:
    """Enforce physical validity: G_nav is ONLY permitted on cooperative range-aided filters."""
    if use_gnav and not is_cooperative:
        raise ValueError(
            "Physics violation: use_gnav=True is ONLY valid for cooperative range-aided filters "
            "(is_cooperative=True, i.e., filter_key == 'coop')."
        )


def uav_outage_loss_gate(
    agent,
    sigma_pos: Optional[np.ndarray],
    use_gnav: bool,
    is_cooperative: bool,
) -> float:
    """Return dimensionless V3 Gaussian sensor precision loss (1 - alpha_0) in [0, 1).

    Equals 0.0 identically when Sigma_pos == 0, ~0.002 when GNSS is ON (sigma ~ 2 m),
    and approaches 1.0 smoothly as horizontal uncertainty grows relative to sensorSigma.
    """
    if (not use_gnav) or (not is_cooperative) or sigma_pos is None:
        return 0.0
    cov = np.asarray(sigma_pos, dtype=float)
    cov_sym = 0.5 * (cov + cov.T)
    sig_s = float(getattr(agent, "sensorSigma", 45.0))
    s2 = sig_s * sig_s
    det0 = max((s2 + float(cov_sym[0, 0])) * (s2 + float(cov_sym[1, 1])) - float(cov_sym[0, 1]) ** 2, 1e-12)
    alpha0 = min(1.0, s2 / math.sqrt(det0))
    return max(0.0, 1.0 - alpha0)


def compute_nav_geometry_factor(
    X: np.ndarray,
    Y: np.ndarray,
    agent,
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    v5cfg: PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
    planner_time_reg_s: float = 30.0,
) -> np.ndarray:
    """Closed-Form 2x2 Information-Filter Predicted V3 Precision Gain G_nav(x, y) in [1, 1 + beta_nav].

    Model [REF:R4, R5, R6]:
      1. Decompose current ENU position covariance Sigma_0 = 0.5*(Sigma_pos + Sigma_pos^T)
         along current LOS u0 = (p_u - p_s)/||p_u - p_s|| and tangential axis u0_perp = [-u0_y, u0_x]:
             var_rad0 = u0^T Sigma_0 u0,   var_tan0 = u0_perp^T Sigma_0 u0_perp       [m^2]
             alpha_0  = s_u^2 / sqrt(det(s_u^2 I_2 + Sigma_0))                        [1]
      2. Flight leg duration T_leg(c) = ||c - p_u|| / v_u + tau_dwell                 [s]
         and outage-scaled prior covariance Sigma_u^-(c) = Sigma_0 + (1 - alpha_0)*q_u*T_leg(c)*I_2.
      3. Accumulate 1 Hz cooperative range Fisher Information J_leg(c) via 3-point uniform
         midpoint quadrature eta in {1/6, 1/2, 5/6} plus dwell at eta = 1, including correlated
         USV anchor floor anc_var and exact 2nd-order EKF Taylor remainder variance:
             E[(e_perp^2 / (2 R_m))^2] = (3/4) * var_tan0^2 / R_m^2                   [m^2]
             sigma_eff^2(R_m) = sigma_r^2 + anc_var + 0.75 * var_tan0^2 / R_m^2       [m^2]
      4. Compare posterior V3 Gaussian detection precision alpha_post(c) under J_leg(c)
         against trace-matched zero-rotation radial flight J_rad(c) = tr(J_leg(c)) * (u0 u0^T):
             frac_gain(c)  = max(0, alpha_post(c) - alpha_rad(c)) / alpha_rad(c)      [1]
             rate_scale(c) = T_cycle / max(T_leg(c), T_cycle),  T_cycle = T_reg + tau_dwell
      5. Weight by Gaussian LOS directional cosine consistency along chord [p_u, c] to suppress
         chords slicing through the EKF near-partner linearization singularity (R_min << sigma_tan):
             C_lin(c) = E[cos(delta_phi)] = exp(-var_tan0 / (2 * R_min(c)^2))         [1]
             G_nav(c) = 1 + beta_nav * tanh(frac_gain(c) * rate_scale(c)) * C_lin(c)  [1]

    Strictly returns 1.0 everywhere unless (`use_gnav` AND `is_cooperative` AND `agent.name == "UAV"`).
    """
    _validate_gnav_guard(use_gnav, is_cooperative)
    if (not use_gnav) or (not is_cooperative) or (agent.name != "UAV") or (partner_xy is None) or (sigma_pos is None):
        return np.ones_like(X, dtype=float)

    cov = np.asarray(sigma_pos, dtype=float)
    cov_sym = 0.5 * (cov + cov.T)
    eigs = np.linalg.eigvalsh(cov_sym)
    lam_min = max(float(eigs[0]), 0.0)
    lam_max = max(float(eigs[1]), lam_min)
    if lam_max <= 1e-12:
        return np.ones_like(X, dtype=float)

    sig_s = float(getattr(agent, "sensorSigma", 45.0))
    s2 = sig_s * sig_s
    det0 = max((s2 + float(cov_sym[0, 0])) * (s2 + float(cov_sym[1, 1])) - float(cov_sym[0, 1]) ** 2, 1e-12)
    alpha0 = min(1.0, s2 / math.sqrt(det0))

    ax = float(agent.x)
    ay = float(agent.y)
    px = float(partner_xy[0])
    py = float(partner_xy[1])
    r0x = ax - px
    r0y = ay - py
    r0_sq = r0x * r0x + r0y * r0y
    if r0_sq < 1e-6:
        return np.ones_like(X, dtype=float)
    r0 = math.sqrt(r0_sq)
    u0x = r0x / r0
    u0y = r0y / r0

    var_tan0 = max(
        0.0,
        float(cov_sym[0, 0]) * u0y * u0y - 2.0 * float(cov_sym[0, 1]) * u0x * u0y + float(cov_sym[1, 1]) * u0x * u0x,
    )
    var_rad0 = max(
        0.0,
        float(cov_sym[0, 0]) * u0x * u0x + 2.0 * float(cov_sym[0, 1]) * u0x * u0y + float(cov_sym[1, 1]) * u0y * u0y,
    )

    v_u = max(float(getattr(agent, "speed", 10.0)), 0.1)
    tau_dw = max(float(getattr(agent, "sensingDuration", 10.0)), 1.0)
    t_reg = max(float(planner_time_reg_s), 1.0)

    dx = X - ax
    dy = Y - ay
    dist = np.hypot(dx, dy)
    tau_tr = dist / v_u
    T_leg = tau_tr + tau_dw

    # Minimum range from chord [p_uav, c] to partner_xy & Gaussian LOS cosine consistency
    d2 = np.maximum(dx * dx + dy * dy, 1e-6)
    s_proj = np.clip(((px - ax) * dx + (py - ay) * dy) / d2, 0.0, 1.0)
    near_x = ax + np.where(dist > 1e-3, s_proj * dx, 0.0) - px
    near_y = ay + np.where(dist > 1e-3, s_proj * dy, 0.0) - py
    r_seg_min_sq = np.maximum(near_x * near_x + near_y * near_y, 1.0)
    c_lin = np.exp(-0.5 * var_tan0 / r_seg_min_sq)

    # Prior 2x2 covariance over T_leg (scaled smoothly by (1 - alpha0) so GNSS-ON stays clamped)
    qT = (1.0 - alpha0) * Q_UAV_POS_M2PS * T_leg
    pr_xx = float(cov_sym[0, 0]) + qT
    pr_xy = float(cov_sym[0, 1])
    pr_yy = float(cov_sym[1, 1]) + qT
    det_pr = np.maximum(pr_xx * pr_yy - pr_xy * pr_xy, 1e-12)
    ipr_xx = pr_yy / det_pr
    ipr_xy = -pr_xy / det_pr
    ipr_yy = pr_xx / det_pr

    anc_var = min(var_rad0, max(RADIO_VAR_M2, USV_DRIFT_SHARE * (lam_min + lam_max)))
    base_meas_var = RADIO_VAR_M2 + anc_var
    lin_num = 0.75 * var_tan0 * var_tan0

    J_xx = np.zeros_like(X, dtype=float)
    J_xy = np.zeros_like(X, dtype=float)
    J_yy = np.zeros_like(X, dtype=float)

    w_tr_node = (RADIO_RATE_HZ / 3.0) * tau_tr
    for eta in (1.0 / 6.0, 0.5, 5.0 / 6.0):
        rx = (ax + eta * dx) - px
        ry = (ay + eta * dy) - py
        r2 = np.maximum(rx * rx + ry * ry, 1.0)
        sig_eff2 = base_meas_var + lin_num / r2
        w = w_tr_node / (r2 * sig_eff2)
        J_xx += w * (rx * rx)
        J_xy += w * (rx * ry)
        J_yy += w * (ry * ry)

    r1x = X - px
    r1y = Y - py
    r1_sq = np.maximum(r1x * r1x + r1y * r1y, 1.0)
    sig_eff2_1 = base_meas_var + lin_num / r1_sq
    w_dw = (RADIO_RATE_HZ * tau_dw) / (r1_sq * sig_eff2_1)
    J_xx += w_dw * (r1x * r1x)
    J_xy += w_dw * (r1x * r1y)
    J_yy += w_dw * (r1y * r1y)

    ip_xx = ipr_xx + J_xx
    ip_xy = ipr_xy + J_xy
    ip_yy = ipr_yy + J_yy
    det_ip = np.maximum(ip_xx * ip_yy - ip_xy * ip_xy, 1e-12)
    po_xx = ip_yy / det_ip
    po_xy = -ip_xy / det_ip
    po_yy = ip_xx / det_ip
    det_po = np.maximum((s2 + po_xx) * (s2 + po_yy) - po_xy * po_xy, 1e-12)
    alpha_post = s2 / np.sqrt(det_po)

    # Trace-matched zero-rotation radial reference J_rad(c) = tr(J_leg(c)) * (u0 u0^T)
    tr_J = J_xx + J_yy
    ir_xx = ipr_xx + tr_J * (u0x * u0x)
    ir_xy = ipr_xy + tr_J * (u0x * u0y)
    ir_yy = ipr_yy + tr_J * (u0y * u0y)
    det_ir = np.maximum(ir_xx * ir_yy - ir_xy * ir_xy, 1e-12)
    ro_xx = ir_yy / det_ir
    ro_xy = -ir_xy / det_ir
    ro_yy = ir_xx / det_ir
    det_ro = np.maximum((s2 + ro_xx) * (s2 + ro_yy) - ro_xy * ro_xy, 1e-12)
    alpha_rad = s2 / np.sqrt(det_ro)

    T_cyc = t_reg + tau_dw
    rate_scale = T_cyc / np.maximum(T_leg, T_cyc)
    frac_eff_gain = np.maximum(0.0, alpha_post - alpha_rad) / np.maximum(alpha_rad, 1e-9)
    return 1.0 + float(v5cfg.beta_nav) * np.tanh(frac_eff_gain * rate_scale) * c_lin


def _coverage_factor_map(coverage: np.ndarray, cfg) -> np.ndarray:
    """Revisit penalty factor in [revisitFloor, 1.0], matching SAR_V6_Bayes_Scaled.py."""
    return float(cfg.revisitFloor) + (1.0 - float(cfg.revisitFloor)) * (
        1.0 - np.clip(coverage, 0.0, 1.0)
    ) ** float(cfg.coveragePenaltyPower)


def _cooperation_penalty_map(X: np.ndarray, Y: np.ndarray, reserved_targets: List[List[float]], cfg) -> np.ndarray:
    """Gaussian repulsion factor from partner's reserved target(s), matching SAR_V6_Bayes_Scaled.py."""
    coop_pen = np.ones_like(X, dtype=float)
    for rx, ry in (reserved_targets or []):
        if np.isnan(rx) or np.isnan(ry):
            continue
        d_res = np.hypot(X - float(rx), Y - float(ry))
        coop_pen *= 1.0 - float(cfg.overlapPenaltyStrength) * np.exp(
            -0.5 * (d_res / float(cfg.overlapPenaltySigma)) ** 2
        )
    return coop_pen


def _select_diverse_top_candidates(
    score_map: np.ndarray,
    top_k: int,
    nms_radius_cells: float,
) -> List[Tuple[int, int]]:
    """Select up to top_k spatially separated local peak cells via greedy NMS.

    Uses column-major (`order="F"`) flattening and stable descending sort so tie-breaking
    matches MV's `np.argmax(point_u.ravel(order="F"))` identically.
    """
    ny, nx = score_map.shape
    flat = score_map.ravel(order="F")
    pos_idx = np.flatnonzero(flat > 0.0)
    if pos_idx.size == 0:
        return []
    vals = flat[pos_idx]
    order = pos_idx[np.argsort(-vals, kind="stable")]
    r2_min = float(nms_radius_cells) ** 2
    chosen: List[Tuple[int, int]] = []
    for idx in order:
        r = int(idx % ny)
        c = int(idx // ny)
        if all((r - cr) ** 2 + (c - cc) ** 2 >= r2_min for (cr, cc) in chosen):
            chosen.append((r, c))
            if len(chosen) >= top_k:
                break
    return chosen


def _compute_point_utility_map(
    agent,
    P: np.ndarray,
    coverage: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    reserved_targets: List[List[float]],
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    v5cfg: PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute point-utility map and shared maps (valid, obs_delay, cov_factor, g_nav, coop_pen)."""
    dist_map = np.hypot(X - float(agent.x), Y - float(agent.y))
    obs_delay = dist_map / float(agent.speed) + float(agent.sensingDuration)
    valid = (
        (X >= float(agent.sensorRadius))
        & (X <= float(cfg.Lx) - float(agent.sensorRadius))
        & (Y >= float(agent.sensorRadius))
        & (Y <= float(cfg.Ly) - float(agent.sensorRadius))
        & (obs_delay <= float(agent.batteryRemaining))
    )

    K = np.atleast_2d(np.asarray(agent.sensorKernel, dtype=float))
    ed_map = convolve2d(P, K, mode="same")
    cov_factor = _coverage_factor_map(coverage, cfg)
    g_nav = compute_nav_geometry_factor(
        X, Y, agent, partner_xy, sigma_pos, v5cfg,
        use_gnav=use_gnav, is_cooperative=is_cooperative,
        planner_time_reg_s=float(getattr(cfg, "plannerTimeRegularization", 30.0)),
    )
    coop_pen = _cooperation_penalty_map(X, Y, reserved_targets, cfg)

    denom = obs_delay + float(cfg.plannerTimeRegularization)
    # [REF:R1 Eq. (26)] value-per-time-unit score * coverage revisit * partner repulsion * optional G_nav
    point_u = (ed_map / denom) * cov_factor * coop_pen * g_nav
    point_u[~valid] = 0.0
    return point_u, valid, obs_delay, cov_factor, g_nav, coop_pen


def score_agent_candidates_v5(
    agent,
    P: np.ndarray,
    coverage: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    reserved_targets: List[List[float]],
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    v5cfg: PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
    extra_cells: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[Dict], Dict[str, np.ndarray]]:
    """Score top-K feasible targets for one agent under point-based value-per-time utility.

    Each candidate dict carries both `utility` (including `g_nav`) and `utility_raw` (without `g_nav`).
    """
    point_u, valid, obs_delay, cov_factor, g_nav, coop_pen = _compute_point_utility_map(
        agent, P, coverage, X, Y, cfg, reserved_targets, partner_xy, sigma_pos,
        v5cfg, use_gnav=use_gnav, is_cooperative=is_cooperative,
    )
    maps = {
        "point_u": point_u,
        "valid": valid,
        "obs_delay": obs_delay,
        "cov_factor": cov_factor,
        "g_nav": g_nav,
        "coop_pen": coop_pen,
    }
    if not np.any(valid):
        return [], maps

    top_rc = _select_diverse_top_candidates(point_u, v5cfg.top_k_candidates, v5cfg.nms_radius_cells)

    seen = set(top_rc)
    for rc in (extra_cells or []):
        if rc not in seen and bool(valid[rc[0], rc[1]]):
            top_rc.append(rc)
            seen.add(rc)

    candidates: List[Dict] = []
    for (r, c) in top_rc:
        u_val = float(point_u[r, c]) if bool(valid[r, c]) else 0.0
        if u_val > 0.0:
            g_val = float(g_nav[r, c])
            u_raw = float(u_val / g_val) if g_val > 0.0 else float(u_val)
            candidates.append(
                {
                    "agent": agent.name,
                    "row": r,
                    "col": c,
                    "x": float(X[r, c]),
                    "y": float(Y[r, c]),
                    "utility": float(u_val),
                    "utility_raw": float(u_raw),
                    "obs_delay": float(obs_delay[r, c]),
                }
            )
    candidates.sort(key=lambda d: d["utility"], reverse=True)
    return candidates, maps


def _apply_chosen_target(agent, cand: Dict, cur_search_time: float) -> None:
    """Assign target cell to agent in-place (matching SAR_V6_Bayes_Scaled.accept_planner_target)."""
    agent.targetX = float(cand["x"])
    agent.targetY = float(cand["y"])
    agent.state = "moving"
    if math.hypot(agent.targetX - float(agent.x), agent.targetY - float(agent.y)) <= 1e-12:
        agent.state = "sensing"
        agent.dwellRemaining = float(agent.sensingDuration)
    else:
        agent.dwellRemaining = 0.0
    agent.dwellCheckCount = 0
    agent.dwellExposureSeconds = 0.0
    agent.plannedArrivalTime = float(cur_search_time) + float(cand["obs_delay"])
    agent.lastReplanSearchTime = float(cur_search_time)


def plan_mv_agent_v5(
    agent,
    P: np.ndarray,
    coverage: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    reserved_targets: List[List[float]],
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    cur_search_time: float,
    v5cfg: PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
) -> bool:
    """Assign best target to one idle agent using clean MV [REF:R1 Eqs. (26)-(27)]."""
    if not agent.active or agent.state != "idle":
        return False

    point_u, valid, obs_delay, _, _, _ = _compute_point_utility_map(
        agent, P, coverage, X, Y, cfg, reserved_targets, partner_xy, sigma_pos,
        v5cfg, use_gnav=use_gnav, is_cooperative=is_cooperative,
    )
    if not np.any(valid):
        agent.targetX = np.nan
        agent.targetY = np.nan
        return False
    # Match MATLAB/SAR_V6 column-major tie-breaking via flat argmax on Fortran order
    best_idx_f = int(np.argmax(point_u.ravel(order="F")))
    r, c = np.unravel_index(best_idx_f, point_u.shape, order="F")
    best_u = float(point_u[r, c])
    if best_u <= 0.0:
        agent.targetX = np.nan
        agent.targetY = np.nan
        return False
    _apply_chosen_target(
        agent,
        {"x": float(X[r, c]), "y": float(Y[r, c]), "obs_delay": float(obs_delay[r, c])},
        cur_search_time,
    )
    return True


def maybe_midcourse_replan_mv_v5(
    agent,
    P: np.ndarray,
    coverage: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    reserved_targets: List[List[float]],
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    cur_search_time: float,
    v5cfg: PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
) -> bool:
    """Hysteresis-gated mid-course replanning for MV with STRICTLY identical scoring ruler."""
    if not agent.active or agent.state != "moving":
        return False
    if float(cur_search_time) - float(agent.lastReplanSearchTime) < float(cfg.midcourseReplanInterval):
        return False

    rem_dist = math.hypot(float(agent.targetX) - float(agent.x), float(agent.targetY) - float(agent.y))
    if rem_dist < float(cfg.midcourseReplanMinRemainingDistance):
        agent.lastReplanSearchTime = float(cur_search_time)
        return False

    cur_c = int(np.argmin(np.abs(cfg.x - float(agent.targetX))))
    cur_r = int(np.argmin(np.abs(cfg.y - float(agent.targetY))))

    point_u, valid, obs_delay, _, _, _ = _compute_point_utility_map(
        agent, P, coverage, X, Y, cfg, reserved_targets, partner_xy, sigma_pos,
        v5cfg, use_gnav=use_gnav, is_cooperative=is_cooperative,
    )
    if not np.any(valid):
        agent.lastReplanSearchTime = float(cur_search_time)
        return False
    best_idx_f = int(np.argmax(point_u.ravel(order="F")))
    br, bc = np.unravel_index(best_idx_f, point_u.shape, order="F")
    best_u = float(point_u[br, bc])
    best_x, best_y, best_delay = float(X[br, bc]), float(Y[br, bc]), float(obs_delay[br, bc])
    cur_u = float(point_u[cur_r, cur_c])

    shift = math.hypot(best_x - float(agent.targetX), best_y - float(agent.targetY))
    hyst = float(cfg.midcourseReplanImprovementThreshold)
    min_shift_eff = float(cfg.midcourseReplanMinTargetShift)
    improvement_enough = (best_u > 0.0) if cur_u <= 0.0 else (best_u > cur_u * (1.0 + hyst))
    if improvement_enough and shift >= min_shift_eff:
        _apply_chosen_target(agent, {"x": best_x, "y": best_y, "obs_delay": best_delay}, cur_search_time)
        return True

    agent.lastReplanSearchTime = float(cur_search_time)
    return False


def plan_cmv_joint_v5(
    uav,
    usv,
    P: np.ndarray,
    uav_cov: np.ndarray,
    usv_cov: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    cov_uav: np.ndarray,
    cov_usv: np.ndarray,
    cur_search_time: float,
    v5cfg: PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
) -> Tuple[bool, bool]:
    """Centralized Competitive Maximum Value (CMV) assignment & dynamic reassignment.

    Implements Wen et al. (2026) Section 4.4, Eqs. (28)-(29) and Algorithm B3 [REF:R1]:
      1. Identify eligible agents: any active idle agent, plus (if `cfg.midcourseReplanEnabled`)
         any active moving agent whose replan interval has elapsed and remaining distance >= min.
      2. For each replan-eligible moving agent, apply hysteresis (`utility > cur_u * (1 + hyst)`)
         and minimum target shift BEFORE entering `pool`, and insert its current target into `pool`
         with `keep=True` and score `cur_u` so rejected targets are never reserved and kept targets
         remain protected in `confirmed_pts`.
      3. Sort `pool` globally in descending order of `utility_raw` (without `G_nav`) so UAV's
         `G_nav` multiplier never skews UAV-vs-USV priority, while UAV selects among its own
         non-conflicting candidates by `utility` (including `G_nav`).
      4. If spatial separation excludes every candidate for a competing idle agent, fall back
         to maximizing `utility * _cooperation_penalty_map(..., confirmed_pts, cfg)`.

    Returns:
        (uav_updated, usv_updated): booleans indicating whether each agent's target changed.
    """
    _validate_gnav_guard(use_gnav, is_cooperative)
    d_sep = float(v5cfg.cmv_sep_factor) * float(cfg.overlapPenaltySigma)
    hyst = float(cfg.midcourseReplanImprovementThreshold)
    min_shift = float(cfg.midcourseReplanMinTargetShift)

    def _is_replan_eligible(ag) -> bool:
        if not (ag.active and ag.state == "moving" and bool(cfg.midcourseReplanEnabled)):
            return False
        if float(cur_search_time) - float(ag.lastReplanSearchTime) < float(cfg.midcourseReplanInterval):
            return False
        rem = math.hypot(float(ag.targetX) - float(ag.x), float(ag.targetY) - float(ag.y))
        if rem < float(cfg.midcourseReplanMinRemainingDistance):
            ag.lastReplanSearchTime = float(cur_search_time)
            return False
        return True

    u_idle = bool(uav.active and uav.state == "idle")
    s_idle = bool(usv.active and usv.state == "idle")
    u_replan = _is_replan_eligible(uav)
    s_replan = _is_replan_eligible(usv)

    u_comp = u_idle or u_replan
    s_comp = s_idle or s_replan
    if not (u_comp or s_comp):
        return False, False

    # Fixed targets of any non-competing active partner act as hard exclusion / repulsion
    locked_targets: List[Tuple[str, float, float]] = []
    if not u_comp and uav.active and uav.state != "idle" and not np.isnan(uav.targetX):
        locked_targets.append(("UAV", float(uav.targetX), float(uav.targetY)))
    if not s_comp and usv.active and usv.state != "idle" and not np.isnan(usv.targetX):
        locked_targets.append(("USV", float(usv.targetX), float(usv.targetY)))

    res_for_u = [[x, y] for (nm, x, y) in locked_targets if nm != "UAV"]
    res_for_s = [[x, y] for (nm, x, y) in locked_targets if nm != "USV"]

    pool: List[Dict] = []

    if u_comp:
        extra_u = []
        if u_replan and not np.isnan(uav.targetX):
            cr = int(np.argmin(np.abs(cfg.y - float(uav.targetY))))
            cc = int(np.argmin(np.abs(cfg.x - float(uav.targetX))))
            extra_u.append((cr, cc))
        u_cands, u_maps = score_agent_candidates_v5(
            uav, P, uav_cov, X, Y, cfg, res_for_u, (float(usv.x), float(usv.y)), cov_uav,
            v5cfg, use_gnav=use_gnav, is_cooperative=is_cooperative,
            extra_cells=extra_u,
        )
        if u_replan and extra_u:
            cr, cc = extra_u[0]
            cur_u = float(u_maps["point_u"][cr, cc]) if bool(u_maps["valid"][cr, cc]) else 0.0
            g_cur = float(u_maps["g_nav"][cr, cc])
            cur_u_raw = float(cur_u / g_cur) if g_cur > 0.0 else float(cur_u)
            for cand in u_cands:
                shift = math.hypot(cand["x"] - float(uav.targetX), cand["y"] - float(uav.targetY))
                imp = (cand["utility"] > 0.0) if cur_u <= 0.0 else (cand["utility"] > cur_u * (1.0 + hyst))
                if imp and shift >= min_shift:
                    entry = dict(cand)
                    entry["keep"] = False
                    pool.append(entry)
            pool.append(
                {
                    "agent": "UAV",
                    "row": cr,
                    "col": cc,
                    "x": float(uav.targetX),
                    "y": float(uav.targetY),
                    "utility": float(cur_u),
                    "utility_raw": float(cur_u_raw),
                    "obs_delay": float(u_maps["obs_delay"][cr, cc]),
                    "keep": True,
                }
            )
        else:
            for cand in u_cands:
                entry = dict(cand)
                entry["keep"] = False
                pool.append(entry)

    if s_comp:
        extra_s = []
        if s_replan and not np.isnan(usv.targetX):
            cr = int(np.argmin(np.abs(cfg.y - float(usv.targetY))))
            cc = int(np.argmin(np.abs(cfg.x - float(usv.targetX))))
            extra_s.append((cr, cc))
        s_cands, s_maps = score_agent_candidates_v5(
            usv, P, usv_cov, X, Y, cfg, res_for_s, (float(uav.x), float(uav.y)), cov_usv,
            v5cfg, use_gnav=False, is_cooperative=is_cooperative,
            extra_cells=extra_s,
        )
        if s_replan and extra_s:
            cr, cc = extra_s[0]
            cur_u = float(s_maps["point_u"][cr, cc]) if bool(s_maps["valid"][cr, cc]) else 0.0
            for cand in s_cands:
                shift = math.hypot(cand["x"] - float(usv.targetX), cand["y"] - float(usv.targetY))
                imp = (cand["utility"] > 0.0) if cur_u <= 0.0 else (cand["utility"] > cur_u * (1.0 + hyst))
                if imp and shift >= min_shift:
                    entry = dict(cand)
                    entry["keep"] = False
                    pool.append(entry)
            pool.append(
                {
                    "agent": "USV",
                    "row": cr,
                    "col": cc,
                    "x": float(usv.targetX),
                    "y": float(usv.targetY),
                    "utility": float(cur_u),
                    "utility_raw": float(cur_u),
                    "obs_delay": float(s_maps["obs_delay"][cr, cc]),
                    "keep": True,
                }
            )
        else:
            for cand in s_cands:
                entry = dict(cand)
                entry["keep"] = False
                pool.append(entry)

    # [REF:R1 Algorithm B3, lines 14-20] Global descending sort by utility_raw (without G_nav)
    # so UAV's G_nav multiplier does not skew joint UAV-vs-USV priority.
    pool.sort(key=lambda d: (d["utility_raw"], d["utility"]), reverse=True)
    assigned: Dict[str, Dict] = {}
    confirmed_pts: List[Tuple[float, float]] = [(x, y) for (_, x, y) in locked_targets]

    for item in pool:
        nm = item["agent"]
        if nm in assigned:
            continue
        if any(math.hypot(item["x"] - cx, item["y"] - cy) < d_sep for (cx, cy) in confirmed_pts):
            continue
        if nm == "UAV" and use_gnav:
            # UAV won priority by utility_raw; pick its best non-conflicting candidate by utility (with G_nav).
            best_uav_item = None
            best_uav_u = -1.0
            for cand in pool:
                if cand["agent"] != "UAV":
                    continue
                if any(math.hypot(cand["x"] - cx, cand["y"] - cy) < d_sep for (cx, cy) in confirmed_pts):
                    continue
                if cand["utility"] > best_uav_u:
                    best_uav_u = cand["utility"]
                    best_uav_item = cand
            chosen = best_uav_item if best_uav_item is not None else item
        else:
            chosen = item
        assigned[nm] = chosen
        confirmed_pts.append((chosen["x"], chosen["y"]))
        if len(assigned) == (int(u_comp) + int(s_comp)):
            break

    # Fallback if spatial separation excluded every candidate for one competing idle agent:
    # select the candidate maximizing utility * soft Gaussian repulsion from confirmed_pts.
    for nm, is_idle in (("UAV", u_idle), ("USV", s_idle)):
        if is_idle and nm not in assigned:
            agent_items = [item for item in pool if item["agent"] == nm]
            if agent_items:
                if confirmed_pts:
                    cx_arr = np.array([item["x"] for item in agent_items], dtype=float)
                    cy_arr = np.array([item["y"] for item in agent_items], dtype=float)
                    soft_pen = _cooperation_penalty_map(
                        cx_arr, cy_arr, [[px, py] for (px, py) in confirmed_pts], cfg
                    )
                    best_i = int(np.argmax([item["utility"] * float(soft_pen[i]) for i, item in enumerate(agent_items)]))
                else:
                    best_i = int(np.argmax([item["utility"] for item in agent_items]))
                chosen_fb = agent_items[best_i]
                assigned[nm] = chosen_fb
                confirmed_pts.append((chosen_fb["x"], chosen_fb["y"]))

    u_updated = False
    s_updated = False

    if u_comp:
        if "UAV" in assigned:
            cand = assigned["UAV"]
            if cand.get("keep", False):
                uav.lastReplanSearchTime = float(cur_search_time)
            else:
                _apply_chosen_target(uav, cand, cur_search_time)
                u_updated = True
        elif u_replan:
            uav.lastReplanSearchTime = float(cur_search_time)

    if s_comp:
        if "USV" in assigned:
            cand = assigned["USV"]
            if cand.get("keep", False):
                usv.lastReplanSearchTime = float(cur_search_time)
            else:
                _apply_chosen_target(usv, cand, cur_search_time)
                s_updated = True
        elif s_replan:
            usv.lastReplanSearchTime = float(cur_search_time)

    return u_updated, s_updated
