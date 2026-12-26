#!/usr/bin/env python3
"""usv_beacon.py -- Proposal #4: Active-Beacon USV (Baseline-Shrinking & Broadside-Perpendicular Support).

Decouples cooperative range-only observability from UAV search planning:
  - UAV planner (`MV` / `CMV`): 100% pure V3 covariance-aware search (`use_gnav = False`).
  - USV role (strictly on `filter == "coop"`): cooperative low-drift mobile range beacon
    operating in three physics-derived regimes around the UAV's active search anchor:
      * Regime A (Catch-Up, R_cur > R_char = 750 m): continuous transit toward the closer
        broadside intercept point on the optimal support circle R_opt = 480 m (no distant dwells).
      * Regime B (In-Band Broadside Support, R_safe <= R_cur <= R_char): pure V3 USV search
        restricted to the support annulus [210 m, 750 m], weighted by (1 + 0.5 * |sin(psi)|)
        when UAV precision alpha_0 < 1/sqrt(2) to favor perpendicular-LOS cells.
      * Regime C (Stand-Off, R_cur < R_safe = 210 m): step cleanly out of the 210 m exclusion
        zone into [210 m, 750 m] with the same broadside |sin(psi)| preference.

Physics & Parameter Provenance (Zero Magic Numbers):
  - QUAD_SIGMA_V_MPS = 0.60 m/s   [REF: 01/.../m2_filters.py L55; planners_v5.py L104]
  - USV_SIGMA_V_MPS  = 0.08 m/s   [REF: 01/.../m2_filters.py L68; planners_v5.py L105]
  - uav.speed        = 10.0 m/s   [REF: 01/.../studio_engine.py CONFIG_DEFAULTS["pilot_quad"]["vmax"]]
  - uav.sensorSigma  = 45.0 m     [REF: 01/.../SAR_V6_Bayes_Scaled.py L192]
  - R_char = (v_u / sigma_v) * s_u = (10.0 / 0.60) * 45.0 = 750.0 m   [DERIVED]
  - R_safe = cmv_sep_factor * overlapPenaltySigma = 1.5 * 140.0 = 210.0 m [DERIVED: planners_v5.py L80, L629]
  - R_opt  = 0.5 * (R_safe + R_char) = 480.0 m                        [DERIVED]
  - ALPHA_GATE_ON = 1 / sqrt(2) = 0.707107                            [DERIVED: planners_v5.py L112]
  - BROADSIDE_WEIGHT = 0.5                                            [USER]

Coordinate Frame Convention:
  - All inputs and outputs are in 2D SAR ENU `[x = East, y = North]` [m], matching `planners_v5.py`.
  - ZERO GROUND-TRUTH LEAKAGE: reads ONLY filter estimates (`uav.x/y`, `usv.x/y`, `uav.targetX/Y`, `cov_uav`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

# Integer encoding for 1 Hz / 5 s trace logging
REGIME_OFF: int = 0
REGIME_CATCHUP: int = 1
REGIME_INBAND: int = 2
REGIME_STANDOFF: int = 3

REGIME_NAME_TO_CODE: Dict[str, int] = {
    "off": REGIME_OFF,
    "catchup": REGIME_CATCHUP,
    "inband": REGIME_INBAND,
    "standoff": REGIME_STANDOFF,
}

# Exact physical constants matching planners_v5.py / m2_filters.py
QUAD_SIGMA_V_MPS: float = 0.60                  # [REF: m2_filters.py L55]
ALPHA_GATE_ON: float = 1.0 / math.sqrt(2.0)     # [DERIVED: 3 dB Gaussian bandwidth, planners_v5.py L112]
BROADSIDE_WEIGHT: float = 0.5                   # [USER: perpendicularity preference 1 + 0.5*|sin(psi)|]


@dataclass(frozen=True)
class BeaconRadii:
    """Physics-derived support annulus radii [m] computed directly from agent & planner configs."""

    r_safe_m: float   # 210.0 m = cmv_sep_factor * overlapPenaltySigma [DERIVED]
    r_char_m: float   # 750.0 m = (v_u / sigma_v) * s_u [DERIVED]
    r_opt_m: float    # 480.0 m = 0.5 * (r_safe_m + r_char_m) [DERIVED]


def validate_usv_beacon_guard(use_usv_beacon: bool, is_cooperative: bool) -> None:
    """Enforce physical validity: Active-Beacon USV is ONLY valid on cooperative range-aided filters."""
    if use_usv_beacon and not is_cooperative:
        raise ValueError(
            "Physics violation: Active-Beacon USV is ONLY valid for cooperative range-aided filters "
            "(is_cooperative=True, i.e., filter_key == 'coop')."
        )


def compute_beacon_radii(uav, cfg, v5cfg) -> BeaconRadii:
    """Derive (R_safe, R_char, R_opt) strictly from physical & planner constants (zero magic numbers)."""
    v_u = max(float(getattr(uav, "speed", 10.0)), 0.1)
    s_u = max(float(getattr(uav, "sensorSigma", 45.0)), 1.0)
    r_safe = float(v5cfg.cmv_sep_factor) * float(cfg.overlapPenaltySigma)
    r_char = (v_u / QUAD_SIGMA_V_MPS) * s_u
    if r_char <= r_safe:
        raise ValueError(f"Invalid support annulus: R_char ({r_char:.1f} m) <= R_safe ({r_safe:.1f} m)")
    r_opt = 0.5 * (r_safe + r_char)
    return BeaconRadii(r_safe_m=r_safe, r_char_m=r_char, r_opt_m=r_opt)


def compute_support_anchor_and_heading(
    uav_hat: Tuple[float, float],
    uav_target: Optional[Tuple[float, float]],
) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
    """Return `(p_anchor, d_u_hat)` strictly from UAV filter estimate and active target.

    - When UAV has a valid active target, `p_anchor = 0.5 * (uav_hat + uav_target)` anticipates
      UAV travel and prevents USV zig-zagging.
    - `d_u_hat` is the unit UAV travel vector when `||uav_target - uav_hat|| > 1.0 m`, else `None`.
    """
    ux, uy = float(uav_hat[0]), float(uav_hat[1])
    if uav_target is not None:
        tx, ty = float(uav_target[0]), float(uav_target[1])
        if math.isfinite(tx) and math.isfinite(ty):
            anchor = (0.5 * (ux + tx), 0.5 * (uy + ty))
            dx, dy = tx - ux, ty - uy
            norm = math.hypot(dx, dy)
            d_u = (dx / norm, dy / norm) if norm > 1.0 else None
            return anchor, d_u
    return (ux, uy), None


def classify_beacon_regime(r_cur_m: float, radii: BeaconRadii) -> str:
    """Classify current USV-to-anchor range into {'catchup', 'inband', 'standoff'}."""
    if r_cur_m > radii.r_char_m:
        return "catchup"
    if r_cur_m < radii.r_safe_m:
        return "standoff"
    return "inband"


def _clamp_to_usv_bounds(px: float, py: float, usv, cfg) -> Tuple[float, float]:
    r_s = float(usv.sensorRadius)
    cx = min(max(float(px), r_s), float(cfg.Lx) - r_s)
    cy = min(max(float(py), r_s), float(cfg.Ly) - r_s)
    return cx, cy


def compute_broadside_ring_point(
    usv_hat: Tuple[float, float],
    p_anchor: Tuple[float, float],
    d_u: Optional[Tuple[float, float]],
    radii: BeaconRadii,
    usv,
    cfg,
) -> Tuple[float, float]:
    """Compute target broadside intercept point `p_ring` on the `R_opt` circle around `p_anchor`.

    - If `d_u` is defined, evaluates both perpendicular flank points `p_anchor +/- R_opt * d_u_perp`
      (clamped to valid USV grid bounds) and selects the one closer to `usv_hat`.
    - If `d_u` is undefined (UAV idle/sensing), returns the closest point on the `R_opt` circle
      along the current `p_anchor -> usv_hat` ray (clamped to valid grid bounds).
    """
    ax, ay = p_anchor
    sx, sy = float(usv_hat[0]), float(usv_hat[1])
    r_opt = radii.r_opt_m

    if d_u is not None:
        # Two unit perpendicular (broadside) vectors: (-d_uy, +d_ux) and (+d_uy, -d_ux)
        p_plus = _clamp_to_usv_bounds(ax - r_opt * d_u[1], ay + r_opt * d_u[0], usv, cfg)
        p_minus = _clamp_to_usv_bounds(ax + r_opt * d_u[1], ay - r_opt * d_u[0], usv, cfg)
        d_plus = math.hypot(p_plus[0] - sx, p_plus[1] - sy)
        d_minus = math.hypot(p_minus[0] - sx, p_minus[1] - sy)
        return p_plus if d_plus <= d_minus + 1e-9 else p_minus

    dx, dy = sx - ax, sy - ay
    dist = math.hypot(dx, dy)
    if dist > 1e-6:
        ux, uy = dx / dist, dy / dist
    else:
        ux, uy = 1.0, 0.0
    return _clamp_to_usv_bounds(ax + r_opt * ux, ay + r_opt * uy, usv, cfg)


def _active_uav_target(uav) -> Optional[Tuple[float, float]]:
    if getattr(uav, "state", "idle") != "idle" and (not np.isnan(uav.targetX)) and (not np.isnan(uav.targetY)):
        return (float(uav.targetX), float(uav.targetY))
    return None


def _nearest_valid_cell(
    target_xy: Tuple[float, float],
    X: np.ndarray,
    Y: np.ndarray,
    valid_mask: np.ndarray,
) -> Optional[Tuple[int, int]]:
    """Return `(row, col)` of the valid grid cell closest to `target_xy` (Fortran tie-break)."""
    if not np.any(valid_mask):
        return None
    d2 = (X - float(target_xy[0])) ** 2 + (Y - float(target_xy[1])) ** 2
    d2_masked = np.where(valid_mask, d2, np.inf)
    idx_f = int(np.argmin(d2_masked.ravel(order="F")))
    r, c = np.unravel_index(idx_f, X.shape, order="F")
    if not bool(valid_mask[r, c]):
        return None
    return int(r), int(c)


def plan_usv_beacon_v5(
    usv,
    uav,
    P: np.ndarray,
    usv_cov: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    cov_uav: np.ndarray,
    cov_usv: np.ndarray,
    cur_search_time: float,
    v5cfg,
    pv5_mod,
    cab_mod,
    is_cooperative: bool,
    broadside_weight: float = BROADSIDE_WEIGHT,
) -> Tuple[bool, str, float]:
    """Execute 3-regime Active-Beacon USV planning strictly from estimated states.

    Anti-churn cadence:
      - Acts only when `usv.state == "idle"` OR (`usv.state == "moving"` and
        `cur_search_time - usv.lastReplanSearchTime >= cfg.midcourseReplanInterval`).
      - Never modifies UAV state or UAV target.

    Returns:
        `(updated, regime_name, r_cur_m)` where `updated` is True if `usv.targetX/Y` changed.
    """
    validate_usv_beacon_guard(True, is_cooperative)
    radii = compute_beacon_radii(uav, cfg, v5cfg)

    uav_hat = (float(uav.x), float(uav.y))
    usv_hat = (float(usv.x), float(usv.y))
    uav_tgt = _active_uav_target(uav)
    p_anchor, d_u = compute_support_anchor_and_heading(uav_hat, uav_tgt)
    r_cur_m = math.hypot(usv_hat[0] - p_anchor[0], usv_hat[1] - p_anchor[1])
    regime = classify_beacon_regime(r_cur_m, radii)

    if not usv.active:
        return False, regime, r_cur_m

    is_idle = (usv.state == "idle")
    is_replan_due = (
        usv.state == "moving"
        and bool(cfg.midcourseReplanEnabled)
        and (float(cur_search_time) - float(usv.lastReplanSearchTime) >= float(cfg.midcourseReplanInterval))
    )
    if not (is_idle or is_replan_due):
        return False, regime, r_cur_m

    # Reserved UAV target avoids sensor overlap in baseline USV utility calculation
    res_s: List[List[float]] = [[uav_tgt[0], uav_tgt[1]]] if uav_tgt is not None else []
    point_u, valid, obs_delay, _, _, _ = pv5_mod._compute_point_utility_map(
        usv, P, usv_cov, X, Y, cfg, res_s, uav_hat, cov_usv, v5cfg,
        use_gnav=False, is_cooperative=is_cooperative,
    )
    if not np.any(valid):
        if is_replan_due:
            usv.lastReplanSearchTime = float(cur_search_time)
        return False, regime, r_cur_m

    p_ring = compute_broadside_ring_point(usv_hat, p_anchor, d_u, radii, usv, cfg)
    min_shift = float(cfg.midcourseReplanMinTargetShift)
    hyst = float(cfg.midcourseReplanImprovementThreshold)

    # --- REGIME A: Far-Range Broadside Catch-Up (R_cur > R_char = 750 m) ---
    if regime == "catchup":
        rc = _nearest_valid_cell(p_ring, X, Y, valid)
        if rc is None:
            if is_replan_due:
                usv.lastReplanSearchTime = float(cur_search_time)
            return False, regime, r_cur_m
        br, bc = rc
        bx, by, bdelay = float(X[br, bc]), float(Y[br, bc]), float(obs_delay[br, bc])
        if (not is_idle) and (not np.isnan(usv.targetX)):
            shift = math.hypot(bx - float(usv.targetX), by - float(usv.targetY))
            if shift < min_shift:
                usv.lastReplanSearchTime = float(cur_search_time)
                return False, regime, r_cur_m
        pv5_mod._apply_chosen_target(usv, {"x": bx, "y": by, "obs_delay": bdelay}, cur_search_time)
        return True, regime, r_cur_m

    # --- REGIME B (In-Band Support) & REGIME C (Too-Close Stand-Off) ---
    dist_anchor = np.hypot(X - p_anchor[0], Y - p_anchor[1])
    in_annulus = valid & (dist_anchor >= radii.r_safe_m) & (dist_anchor <= radii.r_char_m)

    # Broadside perpendicularity boost 1 + 0.5 * |sin(psi(c))| when UAV is moving and uncertainty elevated
    alpha0_uav = float(cab_mod.precision_alpha(float(uav.sensorSigma), cov_uav))
    if (d_u is not None) and (alpha0_uav < ALPHA_GATE_ON):
        rx = X - p_anchor[0]
        ry = Y - p_anchor[1]
        dn = np.maximum(dist_anchor, 1e-6)
        abs_sin_psi = np.abs((rx * d_u[1] - ry * d_u[0]) / dn)
        broadside_mult = 1.0 + float(broadside_weight) * abs_sin_psi
    else:
        broadside_mult = np.ones_like(X, dtype=float)

    score_map = np.where(in_annulus, point_u * broadside_mult, 0.0)
    best_idx_f = int(np.argmax(score_map.ravel(order="F")))
    br, bc = np.unravel_index(best_idx_f, score_map.shape, order="F")
    best_score = float(score_map[br, bc])

    if best_score <= 0.0:
        # Fallback to valid cell inside annulus (or globally valid) closest to broadside ring point
        fb_mask = in_annulus if np.any(in_annulus) else valid
        rc = _nearest_valid_cell(p_ring, X, Y, fb_mask)
        if rc is None:
            if is_replan_due:
                usv.lastReplanSearchTime = float(cur_search_time)
            return False, regime, r_cur_m
        br, bc = rc

    bx, by, bdelay = float(X[br, bc]), float(Y[br, bc]), float(obs_delay[br, bc])

    if not is_idle:
        # Mid-course check: if existing target is outside the valid annulus, update immediately
        cur_tx, cur_ty = float(usv.targetX), float(usv.targetY)
        cur_d_anchor = math.hypot(cur_tx - p_anchor[0], cur_ty - p_anchor[1]) if (not np.isnan(cur_tx)) else float("inf")
        cur_in_annulus = (radii.r_safe_m <= cur_d_anchor <= radii.r_char_m)
        shift = math.hypot(bx - cur_tx, by - cur_ty) if (not np.isnan(cur_tx)) else float("inf")

        if cur_in_annulus:
            cur_c = int(np.argmin(np.abs(cfg.x - cur_tx)))
            cur_r = int(np.argmin(np.abs(cfg.y - cur_ty)))
            cur_score = float(score_map[cur_r, cur_c])
            imp = (best_score > 0.0) if cur_score <= 0.0 else (best_score > cur_score * (1.0 + hyst))
            if not (imp and shift >= min_shift):
                usv.lastReplanSearchTime = float(cur_search_time)
                return False, regime, r_cur_m
        else:
            if shift < min_shift:
                usv.lastReplanSearchTime = float(cur_search_time)
                return False, regime, r_cur_m

    pv5_mod._apply_chosen_target(usv, {"x": bx, "y": by, "obs_delay": bdelay}, cur_search_time)
    return True, regime, r_cur_m
