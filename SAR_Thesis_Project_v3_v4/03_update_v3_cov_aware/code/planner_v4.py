#!/usr/bin/env python3
"""planner_v4.py -- Smart Maritime SAR Planner (V4) on top of V3 Belief Updates.

Implements the four core priorities from SAR_V4_Optimization_Roadmap_fa.md:
  1. Navigation-Geometry Coupling (G_nav):
     When UAV position uncertainty sigma_pos = sqrt(tr(Sigma_pos)) grows during
     GNSS-OFF, favors candidate headings with higher |sin(theta)| relative to
     the UAV-USV range vector so cooperative range updates shrink Sigma_pos.
     Strictly 1.0 when Sigma_pos == 0 (Oracle).
  2. Path-Integrated Utility (U_path):
     Evaluates top spatially-diverse candidates using expected detection accrued
     along the transit path (midpoint samples) plus destination expected detection,
     divided by effective travel time + dwell + time regularization.
  3. Competitive Maximum Value Allocation (CMV) [REF:R3]:
     Jointly ranks UAV and USV candidates in a single competitive list and assigns
     spatially separated targets simultaneously (removing fixed UAV-first bias),
     with hysteresis on mid-course replanning (from cfg.midcourseReplanImprovementThreshold).
  4. Turn-Angle Travel Time Penalty [REF:R4 Eq. (5)]:
     T_eff(x, y) = (1 + c_turn * (1 - cos(dpsi)) / 2) * d(x, y) / v_k
     Penalizes sharp heading reversals for smoother, faster search trajectories.

Coordinate Frame & Units:
  - Positions (X, Y), distances, radii: ENU [m].
  - Speeds: [m/s]; times: [s]; headings: [rad] CCW from +East.

References:
  - [R1] Bourgault, Furukawa & Durrant-Whyte (2003), Field and Service Robotics.
  - [R3] Wen et al. (2026), Expert Systems With Applications, 325, 132699 (CMV).
  - [R4] Larsen et al. (2025), Engineering Optimization, 57(11), 3521-3540, Eq. (5).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import convolve2d


@dataclass(frozen=True)
class PlannerV4Config:
    """Configuration for V4 Smart Planner (all units SI; see PARAMETERS.md).

    Every numerical value carries its explicit provenance in PARAMETERS.md:
      - beta_nav, c_turn_uav, c_turn_usv: [USER] SAR_V4_Optimization_Roadmap_fa.md
      - sigma_low_ratio, sigma_high_ratio: [DERIVED] relative to uavSensorSigma
        (0.25*s -> alpha~0.94; 1.0*s -> alpha=0.50 for isotropic Sigma_pos)
      - top_k_candidates, path_midpoints: [USER] SAR_V4_Optimization_Roadmap_fa.md
        (20-30 candidates, 5-8 midpoints)
    """

    beta_nav: float = 0.45              # [USER] roadmap Sec. 1 (range 0.3-0.8)
    sigma_low_ratio: float = 0.25       # [DERIVED] fraction of agent.sensorSigma
    sigma_high_ratio: float = 1.00      # [DERIVED] fraction of agent.sensorSigma
    top_k_candidates: int = 24          # [USER] roadmap Sec. 2 (range 20-30)
    path_midpoints: int = 6             # [USER] roadmap Sec. 2 (range 5-8)
    nms_radius_cells: float = 1.5       # [DERIVED] > sqrt(2) cells for 8-neighbor NMS
    cmv_sep_factor: float = 1.5         # [DERIVED] multiplier on cfg.overlapPenaltySigma
    c_turn_uav: float = 0.35            # [USER] roadmap Sec. 4 [REF:R4 Eq. (5)] (0.3-0.6)
    c_turn_usv: float = 0.80            # [USER] roadmap Sec. 4 [REF:R4 Eq. (5)] (0.8-1.2)

    def __post_init__(self) -> None:
        if not (self.beta_nav >= 0.0 and math.isfinite(self.beta_nav)):
            raise ValueError(f"beta_nav must be finite and >= 0, got {self.beta_nav!r}")
        if not (0.0 <= self.sigma_low_ratio < self.sigma_high_ratio):
            raise ValueError("Require 0 <= sigma_low_ratio < sigma_high_ratio")
        if self.top_k_candidates < 1 or self.path_midpoints < 1:
            raise ValueError("top_k_candidates and path_midpoints must be >= 1")
        if not (self.c_turn_uav >= 0.0 and self.c_turn_usv >= 0.0):
            raise ValueError("Turn penalties c_turn_uav and c_turn_usv must be >= 0")


def _agent_heading_rad(agent, heading_cache: Dict[str, float]) -> Optional[float]:
    """Return current heading [rad] in ENU frame, or None if unavailable."""
    if agent.name in heading_cache and math.isfinite(heading_cache[agent.name]):
        return heading_cache[agent.name]
    if not (math.isnan(agent.targetX) or math.isnan(agent.targetY)):
        dx = float(agent.targetX - agent.x)
        dy = float(agent.targetY - agent.y)
        if math.hypot(dx, dy) > 1e-6:
            return math.atan2(dy, dx)
    return None


def _compute_nav_geometry_factor(
    X: np.ndarray,
    Y: np.ndarray,
    agent,
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    v4cfg: PlannerV4Config,
) -> np.ndarray:
    """Priority 1: G_nav = 1 + beta_nav * w_unc * |sin(theta)| for UAV during GNSS-OFF."""
    if agent.name != "UAV" or partner_xy is None or sigma_pos is None:
        return np.ones_like(X, dtype=float)
    tr_cov = float(max(0.0, sigma_pos[0, 0] + sigma_pos[1, 1]))
    sig_pos = math.sqrt(tr_cov)
    sig_low = v4cfg.sigma_low_ratio * float(agent.sensorSigma)
    sig_high = v4cfg.sigma_high_ratio * float(agent.sensorSigma)
    if sig_pos <= sig_low:
        return np.ones_like(X, dtype=float)
    w_unc = min(1.0, max(0.0, (sig_pos - sig_low) / max(sig_high - sig_low, 1e-6)))

    rx = float(agent.x - partner_xy[0])
    ry = float(agent.y - partner_xy[1])
    r_norm = math.hypot(rx, ry)
    if r_norm < 1e-3:
        return np.ones_like(X, dtype=float)

    dx = X - float(agent.x)
    dy = Y - float(agent.y)
    d_norm = np.hypot(dx, dy)
    # |sin(theta)| = |r x d| / (|r| |d|)
    sin_theta = np.where(d_norm > 1e-3, np.abs(rx * dy - ry * dx) / (r_norm * np.maximum(d_norm, 1e-3)), 0.0)
    return 1.0 + v4cfg.beta_nav * w_unc * sin_theta


def _compute_effective_travel_time(
    X: np.ndarray,
    Y: np.ndarray,
    agent,
    heading_rad: Optional[float],
    v4cfg: PlannerV4Config,
) -> Tuple[np.ndarray, np.ndarray]:
    """Priority 4: Turn-angle penalized travel time T_eff [s] [REF:R4 Eq. (5)]."""
    dx = X - float(agent.x)
    dy = Y - float(agent.y)
    dist = np.hypot(dx, dy)
    base_t = dist / float(agent.speed)
    if heading_rad is None:
        return dist, base_t
    c_turn = v4cfg.c_turn_uav if agent.name == "UAV" else v4cfg.c_turn_usv
    bearing = np.arctan2(dy, dx)
    dpsi = bearing - float(heading_rad)
    turn_mult = 1.0 + c_turn * 0.5 * (1.0 - np.cos(dpsi))
    turn_mult = np.where(dist > 1e-3, turn_mult, 1.0)
    return dist, base_t * turn_mult


def _select_diverse_top_candidates(
    score_map: np.ndarray,
    top_k: int,
    nms_radius_cells: float,
) -> List[Tuple[int, int]]:
    """Select up to top_k spatially separated (row, col) cells via greedy NMS."""
    flat = score_map.ravel()
    pos_idx = np.flatnonzero(flat > 0.0)
    if pos_idx.size == 0:
        return []
    k_pool = min(pos_idx.size, max(top_k * 25, 250))
    if pos_idx.size > k_pool:
        part = np.argpartition(flat[pos_idx], -k_pool)[-k_pool:]
        pool = pos_idx[part]
    else:
        pool = pos_idx
    order = pool[np.argsort(flat[pool])[::-1]]

    ny, nx = score_map.shape
    r2_min = float(nms_radius_cells) ** 2
    chosen: List[Tuple[int, int]] = []
    for flat_i in order:
        r = int(flat_i // nx)
        c = int(flat_i % nx)
        if all((r - cr) ** 2 + (c - cc) ** 2 >= r2_min for (cr, cc) in chosen):
            chosen.append((r, c))
            if len(chosen) >= top_k:
                break
    return chosen


def score_agent_candidates_v4(
    agent,
    P: np.ndarray,
    coverage: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    reserved_targets: List[List[float]],
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    heading_rad: Optional[float],
    v4cfg: PlannerV4Config,
) -> List[Dict]:
    """Compute Priority 1+2+4 path-integrated candidate list for one agent."""
    dist_map, t_eff = _compute_effective_travel_time(X, Y, agent, heading_rad, v4cfg)
    obs_delay = t_eff + float(agent.sensingDuration)

    valid = (
        (X >= agent.sensorRadius)
        & (X <= cfg.Lx - agent.sensorRadius)
        & (Y >= agent.sensorRadius)
        & (Y <= cfg.Ly - agent.sensorRadius)
        & (obs_delay <= agent.batteryRemaining)
    )
    if not np.any(valid):
        return []

    K = np.atleast_2d(np.asarray(agent.sensorKernel, dtype=float))
    ed_map = convolve2d(P, K, mode="same")

    cov_factor = cfg.revisitFloor + (1.0 - cfg.revisitFloor) * (1.0 - np.clip(coverage, 0.0, 1.0)) ** cfg.coveragePenaltyPower
    g_nav = _compute_nav_geometry_factor(X, Y, agent, partner_xy, sigma_pos, v4cfg)

    coop_pen = np.ones_like(P, dtype=float)
    for rx, ry in (reserved_targets or []):
        d_res = np.hypot(X - rx, Y - ry)
        coop_pen *= 1.0 - cfg.overlapPenaltyStrength * np.exp(-0.5 * (d_res / cfg.overlapPenaltySigma) ** 2)

    base_score = (ed_map / (obs_delay + float(cfg.plannerTimeRegularization))) * cov_factor * g_nav * coop_pen
    base_score[~valid] = 0.0

    top_rc = _select_diverse_top_candidates(base_score, v4cfg.top_k_candidates, v4cfg.nms_radius_cells)
    if not top_rc:
        return []

    M = max(1, int(v4cfg.path_midpoints))
    fracs = np.linspace(1.0 / (M + 1), M / (M + 1), M)
    ny, nx = P.shape
    dx_g, dy_g = float(cfg.dx), float(cfg.dy)
    transit_eff = float(getattr(agent, "transitEfficiency", 0.5)) if getattr(agent, "transitDetectionEnabled", True) else 0.0

    candidates: List[Dict] = []
    for (r, c) in top_rc:
        tx = float(X[r, c])
        ty = float(Y[r, c])
        d_c = float(dist_map[r, c])
        ed_dest = float(ed_map[r, c]) * float(cov_factor[r, c])

        ed_path_mid = 0.0
        if transit_eff > 0.0 and d_c > float(agent.sensorRadius):
            seg_len = d_c / float(M + 1)
            w_seg = transit_eff * min(1.0, seg_len / max(2.0 * float(agent.sensorRadius), 1.0))
            seen_cells = {(r, c)}
            for f in fracs:
                mx = float(agent.x) + f * (tx - float(agent.x))
                my = float(agent.y) + f * (ty - float(agent.y))
                mc = int(np.clip(round(mx / dx_g), 0, nx - 1))
                mr = int(np.clip(round(my / dy_g), 0, ny - 1))
                if (mr, mc) not in seen_cells:
                    seen_cells.add((mr, mc))
                    ed_path_mid += w_seg * float(ed_map[mr, mc]) * float(cov_factor[mr, mc])

        u_path = (
            (ed_dest + ed_path_mid)
            / (float(obs_delay[r, c]) + float(cfg.plannerTimeRegularization))
            * float(g_nav[r, c])
            * float(coop_pen[r, c])
        )
        candidates.append(
            {
                "agent": agent.name,
                "row": r,
                "col": c,
                "x": tx,
                "y": ty,
                "u_path": float(u_path),
                "obs_delay": float(obs_delay[r, c]),
                "ed_dest": float(ed_map[r, c]),
            }
        )

    candidates.sort(key=lambda d: d["u_path"], reverse=True)
    return candidates


def _apply_chosen_target(agent, chosen: Dict, cur_search_time: float) -> None:
    """Assign target to agent cleanly."""
    agent.targetX = float(chosen["x"])
    agent.targetY = float(chosen["y"])
    agent.state = "moving"
    if math.hypot(agent.targetX - agent.x, agent.targetY - agent.y) <= 1e-12:
        agent.state = "sensing"
        agent.dwellRemaining = agent.sensingDuration
        agent.dwellExposureSeconds = 0.0
        agent.dwellCheckCount = 0
    agent.lastReplanSearchTime = float(cur_search_time)


def plan_joint_cmv_v4(
    uav,
    usv,
    P: np.ndarray,
    uav_cov: np.ndarray,
    usv_cov: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    cov_uav: Optional[np.ndarray],
    cov_usv: Optional[np.ndarray],
    heading_cache: Dict[str, float],
    cur_search_time: float,
    v4cfg: PlannerV4Config,
) -> Tuple[bool, bool]:
    """Priority 3 (CMV) [REF:R3]: Jointly allocate targets to idle UAV & USV."""
    need_uav = bool(uav.active and uav.state == "idle")
    need_usv = bool(usv.active and usv.state == "idle")
    if not need_uav and not need_usv:
        return False, False

    uav_assigned = False
    usv_assigned = False

    if need_uav and need_usv:
        cands_u = score_agent_candidates_v4(
            uav, P, uav_cov, X, Y, cfg, [], (usv.x, usv.y), cov_uav, _agent_heading_rad(uav, heading_cache), v4cfg
        )
        cands_s = score_agent_candidates_v4(
            usv, P, usv_cov, X, Y, cfg, [], (uav.x, uav.y), cov_usv, _agent_heading_rad(usv, heading_cache), v4cfg
        )
        merged = sorted(cands_u + cands_s, key=lambda d: d["u_path"], reverse=True)
        r_sep = float(v4cfg.cmv_sep_factor) * float(cfg.overlapPenaltySigma)
        assigned: Dict[str, Dict] = {}
        for item in merged:
            ag_name = item["agent"]
            if ag_name in assigned:
                continue
            too_close = any(
                math.hypot(item["x"] - prev["x"], item["y"] - prev["y"]) < r_sep
                for prev in assigned.values()
            )
            if not too_close:
                assigned[ag_name] = item
                if len(assigned) == 2:
                    break
        if "UAV" not in assigned and cands_u:
            assigned["UAV"] = cands_u[0]
        if "USV" not in assigned and cands_s:
            assigned["USV"] = cands_s[0]

        if "UAV" in assigned:
            _apply_chosen_target(uav, assigned["UAV"], cur_search_time)
            uav_assigned = True
        if "USV" in assigned:
            _apply_chosen_target(usv, assigned["USV"], cur_search_time)
            usv_assigned = True
        return uav_assigned, usv_assigned

    if need_uav:
        res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
        cands_u = score_agent_candidates_v4(
            uav, P, uav_cov, X, Y, cfg, res_u, (usv.x, usv.y), cov_uav, _agent_heading_rad(uav, heading_cache), v4cfg
        )
        if cands_u:
            _apply_chosen_target(uav, cands_u[0], cur_search_time)
            uav_assigned = True
    if need_usv:
        res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
        cands_s = score_agent_candidates_v4(
            usv, P, usv_cov, X, Y, cfg, res_s, (uav.x, uav.y), cov_usv, _agent_heading_rad(usv, heading_cache), v4cfg
        )
        if cands_s:
            _apply_chosen_target(usv, cands_s[0], cur_search_time)
            usv_assigned = True
    return uav_assigned, usv_assigned


def maybe_midcourse_replan_v4(
    agent,
    P: np.ndarray,
    coverage: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cfg,
    reserved_targets: List[List[float]],
    partner_xy: Optional[Tuple[float, float]],
    sigma_pos: Optional[np.ndarray],
    heading_cache: Dict[str, float],
    cur_search_time: float,
    v4cfg: PlannerV4Config,
) -> bool:
    """Mid-course replanning with V4 path-utility and cfg hysteresis threshold."""
    if not agent.active or agent.state != "moving":
        return False
    if cur_search_time - agent.lastReplanSearchTime < cfg.midcourseReplanInterval:
        return False
    if np.isnan(agent.targetX) or np.isnan(agent.targetY):
        return False
    rem_dist = math.hypot(agent.targetX - agent.x, agent.targetY - agent.y)
    if rem_dist < cfg.midcourseReplanMinRemainingDistance:
        agent.lastReplanSearchTime = float(cur_search_time)
        return False

    cands = score_agent_candidates_v4(
        agent, P, coverage, X, Y, cfg, reserved_targets, partner_xy, sigma_pos,
        _agent_heading_rad(agent, heading_cache), v4cfg
    )
    if not cands:
        agent.lastReplanSearchTime = float(cur_search_time)
        return False

    best = cands[0]
    shift = math.hypot(best["x"] - agent.targetX, best["y"] - agent.targetY)
    if shift < cfg.midcourseReplanMinTargetShift:
        agent.lastReplanSearchTime = float(cur_search_time)
        return False

    cur_c = int(np.argmin(np.abs(cfg.x - agent.targetX)))
    cur_r = int(np.argmin(np.abs(cfg.y - agent.targetY)))
    cur_u = 0.0
    for c_item in cands:
        if c_item["row"] == cur_r and c_item["col"] == cur_c:
            cur_u = c_item["u_path"]
            break
    if cur_u <= 0.0:
        K = np.atleast_2d(np.asarray(agent.sensorKernel, dtype=float))
        ed_map = convolve2d(P, K, mode="same")
        cov_f = cfg.revisitFloor + (1.0 - cfg.revisitFloor) * (1.0 - np.clip(coverage[cur_r, cur_c], 0.0, 1.0)) ** cfg.coveragePenaltyPower
        cur_u = float(ed_map[cur_r, cur_c] * cov_f) / (rem_dist / float(agent.speed) + float(agent.sensingDuration) + float(cfg.plannerTimeRegularization))

    hyst = float(getattr(cfg, "midcourseReplanImprovementThreshold", 0.15))
    if best["u_path"] > cur_u * (1.0 + hyst):
        _apply_chosen_target(agent, best, cur_search_time)
        return True

    agent.lastReplanSearchTime = float(cur_search_time)
    return False
