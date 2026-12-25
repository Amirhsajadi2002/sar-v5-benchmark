#!/usr/bin/env python3
"""closed_loop_exp.py -- Isolated Closed-Loop SAR Runner for Guidance-Layer Active Observability.

Imports read-only physics, filter, V3 update, and planner modules from `01_Project_Code/`.
Strictly enforces:
  - Filter: `coop` ONLY.
  - Planner: `MV` (`mv_v3`, `mv_v3_guide`) and `CMV` (`cmv_v3`, `cmv_v3_guide`) with
    `use_cov_update = True` (V3) and `use_gnav = False` ALWAYS (completely decoupled).
  - Guidance: `ObservabilityQuadWaypointController` installed ONLY on `*_guide` modes.
  - 1 Hz trace logging inside each 5 s SAR step (`5 x E.move(1.0)` — mathematically identical
    to `E.move(5.0)` because `1 / ccfg.rate == 1.0 s`) to enable exact, survivorship-free
    common-prefix navigation error, LOS rotation, and path-length overhead analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

EXP_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(EXP_CODE_DIR, "..", ".."))


def resolve_proj_code_root() -> str:
    """Locate `01_original_and_previous_work/kalman_lab` locally (`01_Project_Code/`) or on GitHub repo root."""
    for cand in (
        os.path.join(WORKSPACE_ROOT, "01_Project_Code"),
        WORKSPACE_ROOT,
        os.path.join(WORKSPACE_ROOT, "SAR_Thesis_Project_v3_v4"),
    ):
        if os.path.isdir(os.path.join(cand, "01_original_and_previous_work", "kalman_lab")):
            return cand
    raise FileNotFoundError(f"Could not locate 01_original_and_previous_work/kalman_lab relative to {WORKSPACE_ROOT}")


PROJ_CODE_ROOT = resolve_proj_code_root()

for _d in (
    EXP_CODE_DIR,
    os.path.join(PROJ_CODE_ROOT, "06_clean_ablation_v5", "code"),
    os.path.join(PROJ_CODE_ROOT, "05_fast_runner_v3_v4", "code"),
    os.path.join(PROJ_CODE_ROOT, "03_update_v3_cov_aware", "code"),
    os.path.join(PROJ_CODE_ROOT, "01_original_and_previous_work", "kalman_lab"),
    os.path.join(PROJ_CODE_ROOT, "01_original_and_previous_work", "sar_search"),
):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import planners_v5 as pv5
import sar_nav_closed_loop_v5 as v5
from observability_guidance import GuidanceConfig, ObservabilityQuadWaypointController


@dataclass(frozen=True)
class ExpModeSpec:
    name: str
    planner_type: str     # "mv" or "cmv"
    use_guidance: bool    # True -> ObservabilityQuadWaypointController; False -> baseline


EXP_MODES: Dict[str, ExpModeSpec] = {
    "mv_v3":        ExpModeSpec("mv_v3",        "mv",  False),
    "mv_v3_guide":  ExpModeSpec("mv_v3_guide",  "mv",  True),
    "cmv_v3":       ExpModeSpec("cmv_v3",       "cmv", False),
    "cmv_v3_guide": ExpModeSpec("cmv_v3_guide", "cmv", True),
}

ALL_EXP_MODES: Tuple[str, ...] = ("mv_v3", "mv_v3_guide", "cmv_v3", "cmv_v3_guide")


def _extract_coop_nav_context_ned(E) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(usv_est_ne, P_pos_ned)` strictly from the UAV's own cooperative filter (`kfo`).

    ZERO ground-truth leakage: uses `kfo.x[kfo.IPP]` (the UAV filter's own partner shadow copy,
    matching `coop_filters._los_unit`) when `partner_ready` is True, else falls back to the
    partner filter's own estimate.
    """
    kfo = E.W.kfo
    p_pos_ned = 0.5 * (kfo.P[:2, :2] + kfo.P[:2, :2].T)
    if getattr(kfo, "partner_ready", False):
        usv_est_ne = np.asarray(kfo.x[kfo.IPP], dtype=float)[:2].copy()
    else:
        pkf = E.partner.W.kfo
        pp = pkf.p if hasattr(pkf, "p") else pkf.x
        usv_est_ne = np.asarray(pp[:2], dtype=float).copy()
    return usv_est_ne, p_pos_ned


def _compute_cumulative_los_rot_deg(los_rad: np.ndarray) -> float:
    """Return total absolute cumulative LOS angular rotation [deg] from a 1 Hz angle trace."""
    if los_rad.size < 2:
        return 0.0
    unwrapped = np.unwrap(los_rad)
    return float(np.degrees(np.sum(np.abs(np.diff(unwrapped)))))


def _compute_path_length_m(xs: np.ndarray, ys: np.ndarray) -> float:
    if xs.size < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))


def run_one_experiment_episode(
    E,
    mode_name: str,
    seed: int,
    sar,
    cab,
    v5cfg: pv5.PlannerV5Config,
    gcfg: GuidanceConfig,
    cfg,
    p_arrival: np.ndarray,
    truth,
    sensor_random: Dict[str, np.ndarray],
    off_min: float,
    on_min: float,
    scenario_name: str,
    trace_out_path: Optional[str] = None,
) -> Dict:
    """Execute one paired closed-loop episode on `filter_key = 'coop'` with 1 Hz trace logging."""
    if mode_name not in EXP_MODES:
        raise ValueError(f"Unknown experiment mode {mode_name!r}; valid: {ALL_EXP_MODES}")
    spec = EXP_MODES[mode_name]
    filter_key = "coop"
    is_cooperative = True

    t_wall0 = time.time()
    v5._configure_steer_mode(E, filter_key)

    # Install Guidance-Layer Active Observability ONLY on `*_guide` modes
    guide_ctrl: Optional[ObservabilityQuadWaypointController] = None
    if spec.use_guidance:
        inner_base = E.W.pilot.c
        guide_ctrl = ObservabilityQuadWaypointController.from_existing(
            inner_base, gcfg=gcfg, guidance_enabled=True
        )
        E.W.pilot.c = guide_ctrl

    uav_hat0 = v5._get_filter_pos_xy(E, filter_key)
    usv_hat0 = v5._get_filter_pos_xy(E.partner, filter_key)
    uav_true_prev = v5._get_true_pos_xy(E)
    usv_true_prev = v5._get_true_pos_xy(E.partner)

    alt0, tilt0 = v5._uav_alt_and_tilt_deg(E)
    uav_min_alt_m = alt0
    uav_max_tilt_deg = tilt0

    P = p_arrival.copy()
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt
    believed_cov = np.zeros_like(P)
    cooldown_s = 2.0 * float(getattr(cfg, "midcourseReplanInterval", 60.0))
    pg_cov = cab.PrecisionGatedCoverage(P.shape, cooldown_s=cooldown_s)
    true_cov = np.zeros_like(P)

    uav = sar.create_agent(
        "UAV", list(uav_hat0), cfg.uavSpeed, cfg.uavPDmax, cfg.uavSensorSigma, cfg.uavSensorRadius,
        cfg.uavSensingDuration, cfg.uavEndurance, cfg.uavTransitDetectionEnabled,
        cfg.uavReferenceExposure, cfg.uavTransitEfficiency, cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel,
    )
    usv = sar.create_agent(
        "USV", list(usv_hat0), cfg.usvSpeed, cfg.usvPDmax, cfg.usvSensorSigma, cfg.usvSensorRadius,
        cfg.usvSensingDuration, cfg.usvEndurance, cfg.usvTransitDetectionEnabled,
        cfg.usvReferenceExposure, cfg.usvTransitEfficiency, cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel,
    )

    cov_uav0 = v5._get_filter_pos_cov(E, filter_key, cab)
    cov_usv0 = v5._get_filter_pos_cov(E.partner, filter_key, cab)

    # Initial assignment at t = 0 (strictly pure V3 search: use_gnav = False ALWAYS)
    if spec.planner_type == "cmv":
        pv5.plan_cmv_joint_v5(
            uav, usv, P, believed_cov, believed_cov, X, Y, cfg,
            cov_uav0, cov_usv0, 0.0, v5cfg,
            use_gnav=False, is_cooperative=is_cooperative,
        )
    else:
        pv5.plan_mv_agent_v5(
            uav, P, believed_cov, X, Y, cfg, [], (usv.x, usv.y), cov_uav0, 0.0, v5cfg,
            use_gnav=False, is_cooperative=is_cooperative,
        )
        res_t = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
        pv5.plan_mv_agent_v5(
            usv, P, believed_cov, X, Y, cfg, res_t, (uav.x, uav.y), cov_usv0, 0.0, v5cfg,
            use_gnav=False, is_cooperative=is_cooperative,
        )
    v5._set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
    v5._set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)
    if guide_ctrl is not None:
        guide_ctrl.notify_new_transit_leg()

    off_s, on_s = float(off_min) * 60.0, float(on_min) * 60.0
    cycle_s = off_s + on_s
    gnss_state = True
    found, found_by, found_time_min = False, "-", float("nan")
    nav_miss_events = ghost_clear_events = 0
    replan_count_uav = replan_count_usv = 0
    in_miss = {"UAV": False, "USV": False}
    ghost_cleared_mass = 0.0
    uav_nav_errs_5s: List[float] = []
    usv_nav_errs_5s: List[float] = []
    alpha_uav_hist: List[float] = []
    alpha_usv_hist: List[float] = []

    # 1 Hz trace buffers (pre-allocated for 3001 seconds: t = 0 .. 3000 s)
    n_sec_max = int(round(cfg.searchDuration)) + 1
    tr_t_s = np.empty(n_sec_max, dtype=np.float32)
    tr_uav_err_m = np.empty(n_sec_max, dtype=np.float32)
    tr_los_rad_true = np.empty(n_sec_max, dtype=np.float64)
    tr_uav_tx = np.empty(n_sec_max, dtype=np.float32)
    tr_uav_ty = np.empty(n_sec_max, dtype=np.float32)
    tr_transit_act = np.zeros(n_sec_max, dtype=np.uint8)
    tr_loiter_act = np.zeros(n_sec_max, dtype=np.uint8)
    tr_sigma_max_m = np.empty(n_sec_max, dtype=np.float32)
    tr_w_unc_v3 = np.empty(n_sec_max, dtype=np.float32)
    tr_g_sigma = np.empty(n_sec_max, dtype=np.float32)
    tr_gnss_on = np.zeros(n_sec_max, dtype=np.uint8)

    # Record t = 0 sample
    tr_idx = 0
    tr_t_s[0] = 0.0
    tr_uav_err_m[0] = math.hypot(uav_hat0[0] - uav_true_prev[0], uav_hat0[1] - uav_true_prev[1])
    tr_los_rad_true[0] = math.atan2(uav_true_prev[1] - usv_true_prev[1], uav_true_prev[0] - usv_true_prev[0])
    tr_uav_tx[0] = uav_true_prev[0]
    tr_uav_ty[0] = uav_true_prev[1]
    tr_sigma_max_m[0] = math.sqrt(max(float(np.linalg.eigvalsh(0.5 * (cov_uav0 + cov_uav0.T))[1]), 0.0))
    tr_w_unc_v3[0] = pv5.uav_outage_loss_gate(uav, cov_uav0, True, True)
    tr_g_sigma[0] = 0.0
    tr_gnss_on[0] = 1
    tr_idx = 1

    n_sub_1hz = int(round(float(dt)))  # 5 x 1.0 s == 5.0 s exact integer match to 1 Hz radio rate
    assert abs(n_sub_1hz - float(dt)) < 1e-9, f"Expected integer dt [s], got {dt}"

    for k in range(1, cfg.searchSteps + 1):
        prev_t, cur_t = (k - 1) * dt, k * dt
        abs_prev_t = cfg.deploymentDelay + prev_t
        want_gnss = (prev_t % cycle_s) >= off_s
        if want_gnss != gnss_state:
            E.set_gnss(want_gnss, who="both")
            gnss_state = want_gnss

        t_prev_x, t_prev_y = truth.x[cfg.deploymentSteps + k - 1], truth.y[cfg.deploymentSteps + k - 1]
        t_cur_x, t_cur_y = truth.x[cfg.deploymentSteps + k], truth.y[cfg.deploymentSteps + k]

        P, _ = sar.predict_belief_one_step(P, X, Y, abs_prev_t, dt, cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly)
        uav_prev_hat, usv_prev_hat = (uav.x, uav.y), (usv.x, usv.y)
        uav_prev_st, usv_prev_st = uav.state, usv.state

        # Advance physics in five 1.0 s radio-aligned chunks (identical to E.move(5.0) for baseline)
        for s_sub in range(1, n_sub_1hz + 1):
            if guide_ctrl is not None:
                usv_ne, p_pos_ned = _extract_coop_nav_context_ned(E)
                guide_ctrl.update_nav_context(usv_ne, p_pos_ned, gnss_on=gnss_state)

            E.move(1.0)

            alt_now, tilt_now = v5._uav_alt_and_tilt_deg(E)
            if alt_now < uav_min_alt_m:
                uav_min_alt_m = alt_now
            if tilt_now > uav_max_tilt_deg:
                uav_max_tilt_deg = tilt_now

            u_h = v5._get_filter_pos_xy(E, filter_key)
            u_t = v5._get_true_pos_xy(E)
            s_t = v5._get_true_pos_xy(E.partner)
            c_u = v5._get_filter_pos_cov(E, filter_key, cab)
            sig_m = math.sqrt(max(float(np.linalg.eigvalsh(0.5 * (c_u + c_u.T))[1]), 0.0))

            tr_t_s[tr_idx] = prev_t + float(s_sub)
            tr_uav_err_m[tr_idx] = math.hypot(u_h[0] - u_t[0], u_h[1] - u_t[1])
            tr_los_rad_true[tr_idx] = math.atan2(u_t[1] - s_t[1], u_t[0] - s_t[0])
            tr_uav_tx[tr_idx] = u_t[0]
            tr_uav_ty[tr_idx] = u_t[1]
            tr_sigma_max_m[tr_idx] = sig_m
            tr_w_unc_v3[tr_idx] = pv5.uav_outage_loss_gate(uav, c_u, True, True)
            tr_gnss_on[tr_idx] = 1 if gnss_state else 0
            if guide_ctrl is not None:
                tr_transit_act[tr_idx] = 1 if guide_ctrl.last_transit_active else 0
                tr_loiter_act[tr_idx] = 1 if guide_ctrl.last_loiter_active else 0
                tr_g_sigma[tr_idx] = float(guide_ctrl.last_g_sigma)
            else:
                tr_g_sigma[tr_idx] = 0.0
            tr_idx += 1

        uav_hat, usv_hat = v5._get_filter_pos_xy(E, filter_key), v5._get_filter_pos_xy(E.partner, filter_key)
        uav_true, usv_true = v5._get_true_pos_xy(E), v5._get_true_pos_xy(E.partner)
        cov_uav = v5._get_filter_pos_cov(E, filter_key, cab)
        cov_usv = v5._get_filter_pos_cov(E.partner, filter_key, cab)
        uav_nav_errs_5s.append(math.hypot(uav_hat[0] - uav_true[0], uav_hat[1] - uav_true[1]))
        usv_nav_errs_5s.append(math.hypot(usv_hat[0] - usv_true[0], usv_hat[1] - usv_true[1]))

        sense_flags = []
        for ag, eng_ag, is_uav, p_hat_now, arr_tol in (
            (uav, E, True, uav_hat, 35.0),
            (usv, E.partner, False, usv_hat, 20.0),
        ):
            ag.x, ag.y = p_hat_now[0], p_hat_now[1]
            ag.batteryRemaining = max(0.0, ag.batteryRemaining - dt)
            ag.lastStepExposureDuration = ag.lastStepMotionDuration = dt
            sense_now = False
            if ag.state == "moving" and not np.isnan(ag.targetX):
                if math.hypot(ag.targetX - ag.x, ag.targetY - ag.y) <= arr_tol:
                    ag.state, ag.dwellRemaining, ag.dwellExposureSeconds = "sensing", ag.sensingDuration, 0.0
                    v5._lock_engine_dwell(eng_ag, ag.targetX, ag.targetY, is_uav=is_uav)
                    if is_uav and guide_ctrl is not None:
                        kfo_v = E.W.kfo.v[:2] if hasattr(E.W.kfo, "v") else None
                        kfo_p = E.W.kfo.p[:2] if hasattr(E.W.kfo, "p") else np.array([ag.y, ag.x], dtype=float)
                        guide_ctrl.notify_enter_dwell(
                            np.array([float(ag.targetY), float(ag.targetX), -50.0], dtype=float),
                            vel_ne=kfo_v,
                            pos_ne=kfo_p,
                        )
            elif ag.state == "sensing":
                exp = min(dt, max(ag.dwellRemaining, 0.0))
                ag.lastStepExposureDuration = exp
                ag.dwellExposureSeconds += exp
                ag.dwellRemaining = max(0.0, ag.dwellRemaining - exp)
                if ag.dwellRemaining <= 1e-12:
                    sense_now, ag.state, ag.targetX, ag.targetY = True, "idle", np.nan, np.nan
                    if is_uav and guide_ctrl is not None:
                        guide_ctrl.notify_new_transit_leg()
                else:
                    v5._lock_engine_dwell(eng_ag, ag.targetX, ag.targetY, is_uav=is_uav)
            sense_flags.append(sense_now)
        uav_sense_now, usv_sense_now = sense_flags

        uav_chk = sar.evaluate_exposure_detection(
            uav_true_prev[0], uav_true_prev[1], uav_true[0], uav_true[1],
            t_prev_x, t_prev_y, t_cur_x, t_cur_y, uav, uav_prev_st,
            sensor_random["UAV"][k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
        )
        usv_chk = sar.evaluate_exposure_detection(
            usv_true_prev[0], usv_true_prev[1], usv_true[0], usv_true[1],
            t_prev_x, t_prev_y, t_cur_x, t_cur_y, usv, usv_prev_st,
            sensor_random["USV"][k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
        )

        for ag, p_prev_h, p_cur_h, prev_st, real_chk, rng_draw in (
            (uav, uav_prev_hat, uav_hat, uav_prev_st, uav_chk, sensor_random["UAV"][k - 1]),
            (usv, usv_prev_hat, usv_hat, usv_prev_st, usv_chk, sensor_random["USV"][k - 1]),
        ):
            ideal_chk = sar.evaluate_exposure_detection(
                p_prev_h[0], p_prev_h[1], p_cur_h[0], p_cur_h[1],
                t_prev_x, t_prev_y, t_cur_x, t_cur_y, ag, prev_st,
                rng_draw, cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
            )
            if ideal_chk.performed and ideal_chk.distance <= ag.sensorRadius and real_chk.distance > ag.sensorRadius:
                if not in_miss[ag.name]:
                    nav_miss_events += 1
                    in_miss[ag.name] = True
            else:
                in_miss[ag.name] = False

        if uav_chk.detected or usv_chk.detected:
            use_uav = (uav_chk.searchTime <= usv_chk.searchTime) if (uav_chk.detected and usv_chk.detected) else uav_chk.detected
            chosen = uav_chk if use_uav else usv_chk
            found, found_by, found_time_min = True, ("UAV" if use_uav else "USV"), chosen.searchTime / 60.0
            # Trim 1 Hz trace cleanly to ceil(searchTime) <= tr_idx
            keep_n = min(tr_idx, max(2, int(math.floor(chosen.searchTime)) + 1))
            tr_idx = keep_n
            break

        # V3 Transit negative updates
        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st, sig_pos, a_hist in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st, cov_uav, alpha_uav_hist),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st, cov_usv, alpha_usv_hist),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = v5._victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                P_bef = P[r0:r1, c0:c1].copy()
                P, pd_hat, pd_nom, _, alpha = cab.apply_v3_transit_negative_update(
                    P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt, sig_pos, sar
                )
                pg_cov.update(pd_nom, alpha, cur_t)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                a_hist.append(alpha)
                pd_tm = v5._true_transit_pd_map(sar, X, Y, p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag, prev_st, cfg, dt)
                true_cov = sar.update_coverage(true_cov, pd_tm)
                d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
                d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
                if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and chk.distance > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                    ghost_clear_events += 1
                    ghost_cleared_mass += float((P_bef * pd_hat[r0:r1, c0:c1]).sum())

        # V3 Scheduled dwell negative updates
        for ag, sense_now, p_cur_t, sig_pos, a_hist in (
            (uav, uav_sense_now, uav_true, cov_uav, alpha_uav_hist),
            (usv, usv_sense_now, usv_true, cov_usv, alpha_usv_hist),
        ):
            if not sense_now:
                continue
            _, (r0, r1, c0, c1) = v5._victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
            P_bef = P[r0:r1, c0:c1].copy()
            P, pd_hat, pd_nom, _, alpha = cab.apply_v3_scheduled_negative_update(
                P, X, Y, ag, cfg, sig_pos, sar
            )
            pg_cov.update(pd_nom, alpha, cur_t)
            believed_cov = sar.update_coverage(believed_cov, pd_hat)
            a_hist.append(alpha)
            ag.searchCount += 1
            pd_dm = v5._true_dwell_pd_map(sar, X, Y, p_cur_t[0], p_cur_t[1], ag, cfg)
            true_cov = sar.update_coverage(true_cov, pd_dm)
            d_true_now = math.hypot(p_cur_t[0] - t_cur_x, p_cur_t[1] - t_cur_y)
            d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
            d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
            if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and d_true_now > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                ghost_clear_events += 1
                ghost_cleared_mass += float((P_bef * pd_hat[r0:r1, c0:c1]).sum())
            ag.dwellExposureSeconds = 0.0

        alpha_uav_now = cab.precision_alpha(uav.sensorSigma, cov_uav)
        alpha_usv_now = cab.precision_alpha(usv.sensorSigma, cov_usv)
        uav_cov_plan = pg_cov.effective_coverage(alpha_uav_now, cur_t)
        usv_cov_plan = pg_cov.effective_coverage(alpha_usv_now, cur_t)

        # Pure V3 planning dispatch (use_gnav = False ALWAYS)
        if spec.planner_type == "cmv":
            u_was_moving = uav.state == "moving"
            s_was_moving = usv.state == "moving"
            u_upd, s_upd = pv5.plan_cmv_joint_v5(
                uav, usv, P, uav_cov_plan, usv_cov_plan, X, Y, cfg,
                cov_uav, cov_usv, cur_t, v5cfg,
                use_gnav=False, is_cooperative=is_cooperative,
            )
            if u_upd:
                if u_was_moving:
                    replan_count_uav += 1
                v5._set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
                if guide_ctrl is not None:
                    guide_ctrl.notify_new_transit_leg()
            if s_upd:
                if s_was_moving:
                    replan_count_usv += 1
                v5._set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)
        else:
            if cfg.midcourseReplanEnabled:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                if pv5.maybe_midcourse_replan_mv_v5(
                    uav, P, uav_cov_plan, X, Y, cfg, res_u, (usv.x, usv.y), cov_uav, cur_t, v5cfg,
                    use_gnav=False, is_cooperative=is_cooperative,
                ):
                    replan_count_uav += 1
                    v5._set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
                    if guide_ctrl is not None:
                        guide_ctrl.notify_new_transit_leg()
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
                if pv5.maybe_midcourse_replan_mv_v5(
                    usv, P, usv_cov_plan, X, Y, cfg, res_s, (uav.x, uav.y), cov_usv, cur_t, v5cfg,
                    use_gnav=False, is_cooperative=is_cooperative,
                ):
                    replan_count_usv += 1
                    v5._set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

            if uav.state == "idle" and uav.active:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                if pv5.plan_mv_agent_v5(
                    uav, P, uav_cov_plan, X, Y, cfg, res_u, (usv.x, usv.y), cov_uav, cur_t, v5cfg,
                    use_gnav=False, is_cooperative=is_cooperative,
                ):
                    v5._set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
                    if guide_ctrl is not None:
                        guide_ctrl.notify_new_transit_leg()

            if usv.state == "idle" and usv.active:
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
                if pv5.plan_mv_agent_v5(
                    usv, P, usv_cov_plan, X, Y, cfg, res_s, (uav.x, uav.y), cov_usv, cur_t, v5cfg,
                    use_gnav=False, is_cooperative=is_cooperative,
                ):
                    v5._set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

        uav_true_prev, usv_true_prev = uav_true, usv_true

    # Slice 1 Hz traces to actual episode length
    t_s_arr = tr_t_s[:tr_idx]
    err_1hz = tr_uav_err_m[:tr_idx]
    los_1hz = tr_los_rad_true[:tr_idx]
    tx_1hz = tr_uav_tx[:tr_idx]
    ty_1hz = tr_uav_ty[:tr_idx]
    tr_act_1hz = tr_transit_act[:tr_idx]
    lo_act_1hz = tr_loiter_act[:tr_idx]
    sig_1hz = tr_sigma_max_m[:tr_idx]
    wv3_1hz = tr_w_unc_v3[:tr_idx]
    gsig_1hz = tr_g_sigma[:tr_idx]
    gnss_1hz = tr_gnss_on[:tr_idx]

    if trace_out_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(trace_out_path)), exist_ok=True)
        np.savez_compressed(
            trace_out_path,
            t_s=t_s_arr,
            uav_err_m=err_1hz,
            los_rad_true=los_1hz,
            uav_true_x=tx_1hz,
            uav_true_y=ty_1hz,
            transit_active=tr_act_1hz,
            loiter_active=lo_act_1hz,
            sigma_max_m=sig_1hz,
            w_unc_v3=wv3_1hz,
            g_sigma=gsig_1hz,
            gnss_on=gnss_1hz,
        )

    bel_sum = float(believed_cov.sum())
    false_cov_pct = 100.0 * float(np.maximum(believed_cov - true_cov, 0.0).sum()) / max(bel_sum, 1e-9)
    n_ticks = max(int(tr_idx - 1), 1)
    transit_active_pct = 100.0 * float(tr_act_1hz[1:].sum()) / n_ticks
    loiter_active_pct = 100.0 * float(lo_act_1hz[1:].sum()) / n_ticks
    t_end_s = float(t_s_arr[-1])

    return {
        "scenario": str(scenario_name),
        "seed": int(seed),
        "filter": filter_key,
        "mode": mode_name,
        "planner_type": spec.planner_type,
        "use_guidance": bool(spec.use_guidance),
        "use_gnav": False,
        "off_min": float(off_min),
        "on_min": float(on_min),
        "found": bool(found),
        "found_by": found_by,
        "tfind_min": round(found_time_min, 3) if found else None,
        "t_end_s": round(t_end_s, 3),
        "mean_uav_nav_err_m": round(float(np.mean(uav_nav_errs_5s)), 3) if uav_nav_errs_5s else 0.0,
        "max_uav_nav_err_m": round(float(np.max(uav_nav_errs_5s)), 3) if uav_nav_errs_5s else 0.0,
        "mean_uav_err_1hz_m": round(float(np.mean(err_1hz[1:])), 3) if err_1hz.size > 1 else 0.0,
        "max_uav_err_1hz_m": round(float(np.max(err_1hz[1:])), 3) if err_1hz.size > 1 else 0.0,
        "mean_usv_nav_err_m": round(float(np.mean(usv_nav_errs_5s)), 3) if usv_nav_errs_5s else 0.0,
        "mean_alpha_uav": round(float(np.mean(alpha_uav_hist)), 4) if alpha_uav_hist else 1.0,
        "mean_alpha_usv": round(float(np.mean(alpha_usv_hist)), 4) if alpha_usv_hist else 1.0,
        "nav_miss_events": int(nav_miss_events),
        "ghost_clear_events": int(ghost_clear_events),
        "ghost_cleared_mass": round(float(ghost_cleared_mass), 6),
        "false_cov_pct": round(float(false_cov_pct), 2),
        "uav_dwells": int(uav.searchCount),
        "usv_dwells": int(usv.searchCount),
        "replan_count_uav": int(replan_count_uav),
        "replan_count_usv": int(replan_count_usv),
        "transit_active_pct": round(float(transit_active_pct), 2),
        "loiter_active_pct": round(float(loiter_active_pct), 2),
        "cum_los_rot_deg": round(_compute_cumulative_los_rot_deg(los_1hz), 2),
        "uav_path_len_m": round(_compute_path_length_m(tx_1hz, ty_1hz), 2),
        "uav_min_alt_m": round(float(uav_min_alt_m), 3),
        "uav_max_tilt_deg": round(float(uav_max_tilt_deg), 2),
        "uav_crashed": bool(uav_min_alt_m <= 1.0),
        "trace_file": os.path.basename(trace_out_path) if trace_out_path else "",
        "wall_s": round(time.time() - t_wall0, 2),
    }
