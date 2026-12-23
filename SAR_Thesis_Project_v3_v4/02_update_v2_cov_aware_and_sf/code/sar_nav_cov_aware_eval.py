#!/usr/bin/env python3
"""sar_nav_cov_aware_eval.py -- Paired Method B Evaluation: Standard CE Bayes vs. Covariance-Aware (P-aware) Bayes.

Runs the exact same Monte Carlo seeds, victim trajectories, sensor random draws, and
real 6-DOF/3-DOF navigation error + covariance trajectories under BOTH:
  1. standard   : Blind Certainty-Equivalence (CE) NOT-FOUND Bayes update at p_hat.
  2. cov_aware  : Covariance-Aware NOT-FOUND Bayes update marginalizing over N(p_hat, Sigma_pos).

All original SAR_V6_Bayes_Scaled.py and kalman_lab files remain untouched.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

FILTER_LEVELS = ("oracle", "coop", "purple", "model", "normal")
UPDATE_MODES = ("standard", "cov_aware")


def _build_sar_env(sar, dx: float = 40.0, use_forecast: bool = False, search_min: float = 50.0):
    dy = dx
    x = np.arange(0.0, sar.Lx + dx / 2, dx)
    y = np.arange(0.0, sar.Ly + dy / 2, dy)
    X, Y = np.meshgrid(x, y)
    P0 = np.exp(-0.5 * (((X - sar.x0) ** 2 + (Y - sar.y0) ** 2) / sar.sigma0 ** 2))
    P0 /= P0.sum()

    dep_steps = sar.mround((sar.deploymentDelay - sar.SIM_START) / sar.dt)
    search_dur = float(search_min) * 60.0
    search_steps = sar.mround(search_dur / sar.dt)

    P = sar.incident_time_cdf(sar.SIM_START) * P0
    for k in range(1, dep_steps + 1):
        tprev = sar.SIM_START + (k - 1) * sar.dt
        tcur = sar.SIM_START + k * sar.dt
        P, _ = sar.predict_belief_one_step(
            P, X, Y, tprev, sar.dt, dx, dy, sar.D_parallel, sar.D_perp, sar.Lx, sar.Ly
        )
        inj = sar.incident_time_cdf(tcur) - sar.incident_time_cdf(tprev)
        if inj > 0:
            P = P + inj * P0
    p_arrival = P

    cfg = sar.SimpleNamespace(
        Lx=sar.Lx, Ly=sar.Ly, dx=dx, dy=dy, x=x, y=y, X=X, Y=Y, Nx=len(x), Ny=len(y), dt=sar.dt,
        D_parallel=sar.D_parallel, D_perp=sar.D_perp,
        deploymentDelay=sar.deploymentDelay, deploymentSteps=dep_steps,
        simStart=sar.SIM_START, incidentTimeUncertainty=sar.INCIDENT_TIME_UNCERTAINTY,
        incidentTimeDistribution=sar.INCIDENT_TIME_DISTRIBUTION,
        searchDuration=search_dur, searchSteps=search_steps,
        searchSnapshotMinutes=sar.searchSnapshotMinutes,
        searchSnapshotTimes=sar.searchSnapshotMinutes * 60,
        sensorModel=sar.SENSOR_MODEL,
        uavInitialPosition=sar.uavInitialPosition, uavSpeed=sar.uavSpeed,
        uavPDmax=sar.UAV_PDMAX, uavSensorSigma=sar.UAV_SENSOR_V6[0],
        uavSensorRadius=sar.UAV_SENSOR_V6[1], uavSensingDuration=sar.uavSensingDuration,
        uavEndurance=sar.uavEndurance, uavTransitDetectionEnabled=sar.uavTransitDetectionEnabled,
        uavReferenceExposure=sar.UAV_REFERENCE_EXPOSURE, uavTransitEfficiency=sar.UAV_TRANSIT_EFFICIENCY,
        usvInitialPosition=sar.usvInitialPosition, usvSpeed=sar.usvSpeed,
        usvPDmax=sar.USV_PDMAX, usvSensorSigma=sar.USV_SENSOR_V6[0],
        usvSensorRadius=sar.USV_SENSOR_V6[1], usvSensingDuration=sar.usvSensingDuration,
        usvEndurance=sar.usvEndurance, usvTransitDetectionEnabled=sar.usvTransitDetectionEnabled,
        usvReferenceExposure=sar.USV_REFERENCE_EXPOSURE, usvTransitEfficiency=sar.USV_TRANSIT_EFFICIENCY,
        overlapPenaltyStrength=sar.overlapPenaltyStrength, overlapPenaltySigma=sar.overlapPenaltySigma,
        coveragePenaltyPower=sar.coveragePenaltyPower, revisitFloor=sar.revisitFloor,
        plannerForecastStep=60.0, plannerTimeRegularization=sar.plannerTimeRegularization,
        midcourseReplanEnabled=sar.midcourseReplanEnabled,
        midcourseReplanInterval=sar.midcourseReplanInterval,
        midcourseReplanImprovementThreshold=sar.midcourseReplanImprovementThreshold,
        midcourseReplanMinTargetShift=sar.midcourseReplanMinTargetShift,
        midcourseReplanMinRemainingDistance=sar.midcourseReplanMinRemainingDistance,
        detectionIntegrationSubsteps=sar.detectionIntegrationSubsteps,
        detectionMode=sar.DETECTION_MODE,
        useForecastPlanner=bool(use_forecast),
        quiet=True, makeVideo=False, videoPeriodicFrameSeconds=10.0, videoFrameRate=4, outputDir="/tmp",
    )
    return cfg, p_arrival


def _nav_state_at_time(
    bank_trajs: List[Dict],
    filter_key: str,
    agent_key: str,
    search_t_s: float,
    seed: int,
    off_dur_s: float = 600.0,
    on_dur_s: float = 300.0,
    rotate: bool = False,
) -> Tuple[float, float, np.ndarray]:
    """Return (ex, ey, Sigma_pos_2x2) in ENU at search_t_s under recurring GNSS jamming."""
    zero_cov = np.zeros((2, 2), dtype=float)
    if filter_key == "oracle":
        return 0.0, 0.0, zero_cov

    cycle_s = off_dur_s + on_dur_s
    cycle_idx = int(search_t_s // cycle_s)
    t_in_cycle = search_t_s - cycle_idx * cycle_s
    if t_in_cycle > off_dur_s:
        return 0.0, 0.0, zero_cov

    traj = bank_trajs[(seed - 1 + cycle_idx) % len(bank_trajs)]
    dt_b = float(traj["dt_s"])
    rec = traj[agent_key][filter_key]
    idx = min(int(round(t_in_cycle / dt_b)), len(rec["ex"]) - 1)
    ex0 = float(rec["ex"][idx])
    ey0 = float(rec["ey"][idx])
    cov = np.array(
        [[float(rec["Pxx"][idx]), float(rec["Pxy"][idx])],
         [float(rec["Pxy"][idx]), float(rec["Pyy"][idx])]],
        dtype=float,
    )

    if not rotate:
        return ex0, ey0, cov

    rng = np.random.RandomState(90000 + seed * 31 + cycle_idx * 7)
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return c * ex0 - s * ey0, s * ex0 + c * ey0, rot @ cov @ rot.T


def _grid_idx(val: float, arr: np.ndarray) -> int:
    return int(np.clip(np.argmin(np.abs(arr - val)), 0, len(arr) - 1))


def _victim_nbhd_mass(P: np.ndarray, x_arr: np.ndarray, y_arr: np.ndarray, vx: float, vy: float, half_w: int = 1):
    c = _grid_idx(vx, x_arr)
    r = _grid_idx(vy, y_arr)
    r0, r1 = max(0, r - half_w), min(P.shape[0], r + half_w + 1)
    c0, c1 = max(0, c - half_w), min(P.shape[1], c + half_w + 1)
    return float(P[r0:r1, c0:c1].sum()), (r0, r1, c0, c1)


def _true_transit_pd_map(sar, X, Y, prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, cfg, dt):
    if prev_state != "moving" or not agent.transitDetectionEnabled:
        return np.zeros_like(X)
    ax, ay, tau, sub_dt, eff = sar.sensor_exposure_quadrature(
        prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, dt, 5
    )
    if tau.size == 0:
        return np.zeros_like(X)
    lam = sar.sensor_hazard_rate(agent) * eff
    haz = np.zeros_like(X)
    for j in range(tau.size):
        dmap = np.hypot(X - ax[j], Y - ay[j])
        haz += lam * sub_dt * sar.sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    return -np.expm1(-haz)


def _true_dwell_pd_map(sar, X, Y, cur_tx, cur_ty, agent, cfg):
    dmap = np.hypot(X - cur_tx, Y - cur_ty)
    lam = sar.sensor_hazard_rate(agent)
    w = sar.sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    pd_map = -np.expm1(-(lam * w * agent.dwellExposureSeconds))
    pd_map[dmap > agent.sensorRadius] = 0.0
    return pd_map


def run_paired_scenario(
    sar,
    cab,
    p_arrival,
    cfg,
    truth,
    sensor_random,
    bank_trajs,
    filter_key: str,
    update_mode: str,
    seed: int,
    off_dur_s: float = 600.0,
    on_dur_s: float = 300.0,
    rotate: bool = False,
    cov_kernel: str = "gaussian_convolution",
) -> Dict:
    P = p_arrival.copy()
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt

    uav = sar.create_agent(
        "UAV", cfg.uavInitialPosition, cfg.uavSpeed, cfg.uavPDmax,
        cfg.uavSensorSigma, cfg.uavSensorRadius, cfg.uavSensingDuration,
        cfg.uavEndurance, cfg.uavTransitDetectionEnabled,
        cfg.uavReferenceExposure, cfg.uavTransitEfficiency,
        cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel,
    )
    usv = sar.create_agent(
        "USV", cfg.usvInitialPosition, cfg.usvSpeed, cfg.usvPDmax,
        cfg.usvSensorSigma, cfg.usvSensorRadius, cfg.usvSensingDuration,
        cfg.usvEndurance, cfg.usvTransitDetectionEnabled,
        cfg.usvReferenceExposure, cfg.usvTransitEfficiency,
        cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel,
    )

    believed_cov = np.zeros_like(P)
    true_cov = np.zeros_like(P)

    uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, [], cfg.deploymentDelay, 0.0, "INITIAL PLAN")
    res_t = [[uav.targetX, uav.targetY]] if not np.isnan(uav.targetX) else []
    usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_t, cfg.deploymentDelay, 0.0, "INITIAL PLAN")

    found = False
    found_by = "-"
    found_time_min = float("nan")
    nav_miss_events = 0
    in_miss = {"UAV": False, "USV": False}
    ghost_clear_events = 0
    ghost_cleared_mass = 0.0
    nav_err_uav_hist = []
    nav_err_usv_hist = []
    alpha_uav_hist = []
    alpha_usv_hist = []

    eu0, ey_u0, _ = _nav_state_at_time(bank_trajs, filter_key, "uav", 0.0, seed, off_dur_s, on_dur_s, rotate)
    es0, ey_s0, _ = _nav_state_at_time(bank_trajs, filter_key, "usv", 0.0, seed, off_dur_s, on_dur_s, rotate)
    uav_true_prev = (uav.x - eu0, uav.y - ey_u0)
    usv_true_prev = (usv.x - es0, usv.y - ey_s0)

    final_step = cfg.searchSteps
    for k in range(1, cfg.searchSteps + 1):
        prev_t = (k - 1) * dt
        cur_t = k * dt
        abs_prev_t = cfg.deploymentDelay + prev_t
        abs_cur_t = cfg.deploymentDelay + cur_t

        t_prev_x = truth.x[cfg.deploymentSteps + k - 1]
        t_prev_y = truth.y[cfg.deploymentSteps + k - 1]
        t_cur_x = truth.x[cfg.deploymentSteps + k]
        t_cur_y = truth.y[cfg.deploymentSteps + k]

        P, _ = sar.predict_belief_one_step(
            P, X, Y, abs_prev_t, dt, cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly
        )

        uav_prev_hat = (uav.x, uav.y)
        usv_prev_hat = (usv.x, usv.y)
        uav_prev_st = uav.state
        usv_prev_st = usv.state

        _, uav_sense_now = sar.advance_agent(uav, dt)
        _, usv_sense_now = sar.advance_agent(usv, dt)

        eux, euy, cov_u = _nav_state_at_time(bank_trajs, filter_key, "uav", cur_t, seed, off_dur_s, on_dur_s, rotate)
        esx, esy, cov_s = _nav_state_at_time(bank_trajs, filter_key, "usv", cur_t, seed, off_dur_s, on_dur_s, rotate)
        uav_true = (uav.x - eux, uav.y - euy)
        usv_true = (usv.x - esx, usv.y - esy)
        nav_err_uav_hist.append(math.hypot(eux, euy))
        nav_err_usv_hist.append(math.hypot(esx, esy))

        uav_chk = sar.evaluate_exposure_detection(
            uav_true_prev[0], uav_true_prev[1], uav_true[0], uav_true[1],
            t_prev_x, t_prev_y, t_cur_x, t_cur_y,
            uav, uav_prev_st, sensor_random["UAV"][k - 1], cfg.sensorModel,
            prev_t, dt, cfg.detectionIntegrationSubsteps,
        )
        usv_chk = sar.evaluate_exposure_detection(
            usv_true_prev[0], usv_true_prev[1], usv_true[0], usv_true[1],
            t_prev_x, t_prev_y, t_cur_x, t_cur_y,
            usv, usv_prev_st, sensor_random["USV"][k - 1], cfg.sensorModel,
            prev_t, dt, cfg.detectionIntegrationSubsteps,
        )

        for ag, p_prev_h, p_cur_h, prev_st, real_chk, rng_draw in (
            (uav, uav_prev_hat, (uav.x, uav.y), uav_prev_st, uav_chk, sensor_random["UAV"][k - 1]),
            (usv, usv_prev_hat, (usv.x, usv.y), usv_prev_st, usv_chk, sensor_random["USV"][k - 1]),
        ):
            ideal_chk = sar.evaluate_exposure_detection(
                p_prev_h[0], p_prev_h[1], p_cur_h[0], p_cur_h[1],
                t_prev_x, t_prev_y, t_cur_x, t_cur_y,
                ag, prev_st, rng_draw, cfg.sensorModel,
                prev_t, dt, cfg.detectionIntegrationSubsteps,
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
            found = True
            found_by = "UAV" if use_uav else "USV"
            found_time_min = chosen.searchTime / 60.0
            final_step = k
            break

        # Transit negative updates
        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st, sig_pos, a_hist in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st, cov_u, alpha_uav_hist),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st, cov_s, alpha_usv_hist),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                p_before = P[r0:r1, c0:c1].copy()
                if update_mode == "cov_aware":
                    P, pd_hat, _, alpha = cab.apply_cov_aware_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt, sig_pos, sar,
                        mode=cov_kernel,
                    )
                    a_hist.append(alpha)
                else:
                    P, pd_hat, _ = sar.apply_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt
                    )
                    a_hist.append(1.0)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                pd_true_map = _true_transit_pd_map(sar, X, Y, p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag, prev_st, cfg, dt)
                true_cov = sar.update_coverage(true_cov, pd_true_map)

                d_hat = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
                d_nav = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
                if d_nav > 1e-6 and d_hat <= ag.sensorRadius and chk.distance > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                    ghost_clear_events += 1
                    ghost_cleared_mass += float((p_before * pd_hat[r0:r1, c0:c1]).sum())

        # Scheduled dwell negative updates
        for ag, sense_now, p_cur_t, sig_pos, a_hist in (
            (uav, uav_sense_now, uav_true, cov_u, alpha_uav_hist),
            (usv, usv_sense_now, usv_true, cov_s, alpha_usv_hist),
        ):
            if not sense_now:
                continue
            _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
            p_before = P[r0:r1, c0:c1].copy()
            if update_mode == "cov_aware":
                P, pd_hat, _, _, _, alpha = cab.apply_cov_aware_scheduled_negative_update(
                    P, X, Y, ag, t_cur_x, t_cur_y, cfg, sig_pos, sar,
                    mode=cov_kernel,
                )
                a_hist.append(alpha)
            else:
                P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, t_cur_x, t_cur_y, cfg)
                a_hist.append(1.0)
            ag.searchCount += 1
            believed_cov = sar.update_coverage(believed_cov, pd_hat)
            pd_true_map = _true_dwell_pd_map(sar, X, Y, p_cur_t[0], p_cur_t[1], ag, cfg)
            true_cov = sar.update_coverage(true_cov, pd_true_map)

            d_true = math.hypot(p_cur_t[0] - t_cur_x, p_cur_t[1] - t_cur_y)
            d_hat = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
            d_nav = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
            if d_nav > 1e-6 and d_hat <= ag.sensorRadius and d_true > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                ghost_clear_events += 1
                ghost_cleared_mass += float((p_before * pd_hat[r0:r1, c0:c1]).sum())

            ag.dwellCheckCount = 0
            ag.dwellExposureSeconds = 0.0

        if cfg.midcourseReplanEnabled:
            res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
            sar.maybe_midcourse_replan(uav, P, believed_cov, X, Y, cfg, res_u, abs_cur_t, cur_t)
            res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
            sar.maybe_midcourse_replan(usv, P, believed_cov, X, Y, cfg, res_s, abs_cur_t, cur_t)

        uav.pathX.append(uav.x)
        uav.pathY.append(uav.y)
        usv.pathX.append(usv.x)
        usv.pathY.append(usv.y)

        if uav.state == "idle" and uav.active:
            res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
            uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, res_u, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")
        if usv.state == "idle" and usv.active:
            res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
            usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_s, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")

        uav_true_prev = uav_true
        usv_true_prev = usv_true
        if not uav.active and not usv.active:
            final_step = k
            break

    f_idx = min(cfg.deploymentSteps + final_step, len(truth.x) - 1)
    ftx, fty = float(truth.x[f_idx]), float(truth.y[f_idx])
    p_victim_final, _ = _victim_nbhd_mass(P, x, y, ftx, fty, half_w=1)
    _, (pr, pc) = sar.matlab_max(P)
    peak_to_truth_m = math.hypot(float(x[pc]) - ftx, float(y[pr]) - fty)
    bel_sum = float(believed_cov.sum())
    false_cov_pct = 100.0 * float(np.maximum(believed_cov - true_cov, 0.0).sum()) / max(bel_sum, 1e-9)

    return {
        "seed": seed,
        "filter": filter_key,
        "update_mode": update_mode,
        "found": bool(found),
        "found_by": found_by,
        "tfind_min": None if math.isnan(found_time_min) else round(float(found_time_min), 3),
        "nav_miss_events": int(nav_miss_events),
        "ghost_clear_events": int(ghost_clear_events),
        "ghost_cleared_mass_victim": round(float(ghost_cleared_mass), 6),
        "p_victim_3x3_final": round(float(p_victim_final), 6),
        "peak_to_truth_final_m": round(float(peak_to_truth_m), 1),
        "false_coverage_pct": round(float(false_cov_pct), 2),
        "mean_uav_nav_err_m": round(float(np.mean(nav_err_uav_hist)) if nav_err_uav_hist else 0.0, 1),
        "mean_usv_nav_err_m": round(float(np.mean(nav_err_usv_hist)) if nav_err_usv_hist else 0.0, 1),
        "mean_alpha_uav": round(float(np.mean(alpha_uav_hist)) if alpha_uav_hist else 1.0, 4),
        "mean_alpha_usv": round(float(np.mean(alpha_usv_hist)) if alpha_usv_hist else 1.0, 4),
    }


def _worker_seed(args):
    seed, sar_dir, bank_path, dx, search_min, off_dur_s, on_dur_s, rotate, cov_kernel = args
    for p in (THIS_DIR, sar_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import SAR_V6_Bayes_Scaled as sar
    import cov_aware_bayes as cab

    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False

    global _W_CACHE
    ckey = (bank_path, dx, search_min)
    if "_W_CACHE" not in globals() or _W_CACHE[0] != ckey:
        with open(bank_path, "r", encoding="utf-8") as f:
            _trajs = json.load(f)["trajectories"]
        _W_CACHE = (ckey, _trajs, _build_sar_env(sar, dx=dx, search_min=search_min))
    _, bank_trajs, (cfg, p_arrival) = _W_CACHE
    total_steps = cfg.deploymentSteps + cfg.searchSteps

    fall_t = sar.sample_incident_time(16180 + seed)
    truth = sar.build_truth_trajectory(
        sar.x0 + sar.TRUTH_INITIAL_OFFSET[0], sar.y0 + sar.TRUTH_INITIAL_OFFSET[1],
        total_steps, sar.dt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    srand = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}

    rows = []
    for fk in FILTER_LEVELS:
        for um in UPDATE_MODES:
            rows.append(
                run_paired_scenario(
                    sar, cab, p_arrival, cfg, truth, srand, bank_trajs, fk, um, seed,
                    off_dur_s=off_dur_s, on_dur_s=on_dur_s, rotate=rotate,
                    cov_kernel=cov_kernel,
                )
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired Method B: Standard Bayes vs Covariance-Aware (P-aware) Bayes")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--search-min", type=float, default=10.0, help="Search duration [min] (10 min = exact 600s continuous outage bank, zero teleport)")
    ap.add_argument("--off-min", type=float, default=10.0)
    ap.add_argument("--on-min", type=float, default=5.0)
    ap.add_argument("--rotate", action="store_true", help="Apply isotropic rotation to nav error & covariance")
    ap.add_argument("--cov-kernel", type=str, default="gaussian_convolution", choices=["gaussian_convolution", "sigma_point"])
    ap.add_argument("--sar-dir", type=str, required=True)
    ap.add_argument("--bank", type=str, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-json", type=str, default="cov_aware_comparison_results.json")
    ap.add_argument("--out-csv", type=str, default="cov_aware_comparison_results.csv")
    args = ap.parse_args()

    t0 = time.time()
    tasks = [
        (s, args.sar_dir, args.bank, args.dx, args.search_min, args.off_min * 60.0, args.on_min * 60.0, args.rotate, args.cov_kernel)
        for s in range(args.seed_start, args.seed_start + args.seeds)
    ]
    print(
        f"Running {args.seeds} paired seeds x {len(FILTER_LEVELS)} filters x 2 Bayes modes = "
        f"{args.seeds * len(FILTER_LEVELS) * 2} runs (kernel={args.cov_kernel}, workers={args.workers})...",
        flush=True,
    )

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        for k, s_rows in enumerate(ex.map(_worker_seed, tasks), 1):
            all_rows.extend(s_rows)
            if k % 10 == 0 or k == args.seeds:
                print(f"  Completed {k}/{args.seeds} seeds in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_csv, index=False)

    summary = {}
    for fk in FILTER_LEVELS:
        summary[fk] = {}
        for um in UPDATE_MODES:
            sub = df[(df["filter"] == fk) & (df["update_mode"] == um)]
            found_sub = sub[sub["found"]]
            summary[fk][um] = {
                "N": int(len(sub)),
                "found_count": int(sub["found"].sum()),
                "success_rate_pct": round(float(100.0 * sub["found"].mean()), 1),
                "tfind_penalized_mean_min": round(float(sub["tfind_min"].fillna(args.search_min).mean()), 2),
                "tfind_median_min": None if found_sub.empty else round(float(found_sub["tfind_min"].median()), 2),
                "ghost_clear_events_total": int(sub["ghost_clear_events"].sum()),
                "ghost_cleared_mass_mean": round(float(sub["ghost_cleared_mass_victim"].mean()), 6),
                "false_coverage_mean_pct": round(float(sub["false_coverage_pct"].mean()), 2),
                "p_victim_final_mean": round(float(sub["p_victim_3x3_final"].mean()), 6),
                "peak_to_truth_median_m": round(float(sub["peak_to_truth_final_m"].median()), 1),
                "mean_alpha_uav": round(float(sub["mean_alpha_uav"].mean()), 3),
                "mean_alpha_usv": round(float(sub["mean_alpha_usv"].mean()), 3),
            }

    out_obj = {
        "meta": {
            "seeds": args.seeds,
            "total_runs": len(all_rows),
            "dx_m": args.dx,
            "cov_kernel": args.cov_kernel,
            "search_min": args.search_min,
            "gnss_off_min": args.off_min,
            "gnss_on_min": args.on_min,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "summary": summary,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print("\n=== PAIRED STANDARD vs COVARIANCE-AWARE BAYES SUMMARY ===")
    for fk in FILTER_LEVELS:
        st = summary[fk]["standard"]
        ca = summary[fk]["cov_aware"]
        print(
            f"{fk:7s} | STD: Found={st['found_count']:2d}/{st['N']} ({st['success_rate_pct']:5.1f}%), "
            f"Ghost={st['ghost_clear_events_total']:3d} (m={st['ghost_cleared_mass_mean']:.5f}), "
            f"FalseCov={st['false_coverage_mean_pct']:5.2f}%, Peak={st['peak_to_truth_median_m']:5.1f}m"
        )
        print(
            f"        | COV: Found={ca['found_count']:2d}/{ca['N']} ({ca['success_rate_pct']:5.1f}%), "
            f"Ghost={ca['ghost_clear_events_total']:3d} (m={ca['ghost_cleared_mass_mean']:.5f}), "
            f"FalseCov={ca['false_coverage_mean_pct']:5.2f}%, Peak={ca['peak_to_truth_median_m']:5.1f}m "
            f"[a_uav={ca['mean_alpha_uav']:.3f}, a_usv={ca['mean_alpha_usv']:.3f}]"
        )
    print(f"Saved {args.out_json} and {args.out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
