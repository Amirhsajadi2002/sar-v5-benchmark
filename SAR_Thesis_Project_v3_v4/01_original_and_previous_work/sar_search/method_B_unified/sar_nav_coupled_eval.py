#!/usr/bin/env python3
"""sar_nav_coupled_eval.py -- Non-destructive coupled SAR-Navigation evaluation (Method B).

Evaluates 5 navigation filter levels inside the unmodified Bayesian maritime SAR search
planner (SAR_V6_Bayes_Scaled.py) using Certainty-Equivalence coupling:
  - Planner, motion, coverage, and NOT-FOUND Bayes updates operate blindly on p_hat.
  - Physical victim detection (evaluate_exposure_detection) operates strictly on
    p_true = p_hat - e(t), where e(t) is a real 6-DOF GNSS-outage error trajectory
    extracted directly from wind-scaled studio_engine.py.

Tracks 5 thesis-grade diagnostic metric families across N Monte Carlo seeds (default: 50):
  1. Mission Success Rate & Detection Time (Tfind)
  2. Navigation-Induced Missed Opportunities (planner hits victim with p_hat, p_true misses)
  3. Ghost Clearing / Belief Map Corruption (NOT-FOUND falsely erases victim probability)
  4. Final Belief Alignment with Hidden Truth (P_3x3(truth) & Peak-to-Truth distance)
  5. False Coverage (%) & Path Effort (believed vs. true coverage map)

Original SAR_V6_Bayes_Scaled.py and all kalman_lab files remain strictly untouched.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

FILTER_LEVELS = ("oracle", "coop", "purple", "model", "normal")
FILTER_LABELS = {
    "oracle": "Oracle (Zero Nav Error)",
    "coop":   "Full Coop v14 (Wind-Scaled)",
    "purple": "Purple (Model + Wind/Current)",
    "model":  "Model-Only (No Flow)",
    "normal": "Normal INS (IMU Only)",
}


def _build_sar_env(sar, dx=40.0, use_forecast=False):
    """Build exact 5 km x 5 km SAR grid, cfg, and deterministic pre-arrival belief Parrival."""
    dy = dx
    x = np.arange(0.0, sar.Lx + dx / 2, dx)
    y = np.arange(0.0, sar.Ly + dy / 2, dy)
    X, Y = np.meshgrid(x, y)
    P0 = np.exp(-0.5 * (((X - sar.x0) ** 2 + (Y - sar.y0) ** 2) / sar.sigma0 ** 2))
    P0 /= P0.sum()

    depSteps = sar.mround((sar.deploymentDelay - sar.SIM_START) / sar.dt)
    searchSteps = sar.mround(sar.searchDuration / sar.dt)

    P = sar.incident_time_cdf(sar.SIM_START) * P0
    for k in range(1, depSteps + 1):
        tprev = sar.SIM_START + (k - 1) * sar.dt
        tcur = sar.SIM_START + k * sar.dt
        P, _ = sar.predict_belief_one_step(
            P, X, Y, tprev, sar.dt, dx, dy, sar.D_parallel, sar.D_perp, sar.Lx, sar.Ly
        )
        inj = sar.incident_time_cdf(tcur) - sar.incident_time_cdf(tprev)
        if inj > 0:
            P = P + inj * P0
    Parrival = P

    cfg = sar.SimpleNamespace(
        Lx=sar.Lx, Ly=sar.Ly, dx=dx, dy=dy, x=x, y=y, X=X, Y=Y, Nx=len(x), Ny=len(y), dt=sar.dt,
        D_parallel=sar.D_parallel, D_perp=sar.D_perp,
        deploymentDelay=sar.deploymentDelay, deploymentSteps=depSteps,
        simStart=sar.SIM_START, incidentTimeUncertainty=sar.INCIDENT_TIME_UNCERTAINTY,
        incidentTimeDistribution=sar.INCIDENT_TIME_DISTRIBUTION,
        searchDuration=sar.searchDuration, searchSteps=searchSteps,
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
    return cfg, Parrival


def _nav_error_at_time(bank_trajs, filter_key, agent_key, search_t_s, seed,
                       off_dur_s=600.0, on_dur_s=300.0, rotate=True):
    """Return rotated 2D navigation error (ex, ey) [m] at search_t_s under recurring GNSS jamming."""
    if filter_key == "oracle":
        return 0.0, 0.0
    cycle_s = off_dur_s + on_dur_s
    cycle_idx = int(search_t_s // cycle_s)
    t_in_cycle = search_t_s - cycle_idx * cycle_s
    if t_in_cycle > off_dur_s:
        return 0.0, 0.0  # GNSS available in ON window

    n_bank = len(bank_trajs)
    traj = bank_trajs[(seed - 1 + cycle_idx) % n_bank]
    dt_b = float(traj["dt_s"])
    idx = min(int(round(t_in_cycle / dt_b)), len(traj[agent_key][filter_key]["ex"]) - 1)
    ex0 = traj[agent_key][filter_key]["ex"][idx]
    ey0 = traj[agent_key][filter_key]["ey"][idx]

    if not rotate:
        return float(ex0), float(ey0)
    # Deterministic isotropic rotation per (seed, cycle_idx), identical across all 4 filters
    rng = np.random.RandomState(90000 + seed * 31 + cycle_idx * 7)
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = math.cos(ang), math.sin(ang)
    return c * ex0 - s * ey0, s * ex0 + c * ey0


def _grid_idx(val, arr):
    return int(np.clip(np.argmin(np.abs(arr - val)), 0, len(arr) - 1))


def _victim_nbhd_mass(P, x_arr, y_arr, vx, vy, half_w=1):
    """Sum of belief mass in (2*half_w+1)x(2*half_w+1) neighborhood around victim (vx, vy)."""
    c = _grid_idx(vx, x_arr)
    r = _grid_idx(vy, y_arr)
    r0, r1 = max(0, r - half_w), min(P.shape[0], r + half_w + 1)
    c0, c1 = max(0, c - half_w), min(P.shape[1], c + half_w + 1)
    return float(P[r0:r1, c0:c1].sum()), (r0, r1, c0, c1)


def _true_transit_pd_map(sar, X, Y, prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, cfg, dt):
    """Compute physical coverage PD map along p_true trajectory (evaluator-only)."""
    if prev_state != "moving" or not agent.transitDetectionEnabled:
        return np.zeros_like(X)
    ax, ay, tau, subDt, eff = sar.sensor_exposure_quadrature(
        prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, dt, 5
    )
    if tau.size == 0:
        return np.zeros_like(X)
    lam = sar.sensor_hazard_rate(agent) * eff
    haz = np.zeros_like(X)
    for j in range(tau.size):
        dmap = np.hypot(X - ax[j], Y - ay[j])
        haz += lam * subDt * sar.sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    return -np.expm1(-haz)


def _true_dwell_pd_map(sar, X, Y, cur_tx, cur_ty, agent, cfg):
    """Compute physical coverage PD map at p_true during dwell (evaluator-only)."""
    dmap = np.hypot(X - cur_tx, Y - cur_ty)
    lam = sar.sensor_hazard_rate(agent)
    w = sar.sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    pd_map = -np.expm1(-(lam * w * agent.dwellExposureSeconds))
    pd_map[dmap > agent.sensorRadius] = 0.0
    return pd_map


def run_coupled_scenario(sar, Parrival, cfg, truth, sensor_random, bank_trajs, filter_key, seed,
                         off_dur_s=600.0, on_dur_s=300.0, rotate=True):
    """Run one 50-minute SAR search with Certainty-Equivalence navigation error coupling."""
    P = Parrival.copy()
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
    bel_cov_ag = {"UAV": np.zeros_like(P), "USV": np.zeros_like(P)}
    tru_cov_ag = {"UAV": np.zeros_like(P), "USV": np.zeros_like(P)}

    # Initial plan (unmodified planner using p_hat = agent.x, agent.y)
    uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, [], cfg.deploymentDelay, 0.0, "INITIAL PLAN")
    res_t = [[uav.targetX, uav.targetY]] if not np.isnan(uav.targetX) else []
    usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_t, cfg.deploymentDelay, 0.0, "INITIAL PLAN")

    # Track diagnostics
    found = False
    found_by = "-"
    found_time_min = float("nan")
    nav_miss_steps = 0
    nav_miss_events = 0
    nav_miss_events_ag = {"UAV": 0, "USV": 0}
    in_miss_episode = {"UAV": False, "USV": False}
    lost_pd_sum = 0.0
    ghost_clear_events = 0
    ghost_clear_events_ag = {"UAV": 0, "USV": 0}
    ghost_cleared_mass_victim = 0.0
    ghost_cleared_mass_ag = {"UAV": 0.0, "USV": 0.0}
    nav_err_uav_hist = []
    nav_err_usv_hist = []

    # Previous physical positions
    eu0 = _nav_error_at_time(bank_trajs, filter_key, "uav", 0.0, seed, off_dur_s, on_dur_s, rotate=rotate)
    es0 = _nav_error_at_time(bank_trajs, filter_key, "usv", 0.0, seed, off_dur_s, on_dur_s, rotate=rotate)
    uav_true_prev = (uav.x - eu0[0], uav.y - eu0[1])
    usv_true_prev = (usv.x - es0[0], usv.y - es0[1])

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

        # 1) Unmodified belief prediction
        P, _ = sar.predict_belief_one_step(
            P, X, Y, abs_prev_t, dt, cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly
        )

        # 2) Move agents in estimated frame p_hat
        uav_prev_hat = (uav.x, uav.y)
        usv_prev_hat = (usv.x, usv.y)
        uav_prev_st = uav.state
        usv_prev_st = usv.state

        _, uav_sense_now = sar.advance_agent(uav, dt)
        _, usv_sense_now = sar.advance_agent(usv, dt)

        # 3) Compute physical positions p_true = p_hat - e(t)
        eu = _nav_error_at_time(bank_trajs, filter_key, "uav", cur_t, seed, off_dur_s, on_dur_s, rotate=rotate)
        es = _nav_error_at_time(bank_trajs, filter_key, "usv", cur_t, seed, off_dur_s, on_dur_s, rotate=rotate)
        uav_true = (uav.x - eu[0], uav.y - eu[1])
        usv_true = (usv.x - es[0], usv.y - es[1])
        nav_err_uav_hist.append(math.hypot(eu[0], eu[1]))
        nav_err_usv_hist.append(math.hypot(es[0], es[1]))

        # 4) Physical victim detection strictly at p_true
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

        # Diagnostic Metric 2: Counterfactual check at p_hat (what WOULD have happened without nav error?)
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
                nav_miss_steps += 1
                if not in_miss_episode[ag.name]:
                    nav_miss_events += 1
                    nav_miss_events_ag[ag.name] += 1
                    in_miss_episode[ag.name] = True
            else:
                in_miss_episode[ag.name] = False
            if ideal_chk.performed:
                lost_pd_sum += max(0.0, ideal_chk.PD - real_chk.PD)

        # 5) Check positive detection (at p_true!)
        if uav_chk.detected or usv_chk.detected:
            if uav_chk.detected and usv_chk.detected:
                use_uav = uav_chk.searchTime <= usv_chk.searchTime
            else:
                use_uav = uav_chk.detected
            chosen = uav_chk if use_uav else usv_chk
            found = True
            found_by = "UAV" if use_uav else "USV"
            found_time_min = chosen.searchTime / 60.0
            final_step = k
            break

        # 6) Unmodified transit NOT-FOUND updates applied blindly at p_hat (while evaluator tracks true_cov at p_true)
        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                P_before_nbhd = P[r0:r1, c0:c1].copy()
                P, pd_hat, _ = sar.apply_transit_negative_update(
                    P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt
                )
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                bel_cov_ag[ag.name] = sar.update_coverage(bel_cov_ag[ag.name], pd_hat)
                pd_true_map = _true_transit_pd_map(sar, X, Y, p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag, prev_st, cfg, dt)
                true_cov = sar.update_coverage(true_cov, pd_true_map)
                tru_cov_ag[ag.name] = sar.update_coverage(tru_cov_ag[ag.name], pd_true_map)

                # Diagnostic Metric 3: Pure Nav-Induced Ghost Clearing on victim neighborhood
                d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
                d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
                if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and chk.distance > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                    dm = float((P_before_nbhd * pd_hat[r0:r1, c0:c1]).sum())
                    ghost_clear_events += 1
                    ghost_clear_events_ag[ag.name] += 1
                    ghost_cleared_mass_victim += dm
                    ghost_cleared_mass_ag[ag.name] += dm

        # 7) Unmodified scheduled dwell NOT-FOUND updates applied blindly at p_hat
        for ag, sense_now, p_cur_t in ((uav, uav_sense_now, uav_true), (usv, usv_sense_now, usv_true)):
            if not sense_now:
                continue
            _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
            P_before_nbhd = P[r0:r1, c0:c1].copy()
            P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, t_cur_x, t_cur_y, cfg)
            ag.searchCount += 1
            believed_cov = sar.update_coverage(believed_cov, pd_hat)
            bel_cov_ag[ag.name] = sar.update_coverage(bel_cov_ag[ag.name], pd_hat)
            pd_true_map = _true_dwell_pd_map(sar, X, Y, p_cur_t[0], p_cur_t[1], ag, cfg)
            true_cov = sar.update_coverage(true_cov, pd_true_map)
            tru_cov_ag[ag.name] = sar.update_coverage(tru_cov_ag[ag.name], pd_true_map)

            d_true_now = math.hypot(p_cur_t[0] - t_cur_x, p_cur_t[1] - t_cur_y)
            d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
            d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
            if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and d_true_now > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                dm = float((P_before_nbhd * pd_hat[r0:r1, c0:c1]).sum())
                ghost_clear_events += 1
                ghost_clear_events_ag[ag.name] += 1
                ghost_cleared_mass_victim += dm
                ghost_cleared_mass_ag[ag.name] += dm

            ag.dwellCheckCount = 0
            ag.dwellExposureSeconds = 0.0

        # 8) Unmodified mid-course replanning & idle replanning (using p_hat and believed_cov)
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

    # Final belief alignment & false coverage metrics
    f_idx = min(cfg.deploymentSteps + final_step, len(truth.x) - 1)
    ftx, fty = float(truth.x[f_idx]), float(truth.y[f_idx])
    p_victim_final, _ = _victim_nbhd_mass(P, x, y, ftx, fty, half_w=1)
    _, (pr, pc) = sar.matlab_max(P)
    peak_to_truth_m = math.hypot(float(x[pc]) - ftx, float(y[pr]) - fty)

    bel_sum = float(believed_cov.sum())
    false_cov_pct = 100.0 * float(np.maximum(believed_cov - true_cov, 0.0).sum()) / max(bel_sum, 1e-9)
    uav_false_cov_pct = 100.0 * float(np.maximum(bel_cov_ag["UAV"] - tru_cov_ag["UAV"], 0.0).sum()) / max(float(bel_cov_ag["UAV"].sum()), 1e-9)
    usv_false_cov_pct = 100.0 * float(np.maximum(bel_cov_ag["USV"] - tru_cov_ag["USV"], 0.0).sum()) / max(float(bel_cov_ag["USV"].sum()), 1e-9)

    return {
        "seed": seed,
        "filter": filter_key,
        "found": bool(found),
        "found_by": found_by,
        "tfind_min": None if math.isnan(found_time_min) else round(float(found_time_min), 3),
        "nav_miss_steps": int(nav_miss_steps),
        "nav_miss_events": int(nav_miss_events),
        "lost_pd_sum": round(float(lost_pd_sum), 4),
        "ghost_clear_events": int(ghost_clear_events),
        "ghost_cleared_mass_victim": round(float(ghost_cleared_mass_victim), 6),
        "p_victim_3x3_final": round(float(p_victim_final), 6),
        "peak_to_truth_final_m": round(float(peak_to_truth_m), 1),
        "false_coverage_pct": round(float(false_cov_pct), 2),
        "uav_false_coverage_pct": round(float(uav_false_cov_pct), 2),
        "usv_false_coverage_pct": round(float(usv_false_cov_pct), 2),
        "uav_nav_miss_events": int(nav_miss_events_ag["UAV"]),
        "usv_nav_miss_events": int(nav_miss_events_ag["USV"]),
        "uav_ghost_clear_events": int(ghost_clear_events_ag["UAV"]),
        "usv_ghost_clear_events": int(ghost_clear_events_ag["USV"]),
        "uav_ghost_cleared_mass": round(float(ghost_cleared_mass_ag["UAV"]), 6),
        "usv_ghost_cleared_mass": round(float(ghost_cleared_mass_ag["USV"]), 6),
        "uav_searches": int(uav.searchCount),
        "usv_searches": int(usv.searchCount),
        "uav_dist_m": round(float(sar.path_length(uav.pathX, uav.pathY)), 1),
        "usv_dist_m": round(float(sar.path_length(usv.pathX, usv.pathY)), 1),
        "mean_uav_nav_err_m": round(float(np.mean(nav_err_uav_hist)) if nav_err_uav_hist else 0.0, 1),
        "mean_usv_nav_err_m": round(float(np.mean(nav_err_usv_hist)) if nav_err_usv_hist else 0.0, 1),
    }


def _worker_seed(args):
    seed, sar_dir, bank_path, dx, use_forecast, off_dur_s, on_dur_s, rotate, current_mode, current_nc = args
    if sar_dir not in sys.path:
        sys.path.insert(0, sar_dir)
    import SAR_V6_Bayes_Scaled as sar
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False

    global _WORKER_CACHE
    ckey = (bank_path, dx, use_forecast, current_mode, current_nc)
    if "_WORKER_CACHE" not in globals() or _WORKER_CACHE[0] != ckey:
        import ocean_currents as oc
        oc.bind_sar_module_current(sar, mode=current_mode, nc_path=current_nc)
        _WORKER_CACHE = (ckey, json.load(open(bank_path))["trajectories"], _build_sar_env(sar, dx=dx, use_forecast=use_forecast))
    _, bank_trajs, (cfg, Parrival) = _WORKER_CACHE
    totalSteps = cfg.deploymentSteps + cfg.searchSteps

    # Common Random Numbers across all 5 filters for this seed!
    fall_t = sar.sample_incident_time(16180 + seed)
    truth = sar.build_truth_trajectory(
        sar.x0 + sar.TRUTH_INITIAL_OFFSET[0], sar.y0 + sar.TRUTH_INITIAL_OFFSET[1],
        totalSteps, sar.dt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    srand = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}

    rows = []
    for fk in FILTER_LEVELS:
        rows.append(run_coupled_scenario(
            sar, Parrival, cfg, truth, srand, bank_trajs, fk, seed,
            off_dur_s=off_dur_s, on_dur_s=on_dur_s, rotate=rotate,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser(description="50-seed Method B coupled SAR-Navigation evaluation")
    ap.add_argument("--seeds", type=int, default=50, help="Number of Monte Carlo seeds (default: 50)")
    ap.add_argument("--seed-start", type=int, default=1, help="First seed (default: 1)")
    ap.add_argument("--dx", type=float, default=40.0, help="Grid spacing in meters (default: 40 m)")
    ap.add_argument("--use-forecast", action="store_true", help="Enable forecast planner (slower)")
    ap.add_argument("--no-rotate", action="store_true", help="Preserve physical current-aligned error direction (for unified SAR_V6 bank)")
    ap.add_argument("--current-mode", type=str, default="sar_v6", choices=["sar_v6", "persian_gulf", "netcdf"], help="Unified ocean current mode for both victim and USV")
    ap.add_argument("--current-nc", type=str, default=None, help="Path to local CMEMS/HYCOM NetCDF (.nc) or CSV file when --current-mode netcdf")
    ap.add_argument("--off-min", type=float, default=10.0, help="GNSS outage duration per cycle [min]")
    ap.add_argument("--on-min", type=float, default=5.0, help="GNSS recovery duration per cycle [min]")
    ap.add_argument("--sar-dir", type=str, default=THIS_DIR, help="Directory containing SAR_V6_Bayes_Scaled.py")
    ap.add_argument("--bank", type=str, default=os.path.join(THIS_DIR, "nav_error_bank_600s.json"),
                    help="Path to real 6-DOF 600s navigation error bank JSON")
    ap.add_argument("--workers", type=int, default=2, help="Parallel workers")
    ap.add_argument("--out-json", type=str, default="sar_nav_50seed_results.json")
    ap.add_argument("--out-csv", type=str, default="sar_nav_50seed_results.csv")
    args = ap.parse_args()

    t0 = time.time()
    all_rows = []
    tasks = [
        (s, args.sar_dir, args.bank, args.dx, args.use_forecast, args.off_min * 60.0, args.on_min * 60.0, not args.no_rotate, args.current_mode, args.current_nc)
        for s in range(args.seed_start, args.seed_start + args.seeds)
    ]
    print(f"Running {args.seeds} seeds x {len(FILTER_LEVELS)} filters = {args.seeds * len(FILTER_LEVELS)} SAR runs (dx={args.dx}m, GNSS {args.off_min:.0f}m OFF / {args.on_min:.0f}m ON)...", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        for k, s_rows in enumerate(ex.map(_worker_seed, tasks), 1):
            all_rows.extend(s_rows)
            if k % 5 == 0 or k == args.seeds:
                print(f"  Completed {k}/{args.seeds} seeds ({k*5} runs) in {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_csv, index=False)

    summary = {}
    for fk in FILTER_LEVELS:
        sub = df[df["filter"] == fk]
        found_sub = sub[sub["found"]]
        summary[fk] = {
            "label": FILTER_LABELS[fk],
            "N": int(len(sub)),
            "found_count": int(sub["found"].sum()),
            "success_rate_pct": round(float(100.0 * sub["found"].mean()), 1),
            "found_by_uav": int((found_sub["found_by"] == "UAV").sum()),
            "found_by_usv": int((found_sub["found_by"] == "USV").sum()),
            "tfind_median_min": None if found_sub.empty else round(float(found_sub["tfind_min"].median()), 2),
            "tfind_mean_min": None if found_sub.empty else round(float(found_sub["tfind_min"].mean()), 2),
            "tfind_penalized_mean_min": round(float(sub["tfind_min"].fillna(50.0).mean()), 2),
            "nav_miss_events_mean": round(float(sub["nav_miss_events"].mean()), 2),
            "nav_miss_events_total": int(sub["nav_miss_events"].sum()),
            "nav_miss_seeds_pct": round(float(100.0 * (sub["nav_miss_events"] > 0).mean()), 1),
            "lost_pd_mean": round(float(sub["lost_pd_sum"].mean()), 3),
            "ghost_clear_events_mean": round(float(sub["ghost_clear_events"].mean()), 2),
            "ghost_clear_events_total": int(sub["ghost_clear_events"].sum()),
            "ghost_cleared_mass_mean": round(float(sub["ghost_cleared_mass_victim"].mean()), 5),
            "p_victim_final_mean": round(float(sub["p_victim_3x3_final"].mean()), 5),
            "peak_to_truth_median_m": round(float(sub["peak_to_truth_final_m"].median()), 1),
            "false_coverage_mean_pct": round(float(sub["false_coverage_pct"].mean()), 1),
            "uav_dist_mean_m": round(float(sub["uav_dist_m"].mean()), 1),
            "usv_dist_mean_m": round(float(sub["usv_dist_m"].mean()), 1),
            "mean_uav_nav_err_m": round(float(sub["mean_uav_nav_err_m"].mean()), 1),
            "mean_usv_nav_err_m": round(float(sub["mean_usv_nav_err_m"].mean()), 1),
            "uav_false_coverage_mean_pct": round(float(sub["uav_false_coverage_pct"].mean()), 2),
            "usv_false_coverage_mean_pct": round(float(sub["usv_false_coverage_pct"].mean()), 2),
            "uav_nav_miss_total": int(sub["uav_nav_miss_events"].sum()),
            "usv_nav_miss_total": int(sub["usv_nav_miss_events"].sum()),
            "uav_ghost_clear_total": int(sub["uav_ghost_clear_events"].sum()),
            "usv_ghost_clear_total": int(sub["usv_ghost_clear_events"].sum()),
            "uav_ghost_cleared_mass_mean": round(float(sub["uav_ghost_cleared_mass"].mean()), 5),
            "usv_ghost_cleared_mass_mean": round(float(sub["usv_ghost_cleared_mass"].mean()), 5),
            "uav_searches_mean": round(float(sub["uav_searches"].mean()), 2),
            "usv_searches_mean": round(float(sub["usv_searches"].mean()), 2),
        }

    out_obj = {
        "meta": {
            "seeds": args.seeds,
            "total_runs": len(all_rows),
            "dx_m": args.dx,
            "use_forecast_planner": bool(args.use_forecast),
            "gnss_off_min": args.off_min,
            "gnss_on_min": args.on_min,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "rows": all_rows,
    }
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)

    print("\n=== 50-SEED COUPLED SAR-NAVIGATION SUMMARY ===")
    for fk in FILTER_LEVELS:
        s = summary[fk]
        print(
            f"{fk:7s} | Found={s['found_count']:2d}/{s['N']} ({s['success_rate_pct']:5.1f}%) "
            f"| Tfind_med={str(s['tfind_median_min']):>5s}m (pen_mean={s['tfind_penalized_mean_min']:5.2f}m) "
            f"| NavMiss={s['nav_miss_events_total']:3d} ({s['nav_miss_seeds_pct']:4.1f}% seeds) "
            f"| GhostClr={s['ghost_clear_events_total']:3d} (mass={s['ghost_cleared_mass_mean']:.4f}) "
            f"| FalseCov={s['false_coverage_mean_pct']:5.1f}% | UAV_err={s['mean_uav_nav_err_m']:6.1f}m"
        )
    print(f"Saved JSON: {args.out_json} | CSV: {args.out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
