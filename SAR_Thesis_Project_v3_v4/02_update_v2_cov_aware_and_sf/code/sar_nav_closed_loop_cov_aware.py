#!/usr/bin/env python3
"""sar_nav_closed_loop_cov_aware.py -- Method A (Live 6-DOF/3-DOF Closed-Loop) Paired Evaluation:
Standard CE Bayes vs. Parameter-Free Covariance-Aware (P-Aware) Bayes.

Runs under the EXACT original Method A unified benchmark parameters:
  - search_min = 15.0 min, off_min = 10.0 min, on_min = 5.0 min, dx = 40.0 m
  - current_mode = sar_v6 (unified nonlinear ocean current on victim, map, and USV)
  - Live 6-DOF UAV + 3-DOF USV autopilot steered by filter estimate (pilot_mode='estimate')
  - Live filter covariance P extracted directly from each vehicle's EKF/ESKF at every step
  - Shared per-seed 140s GNSS-ON warm-up via copy.deepcopy + incremental --resume checkpointing

All original kalman_lab and sar_search files remain strictly untouched.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

FILTER_LEVELS = ("oracle", "coop", "purple", "model", "normal")
UPDATE_MODES = ("standard", "cov_aware")
STEER_MAP = {"oracle": "coop", "coop": "coop", "purple": "current", "model": "model", "normal": "normal"}


def _patch_deepcopy_safety():
    import ko_quad
    orig_getattr = ko_quad.CourseYawController.__getattr__

    def _safe_getattr(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if "c" not in self.__dict__:
            raise AttributeError(name)
        return orig_getattr(self, name)

    ko_quad.CourseYawController.__getattr__ = _safe_getattr
    copy._deepcopy_dispatch[type(sys)] = lambda x, memo: x


def _get_filter_pos_xy(eng, filter_key: str):
    if filter_key == "oracle":
        p = eng.true_ned()
        return float(p[1]), float(p[0])
    kf = {"normal": eng.W.kf, "model": eng.W.kfm, "purple": eng.W.kfc, "coop": eng.W.kfo}[filter_key]
    return float(kf.x[1]), float(kf.x[0])


def _get_filter_pos_cov(eng, filter_key: str, cab) -> np.ndarray:
    if filter_key == "oracle":
        return np.zeros((2, 2), dtype=float)
    kf = {"normal": eng.W.kf, "model": eng.W.kfm, "purple": eng.W.kfc, "coop": eng.W.kfo}[filter_key]
    return cab.extract_enu_pos_cov(kf.P)


def _get_true_pos_xy(eng):
    p = eng.true_ned()
    return float(p[1]), float(p[0])


def _set_engine_target(eng, tx, ty, cur_x, cur_y, is_uav: bool = True):
    if np.isnan(tx) or np.isnan(ty):
        return
    if is_uav:
        eng.W.pilot.wp = np.array([[float(cur_y), float(cur_x), -50.0], [float(ty), float(tx), -50.0]], dtype=float)
    else:
        eng.W.pilot.wp = np.array([[float(cur_y), float(cur_x)], [float(ty), float(tx)]], dtype=float)
    eng.W.pilot.k = 1
    eng.W.pilot.done = False


def _configure_steer_mode(E, filter_key: str):
    if filter_key == "oracle":
        E.W.pilot_mode = "truth"
        E.partner.W.pilot_mode = "truth"
    else:
        st = STEER_MAP[filter_key]
        E.W.pilot_mode = "estimate"
        E.W.steer = st
        E.partner.W.pilot_mode = "estimate"
        E.partner.W.steer = st


def _grid_idx(val, arr):
    return int(np.clip(np.argmin(np.abs(arr - val)), 0, len(arr) - 1))


def _victim_nbhd_mass(P, x_arr, y_arr, vx, vy, half_w: int = 1):
    c = _grid_idx(vx, x_arr)
    r = _grid_idx(vy, y_arr)
    r0, r1 = max(0, r - half_w), min(P.shape[0], r + half_w + 1)
    c0, c1 = max(0, c - half_w), min(P.shape[1], c + half_w + 1)
    return float(P[r0:r1, c0:c1].sum()), (r0, r1, c0, c1)


def _true_transit_pd_map(sar, X, Y, prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, cfg, dt):
    if prev_state != "moving" or not agent.transitDetectionEnabled:
        return np.zeros_like(X)
    ax, ay, tau, sub_dt, eff = sar.sensor_exposure_quadrature(prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, dt, 5)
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


def _build_sar_env(sar, dx: float = 40.0, search_min: float = 15.0):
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
        P, _ = sar.predict_belief_one_step(P, X, Y, tprev, sar.dt, dx, dy, sar.D_parallel, sar.D_perp, sar.Lx, sar.Ly)
        inj = sar.incident_time_cdf(tcur) - sar.incident_time_cdf(tprev)
        if inj > 0:
            P = P + inj * P0
    cfg = sar.SimpleNamespace(
        Lx=sar.Lx, Ly=sar.Ly, dx=dx, dy=dy, x=x, y=y, X=X, Y=Y, Nx=len(x), Ny=len(y), dt=sar.dt,
        D_parallel=sar.D_parallel, D_perp=sar.D_perp, deploymentDelay=sar.deploymentDelay, deploymentSteps=dep_steps,
        simStart=sar.SIM_START, incidentTimeUncertainty=sar.INCIDENT_TIME_UNCERTAINTY,
        incidentTimeDistribution=sar.INCIDENT_TIME_DISTRIBUTION, searchDuration=search_dur,
        searchSteps=search_steps, searchSnapshotMinutes=sar.searchSnapshotMinutes,
        searchSnapshotTimes=sar.searchSnapshotMinutes * 60, sensorModel=sar.SENSOR_MODEL,
        uavInitialPosition=sar.uavInitialPosition, uavSpeed=sar.uavSpeed, uavPDmax=sar.UAV_PDMAX,
        uavSensorSigma=sar.UAV_SENSOR_V6[0], uavSensorRadius=sar.UAV_SENSOR_V6[1], uavSensingDuration=sar.uavSensingDuration,
        uavEndurance=sar.uavEndurance, uavTransitDetectionEnabled=sar.uavTransitDetectionEnabled,
        uavReferenceExposure=sar.UAV_REFERENCE_EXPOSURE, uavTransitEfficiency=sar.UAV_TRANSIT_EFFICIENCY,
        usvInitialPosition=sar.usvInitialPosition, usvSpeed=sar.usvSpeed, usvPDmax=sar.USV_PDMAX,
        usvSensorSigma=sar.USV_SENSOR_V6[0], usvSensorRadius=sar.USV_SENSOR_V6[1], usvSensingDuration=sar.usvSensingDuration,
        usvEndurance=sar.usvEndurance, usvTransitDetectionEnabled=sar.usvTransitDetectionEnabled,
        usvReferenceExposure=sar.USV_REFERENCE_EXPOSURE, usvTransitEfficiency=sar.USV_TRANSIT_EFFICIENCY,
        overlapPenaltyStrength=sar.overlapPenaltyStrength, overlapPenaltySigma=sar.overlapPenaltySigma,
        coveragePenaltyPower=sar.coveragePenaltyPower, revisitFloor=sar.revisitFloor,
        plannerForecastStep=60.0, plannerTimeRegularization=sar.plannerTimeRegularization,
        midcourseReplanEnabled=sar.midcourseReplanEnabled, midcourseReplanInterval=sar.midcourseReplanInterval,
        midcourseReplanImprovementThreshold=sar.midcourseReplanImprovementThreshold,
        midcourseReplanMinTargetShift=sar.midcourseReplanMinTargetShift,
        midcourseReplanMinRemainingDistance=sar.midcourseReplanMinRemainingDistance,
        detectionIntegrationSubsteps=sar.detectionIntegrationSubsteps, detectionMode=sar.DETECTION_MODE,
        useForecastPlanner=False, quiet=True, makeVideo=False, videoPeriodicFrameSeconds=10.0, videoFrameRate=4, outputDir="/tmp",
    )
    return cfg, P


def _run_one_closed_loop(E, filter_key: str, update_mode: str, seed: int, sar, cab, cfg, p_arrival, truth, sensor_random, off_min: float, on_min: float) -> Dict:
    t_wall0 = time.perf_counter()
    _configure_steer_mode(E, filter_key)
    uav_hat0 = _get_filter_pos_xy(E, filter_key)
    usv_hat0 = _get_filter_pos_xy(E.partner, filter_key)
    uav_true_prev = _get_true_pos_xy(E)
    usv_true_prev = _get_true_pos_xy(E.partner)

    P = p_arrival.copy()
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt
    believed_cov = np.zeros_like(P)
    true_cov = np.zeros_like(P)

    uav = sar.create_agent("UAV", list(uav_hat0), cfg.uavSpeed, cfg.uavPDmax, cfg.uavSensorSigma, cfg.uavSensorRadius,
                           cfg.uavSensingDuration, cfg.uavEndurance, cfg.uavTransitDetectionEnabled,
                           cfg.uavReferenceExposure, cfg.uavTransitEfficiency, cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel)
    usv = sar.create_agent("USV", list(usv_hat0), cfg.usvSpeed, cfg.usvPDmax, cfg.usvSensorSigma, cfg.usvSensorRadius,
                           cfg.usvSensingDuration, cfg.usvEndurance, cfg.usvTransitDetectionEnabled,
                           cfg.usvReferenceExposure, cfg.usvTransitEfficiency, cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel)

    uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, [], cfg.deploymentDelay, 0.0, "INITIAL PLAN")
    res_t = [[uav.targetX, uav.targetY]] if not np.isnan(uav.targetX) else []
    usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_t, cfg.deploymentDelay, 0.0, "INITIAL PLAN")
    _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
    _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

    off_s, on_s = float(off_min) * 60.0, float(on_min) * 60.0
    cycle_s = off_s + on_s
    gnss_state = True
    found, found_by, found_time_min = False, "-", float("nan")
    nav_miss_events = ghost_clear_events = 0
    in_miss = {"UAV": False, "USV": False}
    ghost_cleared_mass = 0.0
    uav_nav_errs, usv_nav_errs = [], []
    alpha_uav_hist, alpha_usv_hist = [], []

    for k in range(1, cfg.searchSteps + 1):
        prev_t, cur_t = (k - 1) * dt, k * dt
        abs_prev_t, abs_cur_t = cfg.deploymentDelay + prev_t, cfg.deploymentDelay + cur_t
        want_gnss = (filter_key == "oracle") or ((prev_t % cycle_s) >= off_s)
        if want_gnss != gnss_state:
            E.set_gnss(want_gnss, who="both")
            gnss_state = want_gnss

        t_prev_x, t_prev_y = truth.x[cfg.deploymentSteps + k - 1], truth.y[cfg.deploymentSteps + k - 1]
        t_cur_x, t_cur_y = truth.x[cfg.deploymentSteps + k], truth.y[cfg.deploymentSteps + k]

        P, _ = sar.predict_belief_one_step(P, X, Y, abs_prev_t, dt, cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly)
        uav_prev_hat, usv_prev_hat = (uav.x, uav.y), (usv.x, usv.y)
        uav_prev_st, usv_prev_st = uav.state, usv.state

        E.move(float(dt))
        uav_hat, usv_hat = _get_filter_pos_xy(E, filter_key), _get_filter_pos_xy(E.partner, filter_key)
        uav_true, usv_true = _get_true_pos_xy(E), _get_true_pos_xy(E.partner)
        cov_uav = _get_filter_pos_cov(E, filter_key, cab)
        cov_usv = _get_filter_pos_cov(E.partner, filter_key, cab)
        uav_nav_errs.append(math.hypot(uav_hat[0] - uav_true[0], uav_hat[1] - uav_true[1]))
        usv_nav_errs.append(math.hypot(usv_hat[0] - usv_true[0], usv_hat[1] - usv_true[1]))

        sense_flags = []
        for ag, p_hat_now, arr_tol in ((uav, uav_hat, 35.0), (usv, usv_hat, 20.0)):
            ag.x, ag.y = p_hat_now[0], p_hat_now[1]
            ag.batteryRemaining = max(0.0, ag.batteryRemaining - dt)
            ag.lastStepExposureDuration = ag.lastStepMotionDuration = dt
            sense_now = False
            if ag.state == "moving" and not np.isnan(ag.targetX):
                if math.hypot(ag.targetX - ag.x, ag.targetY - ag.y) <= arr_tol:
                    ag.state, ag.dwellRemaining, ag.dwellExposureSeconds = "sensing", ag.sensingDuration, 0.0
            elif ag.state == "sensing":
                exp = min(dt, max(ag.dwellRemaining, 0.0))
                ag.lastStepExposureDuration = exp
                ag.dwellExposureSeconds += exp
                ag.dwellRemaining = max(0.0, ag.dwellRemaining - exp)
                if ag.dwellRemaining <= 1e-12:
                    sense_now, ag.state, ag.targetX, ag.targetY = True, "idle", np.nan, np.nan
            sense_flags.append(sense_now)
        uav_sense_now, usv_sense_now = sense_flags

        uav_chk = sar.evaluate_exposure_detection(uav_true_prev[0], uav_true_prev[1], uav_true[0], uav_true[1],
                                                  t_prev_x, t_prev_y, t_cur_x, t_cur_y, uav, uav_prev_st,
                                                  sensor_random["UAV"][k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps)
        usv_chk = sar.evaluate_exposure_detection(usv_true_prev[0], usv_true_prev[1], usv_true[0], usv_true[1],
                                                  t_prev_x, t_prev_y, t_cur_x, t_cur_y, usv, usv_prev_st,
                                                  sensor_random["USV"][k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps)

        for ag, p_prev_h, p_cur_h, prev_st, real_chk, rng_draw in (
            (uav, uav_prev_hat, uav_hat, uav_prev_st, uav_chk, sensor_random["UAV"][k - 1]),
            (usv, usv_prev_hat, usv_hat, usv_prev_st, usv_chk, sensor_random["USV"][k - 1]),
        ):
            ideal_chk = sar.evaluate_exposure_detection(p_prev_h[0], p_prev_h[1], p_cur_h[0], p_cur_h[1],
                                                        t_prev_x, t_prev_y, t_cur_x, t_cur_y, ag, prev_st,
                                                        rng_draw, cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps)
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
            break

        # Transit negative updates (live P for cov_aware)
        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st, sig_pos, a_hist in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st, cov_uav, alpha_uav_hist),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st, cov_usv, alpha_usv_hist),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                P_bef = P[r0:r1, c0:c1].copy()
                if update_mode == "cov_aware":
                    P, pd_hat, _, alpha = cab.apply_cov_aware_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt, sig_pos, sar
                    )
                    a_hist.append(alpha)
                else:
                    P, pd_hat, _ = sar.apply_transit_negative_update(P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt)
                    a_hist.append(1.0)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                pd_tm = _true_transit_pd_map(sar, X, Y, p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag, prev_st, cfg, dt)
                true_cov = sar.update_coverage(true_cov, pd_tm)
                d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
                d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
                if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and chk.distance > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                    ghost_clear_events += 1
                    ghost_cleared_mass += float((P_bef * pd_hat[r0:r1, c0:c1]).sum())

        # Scheduled dwell negative updates (live P for cov_aware)
        for ag, sense_now, p_cur_t, sig_pos, a_hist in (
            (uav, uav_sense_now, uav_true, cov_uav, alpha_uav_hist),
            (usv, usv_sense_now, usv_true, cov_usv, alpha_usv_hist),
        ):
            if not sense_now:
                continue
            _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
            P_bef = P[r0:r1, c0:c1].copy()
            if update_mode == "cov_aware":
                P, pd_hat, _, _, _, alpha = cab.apply_cov_aware_scheduled_negative_update(
                    P, X, Y, ag, t_cur_x, t_cur_y, cfg, sig_pos, sar
                )
                a_hist.append(alpha)
            else:
                P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, t_cur_x, t_cur_y, cfg)
                a_hist.append(1.0)
            ag.searchCount += 1
            believed_cov = sar.update_coverage(believed_cov, pd_hat)
            pd_dm = _true_dwell_pd_map(sar, X, Y, p_cur_t[0], p_cur_t[1], ag, cfg)
            true_cov = sar.update_coverage(true_cov, pd_dm)
            d_true_now = math.hypot(p_cur_t[0] - t_cur_x, p_cur_t[1] - t_cur_y)
            d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
            d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
            if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and d_true_now > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                ghost_clear_events += 1
                ghost_cleared_mass += float((P_bef * pd_hat[r0:r1, c0:c1]).sum())
            ag.dwellExposureSeconds = 0.0

        if cfg.midcourseReplanEnabled:
            res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
            if sar.maybe_midcourse_replan(uav, P, believed_cov, X, Y, cfg, res_u, abs_cur_t, cur_t):
                _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
            res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
            if sar.maybe_midcourse_replan(usv, P, believed_cov, X, Y, cfg, res_s, abs_cur_t, cur_t):
                _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

        if uav.state == "idle" and uav.active:
            res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
            uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, res_u, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")
            _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
        if usv.state == "idle" and usv.active:
            res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and usv.state != "idle") else []
            usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_s, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")
            _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

        uav_true_prev, usv_true_prev = uav_true, usv_true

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
        "false_coverage_pct": round(float(false_cov_pct), 2),
        "mean_uav_nav_err_m": round(float(np.mean(uav_nav_errs)) if uav_nav_errs else 0.0, 1),
        "mean_usv_nav_err_m": round(float(np.mean(usv_nav_errs)) if usv_nav_errs else 0.0, 1),
        "mean_alpha_uav": round(float(np.mean(alpha_uav_hist)) if alpha_uav_hist else 1.0, 3),
        "mean_alpha_usv": round(float(np.mean(alpha_usv_hist)) if alpha_usv_hist else 1.0, 3),
        "wall_s": round(time.perf_counter() - t_wall0, 1),
    }


def _worker_single_task(args) -> Dict:
    seed, fk, um, lab_dir, sar_dir, dx, search_min, off_min, on_min, current_mode = args
    for d in (THIS_DIR, lab_dir, sar_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    _patch_deepcopy_safety()
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    import ocean_currents as oc
    import cov_aware_bayes as cab

    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode=current_mode, nc_path=None)

    cfg, p_arrival = _build_sar_env(sar, dx=dx, search_min=search_min)
    total_steps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    truth = sar.build_truth_trajectory(
        sar.x0 + sar.TRUTH_INITIAL_OFFSET[0], sar.y0 + sar.TRUTH_INITIAL_OFFSET[1],
        total_steps, sar.dt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    srand = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}

    E = se.Engine(se.default_config(), "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E.partner.W.current_field = oc.make_current_field(
        current_mode, sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None
    )
    E.partner.W.flow_wrap = None
    E.partner.W.set_current(True)
    E.move(140.0)
    row = _run_one_closed_loop(E, fk, um, seed, sar, cab, cfg, p_arrival, truth, srand, off_min, on_min)
    print(
        f"  [Seed {seed:2d} | {fk:6s} | {um:9s}] Found={str(row['found']):5s} "
        f"Tfind={str(row['tfind_min']):>6s}m Ghost={row['ghost_clear_events']:2d} "
        f"UAV_err={row['mean_uav_nav_err_m']:6.1f}m a_uav={row['mean_alpha_uav']:.3f} ({row['wall_s']:.1f}s)",
        flush=True,
    )
    return row


def _summarize(rows: List[Dict], search_min: float) -> Dict:
    df = pd.DataFrame(rows)
    summary = {}
    for fk in FILTER_LEVELS:
        summary[fk] = {}
        for um in UPDATE_MODES:
            sub = df[(df["filter"] == fk) & (df["update_mode"] == um)]
            if sub.empty:
                continue
            fsub = sub[sub["found"]]
            summary[fk][um] = {
                "N": int(len(sub)),
                "found_count": int(sub["found"].sum()),
                "success_rate_pct": round(float(100.0 * sub["found"].mean()), 1),
                "tfind_penalized_mean_min": round(float(sub["tfind_min"].fillna(search_min).mean()), 2),
                "tfind_median_min": None if fsub.empty else round(float(fsub["tfind_min"].median()), 2),
                "nav_miss_total": int(sub["nav_miss_events"].sum()),
                "ghost_clear_events_total": int(sub["ghost_clear_events"].sum()),
                "ghost_cleared_mass_mean": round(float(sub["ghost_cleared_mass_victim"].mean()), 6),
                "false_coverage_mean_pct": round(float(sub["false_coverage_pct"].mean()), 2),
                "mean_uav_nav_err_m": round(float(sub["mean_uav_nav_err_m"].mean()), 1),
                "mean_usv_nav_err_m": round(float(sub["mean_usv_nav_err_m"].mean()), 1),
                "mean_alpha_uav": round(float(sub["mean_alpha_uav"].mean()), 3),
                "mean_alpha_usv": round(float(sub["mean_alpha_usv"].mean()), 3),
            }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Method A Live Closed-Loop Paired Standard vs P-Aware Evaluation")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--search-min", type=float, default=15.0)
    ap.add_argument("--off-min", type=float, default=10.0)
    ap.add_argument("--on-min", type=float, default=5.0)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--current-mode", type=str, default="sar_v6")
    ap.add_argument("--lab-dir", type=str, required=True)
    ap.add_argument("--sar-dir", type=str, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--filters", type=str, default="", help="Optional comma-separated filter subset")
    ap.add_argument("--out-json", type=str, default="methodA_cov_aware_results.json")
    ap.add_argument("--out-csv", type=str, default="methodA_cov_aware_results.csv")
    args = ap.parse_args()

    t0 = time.time()
    rows: List[Dict] = []
    done_keys = set()
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
        rows = prev.get("rows", [])
        done_keys = {(r["seed"], r["filter"], r["update_mode"]) for r in rows}
        print(f"Resuming: {len(done_keys)} (seed, filter, mode) runs already done.", flush=True)

    tasks = []
    for s in range(args.seed_start, args.seed_start + args.seeds):
        active_f = [x.strip() for x in args.filters.split(",") if x.strip()] if args.filters else list(FILTER_LEVELS)
        for fk in active_f:
            for um in UPDATE_MODES:
                if (s, fk, um) in done_keys:
                    continue
                if fk == "oracle" and um == "cov_aware":
                    continue  # Mirrored from oracle standard automatically
                tasks.append((s, fk, um, args.lab_dir, args.sar_dir, args.dx, args.search_min, args.off_min, args.on_min, args.current_mode))

    print(f"Dispatching {len(tasks)} live closed-loop Method A runs (workers={args.workers})...", flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_worker_single_task, t) for t in tasks]
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                if row["filter"] == "oracle" and row["update_mode"] == "standard":
                    r_oc = dict(row)
                    r_oc["update_mode"] = "cov_aware"
                    rows.append(r_oc)
                summary = _summarize(rows, args.search_min)
                n_seeds = len({r["seed"] for r in rows})
                out_obj = {
                    "meta": {
                        "seeds": n_seeds, "total_runs": len(rows), "dx_m": args.dx,
                        "search_min": args.search_min, "gnss_off_min": args.off_min,
                        "gnss_on_min": args.on_min, "current_mode": args.current_mode,
                        "wall_time_s": round(time.time() - t0, 1),
                    },
                    "summary": summary,
                    "rows": rows,
                }
                with open(args.out_json, "w", encoding="utf-8") as f:
                    json.dump(out_obj, f, indent=2)
                pd.DataFrame(rows).to_csv(args.out_csv, index=False)

    summary = _summarize(rows, args.search_min)
    print("\n=== METHOD A (LIVE CLOSED-LOOP) STANDARD vs P-AWARE SUMMARY ===")
    for fk in FILTER_LEVELS:
        if fk not in summary or "standard" not in summary[fk] or "cov_aware" not in summary[fk]:
            continue
        st = summary[fk]["standard"]
        ca = summary[fk]["cov_aware"]
        print(
            f"{fk:7s} | STD: Found={st['found_count']:2d}/{st['N']} ({st['success_rate_pct']:5.1f}%), "
            f"Tpen={st['tfind_penalized_mean_min']:5.2f}m, Ghost={st['ghost_clear_events_total']:3d} (m={st['ghost_cleared_mass_mean']:.5f}), "
            f"UAV_err={st['mean_uav_nav_err_m']:6.1f}m"
        )
        print(
            f"        | COV: Found={ca['found_count']:2d}/{ca['N']} ({ca['success_rate_pct']:5.1f}%), "
            f"Tpen={ca['tfind_penalized_mean_min']:5.2f}m, Ghost={ca['ghost_clear_events_total']:3d} (m={ca['ghost_cleared_mass_mean']:.5f}), "
            f"UAV_err={ca['mean_uav_nav_err_m']:6.1f}m [a_uav={ca['mean_alpha_uav']:.3f}, a_usv={ca['mean_alpha_usv']:.3f}]"
        )
    print(f"Saved {args.out_json} & {args.out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
