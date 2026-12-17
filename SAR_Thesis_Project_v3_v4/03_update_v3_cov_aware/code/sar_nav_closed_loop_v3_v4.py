#!/usr/bin/env python3
"""sar_nav_closed_loop_v3_v4.py -- Paired 3-Way Live Closed-Loop Method A Benchmark:
  1. standard        : Baseline Certainty-Equivalence Bayes + Original Greedy Planner
  2. cov_aware_v3    : V3 Local Peak-Attenuated Hard-Cutoff Bayes + Cooldown PrecisionGatedCoverage
  3. v4_smart_planner: V3 Belief + V4 Smart Planner (G_nav + Path Utility + CMV + Turn Penalty)

Features:
  - Shared per-seed 140s GNSS-ON warm-up via copy.deepcopy(E_warm)
  - Incremental --resume checkpointing to JSON & CSV after every completed seed
  - Automatic paired McNemar & Wilcoxon statistical comparison at completion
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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

FILTER_LEVELS = ("oracle", "coop", "purple", "model", "normal")
UPDATE_MODES = ("standard", "cov_aware_v3", "v4_smart_planner")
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


def _get_filter_pos_xy(eng, filter_key: str) -> Tuple[float, float]:
    if filter_key == "oracle":
        p = eng.true_ned()
        return float(p[1]), float(p[0])
    kf = {"normal": eng.W.kf, "model": eng.W.kfm, "purple": eng.W.kfc, "coop": eng.W.kfo}[filter_key]
    p = kf.p if hasattr(kf, "p") else kf.x
    return float(p[1]), float(p[0])


def _get_filter_pos_cov(eng, filter_key: str, cab) -> np.ndarray:
    if filter_key == "oracle":
        return np.zeros((2, 2), dtype=float)
    kf = {"normal": eng.W.kf, "model": eng.W.kfm, "purple": eng.W.kfc, "coop": eng.W.kfo}[filter_key]
    return cab.extract_enu_pos_cov(kf.P)


def _get_true_pos_xy(eng) -> Tuple[float, float]:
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


def _lock_engine_dwell(eng, tx, ty, is_uav: bool = True):
    if np.isnan(tx) or np.isnan(ty):
        return
    pt = [float(ty), float(tx), -50.0] if is_uav else [float(ty), float(tx)]
    eng.W.pilot.wp = np.array([pt, pt], dtype=float)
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


def _build_sar_env(sar, dx: float = 40.0, search_min: float = 50.0):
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


def _run_one_closed_loop(
    E, filter_key: str, update_mode: str, seed: int, sar, cab, pv4, v4cfg,
    cfg, p_arrival, truth, sensor_random, off_min: float, on_min: float
) -> Dict:
    t_wall0 = time.perf_counter()
    _configure_steer_mode(E, filter_key)
    uav_hat0 = _get_filter_pos_xy(E, filter_key)
    usv_hat0 = _get_filter_pos_xy(E.partner, filter_key)
    uav_true_prev = _get_true_pos_xy(E)
    usv_true_prev = _get_true_pos_xy(E.partner)

    use_cov_update = update_mode in ("cov_aware_v3", "v4_smart_planner")
    use_v4_planner = update_mode == "v4_smart_planner"

    P = p_arrival.copy()
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt
    believed_cov = np.zeros_like(P)
    # [DERIVED] cooldown_s = 2 * midcourseReplanInterval (prevents immediate revisit oscillation)
    cooldown_s = 2.0 * float(getattr(cfg, "midcourseReplanInterval", 60.0))
    pg_cov = cab.PrecisionGatedCoverage(P.shape, cooldown_s=cooldown_s)
    true_cov = np.zeros_like(P)
    heading_cache: Dict[str, float] = {}

    uav = sar.create_agent("UAV", list(uav_hat0), cfg.uavSpeed, cfg.uavPDmax, cfg.uavSensorSigma, cfg.uavSensorRadius,
                           cfg.uavSensingDuration, cfg.uavEndurance, cfg.uavTransitDetectionEnabled,
                           cfg.uavReferenceExposure, cfg.uavTransitEfficiency, cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel)
    usv = sar.create_agent("USV", list(usv_hat0), cfg.usvSpeed, cfg.usvPDmax, cfg.usvSensorSigma, cfg.usvSensorRadius,
                           cfg.usvSensingDuration, cfg.usvEndurance, cfg.usvTransitDetectionEnabled,
                           cfg.usvReferenceExposure, cfg.usvTransitEfficiency, cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel)

    cov_uav0 = _get_filter_pos_cov(E, filter_key, cab)
    cov_usv0 = _get_filter_pos_cov(E.partner, filter_key, cab)
    if use_v4_planner:
        pv4.plan_joint_cmv_v4(
            uav, usv, P, believed_cov, believed_cov, X, Y, cfg,
            cov_uav0, cov_usv0, heading_cache, 0.0, v4cfg
        )
    else:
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

        if math.hypot(uav_hat[0] - uav_prev_hat[0], uav_hat[1] - uav_prev_hat[1]) > 1.0:
            heading_cache["UAV"] = math.atan2(uav_hat[1] - uav_prev_hat[1], uav_hat[0] - uav_prev_hat[0])
        if math.hypot(usv_hat[0] - usv_prev_hat[0], usv_hat[1] - usv_prev_hat[1]) > 0.5:
            heading_cache["USV"] = math.atan2(usv_hat[1] - usv_prev_hat[1], usv_hat[0] - usv_prev_hat[0])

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
                    _lock_engine_dwell(eng_ag, ag.targetX, ag.targetY, is_uav=is_uav)
            elif ag.state == "sensing":
                exp = min(dt, max(ag.dwellRemaining, 0.0))
                ag.lastStepExposureDuration = exp
                ag.dwellExposureSeconds += exp
                ag.dwellRemaining = max(0.0, ag.dwellRemaining - exp)
                if ag.dwellRemaining <= 1e-12:
                    sense_now, ag.state, ag.targetX, ag.targetY = True, "idle", np.nan, np.nan
                else:
                    _lock_engine_dwell(eng_ag, ag.targetX, ag.targetY, is_uav=is_uav)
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

        # Transit negative updates
        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st, sig_pos, a_hist in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st, cov_uav, alpha_uav_hist),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st, cov_usv, alpha_usv_hist),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                P_bef = P[r0:r1, c0:c1].copy()
                if use_cov_update:
                    P, pd_hat, pd_nom, _, alpha = cab.apply_v3_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt, sig_pos, sar
                    )
                    pg_cov.update(pd_nom, alpha, cur_t)
                    believed_cov = pg_cov.cov_raw
                    a_hist.append(alpha)
                else:
                    P, pd_hat, _ = sar.apply_transit_negative_update(P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt)
                    believed_cov = sar.update_coverage(believed_cov, pd_hat)
                    a_hist.append(1.0)
                pd_tm = _true_transit_pd_map(sar, X, Y, p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag, prev_st, cfg, dt)
                true_cov = sar.update_coverage(true_cov, pd_tm)
                d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
                d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
                if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and chk.distance > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                    ghost_clear_events += 1
                    ghost_cleared_mass += float((P_bef * pd_hat[r0:r1, c0:c1]).sum())

        # Scheduled dwell negative updates
        for ag, sense_now, p_cur_t, sig_pos, a_hist in (
            (uav, uav_sense_now, uav_true, cov_uav, alpha_uav_hist),
            (usv, usv_sense_now, usv_true, cov_usv, alpha_usv_hist),
        ):
            if not sense_now:
                continue
            _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
            P_bef = P[r0:r1, c0:c1].copy()
            if use_cov_update:
                P, pd_hat, pd_nom, _, alpha = cab.apply_v3_scheduled_negative_update(
                    P, X, Y, ag, cfg, sig_pos, sar
                )
                pg_cov.update(pd_nom, alpha, cur_t)
                believed_cov = pg_cov.cov_raw
                a_hist.append(alpha)
            else:
                P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, t_cur_x, t_cur_y, cfg)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                a_hist.append(1.0)
            ag.searchCount += 1
            pd_dm = _true_dwell_pd_map(sar, X, Y, p_cur_t[0], p_cur_t[1], ag, cfg)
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
        uav_cov_plan = pg_cov.effective_coverage(alpha_uav_now, cur_t) if use_cov_update else believed_cov
        usv_cov_plan = pg_cov.effective_coverage(alpha_usv_now, cur_t) if use_cov_update else believed_cov

        if use_v4_planner:
            if cfg.midcourseReplanEnabled:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                if pv4.maybe_midcourse_replan_v4(uav, P, uav_cov_plan, X, Y, cfg, res_u, (usv.x, usv.y), cov_uav, heading_cache, cur_t, v4cfg):
                    _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
                if pv4.maybe_midcourse_replan_v4(usv, P, usv_cov_plan, X, Y, cfg, res_s, (uav.x, uav.y), cov_usv, heading_cache, cur_t, v4cfg):
                    _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)
            u_asgn, s_asgn = pv4.plan_joint_cmv_v4(
                uav, usv, P, uav_cov_plan, usv_cov_plan, X, Y, cfg,
                cov_uav, cov_usv, heading_cache, cur_t, v4cfg
            )
            if u_asgn:
                _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
            if s_asgn:
                _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)
        else:
            if cfg.midcourseReplanEnabled:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                if sar.maybe_midcourse_replan(uav, P, uav_cov_plan, X, Y, cfg, res_u, abs_cur_t, cur_t):
                    _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and usv.state != "idle") else []
                if sar.maybe_midcourse_replan(usv, P, usv_cov_plan, X, Y, cfg, res_s, abs_cur_t, cur_t):
                    _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)
            if uav.state == "idle" and uav.active:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                uav = sar.plan_agent_target(uav, P, uav_cov_plan, X, Y, cfg, res_u, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")
                _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
            if usv.state == "idle" and usv.active:
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and usv.state != "idle") else []
                usv = sar.plan_agent_target(usv, P, usv_cov_plan, X, Y, cfg, res_s, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")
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


def _append_ckpt_row(ckpt_path: Optional[str], row: Dict) -> None:
    """Append one completed simulation row to this seed's exclusive JSONL checkpoint and fsync."""
    if not ckpt_path:
        return
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    with open(ckpt_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_ckpt_rows(ckpt_dir: str) -> List[Dict]:
    """Load all valid JSONL checkpoint rows across all per-seed checkpoint files."""
    loaded: List[Dict] = []
    if not os.path.isdir(ckpt_dir):
        return loaded
    for name in sorted(os.listdir(ckpt_dir)):
        if not name.endswith(".jsonl"):
            continue
        path = os.path.join(ckpt_dir, name)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    loaded.append(json.loads(s))
                except json.JSONDecodeError:
                    # Ignore a trailing half-written line only if a worker died mid-write
                    continue
    return loaded


def _dedup_rows(rows: List[Dict]) -> List[Dict]:
    """Deduplicate rows by (seed, filter, update_mode), keeping the latest entry, sorted cleanly."""
    by_key: Dict[Tuple[int, str, str], Dict] = {}
    for r in rows:
        key = (int(r["seed"]), str(r["filter"]), str(r["update_mode"]))
        by_key[key] = r
    return [by_key[k] for k in sorted(by_key.keys())]


def _write_outputs_atomic(rows: List[Dict], args, t0: float) -> Dict:
    """Atomically write summary JSON and flat CSV from the deduplicated row list."""
    clean_rows = _dedup_rows(rows)
    summary = _summarize(clean_rows, args.search_min)
    out_obj = {
        "meta": {
            "seeds": len({r["seed"] for r in clean_rows}),
            "total_runs": len(clean_rows),
            "dx_m": args.dx,
            "search_min": args.search_min,
            "gnss_off_min": args.off_min,
            "gnss_on_min": args.on_min,
            "current_mode": args.current_mode,
            "filter_type": args.filter_type,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "rows": clean_rows,
    }
    for out_path in (args.out_json, args.out_csv):
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    tmp_json = f"{args.out_json}.tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_json, args.out_json)

    tmp_csv = f"{args.out_csv}.tmp"
    pd.DataFrame(clean_rows).to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, args.out_csv)
    return summary


def _worker_seed_bundle(args) -> List[Dict]:
    """Run all requested (filter, mode) pairs for ONE seed sharing a single 140s warm-up."""
    seed, pairs, lab_dir, sar_dir, dx, search_min, off_min, on_min, current_mode, filter_type, ckpt_path = args
    for d in (THIS_DIR, lab_dir, sar_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    _patch_deepcopy_safety()
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    import ocean_currents as oc
    import cov_aware_v3 as cab
    import planner_v4 as pv4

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

    se_cfg = se.default_config()
    se_cfg["filter"]["eskf"] = 1 if filter_type == "eskf" else 0
    E_warm = se.Engine(se_cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E_warm.partner.W.current_field = oc.make_current_field(
        current_mode, sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None
    )
    E_warm.partner.W.flow_wrap = None
    E_warm.partner.W.set_current(True)
    E_warm.move(140.0)

    v4cfg = pv4.PlannerV4Config()
    out_rows: List[Dict] = []
    for fk, um in pairs:
        if fk == "oracle" and um == "cov_aware_v3" and ("oracle", "standard") in pairs:
            continue  # Identical to oracle standard; mirrored below
        E_run = copy.deepcopy(E_warm)
        row = _run_one_closed_loop(E_run, fk, um, seed, sar, cab, pv4, v4cfg, cfg, p_arrival, truth, srand, off_min, on_min)
        row["filter_type"] = filter_type
        out_rows.append(row)
        _append_ckpt_row(ckpt_path, row)
        print(
            f"  [Seed {seed:2d} | {fk:6s} | {um:16s}] Found={str(row['found']):5s} "
            f"Tfind={str(row['tfind_min']):>6s}m Ghost={row['ghost_clear_events']:2d} "
            f"UAV_err={row['mean_uav_nav_err_m']:6.1f}m a_uav={row['mean_alpha_uav']:.3f} ({row['wall_s']:.1f}s)",
            flush=True,
        )
        if fk == "oracle" and um == "standard" and ("oracle", "cov_aware_v3") in pairs:
            r_oc = dict(row)
            r_oc["update_mode"] = "cov_aware_v3"
            out_rows.append(r_oc)
            _append_ckpt_row(ckpt_path, r_oc)
    return out_rows


def _summarize(rows: List[Dict], search_min: float) -> Dict:
    df = pd.DataFrame(rows)
    summary: Dict = {}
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
            }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired 3-Way Method A Benchmark: Standard vs V3 vs V4")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--search-min", type=float, default=50.0)
    ap.add_argument("--off-min", type=float, default=10.0)
    ap.add_argument("--on-min", type=float, default=5.0)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--current-mode", type=str, default="sar_v6")
    ap.add_argument("--filter-type", choices=["ekf", "eskf"], default="eskf")
    ap.add_argument("--lab-dir", type=str, required=True)
    ap.add_argument("--sar-dir", type=str, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--filters", type=str, default="", help="Optional comma-separated filter subset")
    ap.add_argument("--modes", type=str, default="", help="Optional comma-separated mode subset")
    ap.add_argument("--out-json", type=str, default="methodA_v3_v4_results.json")
    ap.add_argument("--out-csv", type=str, default="methodA_v3_v4_results.csv")
    args = ap.parse_args()

    t0 = time.time()
    ckpt_dir = f"{args.out_json}.ckpt"
    rows: List[Dict] = []
    done_keys = set()
    if args.resume:
        if os.path.exists(args.out_json):
            with open(args.out_json, "r", encoding="utf-8") as f:
                prev = json.load(f)
            rows.extend(prev.get("rows", []))
        rows.extend(_load_ckpt_rows(ckpt_dir))
        rows = _dedup_rows(rows)
        done_keys = {(int(r["seed"]), str(r["filter"]), str(r["update_mode"])) for r in rows}
        if done_keys:
            print(f"Resuming: {len(done_keys)} runs already done (json + per-run ckpt).", flush=True)
            _write_outputs_atomic(rows, args, t0)
    elif os.path.isdir(ckpt_dir):
        for name in os.listdir(ckpt_dir):
            if name.endswith(".jsonl"):
                os.remove(os.path.join(ckpt_dir, name))

    active_f = [x.strip() for x in args.filters.split(",") if x.strip()] if args.filters else list(FILTER_LEVELS)
    active_m = [x.strip() for x in args.modes.split(",") if x.strip()] if args.modes else list(UPDATE_MODES)

    seed_tasks = []
    for s in range(args.seed_start, args.seed_start + args.seeds):
        pairs = [(fk, um) for fk in active_f for um in active_m if (s, fk, um) not in done_keys]
        if pairs:
            ckpt_path = os.path.join(ckpt_dir, f"seed_{s:04d}.jsonl")
            seed_tasks.append((s, pairs, args.lab_dir, args.sar_dir, args.dx, args.search_min, args.off_min, args.on_min, args.current_mode, args.filter_type, ckpt_path))

    print(f"Dispatching {len(seed_tasks)} seed bundles (workers={args.workers}, search_min={args.search_min})...", flush=True)
    if seed_tasks:
        os.makedirs(ckpt_dir, exist_ok=True)
        last_written_count = len(rows)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            pending = {ex.submit(_worker_seed_bundle, t) for t in seed_tasks}
            while pending:
                done, pending = wait(pending, timeout=15.0, return_when=FIRST_COMPLETED)
                for fut in done:
                    rows.extend(fut.result())
                # Sync any per-run JSONL checkpoints written by still-running workers
                ckpt_rows = _load_ckpt_rows(ckpt_dir)
                if ckpt_rows:
                    rows = _dedup_rows(rows + ckpt_rows)
                else:
                    rows = _dedup_rows(rows)
                if len(rows) > last_written_count or done:
                    _write_outputs_atomic(rows, args, t0)
                    last_written_count = len(rows)

    summary = _summarize(rows, args.search_min)
    print("\n=== PAIRED 3-WAY SUMMARY: STANDARD vs V3 vs V4 SMART PLANNER ===")
    for fk in active_f:
        if fk not in summary:
            continue
        for um in active_m:
            if um not in summary[fk]:
                continue
            st = summary[fk][um]
            print(
                f"{fk:7s} | {um:16s}: Found={st['found_count']:2d}/{st['N']} ({st['success_rate_pct']:5.1f}%), "
                f"Tmed={str(st['tfind_median_min']):>5s}m, Tpen={st['tfind_penalized_mean_min']:5.2f}m, "
                f"GhostM={st['ghost_cleared_mass_mean']:.6f}, UAV_err={st['mean_uav_nav_err_m']:5.1f}m"
            )
    print(f"Saved {args.out_json} & {args.out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
