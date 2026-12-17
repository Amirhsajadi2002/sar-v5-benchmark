#!/usr/bin/env python3
"""sar_nav_closed_loop_eval.py -- Full 6-DOF Closed-Loop SAR-Navigation Coupling (Method A).

Optimized with per-seed shared 140s GNSS-ON calibration warm-up (copy.deepcopy) and
automatic per-seed checkpointing (--resume) for seamless large-scale runs (e.g. 200 seeds).
All original project files (studio_engine.py, SAR_V6_Bayes_Scaled.py, etc.) remain untouched.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FILTER_LEVELS = ("oracle", "coop", "purple", "model", "normal")
FILTER_LABELS = {
    "oracle": "Oracle (Truth Pilot & Position)",
    "coop":   "Full Coop v14 (Closed-Loop)",
    "purple": "Purple Model+Flow (Closed-Loop)",
    "model":  "Model-Only (Closed-Loop)",
    "normal": "Normal INS (Closed-Loop)",
}
STEER_MAP = {"oracle": "coop", "coop": "coop", "purple": "current", "model": "model", "normal": "normal"}



class SARUnifiedCurrentField:
    """Exact unified SAR_V6_Bayes_Scaled nonlinear ocean current + mismatch in NED."""
    def __init__(self, sar, t0_abs=1360.0):
        self.sar = sar
        self.t0_abs = float(t0_abs)
        self.mean = np.zeros(2)
        self.amp = 0.0

    def __call__(self, x_N, y_E, t):
        sar = self.sar
        X = float(np.clip(y_E, 0.0, sar.Lx))
        Y = float(np.clip(x_N, 0.0, sar.Ly))
        tt = self.t0_abs + float(t)
        vx, vy = sar.nonlinear_current_field_reference(X, Y, tt, sar.Lx, sar.Ly)
        dvx, dvy = sar.true_current_mismatch(X, Y, tt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY)
        return np.array([float(vy + dvy), float(vx + dvx)], dtype=float)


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


def _get_filter_pos_xy(eng, filter_key):
    if filter_key == "oracle":
        p = eng.true_ned()
        return float(p[1]), float(p[0])
    kf = {"normal": eng.W.kf, "model": eng.W.kfm, "purple": eng.W.kfc, "coop": eng.W.kfo}[filter_key]
    return float(kf.x[1]), float(kf.x[0])


def _get_true_pos_xy(eng):
    p = eng.true_ned()
    return float(p[1]), float(p[0])


def _set_engine_target(eng, tx, ty, cur_x, cur_y, is_uav=True):
    if np.isnan(tx) or np.isnan(ty):
        return
    if is_uav:
        eng.W.pilot.wp = np.array([[float(cur_y), float(cur_x), -50.0], [float(ty), float(tx), -50.0]], dtype=float)
    else:
        eng.W.pilot.wp = np.array([[float(cur_y), float(cur_x)], [float(ty), float(tx)]], dtype=float)
    eng.W.pilot.k = 1
    eng.W.pilot.done = False


def _configure_steer_mode(E, filter_key):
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


def _victim_nbhd_mass(P, x_arr, y_arr, vx, vy, half_w=1):
    c = _grid_idx(vx, x_arr)
    r = _grid_idx(vy, y_arr)
    r0, r1 = max(0, r - half_w), min(P.shape[0], r + half_w + 1)
    c0, c1 = max(0, c - half_w), min(P.shape[1], c + half_w + 1)
    return float(P[r0:r1, c0:c1].sum()), (r0, r1, c0, c1)


def _true_transit_pd_map(sar, X, Y, prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, cfg, dt):
    if prev_state != "moving" or not agent.transitDetectionEnabled:
        return np.zeros_like(X)
    ax, ay, tau, subDt, eff = sar.sensor_exposure_quadrature(prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, dt, 5)
    if tau.size == 0:
        return np.zeros_like(X)
    lam = sar.sensor_hazard_rate(agent) * eff
    haz = np.zeros_like(X)
    for j in range(tau.size):
        dmap = np.hypot(X - ax[j], Y - ay[j])
        haz += lam * subDt * sar.sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    return -np.expm1(-haz)


def _true_dwell_pd_map(sar, X, Y, cur_tx, cur_ty, agent, cfg):
    dmap = np.hypot(X - cur_tx, Y - cur_ty)
    lam = sar.sensor_hazard_rate(agent)
    w = sar.sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    pd_map = -np.expm1(-(lam * w * agent.dwellExposureSeconds))
    pd_map[dmap > agent.sensorRadius] = 0.0
    return pd_map


def _build_sar_env(sar, dx=40.0, search_min=15.0):
    dy = dx
    x = np.arange(0.0, sar.Lx + dx / 2, dx)
    y = np.arange(0.0, sar.Ly + dy / 2, dy)
    X, Y = np.meshgrid(x, y)
    P0 = np.exp(-0.5 * (((X - sar.x0) ** 2 + (Y - sar.y0) ** 2) / sar.sigma0 ** 2))
    P0 /= P0.sum()
    depSteps = sar.mround((sar.deploymentDelay - sar.SIM_START) / sar.dt)
    searchDuration = float(search_min) * 60.0
    searchSteps = sar.mround(searchDuration / sar.dt)
    P = sar.incident_time_cdf(sar.SIM_START) * P0
    for k in range(1, depSteps + 1):
        tprev = sar.SIM_START + (k - 1) * sar.dt
        tcur = sar.SIM_START + k * sar.dt
        P, _ = sar.predict_belief_one_step(P, X, Y, tprev, sar.dt, dx, dy, sar.D_parallel, sar.D_perp, sar.Lx, sar.Ly)
        inj = sar.incident_time_cdf(tcur) - sar.incident_time_cdf(tprev)
        if inj > 0:
            P = P + inj * P0
    cfg = sar.SimpleNamespace(
        Lx=sar.Lx, Ly=sar.Ly, dx=dx, dy=dy, x=x, y=y, X=X, Y=Y, Nx=len(x), Ny=len(y), dt=sar.dt,
        D_parallel=sar.D_parallel, D_perp=sar.D_perp, deploymentDelay=sar.deploymentDelay, deploymentSteps=depSteps,
        simStart=sar.SIM_START, incidentTimeUncertainty=sar.INCIDENT_TIME_UNCERTAINTY,
        incidentTimeDistribution=sar.INCIDENT_TIME_DISTRIBUTION, searchDuration=searchDuration,
        searchSteps=searchSteps, searchSnapshotMinutes=sar.searchSnapshotMinutes,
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


def _run_filter_from_engine(E, filter_key, seed, sar, cfg, Parrival, truth, sensor_random, off_min, on_min):
    t_wall0 = time.perf_counter()
    _configure_steer_mode(E, filter_key)
    uav_hat0 = _get_filter_pos_xy(E, filter_key)
    usv_hat0 = _get_filter_pos_xy(E.partner, filter_key)
    uav_true_prev = _get_true_pos_xy(E)
    usv_true_prev = _get_true_pos_xy(E.partner)

    P = Parrival.copy()
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt
    believed_cov = np.zeros_like(P)
    true_cov = np.zeros_like(P)
    bel_cov_ag = {"UAV": np.zeros_like(P), "USV": np.zeros_like(P)}
    tru_cov_ag = {"UAV": np.zeros_like(P), "USV": np.zeros_like(P)}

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
    nav_miss_steps = nav_miss_events = ghost_clear_events = 0
    nav_miss_events_ag = {"UAV": 0, "USV": 0}
    ghost_clear_events_ag = {"UAV": 0, "USV": 0}
    ghost_cleared_mass_ag = {"UAV": 0.0, "USV": 0.0}
    in_miss = {"UAV": False, "USV": False}
    ghost_cleared_mass_victim = 0.0
    uav_nav_errs, usv_nav_errs = [], []
    uav_dist_m, usv_dist_m = 0.0, 0.0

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
                nav_miss_steps += 1
                if not in_miss[ag.name]:
                    nav_miss_events += 1
                    nav_miss_events_ag[ag.name] += 1
                    in_miss[ag.name] = True
            else:
                in_miss[ag.name] = False

        if uav_chk.detected or usv_chk.detected:
            use_uav = (uav_chk.searchTime <= usv_chk.searchTime) if (uav_chk.detected and usv_chk.detected) else uav_chk.detected
            chosen = uav_chk if use_uav else usv_chk
            found, found_by, found_time_min = True, ("UAV" if use_uav else "USV"), chosen.searchTime / 60.0
            break

        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                P_bef = P[r0:r1, c0:c1].copy()
                P, pd_hat, _ = sar.apply_transit_negative_update(P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                bel_cov_ag[ag.name] = sar.update_coverage(bel_cov_ag[ag.name], pd_hat)
                pd_tm = _true_transit_pd_map(sar, X, Y, p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag, prev_st, cfg, dt)
                true_cov = sar.update_coverage(true_cov, pd_tm)
                tru_cov_ag[ag.name] = sar.update_coverage(tru_cov_ag[ag.name], pd_tm)
                d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
                d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
                if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and chk.distance > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                    dm = float((P_bef * pd_hat[r0:r1, c0:c1]).sum())
                    ghost_clear_events += 1
                    ghost_clear_events_ag[ag.name] += 1
                    ghost_cleared_mass_victim += dm
                    ghost_cleared_mass_ag[ag.name] += dm

        for ag, sense_now, p_cur_t in ((uav, uav_sense_now, uav_true), (usv, usv_sense_now, usv_true)):
            if not sense_now:
                continue
            _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
            P_bef = P[r0:r1, c0:c1].copy()
            P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, t_cur_x, t_cur_y, cfg)
            ag.searchCount += 1
            believed_cov = sar.update_coverage(believed_cov, pd_hat)
            bel_cov_ag[ag.name] = sar.update_coverage(bel_cov_ag[ag.name], pd_hat)
            pd_dm = _true_dwell_pd_map(sar, X, Y, p_cur_t[0], p_cur_t[1], ag, cfg)
            true_cov = sar.update_coverage(true_cov, pd_dm)
            tru_cov_ag[ag.name] = sar.update_coverage(tru_cov_ag[ag.name], pd_dm)
            d_true_now = math.hypot(p_cur_t[0] - t_cur_x, p_cur_t[1] - t_cur_y)
            d_hat_now = math.hypot(ag.x - t_cur_x, ag.y - t_cur_y)
            d_nav_now = math.hypot(ag.x - p_cur_t[0], ag.y - p_cur_t[1])
            if d_nav_now > 1e-6 and d_hat_now <= ag.sensorRadius and d_true_now > ag.sensorRadius and pd_hat[r0:r1, c0:c1].max() > 0.01:
                dm = float((P_bef * pd_hat[r0:r1, c0:c1]).sum())
                ghost_clear_events += 1
                ghost_clear_events_ag[ag.name] += 1
                ghost_cleared_mass_victim += dm
                ghost_cleared_mass_ag[ag.name] += dm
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
            res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
            usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_s, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")
            _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

        uav_dist_m += math.hypot(uav_true[0] - uav_true_prev[0], uav_true[1] - uav_true_prev[1])
        usv_dist_m += math.hypot(usv_true[0] - usv_true_prev[0], usv_true[1] - usv_true_prev[1])
        uav_true_prev, usv_true_prev = uav_true, usv_true

    bel_sum = float(believed_cov.sum())
    false_cov_pct = 100.0 * float(np.maximum(believed_cov - true_cov, 0.0).sum()) / max(bel_sum, 1e-9)
    uav_false_cov_pct = 100.0 * float(np.maximum(bel_cov_ag["UAV"] - tru_cov_ag["UAV"], 0.0).sum()) / max(float(bel_cov_ag["UAV"].sum()), 1e-9)
    usv_false_cov_pct = 100.0 * float(np.maximum(bel_cov_ag["USV"] - tru_cov_ag["USV"], 0.0).sum()) / max(float(bel_cov_ag["USV"].sum()), 1e-9)
    return {
        "seed": seed, "filter": filter_key, "found": bool(found), "found_by": found_by,
        "tfind_min": None if math.isnan(found_time_min) else round(float(found_time_min), 3),
        "nav_miss_steps": int(nav_miss_steps), "nav_miss_events": int(nav_miss_events),
        "ghost_clear_events": int(ghost_clear_events),
        "ghost_cleared_mass_victim": round(float(ghost_cleared_mass_victim), 6),
        "false_coverage_pct": round(float(false_cov_pct), 2),
        "uav_false_coverage_pct": round(float(uav_false_cov_pct), 2),
        "usv_false_coverage_pct": round(float(usv_false_cov_pct), 2),
        "uav_nav_miss_events": int(nav_miss_events_ag["UAV"]),
        "usv_nav_miss_events": int(nav_miss_events_ag["USV"]),
        "uav_ghost_clear_events": int(ghost_clear_events_ag["UAV"]),
        "usv_ghost_clear_events": int(ghost_clear_events_ag["USV"]),
        "uav_ghost_cleared_mass": round(float(ghost_cleared_mass_ag["UAV"]), 6),
        "usv_ghost_cleared_mass": round(float(ghost_cleared_mass_ag["USV"]), 6),
        "mean_uav_nav_err_m": round(float(np.mean(uav_nav_errs)) if uav_nav_errs else 0.0, 1),
        "max_uav_nav_err_m": round(float(np.max(uav_nav_errs)) if uav_nav_errs else 0.0, 1),
        "mean_usv_nav_err_m": round(float(np.mean(usv_nav_errs)) if usv_nav_errs else 0.0, 1),
        "max_usv_nav_err_m": round(float(np.max(usv_nav_errs)) if usv_nav_errs else 0.0, 1),
        "uav_dist_m": round(float(uav_dist_m), 1),
        "usv_dist_m": round(float(usv_dist_m), 1),
        "uav_searches": int(uav.searchCount), "usv_searches": int(usv.searchCount),
        "wall_s": round(time.perf_counter() - t_wall0, 1),
    }


def _worker_single_run(args):
    seed, fk, lab_dir, sar_dir, dx, search_min, off_min, on_min, current_mode, current_nc = args
    for d in (lab_dir, sar_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    _patch_deepcopy_safety()
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    if THIS_DIR not in sys.path:
        sys.path.insert(0, THIS_DIR)
    import ocean_currents as oc
    oc.bind_sar_module_current(sar, mode=current_mode, nc_path=current_nc)

    cfg, Parrival = _build_sar_env(sar, dx=dx, search_min=search_min)
    totalSteps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    truth = sar.build_truth_trajectory(
        sar.x0 + sar.TRUTH_INITIAL_OFFSET[0], sar.y0 + sar.TRUTH_INITIAL_OFFSET[1],
        totalSteps, sar.dt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    sensor_random = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}

    E = se.Engine(se.default_config(), "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    # Inject selected unified ocean current field (sar_v6 / persian_gulf / netcdf) into live 3-DOF USV physics
    E.partner.W.current_field = oc.make_current_field(current_mode, sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=current_nc)
    E.partner.W.flow_wrap = None
    E.partner.W.set_current(True)
    E.move(140.0)
    return _run_filter_from_engine(E, fk, seed, sar, cfg, Parrival, truth, sensor_random, off_min, on_min)


def main():
    ap = argparse.ArgumentParser(description="Full 6-DOF Closed-Loop SAR-Navigation Coupling (Method A) with --resume")
    ap.add_argument("--seeds", type=int, default=20, help="Number of seeds to run")
    ap.add_argument("--seed-start", type=int, default=1, help="First seed")
    ap.add_argument("--search-min", type=float, default=15.0, help="Closed-loop search horizon [min]")
    ap.add_argument("--off-min", type=float, default=10.0)
    ap.add_argument("--on-min", type=float, default=5.0)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--lab-dir", type=str, default=os.path.abspath(os.path.join(THIS_DIR, "..", "kalman_lab")))
    ap.add_argument("--sar-dir", type=str, default=THIS_DIR)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true", help="Resume from existing out-json checkpoint")
    ap.add_argument("--filters", type=str, default="", help="Optional comma-separated filter subset")
    ap.add_argument("--current-mode", type=str, default="sar_v6", choices=["sar_v6", "persian_gulf", "netcdf"], help="Unified ocean current mode for both victim and USV")
    ap.add_argument("--current-nc", type=str, default=None, help="Path to local CMEMS/HYCOM NetCDF (.nc) or CSV file when --current-mode netcdf")
    ap.add_argument("--out-json", type=str, default="sar_closed_loop_results.json")
    ap.add_argument("--out-csv", type=str, default="sar_closed_loop_results.csv")
    args = ap.parse_args()

    t0 = time.time()
    rows = []
    done_pairs = set()
    if args.resume and os.path.exists(args.out_json):
        prev = json.load(open(args.out_json))
        rows = prev.get("rows", [])
        done_pairs = {(r["seed"], r["filter"]) for r in rows}
        print(f"Resuming from {args.out_json}: {len(done_pairs)} (seed, filter) runs already completed.", flush=True)

    tasks = [
        (s, fk, args.lab_dir, args.sar_dir, args.dx, args.search_min, args.off_min, args.on_min, args.current_mode, args.current_nc)
        for s in range(args.seed_start, args.seed_start + args.seeds)
        for fk in ([x.strip() for x in args.filters.split(",") if x.strip()] if args.filters else FILTER_LEVELS)
        if (s, fk) not in done_pairs
    ]
    print(f"Running Method A: {len(tasks)} pending runs on {args.workers} workers...", flush=True)
    if tasks:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
            futs = [ex.submit(_worker_single_run, t) for t in tasks]
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                rows.append(r)
                print(
                    f"  [{k:2d}/{len(tasks)}] S{r['seed']} {r['filter']:7s} | found={str(r['found']):5s}({r['found_by']:3s}) "
                    f"t={str(r['tfind_min']):>6s}m | UAV_err={r['mean_uav_nav_err_m']:6.1f}m USV_err={r['mean_usv_nav_err_m']:5.1f}m "
                    f"| USV_srch={r['usv_searches']} | Ghost={r['ghost_clear_events']:2d} | FalseCov={r['false_coverage_pct']:5.1f}% ({r['wall_s']:.0f}s)",
                    flush=True,
                )
                df = pd.DataFrame(rows)
                df.to_csv(args.out_csv, index=False)
                json.dump({"meta": {"seeds": int(df["seed"].nunique()), "total_runs": len(rows), "search_min": args.search_min}, "rows": rows}, open(args.out_json, "w"), indent=2)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    summary = {}
    for fk in FILTER_LEVELS:
        sub = df[df["filter"] == fk]
        summary[fk] = {
            "label": FILTER_LABELS[fk], "N": int(len(sub)),
            "found_count": int(sub["found"].sum()),
            "found_by_uav": int((sub["found_by"] == "UAV").sum()),
            "found_by_usv": int((sub["found_by"] == "USV").sum()),
            "success_rate_pct": round(float(100.0 * sub["found"].mean()), 1),
            "tfind_penalized_mean_min": round(float(sub["tfind_min"].fillna(args.search_min).mean()), 2),
            "nav_miss_events_total": int(sub["nav_miss_events"].sum()),
            "ghost_clear_events_total": int(sub["ghost_clear_events"].sum()),
            "ghost_cleared_mass_mean": round(float(sub["ghost_cleared_mass_victim"].mean()), 5),
            "false_coverage_mean_pct": round(float(sub["false_coverage_pct"].mean()), 1),
            "mean_uav_nav_err_m": round(float(sub["mean_uav_nav_err_m"].mean()), 1),
            "mean_usv_nav_err_m": round(float(sub["mean_usv_nav_err_m"].mean()), 1),
            "mean_uav_searches": round(float(sub["uav_searches"].mean()), 1),
            "mean_usv_searches": round(float(sub["usv_searches"].mean()), 1),
        }
    json.dump({"meta": {"seeds": int(df["seed"].nunique()), "total_runs": len(rows), "search_min": args.search_min, "wall_s": round(time.time() - t0, 1)},
               "summary": summary, "rows": rows}, open(args.out_json, "w"), indent=2)
    print(f"Finished & saved {len(rows)} Method A runs to {args.out_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
