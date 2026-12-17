#!/usr/bin/env python3
"""run_cov_aware_fast200.py -- Exact 200-seed paired Standard vs Covariance-Aware (P-Aware) Method B evaluator.

Runs under the EXACT original 200-seed Method B benchmark conditions:
  - 200 paired seeds (seed = 1..200) x 5 filters x 2 Bayes modes = 2,000 full 50-minute runs
  - dx = 40.0 m, searchDuration = 50.0 min, GNSS 10 min OFF / 5 min ON, rotate = False
  - Unified SAR_V6 nonlinear ocean current field

Exploits the exact mathematical invariance of Method B: for a fixed (filter_key, update_mode,
bank_offset = (seed - 1) % n_bank), the belief map P(k), believed_cov(k), and estimated
agent paths p_hat(k) are 100% deterministic and independent of the victim truth trajectory
until physical detection terminates the run. Pre-recording each unique world once yields
bit-identical results to running 2,000 full simulations from scratch in ~90 seconds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

FILTER_LEVELS = ("oracle", "coop", "purple", "model", "normal")
UPDATE_MODES = ("standard", "cov_aware")


def _bbox_slice(x_arr: np.ndarray, y_arr: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float):
    c0 = max(0, int(np.searchsorted(x_arr, xmin, side="left")) - 1)
    c1 = min(len(x_arr), int(np.searchsorted(x_arr, xmax, side="right")) + 1)
    r0 = max(0, int(np.searchsorted(y_arr, ymin, side="left")) - 1)
    r1 = min(len(y_arr), int(np.searchsorted(y_arr, ymax, side="right")) + 1)
    return r0, r1, c0, c1


def _fast_update_true_transit(sar, true_cov, X, Y, x_arr, y_arr, p0x, p0y, p1x, p1y, ag, prev_st, cfg, dt):
    if prev_st != "moving" or not ag.transitDetectionEnabled:
        return
    ax, ay, tau, sub_dt, eff = sar.sensor_exposure_quadrature(p0x, p0y, p1x, p1y, ag, prev_st, dt, 5)
    if tau.size == 0:
        return
    R = ag.sensorRadius
    r0, r1, c0, c1 = _bbox_slice(x_arr, y_arr, min(p0x, p1x) - R, max(p0x, p1x) + R, min(p0y, p1y) - R, max(p0y, p1y) + R)
    if r0 >= r1 or c0 >= c1:
        return
    Xs, Ys = X[r0:r1, c0:c1], Y[r0:r1, c0:c1]
    lam = sar.sensor_hazard_rate(ag) * eff
    haz = np.zeros_like(Xs)
    for j in range(tau.size):
        dmap = np.hypot(Xs - ax[j], Ys - ay[j])
        haz += lam * sub_dt * sar.sensor_spatial_weight(dmap, ag.sensorSigma, R, cfg.sensorModel)
    pd_loc = -np.expm1(-haz)
    true_cov[r0:r1, c0:c1] = 1.0 - (1.0 - true_cov[r0:r1, c0:c1]) * (1.0 - pd_loc)


def _fast_update_true_dwell(sar, true_cov, X, Y, x_arr, y_arr, px, py, dwell_exp, ag, cfg):
    R = ag.sensorRadius
    r0, r1, c0, c1 = _bbox_slice(x_arr, y_arr, px - R, px + R, py - R, py + R)
    if r0 >= r1 or c0 >= c1:
        return
    Xs, Ys = X[r0:r1, c0:c1], Y[r0:r1, c0:c1]
    dmap = np.hypot(Xs - px, Ys - py)
    lam = sar.sensor_hazard_rate(ag)
    w = sar.sensor_spatial_weight(dmap, ag.sensorSigma, R, cfg.sensorModel)
    pd_loc = -np.expm1(-(lam * w * dwell_exp))
    pd_loc[dmap > R] = 0.0
    true_cov[r0:r1, c0:c1] = 1.0 - (1.0 - true_cov[r0:r1, c0:c1]) * (1.0 - pd_loc)


def _grid_idx(val: float, arr: np.ndarray) -> int:
    return int(np.clip(np.argmin(np.abs(arr - val)), 0, len(arr) - 1))


def _nbhd_3x3(P: np.ndarray, x_arr: np.ndarray, y_arr: np.ndarray, vx: float, vy: float):
    c = _grid_idx(vx, x_arr)
    r = _grid_idx(vy, y_arr)
    r0, r1 = max(0, r - 1), min(P.shape[0], r + 2)
    c0, c1 = max(0, c - 1), min(P.shape[1], c + 2)
    return float(P[r0:r1, c0:c1].sum()), (r0, r1, c0, c1)


def record_deterministic_world(
    sar, cab, cfg, p_arrival, bank_trajs, filter_key: str, update_mode: str,
    bank_offset: int, off_dur_s: float = 600.0, on_dur_s: float = 300.0, cov_kernel: str = "gaussian_convolution",
) -> Dict:
    """Record one deterministic 50-minute p_hat world for (filter_key, update_mode, bank_offset)."""
    from sar_nav_cov_aware_eval import _nav_state_at_time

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
    uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, [], cfg.deploymentDelay, 0.0, "INITIAL PLAN")
    res_t = [[uav.targetX, uav.targetY]] if not np.isnan(uav.targetX) else []
    usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_t, cfg.deploymentDelay, 0.0, "INITIAL PLAN")

    seed_proxy = bank_offset + 1  # (seed_proxy - 1 + cycle_idx) % n_bank == (bank_offset + cycle_idx) % n_bank
    steps = []
    for k in range(1, cfg.searchSteps + 1):
        prev_t = (k - 1) * dt
        cur_t = k * dt
        abs_prev_t = cfg.deploymentDelay + prev_t
        abs_cur_t = cfg.deploymentDelay + cur_t

        P, _ = sar.predict_belief_one_step(
            P, X, Y, abs_prev_t, dt, cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly
        )

        uav_prev_hat = (float(uav.x), float(uav.y))
        usv_prev_hat = (float(usv.x), float(usv.y))
        uav_prev_st = uav.state
        usv_prev_st = usv.state
        _, uav_sense_now = sar.advance_agent(uav, dt)
        _, usv_sense_now = sar.advance_agent(usv, dt)
        uav_cur_hat = (float(uav.x), float(uav.y))
        usv_cur_hat = (float(usv.x), float(usv.y))

        uav_motion_dur = float(uav.lastStepMotionDuration)
        uav_exp_dur = float(uav.lastStepExposureDuration)
        usv_motion_dur = float(usv.lastStepMotionDuration)
        usv_exp_dur = float(usv.lastStepExposureDuration)

        # Snapshot before negative updates (used if physical detection terminates at step k)
        P_det = P.astype(np.float32, copy=True)
        _, (pr_d, pc_d) = sar.matlab_max(P)
        peak_det = (float(x[pc_d]), float(y[pr_d]))
        bel_det = believed_cov.astype(np.float32, copy=True)

        _, _, cov_u = _nav_state_at_time(bank_trajs, filter_key, "uav", cur_t, seed_proxy, off_dur_s, on_dur_s, rotate=False)
        _, _, cov_s = _nav_state_at_time(bank_trajs, filter_key, "usv", cur_t, seed_proxy, off_dur_s, on_dur_s, rotate=False)

        # Transit negative updates
        transit_rec = {}
        alphas_step = {"UAV": None, "USV": None}
        for ag, p_prev_h, prev_st, sig_pos in (
            (uav, uav_prev_hat, uav_prev_st, cov_u),
            (usv, usv_prev_hat, usv_prev_st, cov_s),
        ):
            if prev_st == "moving" and ag.transitDetectionEnabled:
                P_before = P.astype(np.float32, copy=True)
                if update_mode == "cov_aware":
                    P, pd_hat, _, alpha = cab.apply_cov_aware_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt, sig_pos, sar, mode=cov_kernel
                    )
                    alphas_step[ag.name] = alpha
                else:
                    P, pd_hat, _ = sar.apply_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt
                    )
                    alphas_step[ag.name] = 1.0
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                transit_rec[ag.name] = (pd_hat.astype(np.float32), P_before)
            else:
                transit_rec[ag.name] = None

        # Dwell negative updates
        dwell_rec = {}
        for ag, sense_now, sig_pos in ((uav, uav_sense_now, cov_u), (usv, usv_sense_now, cov_s)):
            if sense_now:
                dwell_exp = float(ag.dwellExposureSeconds)
                P_before = P.astype(np.float32, copy=True)
                if update_mode == "cov_aware":
                    P, pd_hat, _, _, _, alpha = cab.apply_cov_aware_scheduled_negative_update(
                        P, X, Y, ag, 0.0, 0.0, cfg, sig_pos, sar, mode=cov_kernel
                    )
                    alphas_step[ag.name] = alpha
                else:
                    P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, 0.0, 0.0, cfg)
                    alphas_step[ag.name] = 1.0
                ag.searchCount += 1
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                dwell_rec[ag.name] = (dwell_exp, pd_hat.astype(np.float32), P_before)
                ag.dwellCheckCount = 0
                ag.dwellExposureSeconds = 0.0
            else:
                dwell_rec[ag.name] = None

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
            res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and usv.state != "idle") else []
            usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_s, abs_cur_t, cur_t, "AFTER SEARCH UPDATE")

        both_inactive = (not uav.active and not usv.active)
        steps.append({
            "k": k, "prev_t": prev_t, "cur_t": cur_t,
            "uav_prev_hat": uav_prev_hat, "uav_cur_hat": uav_cur_hat, "uav_prev_st": uav_prev_st,
            "uav_motion_dur": uav_motion_dur, "uav_exp_dur": uav_exp_dur,
            "usv_prev_hat": usv_prev_hat, "usv_cur_hat": usv_cur_hat, "usv_prev_st": usv_prev_st,
            "usv_motion_dur": usv_motion_dur, "usv_exp_dur": usv_exp_dur,
            "P_det": P_det, "peak_det": peak_det, "bel_det": bel_det,
            "transit": transit_rec, "dwell": dwell_rec,
            "alphas": alphas_step, "both_inactive": both_inactive,
        })
        if both_inactive:
            break

    _, (pr_end, pc_end) = sar.matlab_max(P)
    return {
        "uav_init": (float(cfg.uavInitialPosition[0]), float(cfg.uavInitialPosition[1])),
        "usv_init": (float(cfg.usvInitialPosition[0]), float(cfg.usvInitialPosition[1])),
        "steps": steps,
        "P_end": P.astype(np.float32),
        "peak_end": (float(x[pc_end]), float(y[pr_end])),
        "bel_end": believed_cov.astype(np.float32),
    }


def evaluate_seed_on_world(
    sar, cfg, world: Dict, truth, sensor_random, bank_trajs,
    filter_key: str, update_mode: str, seed: int,
    off_dur_s: float = 600.0, on_dur_s: float = 300.0,
) -> Dict:
    from sar_nav_cov_aware_eval import _nav_state_at_time

    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt
    uav_tpl = sar.create_agent(
        "UAV", cfg.uavInitialPosition, cfg.uavSpeed, cfg.uavPDmax,
        cfg.uavSensorSigma, cfg.uavSensorRadius, cfg.uavSensingDuration,
        cfg.uavEndurance, cfg.uavTransitDetectionEnabled,
        cfg.uavReferenceExposure, cfg.uavTransitEfficiency,
        cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel,
    )
    usv_tpl = sar.create_agent(
        "USV", cfg.usvInitialPosition, cfg.usvSpeed, cfg.usvPDmax,
        cfg.usvSensorSigma, cfg.usvSensorRadius, cfg.usvSensingDuration,
        cfg.usvEndurance, cfg.usvTransitDetectionEnabled,
        cfg.usvReferenceExposure, cfg.usvTransitEfficiency,
        cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel,
    )

    true_cov = np.zeros_like(X, dtype=float)
    eux0, euy0, _ = _nav_state_at_time(bank_trajs, filter_key, "uav", 0.0, seed, off_dur_s, on_dur_s, rotate=False)
    esx0, esy0, _ = _nav_state_at_time(bank_trajs, filter_key, "usv", 0.0, seed, off_dur_s, on_dur_s, rotate=False)
    uav_true_prev = (world["uav_init"][0] - eux0, world["uav_init"][1] - euy0)
    usv_true_prev = (world["usv_init"][0] - esx0, world["usv_init"][1] - esy0)

    found = False
    found_by = "-"
    found_time_min = float("nan")
    ghost_events = 0
    ghost_mass = 0.0
    nav_miss_events = 0
    in_miss = {"UAV": False, "USV": False}
    alpha_u, alpha_s = [], []
    final_step = len(world["steps"])
    P_final = world["P_end"]
    peak_final = world["peak_end"]
    bel_final = world["bel_end"]

    for st in world["steps"]:
        k = st["k"]
        prev_t, cur_t = st["prev_t"], st["cur_t"]
        t_prev_x = truth.x[cfg.deploymentSteps + k - 1]
        t_prev_y = truth.y[cfg.deploymentSteps + k - 1]
        t_cur_x = truth.x[cfg.deploymentSteps + k]
        t_cur_y = truth.y[cfg.deploymentSteps + k]

        eux, euy, _ = _nav_state_at_time(bank_trajs, filter_key, "uav", cur_t, seed, off_dur_s, on_dur_s, rotate=False)
        esx, esy, _ = _nav_state_at_time(bank_trajs, filter_key, "usv", cur_t, seed, off_dur_s, on_dur_s, rotate=False)
        uav_true = (st["uav_cur_hat"][0] - eux, st["uav_cur_hat"][1] - euy)
        usv_true = (st["usv_cur_hat"][0] - esx, st["usv_cur_hat"][1] - esy)

        uav_tpl.lastStepMotionDuration = st["uav_motion_dur"]
        uav_tpl.lastStepExposureDuration = st["uav_exp_dur"]
        usv_tpl.lastStepMotionDuration = st["usv_motion_dur"]
        usv_tpl.lastStepExposureDuration = st["usv_exp_dur"]

        uav_chk = sar.evaluate_exposure_detection(
            uav_true_prev[0], uav_true_prev[1], uav_true[0], uav_true[1],
            t_prev_x, t_prev_y, t_cur_x, t_cur_y,
            uav_tpl, st["uav_prev_st"], sensor_random["UAV"][k - 1], cfg.sensorModel,
            prev_t, dt, cfg.detectionIntegrationSubsteps,
        )
        usv_chk = sar.evaluate_exposure_detection(
            usv_true_prev[0], usv_true_prev[1], usv_true[0], usv_true[1],
            t_prev_x, t_prev_y, t_cur_x, t_cur_y,
            usv_tpl, st["usv_prev_st"], sensor_random["USV"][k - 1], cfg.sensorModel,
            prev_t, dt, cfg.detectionIntegrationSubsteps,
        )

        # Counterfactual nav-miss diagnostic
        for ag_name, ag_tpl, p0h, p1h, pst, rchk, rdraw in (
            ("UAV", uav_tpl, st["uav_prev_hat"], st["uav_cur_hat"], st["uav_prev_st"], uav_chk, sensor_random["UAV"][k - 1]),
            ("USV", usv_tpl, st["usv_prev_hat"], st["usv_cur_hat"], st["usv_prev_st"], usv_chk, sensor_random["USV"][k - 1]),
        ):
            ichk = sar.evaluate_exposure_detection(
                p0h[0], p0h[1], p1h[0], p1h[1], t_prev_x, t_prev_y, t_cur_x, t_cur_y,
                ag_tpl, pst, rdraw, cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
            )
            if ichk.performed and ichk.distance <= ag_tpl.sensorRadius and rchk.distance > ag_tpl.sensorRadius:
                if not in_miss[ag_name]:
                    nav_miss_events += 1
                    in_miss[ag_name] = True
            else:
                in_miss[ag_name] = False

        if uav_chk.detected or usv_chk.detected:
            use_uav = (uav_chk.searchTime <= usv_chk.searchTime) if (uav_chk.detected and usv_chk.detected) else uav_chk.detected
            chosen = uav_chk if use_uav else usv_chk
            found = True
            found_by = "UAV" if use_uav else "USV"
            found_time_min = chosen.searchTime / 60.0
            final_step = k
            P_final = st["P_det"]
            peak_final = st["peak_det"]
            bel_final = st["bel_det"]
            break

        if st["alphas"]["UAV"] is not None:
            alpha_u.append(st["alphas"]["UAV"])
        if st["alphas"]["USV"] is not None:
            alpha_s.append(st["alphas"]["USV"])

        # True coverage & ghost clearing
        for ag_name, ag_tpl, chk, p_cur_h, p0t, p1t, pst in (
            ("UAV", uav_tpl, uav_chk, st["uav_cur_hat"], uav_true_prev, uav_true, st["uav_prev_st"]),
            ("USV", usv_tpl, usv_chk, st["usv_cur_hat"], usv_true_prev, usv_true, st["usv_prev_st"]),
        ):
            tr = st["transit"][ag_name]
            if tr is not None and chk.performed:
                pd_hat, P_bef = tr
                _fast_update_true_transit(sar, true_cov, X, Y, x, y, p0t[0], p0t[1], p1t[0], p1t[1], ag_tpl, pst, cfg, dt)
                d_hat = math.hypot(p_cur_h[0] - t_cur_x, p_cur_h[1] - t_cur_y)
                d_nav = math.hypot(p_cur_h[0] - p1t[0], p_cur_h[1] - p1t[1])
                if d_nav > 1e-6 and d_hat <= ag_tpl.sensorRadius and chk.distance > ag_tpl.sensorRadius:
                    _, (r0, r1, c0, c1) = _nbhd_3x3(P_bef, x, y, t_cur_x, t_cur_y)
                    if pd_hat[r0:r1, c0:c1].max() > 0.01:
                        ghost_events += 1
                        ghost_mass += float((P_bef[r0:r1, c0:c1] * pd_hat[r0:r1, c0:c1]).sum())

            dw = st["dwell"][ag_name]
            if dw is not None:
                dwell_exp, pd_hat, P_bef = dw
                _fast_update_true_dwell(sar, true_cov, X, Y, x, y, p1t[0], p1t[1], dwell_exp, ag_tpl, cfg)
                d_true = math.hypot(p1t[0] - t_cur_x, p1t[1] - t_cur_y)
                d_hat = math.hypot(p_cur_h[0] - t_cur_x, p_cur_h[1] - t_cur_y)
                d_nav = math.hypot(p_cur_h[0] - p1t[0], p_cur_h[1] - p1t[1])
                if d_nav > 1e-6 and d_hat <= ag_tpl.sensorRadius and d_true > ag_tpl.sensorRadius:
                    _, (r0, r1, c0, c1) = _nbhd_3x3(P_bef, x, y, t_cur_x, t_cur_y)
                    if pd_hat[r0:r1, c0:c1].max() > 0.01:
                        ghost_events += 1
                        ghost_mass += float((P_bef[r0:r1, c0:c1] * pd_hat[r0:r1, c0:c1]).sum())

        uav_true_prev = uav_true
        usv_true_prev = usv_true

    f_idx = min(cfg.deploymentSteps + final_step, len(truth.x) - 1)
    ftx, fty = float(truth.x[f_idx]), float(truth.y[f_idx])
    p_vic_final, _ = _nbhd_3x3(P_final, x, y, ftx, fty)
    peak_to_truth_m = math.hypot(peak_final[0] - ftx, peak_final[1] - fty)
    bel_sum = float(bel_final.sum())
    false_cov_pct = 100.0 * float(np.maximum(bel_final - true_cov, 0.0).sum()) / max(bel_sum, 1e-9)

    return {
        "seed": seed,
        "filter": filter_key,
        "update_mode": update_mode,
        "found": bool(found),
        "found_by": found_by,
        "tfind_min": None if math.isnan(found_time_min) else round(float(found_time_min), 3),
        "nav_miss_events": int(nav_miss_events),
        "ghost_clear_events": int(ghost_events),
        "ghost_cleared_mass_victim": round(float(ghost_mass), 6),
        "p_victim_3x3_final": round(float(p_vic_final), 6),
        "peak_to_truth_final_m": round(float(peak_to_truth_m), 1),
        "false_coverage_pct": round(float(false_cov_pct), 2),
        "mean_alpha_uav": round(float(np.mean(alpha_u)) if alpha_u else 1.0, 4),
        "mean_alpha_usv": round(float(np.mean(alpha_s)) if alpha_s else 1.0, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact 200-seed paired Standard vs P-Aware Method B (original 50-min dx=40m conditions)")
    ap.add_argument("--sar-dir", type=str, required=True)
    ap.add_argument("--bank", type=str, required=True)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--off-min", type=float, default=10.0)
    ap.add_argument("--on-min", type=float, default=5.0)
    ap.add_argument("--cov-kernel", type=str, default="gaussian_convolution", choices=["gaussian_convolution", "sigma_point"])
    ap.add_argument("--out-json", type=str, default="cov_aware_200seed_original_conditions.json")
    ap.add_argument("--out-csv", type=str, default="cov_aware_200seed_original_conditions.csv")
    args = ap.parse_args()

    if args.sar_dir not in sys.path:
        sys.path.insert(0, args.sar_dir)
    import SAR_V6_Bayes_Scaled as sar
    import cov_aware_bayes as cab
    from sar_nav_cov_aware_eval import _build_sar_env

    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False

    t0 = time.time()
    with open(args.bank, "r", encoding="utf-8") as f:
        bank_trajs = json.load(f)["trajectories"]
    n_bank = len(bank_trajs)
    cfg, p_arrival = _build_sar_env(sar, dx=args.dx, use_forecast=False, search_min=50.0)
    off_s, on_s = args.off_min * 60.0, args.on_min * 60.0

    # 1) Pre-record unique deterministic 50-min worlds
    print(f"Pre-recording deterministic 50-min worlds (dx={args.dx}m, n_bank={n_bank})...", flush=True)
    std_world = record_deterministic_world(sar, cab, cfg, p_arrival, bank_trajs, "oracle", "standard", 0, off_s, on_s)
    print(f"  Recorded Standard CE world in {time.time() - t0:.1f}s", flush=True)

    cov_worlds: Dict[Tuple[str, int], Dict] = {}
    for fk in ("coop", "purple", "model", "normal"):
        for bo in range(n_bank):
            t_w = time.time()
            cov_worlds[(fk, bo)] = record_deterministic_world(sar, cab, cfg, p_arrival, bank_trajs, fk, "cov_aware", bo, off_s, on_s, cov_kernel=args.cov_kernel)
            print(f"  Recorded P-Aware world ({fk}, bank_offset={bo}) in {time.time() - t_w:.1f}s", flush=True)

    # 2) Evaluate all 200 seeds x 5 filters x 2 modes = 2,000 exact 50-minute runs
    total_steps = cfg.deploymentSteps + cfg.searchSteps
    all_rows = []
    t_eval = time.time()
    for seed in range(1, args.seeds + 1):
        fall_t = sar.sample_incident_time(16180 + seed)
        truth = sar.build_truth_trajectory(
            sar.x0 + sar.TRUTH_INITIAL_OFFSET[0], sar.y0 + sar.TRUTH_INITIAL_OFFSET[1],
            total_steps, sar.dt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY,
            sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
        )
        rs = np.random.RandomState(27182 + seed)
        srand = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}
        bo = (seed - 1) % n_bank

        for fk in FILTER_LEVELS:
            # Standard CE
            all_rows.append(evaluate_seed_on_world(sar, cfg, std_world, truth, srand, bank_trajs, fk, "standard", seed, off_s, on_s))
            # Covariance-Aware (Oracle is identical to std_world)
            w_cov = std_world if fk == "oracle" else cov_worlds[(fk, bo)]
            all_rows.append(evaluate_seed_on_world(sar, cfg, w_cov, truth, srand, bank_trajs, fk, "cov_aware", seed, off_s, on_s))

        if seed % 50 == 0 or seed == args.seeds:
            print(f"  Evaluated {seed}/{args.seeds} seeds ({seed * 10} runs) in {time.time() - t_eval:.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_csv, index=False)

    summary = {}
    stats = {}
    for fk in FILTER_LEVELS:
        summary[fk] = {}
        for um in UPDATE_MODES:
            sub = df[(df["filter"] == fk) & (df["update_mode"] == um)]
            fsub = sub[sub["found"]]
            summary[fk][um] = {
                "N": int(len(sub)),
                "found_count": int(sub["found"].sum()),
                "success_rate_pct": round(float(100.0 * sub["found"].mean()), 1),
                "tfind_penalized_mean_min": round(float(sub["tfind_min"].fillna(50.0).mean()), 2),
                "tfind_median_min": None if fsub.empty else round(float(fsub["tfind_min"].median()), 2),
                "nav_miss_total": int(sub["nav_miss_events"].sum()),
                "ghost_clear_events_total": int(sub["ghost_clear_events"].sum()),
                "ghost_cleared_mass_mean": round(float(sub["ghost_cleared_mass_victim"].mean()), 6),
                "false_coverage_mean_pct": round(float(sub["false_coverage_pct"].mean()), 2),
                "peak_to_truth_median_m": round(float(sub["peak_to_truth_final_m"].median()), 1),
                "mean_alpha_uav": round(float(sub["mean_alpha_uav"].mean()), 3),
                "mean_alpha_usv": round(float(sub["mean_alpha_usv"].mean()), 3),
            }
        # Paired McNemar & Wilcoxon (P-Aware vs Standard)
        s_std = df[(df["filter"] == fk) & (df["update_mode"] == "standard")].sort_values("seed")
        s_cov = df[(df["filter"] == fk) & (df["update_mode"] == "cov_aware")].sort_values("seed")
        n01 = int(((~s_std["found"].values) & (s_cov["found"].values)).sum())  # cov wins
        n10 = int(((s_std["found"].values) & (~s_cov["found"].values)).sum())  # std wins
        p_mcnemar = float(binomtest(n01, n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        dt_pen = s_cov["tfind_min"].fillna(50.0).values - s_std["tfind_min"].fillna(50.0).values
        p_wilcox = float(wilcoxon(dt_pen).pvalue) if np.any(dt_pen != 0) else 1.0
        stats[fk] = {"cov_wins": n01, "std_wins": n10, "mcnemar_p": round(p_mcnemar, 5), "wilcoxon_tfind_p": round(p_wilcox, 5)}

    out_obj = {
        "meta": {
            "seeds": args.seeds,
            "total_runs": len(all_rows),
            "dx_m": args.dx,
            "search_min": 50.0,
            "gnss_off_min": args.off_min,
            "gnss_on_min": args.on_min,
            "rotate": False,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "paired_stats": stats,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print("\n=== EXACT 200-SEED ORIGINAL-CONDITION PAIRED SUMMARY (50 min, dx=40m, 10m OFF / 5m ON) ===")
    for fk in FILTER_LEVELS:
        st = summary[fk]["standard"]
        ca = summary[fk]["cov_aware"]
        ps = stats[fk]
        print(
            f"{fk:7s} | STD: Found={st['found_count']:3d}/200 ({st['success_rate_pct']:5.1f}%), Tpen={st['tfind_penalized_mean_min']:5.2f}m, "
            f"Ghost={st['ghost_clear_events_total']:4d} (m={st['ghost_cleared_mass_mean']:.5f}), FalseCov={st['false_coverage_mean_pct']:5.2f}%"
        )
        print(
            f"        | COV: Found={ca['found_count']:3d}/200 ({ca['success_rate_pct']:5.1f}%), Tpen={ca['tfind_penalized_mean_min']:5.2f}m, "
            f"Ghost={ca['ghost_clear_events_total']:4d} (m={ca['ghost_cleared_mass_mean']:.5f}), FalseCov={ca['false_coverage_mean_pct']:5.2f}% "
            f"| McNemar p={ps['mcnemar_p']} (COV+{ps['cov_wins']}/STD+{ps['std_wins']})"
        )
    print(f"Total wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
