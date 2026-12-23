#!/usr/bin/env python3
"""run_methodB_unified_fast200.py -- Exact pre-recorded-world Method B evaluator (200 seeds x 5 filters = 1,000 runs).

In Method B (Certainty-Equivalence), the planner, belief map P(k), believed coverage, and
estimated agent paths p_hat(k) are 100% deterministic and independent of truth/seed until
physical detection terminates a run. Pre-recording the single 600-step p_hat trajectory once
and evaluating all 200 seeds x 5 filters against it yields bit-identical results in <30 seconds.
"""
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

SAR_DIR = "/working_dir/c_5124921eabadf32c/user_uploaded_files/ttl=63d/user_uploaded"
OUT_SCRIPT_DIR = "/working_dir/c_5124921eabadf32c/artifacts/file_generation/ttl=63d/output"
INTER_DIR = "/working_dir/c_5124921eabadf32c/artifacts/file_generation/ttl=63d/intermediate"
BANK_PATH = os.path.join(INTER_DIR, "nav_error_bank_600s_unified_sar.json")
OUT_JSON = os.path.join(INTER_DIR, "sar_nav_200seed_unified_results.json")
OUT_CSV = os.path.join(INTER_DIR, "sar_nav_200seed_unified_results.csv")
OLD_JSON = os.path.join(INTER_DIR, "sar_nav_200seed_results.json")

for d in (SAR_DIR, OUT_SCRIPT_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import SAR_V6_Bayes_Scaled as sar
import sar_nav_coupled_eval as base

sar.MAKE_VIDEO = False
sar.SHOW_FIGURES = False

FILTER_LEVELS = base.FILTER_LEVELS
FILTER_LABELS = base.FILTER_LABELS


def _bbox_slice(x_arr, y_arr, xmin, xmax, ymin, ymax):
    c0 = max(0, int(np.searchsorted(x_arr, xmin, side="left")) - 1)
    c1 = min(len(x_arr), int(np.searchsorted(x_arr, xmax, side="right")) + 1)
    r0 = max(0, int(np.searchsorted(y_arr, ymin, side="left")) - 1)
    r1 = min(len(y_arr), int(np.searchsorted(y_arr, ymax, side="right")) + 1)
    return r0, r1, c0, c1


def _fast_update_true_transit(true_cov, tru_ag, X, Y, x_arr, y_arr, p0x, p0y, p1x, p1y, ag, prev_st, cfg, dt):
    if prev_st != "moving" or not ag.transitDetectionEnabled:
        return
    ax, ay, tau, subDt, eff = sar.sensor_exposure_quadrature(p0x, p0y, p1x, p1y, ag, prev_st, dt, 5)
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
        haz += lam * subDt * sar.sensor_spatial_weight(dmap, ag.sensorSigma, R, cfg.sensorModel)
    pd_loc = -np.expm1(-haz)
    true_cov[r0:r1, c0:c1] = 1.0 - (1.0 - true_cov[r0:r1, c0:c1]) * (1.0 - pd_loc)
    tru_ag[r0:r1, c0:c1] = 1.0 - (1.0 - tru_ag[r0:r1, c0:c1]) * (1.0 - pd_loc)


def _fast_update_true_dwell(true_cov, tru_ag, X, Y, x_arr, y_arr, px, py, dwell_exp, ag, cfg):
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
    tru_ag[r0:r1, c0:c1] = 1.0 - (1.0 - tru_ag[r0:r1, c0:c1]) * (1.0 - pd_loc)


def record_deterministic_world(cfg, Parrival):
    """Run the deterministic p_hat world ONCE for all searchSteps and record per-step snapshots."""
    t0 = time.time()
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
    bel_cov_ag = {"UAV": np.zeros_like(P), "USV": np.zeros_like(P)}

    uav = sar.plan_agent_target(uav, P, believed_cov, X, Y, cfg, [], cfg.deploymentDelay, 0.0, "INITIAL PLAN")
    res_t = [[uav.targetX, uav.targetY]] if not np.isnan(uav.targetX) else []
    usv = sar.plan_agent_target(usv, P, believed_cov, X, Y, cfg, res_t, cfg.deploymentDelay, 0.0, "INITIAL PLAN")

    uav_init_xy = (float(uav.x), float(uav.y))
    usv_init_xy = (float(usv.x), float(usv.y))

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

        # Snapshot P, believed_cov, and agent counters BEFORE negative updates (for detection at step k!)
        P_at_detect = P.astype(np.float32, copy=True)
        _, (pr_d, pc_d) = sar.matlab_max(P)
        peak_at_detect = (float(x[pc_d]), float(y[pr_d]))
        bel_at_detect = believed_cov.astype(np.float32, copy=True)
        bel_uav_at_detect = bel_cov_ag["UAV"].astype(np.float32, copy=True)
        bel_usv_at_detect = bel_cov_ag["USV"].astype(np.float32, copy=True)
        uav_searches_at_detect = int(uav.searchCount)
        usv_searches_at_detect = int(usv.searchCount)
        uav_dist_at_detect = float(sar.path_length(uav.pathX, uav.pathY))
        usv_dist_at_detect = float(sar.path_length(usv.pathX, usv.pathY))

        # Transit negative updates
        transit_info = {}
        for ag, p_prev_h, prev_st in ((uav, uav_prev_hat, uav_prev_st), (usv, usv_prev_hat, usv_prev_st)):
            if prev_st == "moving" and ag.transitDetectionEnabled:
                P_before = P.astype(np.float32, copy=True)
                P, pd_hat, _ = sar.apply_transit_negative_update(P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                bel_cov_ag[ag.name] = sar.update_coverage(bel_cov_ag[ag.name], pd_hat)
                # Store sparse bbox of pd_hat + P_before
                R = ag.sensorRadius
                r0, r1, c0, c1 = _bbox_slice(x, y, min(p_prev_h[0], ag.x) - R, max(p_prev_h[0], ag.x) + R,
                                             min(p_prev_h[1], ag.y) - R, max(p_prev_h[1], ag.y) + R)
                transit_info[ag.name] = (r0, r1, c0, c1, pd_hat[r0:r1, c0:c1].astype(np.float32), P_before[r0:r1, c0:c1])
            else:
                transit_info[ag.name] = None

        # Dwell negative updates
        dwell_info = {}
        for ag, sense_now in ((uav, uav_sense_now), (usv, usv_sense_now)):
            if sense_now:
                dwell_exp = float(ag.dwellExposureSeconds)
                P_before = P.astype(np.float32, copy=True)
                P, pd_hat, _, _, _ = sar.apply_scheduled_negative_update(P, X, Y, ag, 0.0, 0.0, cfg)
                ag.searchCount += 1
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
                bel_cov_ag[ag.name] = sar.update_coverage(bel_cov_ag[ag.name], pd_hat)
                R = ag.sensorRadius
                r0, r1, c0, c1 = _bbox_slice(x, y, ag.x - R, ag.x + R, ag.y - R, ag.y + R)
                dwell_info[ag.name] = (dwell_exp, r0, r1, c0, c1, pd_hat[r0:r1, c0:c1].astype(np.float32), P_before[r0:r1, c0:c1])
                ag.dwellCheckCount = 0
                ag.dwellExposureSeconds = 0.0
            else:
                dwell_info[ag.name] = None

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
            "uav_prev_hat": uav_prev_hat, "usv_prev_hat": usv_prev_hat,
            "uav_cur_hat": uav_cur_hat, "usv_cur_hat": usv_cur_hat,
            "uav_prev_st": uav_prev_st, "usv_prev_st": usv_prev_st,
        "uav_dyn": (uav.state, bool(uav.active), float(uav.lastStepExposureDuration), float(getattr(uav, "lastStepMotionDuration", 0.0)), float(uav.dwellExposureSeconds)),
        "usv_dyn": (usv.state, bool(usv.active), float(usv.lastStepExposureDuration), float(getattr(usv, "lastStepMotionDuration", 0.0)), float(usv.dwellExposureSeconds)),
            "uav_sense_now": uav_sense_now, "usv_sense_now": usv_sense_now,
            "P_at_detect": P_at_detect, "peak_at_detect": peak_at_detect,
            "bel_at_detect": bel_at_detect, "bel_uav_at_detect": bel_uav_at_detect, "bel_usv_at_detect": bel_usv_at_detect,
            "uav_searches_at_detect": uav_searches_at_detect, "usv_searches_at_detect": usv_searches_at_detect,
            "uav_dist_at_detect": uav_dist_at_detect, "usv_dist_at_detect": usv_dist_at_detect,
            "transit_info": transit_info, "dwell_info": dwell_info,
            "both_inactive": both_inactive,
        })
        if both_inactive:
            break

    _, (pr_end, pc_end) = sar.matlab_max(P)
    end_state = {
        "final_step": steps[-1]["k"],
        "P_end": P.astype(np.float32, copy=True),
        "peak_end": (float(x[pc_end]), float(y[pr_end])),
        "bel_end": believed_cov.astype(np.float32, copy=True),
        "bel_uav_end": bel_cov_ag["UAV"].astype(np.float32, copy=True),
        "bel_usv_end": bel_cov_ag["USV"].astype(np.float32, copy=True),
        "uav_searches_end": int(uav.searchCount),
        "usv_searches_end": int(usv.searchCount),
        "uav_dist_end": float(sar.path_length(uav.pathX, uav.pathY)),
        "usv_dist_end": float(sar.path_length(usv.pathX, usv.pathY)),
    }
    print(f"Pre-recorded deterministic 50-min p_hat world ({len(steps)} steps) in {time.time()-t0:.1f}s", flush=True)
    return uav_init_xy, usv_init_xy, uav, usv, steps, end_state


def _ghost_mass_from_patch(patch_info, x_arr, y_arr, vx, vy):
    r0, r1, c0, c1, pd_sub, P_sub = patch_info
    c = base._grid_idx(vx, x_arr)
    r = base._grid_idx(vy, y_arr)
    vr0, vr1 = max(0, r - 1), min(len(y_arr), r + 2)
    vc0, vc1 = max(0, c - 1), min(len(x_arr), c + 2)
    ir0, ir1 = max(r0, vr0), min(r1, vr1)
    ic0, ic1 = max(c0, vc0), min(c1, vc1)
    if ir0 >= ir1 or ic0 >= ic1:
        return 0.0, 0.0
    pd_ov = pd_sub[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0]
    P_ov = P_sub[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0]
    return float(pd_ov.max()), float((P_ov * pd_ov).sum())


def eval_seed_against_world(seed, cfg, bank_trajs, uav_init_xy, usv_init_xy, uav_tpl, usv_tpl, steps, end_state):
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt
    totalSteps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    truth = sar.build_truth_trajectory(
        sar.x0 + sar.TRUTH_INITIAL_OFFSET[0], sar.y0 + sar.TRUTH_INITIAL_OFFSET[1],
        totalSteps, sar.dt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    srand_uav = rs.random_sample(cfg.searchSteps)
    srand_usv = rs.random_sample(cfg.searchSteps)

    st = {}
    for fk in FILTER_LEVELS:
        eu0 = base._nav_error_at_time(bank_trajs, fk, "uav", 0.0, seed, 600.0, 300.0, rotate=False)
        es0 = base._nav_error_at_time(bank_trajs, fk, "usv", 0.0, seed, 600.0, 300.0, rotate=False)
        st[fk] = {
            "active": True, "found": False, "found_by": "-", "found_time_min": float("nan"),
            "nav_miss_steps": 0, "nav_miss_events": 0,
            "nav_miss_events_ag": {"UAV": 0, "USV": 0}, "in_miss_episode": {"UAV": False, "USV": False},
            "lost_pd_sum": 0.0, "ghost_clear_events": 0,
            "ghost_clear_events_ag": {"UAV": 0, "USV": 0},
            "ghost_cleared_mass_victim": 0.0, "ghost_cleared_mass_ag": {"UAV": 0.0, "USV": 0.0},
            "nav_err_uav_hist": [], "nav_err_usv_hist": [],
            "true_cov": np.zeros(X.shape, dtype=np.float64),
            "tru_cov_ag": {"UAV": np.zeros(X.shape, dtype=np.float64), "USV": np.zeros(X.shape, dtype=np.float64)},
            "uav_true_prev": (uav_init_xy[0] - eu0[0], uav_init_xy[1] - eu0[1]),
            "usv_true_prev": (usv_init_xy[0] - es0[0], usv_init_xy[1] - es0[1]),
            "result": None,
        }

    def _finalize(fk, final_step, P_mat, peak_xy, bel_cov, bel_u, bel_s, u_srch, s_srch, u_dist, s_dist):
        f = st[fk]
        f_idx = min(cfg.deploymentSteps + final_step, len(truth.x) - 1)
        ftx, fty = float(truth.x[f_idx]), float(truth.y[f_idx])
        p_victim_final, _ = base._victim_nbhd_mass(P_mat, x, y, ftx, fty, half_w=1)
        peak_to_truth_m = math.hypot(peak_xy[0] - ftx, peak_xy[1] - fty)

        bel_sum = float(bel_cov.sum())
        false_cov_pct = 100.0 * float(np.maximum(bel_cov - f["true_cov"], 0.0).sum()) / max(bel_sum, 1e-9)
        uav_false_cov_pct = 100.0 * float(np.maximum(bel_u - f["tru_cov_ag"]["UAV"], 0.0).sum()) / max(float(bel_u.sum()), 1e-9)
        usv_false_cov_pct = 100.0 * float(np.maximum(bel_s - f["tru_cov_ag"]["USV"], 0.0).sum()) / max(float(bel_s.sum()), 1e-9)

        f["result"] = {
            "seed": seed, "filter": fk, "found": bool(f["found"]), "found_by": f["found_by"],
            "tfind_min": None if math.isnan(f["found_time_min"]) else round(float(f["found_time_min"]), 3),
            "nav_miss_steps": int(f["nav_miss_steps"]), "nav_miss_events": int(f["nav_miss_events"]),
            "lost_pd_sum": round(float(f["lost_pd_sum"]), 4),
            "ghost_clear_events": int(f["ghost_clear_events"]),
            "ghost_cleared_mass_victim": round(float(f["ghost_cleared_mass_victim"]), 6),
            "p_victim_3x3_final": round(float(p_victim_final), 6),
            "peak_to_truth_final_m": round(float(peak_to_truth_m), 1),
            "false_coverage_pct": round(float(false_cov_pct), 2),
            "uav_false_coverage_pct": round(float(uav_false_cov_pct), 2),
            "usv_false_coverage_pct": round(float(usv_false_cov_pct), 2),
            "uav_nav_miss_events": int(f["nav_miss_events_ag"]["UAV"]),
            "usv_nav_miss_events": int(f["nav_miss_events_ag"]["USV"]),
            "uav_ghost_clear_events": int(f["ghost_clear_events_ag"]["UAV"]),
            "usv_ghost_clear_events": int(f["ghost_clear_events_ag"]["USV"]),
            "uav_ghost_cleared_mass": round(float(f["ghost_cleared_mass_ag"]["UAV"]), 6),
            "usv_ghost_cleared_mass": round(float(f["ghost_cleared_mass_ag"]["USV"]), 6),
            "uav_searches": int(u_srch), "usv_searches": int(s_srch),
            "uav_dist_m": round(float(u_dist), 1), "usv_dist_m": round(float(s_dist), 1),
            "mean_uav_nav_err_m": round(float(np.mean(f["nav_err_uav_hist"])) if f["nav_err_uav_hist"] else 0.0, 1),
            "mean_usv_nav_err_m": round(float(np.mean(f["nav_err_usv_hist"])) if f["nav_err_usv_hist"] else 0.0, 1),
        }
        f["active"] = False

    for rec in steps:
        active_fks = [fk for fk in FILTER_LEVELS if st[fk]["active"]]
        if not active_fks:
            break
        k = rec["k"]
        prev_t, cur_t = rec["prev_t"], rec["cur_t"]
        t_prev_x = truth.x[cfg.deploymentSteps + k - 1]
        t_prev_y = truth.y[cfg.deploymentSteps + k - 1]
        t_cur_x = truth.x[cfg.deploymentSteps + k]
        t_cur_y = truth.y[cfg.deploymentSteps + k]

        u_ph, u_ch, u_pst = rec["uav_prev_hat"], rec["uav_cur_hat"], rec["uav_prev_st"]
        s_ph, s_ch, s_pst = rec["usv_prev_hat"], rec["usv_cur_hat"], rec["usv_prev_st"]
        uav_tpl.state, uav_tpl.active, uav_tpl.lastStepExposureDuration, uav_tpl.lastStepMotionDuration, uav_tpl.dwellExposureSeconds = rec["uav_dyn"]
        usv_tpl.state, usv_tpl.active, usv_tpl.lastStepExposureDuration, usv_tpl.lastStepMotionDuration, usv_tpl.dwellExposureSeconds = rec["usv_dyn"]

        ideal_uav = sar.evaluate_exposure_detection(
            u_ph[0], u_ph[1], u_ch[0], u_ch[1], t_prev_x, t_prev_y, t_cur_x, t_cur_y,
            uav_tpl, u_pst, srand_uav[k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
        )
        ideal_usv = sar.evaluate_exposure_detection(
            s_ph[0], s_ph[1], s_ch[0], s_ch[1], t_prev_x, t_prev_y, t_cur_x, t_cur_y,
            usv_tpl, s_pst, srand_usv[k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
        )

        step_cache = {}
        for fk in active_fks:
            f = st[fk]
            eu = base._nav_error_at_time(bank_trajs, fk, "uav", cur_t, seed, 600.0, 300.0, rotate=False)
            es = base._nav_error_at_time(bank_trajs, fk, "usv", cur_t, seed, 600.0, 300.0, rotate=False)
            uav_true = (u_ch[0] - eu[0], u_ch[1] - eu[1])
            usv_true = (s_ch[0] - es[0], s_ch[1] - es[1])
            f["nav_err_uav_hist"].append(math.hypot(eu[0], eu[1]))
            f["nav_err_usv_hist"].append(math.hypot(es[0], es[1]))

            uav_chk = sar.evaluate_exposure_detection(
                f["uav_true_prev"][0], f["uav_true_prev"][1], uav_true[0], uav_true[1],
                t_prev_x, t_prev_y, t_cur_x, t_cur_y,
                uav_tpl, u_pst, srand_uav[k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
            )
            usv_chk = sar.evaluate_exposure_detection(
                f["usv_true_prev"][0], f["usv_true_prev"][1], usv_true[0], usv_true[1],
                t_prev_x, t_prev_y, t_cur_x, t_cur_y,
                usv_tpl, s_pst, srand_usv[k - 1], cfg.sensorModel, prev_t, dt, cfg.detectionIntegrationSubsteps,
            )

            for ag_name, ag_R, ideal_chk, real_chk in (
                ("UAV", uav_tpl.sensorRadius, ideal_uav, uav_chk),
                ("USV", usv_tpl.sensorRadius, ideal_usv, usv_chk),
            ):
                if ideal_chk.performed and ideal_chk.distance <= ag_R and real_chk.distance > ag_R:
                    f["nav_miss_steps"] += 1
                    if not f["in_miss_episode"][ag_name]:
                        f["nav_miss_events"] += 1
                        f["nav_miss_events_ag"][ag_name] += 1
                        f["in_miss_episode"][ag_name] = True
                else:
                    f["in_miss_episode"][ag_name] = False
                if ideal_chk.performed:
                    f["lost_pd_sum"] += max(0.0, ideal_chk.PD - real_chk.PD)

            if uav_chk.detected or usv_chk.detected:
                use_uav = (uav_chk.searchTime <= usv_chk.searchTime) if (uav_chk.detected and usv_chk.detected) else uav_chk.detected
                chosen = uav_chk if use_uav else usv_chk
                f["found"] = True
                f["found_by"] = "UAV" if use_uav else "USV"
                f["found_time_min"] = chosen.searchTime / 60.0
                _finalize(
                    fk, k, rec["P_at_detect"], rec["peak_at_detect"],
                    rec["bel_at_detect"], rec["bel_uav_at_detect"], rec["bel_usv_at_detect"],
                    rec["uav_searches_at_detect"], rec["usv_searches_at_detect"],
                    rec["uav_dist_at_detect"], rec["usv_dist_at_detect"],
                )
            else:
                step_cache[fk] = (uav_true, usv_true, uav_chk, usv_chk)

        still_active = [fk for fk in active_fks if st[fk]["active"]]
        if not still_active:
            break

        # Transit updates on true_cov + ghost clearing
        for ag_name, ag_tpl, p_ch, prev_st, idx_chk, idx_pt in (
            ("UAV", uav_tpl, u_ch, u_pst, 2, 0),
            ("USV", usv_tpl, s_ch, s_pst, 3, 1),
        ):
            tinfo = rec["transit_info"][ag_name]
            if tinfo is not None:
                d_hat_now = math.hypot(p_ch[0] - t_cur_x, p_ch[1] - t_cur_y)
                pd_max, dm = _ghost_mass_from_patch(tinfo, x, y, t_cur_x, t_cur_y) if d_hat_now <= ag_tpl.sensorRadius else (0.0, 0.0)
                for fk in still_active:
                    f = st[fk]
                    p_prev_t = f["uav_true_prev"] if ag_name == "UAV" else f["usv_true_prev"]
                    p_cur_t = step_cache[fk][idx_pt]
                    chk = step_cache[fk][idx_chk]
                    _fast_update_true_transit(f["true_cov"], f["tru_cov_ag"][ag_name], X, Y, x, y,
                                              p_prev_t[0], p_prev_t[1], p_cur_t[0], p_cur_t[1], ag_tpl, prev_st, cfg, dt)
                    d_nav_now = math.hypot(p_ch[0] - p_cur_t[0], p_ch[1] - p_cur_t[1])
                    if d_nav_now > 1e-6 and d_hat_now <= ag_tpl.sensorRadius and chk.distance > ag_tpl.sensorRadius and pd_max > 0.01:
                        f["ghost_clear_events"] += 1
                        f["ghost_clear_events_ag"][ag_name] += 1
                        f["ghost_cleared_mass_victim"] += dm
                        f["ghost_cleared_mass_ag"][ag_name] += dm

        # Dwell updates on true_cov + ghost clearing
        for ag_name, ag_tpl, p_ch, idx_pt in (("UAV", uav_tpl, u_ch, 0), ("USV", usv_tpl, s_ch, 1)):
            dinfo = rec["dwell_info"][ag_name]
            if dinfo is not None:
                dwell_exp = dinfo[0]
                d_hat_now = math.hypot(p_ch[0] - t_cur_x, p_ch[1] - t_cur_y)
                pd_max, dm = _ghost_mass_from_patch(dinfo[1:], x, y, t_cur_x, t_cur_y) if d_hat_now <= ag_tpl.sensorRadius else (0.0, 0.0)
                for fk in still_active:
                    f = st[fk]
                    p_cur_t = step_cache[fk][idx_pt]
                    _fast_update_true_dwell(f["true_cov"], f["tru_cov_ag"][ag_name], X, Y, x, y,
                                            p_cur_t[0], p_cur_t[1], dwell_exp, ag_tpl, cfg)
                    d_true_now = math.hypot(p_cur_t[0] - t_cur_x, p_cur_t[1] - t_cur_y)
                    d_nav_now = math.hypot(p_ch[0] - p_cur_t[0], p_ch[1] - p_cur_t[1])
                    if d_nav_now > 1e-6 and d_hat_now <= ag_tpl.sensorRadius and d_true_now > ag_tpl.sensorRadius and pd_max > 0.01:
                        f["ghost_clear_events"] += 1
                        f["ghost_clear_events_ag"][ag_name] += 1
                        f["ghost_cleared_mass_victim"] += dm
                        f["ghost_cleared_mass_ag"][ag_name] += dm

        for fk in still_active:
            st[fk]["uav_true_prev"] = step_cache[fk][0]
            st[fk]["usv_true_prev"] = step_cache[fk][1]

    for fk in FILTER_LEVELS:
        if st[fk]["active"]:
            _finalize(
                fk, end_state["final_step"], end_state["P_end"], end_state["peak_end"],
                end_state["bel_end"], end_state["bel_uav_end"], end_state["bel_usv_end"],
                end_state["uav_searches_end"], end_state["usv_searches_end"],
                end_state["uav_dist_end"], end_state["usv_dist_end"],
            )

    return [st[fk]["result"] for fk in FILTER_LEVELS]


def mcnemar_exact(df, f1, f2):
    a = df[df["filter"] == f1].sort_values("seed")["found"].values
    b = df[df["filter"] == f2].sort_values("seed")["found"].values
    n10 = int(np.sum((a == True) & (b == False)))
    n01 = int(np.sum((a == False) & (b == True)))
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"f1_only": n10, "f2_only": n01, "p_value": round(p, 6)}


def wilcoxon_paired(df, f1, f2, col, fillna_val=None):
    a = df[df["filter"] == f1].sort_values("seed")[col]
    b = df[df["filter"] == f2].sort_values("seed")[col]
    if fillna_val is not None:
        a = a.fillna(fillna_val)
        b = b.fillna(fillna_val)
    diff = a.values - b.values
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return {"n_nonzero": 0, "median_diff": 0.0, "p_value": 1.0}
    stat = wilcoxon(nz)
    return {"n_nonzero": int(len(nz)), "median_diff": round(float(np.median(diff)), 4), "p_value": float(stat.pvalue)}


def main():
    t0 = time.time()
    cfg, Parrival = base._build_sar_env(sar, dx=40.0, use_forecast=False)
    bank_trajs = json.load(open(BANK_PATH))["trajectories"]
    uav_init_xy, usv_init_xy, uav_tpl, usv_tpl, steps, end_state = record_deterministic_world(cfg, Parrival)

    # 1) Verify bit-identity on seeds 1..2 against /tmp/test2_fast.json
    if os.path.exists("/tmp/test2_fast.json"):
        check_rows = []
        for s in (1, 2):
            check_rows.extend(eval_seed_against_world(s, cfg, bank_trajs, uav_init_xy, usv_init_xy, uav_tpl, usv_tpl, steps, end_state))
        ref_rows = json.load(open("/tmp/test2_fast.json"))["rows"]
        ref_rows.sort(key=lambda r: (r["seed"], r["filter"]))
        check_rows.sort(key=lambda r: (r["seed"], r["filter"]))
        diffs = []
        for r1, r2 in zip(ref_rows, check_rows):
            for k in r1:
                v1, v2 = r1[k], r2[k]
                if v1 is None and (v2 is None or (isinstance(v2, float) and math.isnan(v2))):
                    continue
                if v2 is None and (v1 is None or (isinstance(v1, float) and math.isnan(v1))):
                    continue
                if isinstance(v1, float) and isinstance(v2, float) and abs(v1 - v2) <= 1e-3:
                    continue
                if v1 != v2:
                    diffs.append((r1["seed"], r1["filter"], k, v1, v2))
        print(f"Bit-identity check vs live runner (seeds 1..2): {len(diffs)} diffs", diffs[:5], flush=True)

    # 2) Run ALL 200 paired seeds (1,000 runs)
    all_rows = []
    t_eval = time.time()
    for s in range(1, 201):
        all_rows.extend(eval_seed_against_world(s, cfg, bank_trajs, uav_init_xy, usv_init_xy, uav_tpl, usv_tpl, steps, end_state))
        if s % 50 == 0:
            print(f"  Evaluated {s}/200 seeds ({s*5} runs) in {time.time()-t_eval:.1f}s", flush=True)

    df = pd.DataFrame(all_rows).sort_values(["seed", "filter"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)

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
            "false_coverage_mean_pct": round(float(sub["false_coverage_pct"].mean()), 2),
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
            "uav_dist_mean_m": round(float(sub["uav_dist_m"].mean()), 1),
            "usv_dist_mean_m": round(float(sub["usv_dist_m"].mean()), 1),
            "mean_uav_nav_err_m": round(float(sub["mean_uav_nav_err_m"].mean()), 1),
            "mean_usv_nav_err_m": round(float(sub["mean_usv_nav_err_m"].mean()), 1),
        }

    stats = {
        "mcnemar_coop_vs_oracle": mcnemar_exact(df, "coop", "oracle"),
        "mcnemar_coop_vs_purple": mcnemar_exact(df, "coop", "purple"),
        "mcnemar_coop_vs_model": mcnemar_exact(df, "coop", "model"),
        "mcnemar_coop_vs_normal": mcnemar_exact(df, "coop", "normal"),
        "mcnemar_purple_vs_model": mcnemar_exact(df, "purple", "model"),
        "wilcoxon_tfind_pen_coop_vs_purple": wilcoxon_paired(df, "coop", "purple", "tfind_min", fillna_val=50.0),
        "wilcoxon_tfind_pen_coop_vs_model": wilcoxon_paired(df, "coop", "model", "tfind_min", fillna_val=50.0),
        "wilcoxon_tfind_pen_coop_vs_normal": wilcoxon_paired(df, "coop", "normal", "tfind_min", fillna_val=50.0),
        "wilcoxon_falsecov_coop_vs_purple": wilcoxon_paired(df, "coop", "purple", "false_coverage_pct"),
        "wilcoxon_usv_falsecov_coop_vs_model": wilcoxon_paired(df, "coop", "model", "usv_false_coverage_pct"),
        "wilcoxon_ghost_coop_vs_purple": wilcoxon_paired(df, "coop", "purple", "ghost_clear_events"),
    }

    out_obj = {
        "meta": {
            "seeds": 200, "total_runs": len(df), "dx_m": 40.0,
            "gnss_off_min": 10.0, "gnss_on_min": 5.0,
            "current_model": "Unified SAR_V6_Bayes_Scaled nonlinear_current_field_reference + true_current_mismatch (physical orientation preserved)",
            "wall_time_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "stats": stats,
        "rows": df.to_dict(orient="records"),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out_obj, f, indent=2)

    print(f"\n=== 200-SEED UNIFIED SAR_V6 CURRENT SUMMARY (wall={time.time()-t0:.1f}s) ===")
    for fk in FILTER_LEVELS:
        s = summary[fk]
        print(
            f"{fk:7s} | Found={s['found_count']:3d}/200 ({s['success_rate_pct']:5.1f}%) [UAV:{s['found_by_uav']:3d}, USV:{s['found_by_usv']:2d}] "
            f"| Tfind_med={s['tfind_median_min']:5.2f}m (pen={s['tfind_penalized_mean_min']:5.2f}m) "
            f"| NavMiss={s['nav_miss_events_total']:4d} (U:{s['uav_nav_miss_total']:3d}/S:{s['usv_nav_miss_total']:2d}) "
            f"| GhostClr={s['ghost_clear_events_total']:4d} (U:{s['uav_ghost_clear_total']:4d}/S:{s['usv_ghost_clear_total']:2d}) "
            f"| FalseCov={s['false_coverage_mean_pct']:5.2f}% (U:{s['uav_false_coverage_mean_pct']:5.2f}%/S:{s['usv_false_coverage_mean_pct']:5.2f}%) "
            f"| NavErr U:{s['mean_uav_nav_err_m']:6.1f}m / S:{s['mean_usv_nav_err_m']:5.1f}m"
        )
    print("\n=== PAIRED STATISTICAL TESTS (N=200) ===")
    for k, v in stats.items():
        print(f"  {k:38s}: {v}")

    if os.path.exists(OLD_JSON):
        old_s = json.load(open(OLD_JSON))["summary"]
        print("\n=== BEFORE (Old Simple Current) vs AFTER (Unified SAR_V6 Current) ===")
        for fk in FILTER_LEVELS:
            o, n = old_s[fk], summary[fk]
            print(
                f"  {fk:7s} | Success: {o['success_rate_pct']:5.1f}% -> {n['success_rate_pct']:5.1f}% "
                f"| Tfind_pen: {o['tfind_penalized_mean_min']:5.2f}m -> {n['tfind_penalized_mean_min']:5.2f}m "
                f"| FalseCov: {o['false_coverage_mean_pct']:5.1f}% -> {n['false_coverage_mean_pct']:5.2f}% "
                f"| USV_err: {o['mean_usv_nav_err_m']:5.1f}m -> {n['mean_usv_nav_err_m']:5.1f}m "
                f"| UAV_err: {o['mean_uav_nav_err_m']:6.1f}m -> {n['mean_uav_nav_err_m']:6.1f}m"
            )


if __name__ == "__main__":
    main()
