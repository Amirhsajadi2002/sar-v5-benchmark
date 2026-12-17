#!/usr/bin/env python3
"""sar_nav_closed_loop_v5.py -- Clean Factorial Closed-Loop Maritime SAR Benchmark (V5).

Purpose
-------
Runs the strictly controlled, unconfounded 5-filter x 6-mode maritime SAR closed-loop
benchmark with physics aligned to `sar_nav_studio` (`studio_engine.py`).

Mode Matrix (6 clean point-based modes; 22 rows/seed across 5 filters, 20 simulated runs/seed)
---------------------------------------------------------------------------------------------
All 5 filters (`oracle`, `coop`, `purple`, `model`, `normal`):
  - mv_std      : Clean MV  + Standard Bayes
  - mv_v3       : Clean MV  + Covariance-Aware V3
  - cmv_std     : Wen-2026 CMV + Standard Bayes
  - cmv_v3      : Wen-2026 CMV + Covariance-Aware V3

Cooperative filter ONLY (`coop` ONLY -- enforced by hard runtime guard):
  - mv_v3_gnav  : Clean MV  + V3 + G_nav
  - cmv_v3_gnav : Wen-2026 CMV + V3 + G_nav
"""
from __future__ import annotations

import copy
import math
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

import planners_v5 as pv5


FILTER_LEVELS: Tuple[str, ...] = ("oracle", "coop", "purple", "model", "normal")
STEER_MAP: Dict[str, str] = {
    "oracle": "coop",
    "coop": "coop",
    "purple": "current",
    "model": "model",
    "normal": "normal",
}


@dataclass(frozen=True)
class ModeSpec:
    """Structured specification of one clean benchmark mode."""

    name: str
    planner_type: str     # "mv" or "cmv"
    use_cov_update: bool  # True -> cov_aware_v3, False -> standard
    use_gnav: bool        # True -> active G_nav (ONLY allowed on filter_key == "coop")
    coop_only: bool       # True -> mode only runs for filter_key == "coop"


MODE_SPECS: Dict[str, ModeSpec] = {
    "mv_std":      ModeSpec("mv_std",      "mv",  False, False, False),
    "mv_v3":       ModeSpec("mv_v3",       "mv",  True,  False, False),
    "cmv_std":     ModeSpec("cmv_std",     "cmv", False, False, False),
    "cmv_v3":      ModeSpec("cmv_v3",      "cmv", True,  False, False),
    "mv_v3_gnav":  ModeSpec("mv_v3_gnav",  "mv",  True,  True,  True),
    "cmv_v3_gnav": ModeSpec("cmv_v3_gnav", "cmv", True,  True,  True),
}

ALL_MODES: Tuple[str, ...] = tuple(MODE_SPECS.keys())


def modes_for_filter(filter_key: str, requested_modes: List[str] | Tuple[str, ...] = ALL_MODES) -> List[str]:
    """Return physically valid modes for `filter_key` (excludes coop_only modes on non-coop filters)."""
    out: List[str] = []
    for m in requested_modes:
        if m not in MODE_SPECS:
            raise ValueError(f"Unknown mode {m!r}; valid modes: {ALL_MODES}")
        spec = MODE_SPECS[m]
        if spec.coop_only and filter_key != "coop":
            continue
        out.append(m)
    return out


def _patch_deepcopy_safety() -> None:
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


def _uav_alt_and_tilt_deg(eng) -> Tuple[float, float]:
    """Return UAV true altitude [m] and body tilt angle from vertical [deg]."""
    p = eng.true_ned()
    alt_m = float(-p[2])
    q = eng.W.x[6:10]
    r33 = float(1.0 - 2.0 * (float(q[1]) ** 2 + float(q[2]) ** 2))
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, r33))))
    return alt_m, tilt_deg


def _uav_gnav_w_unc(
    uav,
    cov_uav: np.ndarray,
    v5cfg: pv5.PlannerV5Config,
    use_gnav: bool,
    is_cooperative: bool,
) -> float:
    """Compute dimensionless V3 precision-loss gate (1 - alpha_0) for UAV (mirrors planners_v5.uav_outage_loss_gate)."""
    return pv5.uav_outage_loss_gate(uav, cov_uav, use_gnav, is_cooperative)


def _uav_will_plan(uav, cfg, cur_t: float) -> bool:
    """Return True if UAV will evaluate planning (idle assignment or eligible mid-course replan) at cur_t."""
    if not uav.active:
        return False
    if uav.state == "idle":
        return True
    if uav.state == "moving" and bool(cfg.midcourseReplanEnabled):
        if float(cur_t) - float(uav.lastReplanSearchTime) < float(cfg.midcourseReplanInterval):
            return False
        rem = math.hypot(float(uav.targetX) - float(uav.x), float(uav.targetY) - float(uav.y))
        if rem < float(cfg.midcourseReplanMinRemainingDistance):
            return False
        return True
    return False


def _set_engine_target(eng, tx: float, ty: float, cur_x: float, cur_y: float, is_uav: bool = True) -> None:
    if np.isnan(tx) or np.isnan(ty):
        return
    if is_uav:
        eng.W.pilot.wp = np.array([[float(cur_y), float(cur_x), -50.0], [float(ty), float(tx), -50.0]], dtype=float)
    else:
        eng.W.pilot.wp = np.array([[float(cur_y), float(cur_x)], [float(ty), float(tx)]], dtype=float)
    eng.W.pilot.k = 1
    eng.W.pilot.done = False


def _lock_engine_dwell(eng, tx: float, ty: float, is_uav: bool = True) -> None:
    if np.isnan(tx) or np.isnan(ty):
        return
    pt = [float(ty), float(tx), -50.0] if is_uav else [float(ty), float(tx)]
    eng.W.pilot.wp = np.array([pt, pt], dtype=float)
    eng.W.pilot.k = 1
    eng.W.pilot.done = False


def _configure_steer_mode(E, filter_key: str) -> None:
    if filter_key == "oracle":
        E.W.pilot_mode = "truth"
        E.partner.W.pilot_mode = "truth"
    else:
        st = STEER_MAP[filter_key]
        E.W.pilot_mode = "estimate"
        E.W.steer = st
        E.partner.W.pilot_mode = "estimate"
        E.partner.W.steer = st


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
    n_sub = int(getattr(cfg, "detectionIntegrationSubsteps", 5))
    ax, ay, tau, sub_dt, eff = sar.sensor_exposure_quadrature(prev_tx, prev_ty, cur_tx, cur_ty, agent, prev_state, dt, n_sub)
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


def build_sar_env(sar, dx: float = 40.0, search_min: float = 50.0):
    """Build SAR grid & arrival belief P_arrival with speeds aligned to `studio_engine.CONFIG_DEFAULTS`."""
    import studio_engine as se

    uav_speed_studio = float(se.CONFIG_DEFAULTS["pilot_quad"]["vmax"])  # 10.0 m/s [sar_nav_studio]
    usv_speed_studio = float(se.CONFIG_DEFAULTS["pilot_usv"]["Ud"])     #  1.5 m/s [sar_nav_studio]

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
        searchDuration=search_dur, searchSteps=search_steps, totalSteps=dep_steps + search_steps,
        sensorModel=sar.SENSOR_MODEL, detectionMode=sar.DETECTION_MODE,
        uavInitialPosition=sar.uavInitialPosition, uavSpeed=uav_speed_studio, uavPDmax=sar.UAV_PDMAX,
        uavSensorSigma=sar.UAV_SENSOR_V6[0], uavSensorRadius=sar.UAV_SENSOR_V6[1], uavSensingDuration=sar.uavSensingDuration,
        uavEndurance=max(sar.uavEndurance, search_dur + 300.0), uavTransitDetectionEnabled=sar.uavTransitDetectionEnabled,
        uavReferenceExposure=sar.UAV_REFERENCE_EXPOSURE, uavTransitEfficiency=sar.UAV_TRANSIT_EFFICIENCY,
        usvInitialPosition=sar.usvInitialPosition, usvSpeed=usv_speed_studio, usvPDmax=sar.USV_PDMAX,
        usvSensorSigma=sar.USV_SENSOR_V6[0], usvSensorRadius=sar.USV_SENSOR_V6[1], usvSensingDuration=sar.usvSensingDuration,
        usvEndurance=max(sar.usvEndurance, search_dur + 300.0), usvTransitDetectionEnabled=sar.usvTransitDetectionEnabled,
        usvReferenceExposure=sar.USV_REFERENCE_EXPOSURE, usvTransitEfficiency=sar.USV_TRANSIT_EFFICIENCY,
        detectionIntegrationSubsteps=sar.detectionIntegrationSubsteps,
        overlapPenaltyStrength=sar.overlapPenaltyStrength, overlapPenaltySigma=sar.overlapPenaltySigma,
        coveragePenaltyPower=sar.coveragePenaltyPower, revisitFloor=sar.revisitFloor,
        plannerForecastStep=sar.plannerForecastStep, plannerTimeRegularization=sar.plannerTimeRegularization,
        midcourseReplanEnabled=sar.midcourseReplanEnabled, midcourseReplanInterval=sar.midcourseReplanInterval,
        midcourseReplanImprovementThreshold=sar.midcourseReplanImprovementThreshold,
        midcourseReplanMinTargetShift=sar.midcourseReplanMinTargetShift,
        midcourseReplanMinRemainingDistance=sar.midcourseReplanMinRemainingDistance,
        useForecastPlanner=False, quiet=True, makeVideo=False, videoPeriodicFrameSeconds=10.0, videoFrameRate=4, outputDir="/tmp",
    )
    return cfg, P


def run_one_closed_loop_v5(
    E,
    filter_key: str,
    mode_name: str,
    seed: int,
    sar,
    cab,
    v5cfg: pv5.PlannerV5Config,
    cfg,
    p_arrival: np.ndarray,
    truth,
    sensor_random: Dict[str, np.ndarray],
    off_min: float,
    on_min: float,
) -> Dict:
    """Execute one clean closed-loop episode for `(seed, filter_key, mode_name)`."""
    if mode_name not in MODE_SPECS:
        raise ValueError(f"Unknown mode_name={mode_name!r}")
    spec = MODE_SPECS[mode_name]
    is_cooperative = filter_key == "coop"
    if spec.use_gnav and not is_cooperative:
        raise ValueError(f"Mode {mode_name!r} requires cooperative filter 'coop', got {filter_key!r}")

    t_wall0 = time.time()
    _configure_steer_mode(E, filter_key)

    uav_hat0 = _get_filter_pos_xy(E, filter_key)
    usv_hat0 = _get_filter_pos_xy(E.partner, filter_key)
    uav_true_prev = _get_true_pos_xy(E)
    usv_true_prev = _get_true_pos_xy(E.partner)

    alt0, tilt0 = _uav_alt_and_tilt_deg(E)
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

    cov_uav0 = _get_filter_pos_cov(E, filter_key, cab)
    cov_usv0 = _get_filter_pos_cov(E.partner, filter_key, cab)

    uav_plan_steps = 0
    uav_gnav_active_steps = 0

    # Initial assignment at t = 0
    if _uav_will_plan(uav, cfg, 0.0):
        uav_plan_steps += 1
        if _uav_gnav_w_unc(uav, cov_uav0, v5cfg, spec.use_gnav, is_cooperative) > 0.01:
            uav_gnav_active_steps += 1

    if spec.planner_type == "cmv":
        pv5.plan_cmv_joint_v5(
            uav, usv, P, believed_cov, believed_cov, X, Y, cfg,
            cov_uav0, cov_usv0, 0.0, v5cfg,
            use_gnav=spec.use_gnav, is_cooperative=is_cooperative,
        )
    else:
        pv5.plan_mv_agent_v5(
            uav, P, believed_cov, X, Y, cfg, [], (usv.x, usv.y), cov_uav0, 0.0, v5cfg,
            use_gnav=spec.use_gnav, is_cooperative=is_cooperative,
        )
        res_t = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
        pv5.plan_mv_agent_v5(
            usv, P, believed_cov, X, Y, cfg, res_t, (uav.x, uav.y), cov_usv0, 0.0, v5cfg,
            use_gnav=False, is_cooperative=is_cooperative,
        )
    _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
    _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

    off_s, on_s = float(off_min) * 60.0, float(on_min) * 60.0
    cycle_s = off_s + on_s
    gnss_state = True
    found, found_by, found_time_min = False, "-", float("nan")
    nav_miss_events = ghost_clear_events = 0
    replan_count_uav = replan_count_usv = 0
    in_miss = {"UAV": False, "USV": False}
    ghost_cleared_mass = 0.0
    uav_nav_errs: List[float] = []
    usv_nav_errs: List[float] = []
    alpha_uav_hist: List[float] = []
    alpha_usv_hist: List[float] = []

    for k in range(1, cfg.searchSteps + 1):
        prev_t, cur_t = (k - 1) * dt, k * dt
        abs_prev_t = cfg.deploymentDelay + prev_t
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
        alt_now, tilt_now = _uav_alt_and_tilt_deg(E)
        if alt_now < uav_min_alt_m:
            uav_min_alt_m = alt_now
        if tilt_now > uav_max_tilt_deg:
            uav_max_tilt_deg = tilt_now

        uav_hat, usv_hat = _get_filter_pos_xy(E, filter_key), _get_filter_pos_xy(E.partner, filter_key)
        uav_true, usv_true = _get_true_pos_xy(E), _get_true_pos_xy(E.partner)
        cov_uav = _get_filter_pos_cov(E, filter_key, cab)
        cov_usv = _get_filter_pos_cov(E.partner, filter_key, cab)
        uav_nav_errs.append(math.hypot(uav_hat[0] - uav_true[0], uav_hat[1] - uav_true[1]))
        usv_nav_errs.append(math.hypot(usv_hat[0] - usv_true[0], usv_hat[1] - usv_true[1]))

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
            break

        # Transit negative updates
        for ag, chk, p_prev_h, p_prev_t, p_cur_t, prev_st, sig_pos, a_hist in (
            (uav, uav_chk, uav_prev_hat, uav_true_prev, uav_true, uav_prev_st, cov_uav, alpha_uav_hist),
            (usv, usv_chk, usv_prev_hat, usv_true_prev, usv_true, usv_prev_st, cov_usv, alpha_usv_hist),
        ):
            if prev_st == "moving" and chk.performed:
                _, (r0, r1, c0, c1) = _victim_nbhd_mass(P, x, y, t_cur_x, t_cur_y, half_w=1)
                P_bef = P[r0:r1, c0:c1].copy()
                if spec.use_cov_update:
                    P, pd_hat, pd_nom, _, alpha = cab.apply_v3_transit_negative_update(
                        P, X, Y, p_prev_h[0], p_prev_h[1], ag, prev_st, cfg, dt, sig_pos, sar
                    )
                    pg_cov.update(pd_nom, alpha, cur_t)
                    believed_cov = sar.update_coverage(believed_cov, pd_hat)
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
            if spec.use_cov_update:
                P, pd_hat, pd_nom, _, alpha = cab.apply_v3_scheduled_negative_update(
                    P, X, Y, ag, cfg, sig_pos, sar
                )
                pg_cov.update(pd_nom, alpha, cur_t)
                believed_cov = sar.update_coverage(believed_cov, pd_hat)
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
        uav_cov_plan = pg_cov.effective_coverage(alpha_uav_now, cur_t) if spec.use_cov_update else believed_cov
        usv_cov_plan = pg_cov.effective_coverage(alpha_usv_now, cur_t) if spec.use_cov_update else believed_cov

        # Track UAV planning steps where G_nav Rayleigh gate is active (w_unc > 0.01)
        if _uav_will_plan(uav, cfg, cur_t):
            uav_plan_steps += 1
            if _uav_gnav_w_unc(uav, cov_uav, v5cfg, spec.use_gnav, is_cooperative) > 0.01:
                uav_gnav_active_steps += 1

        # Clean planning dispatch (MV vs CMV)
        if spec.planner_type == "cmv":
            u_was_moving = uav.state == "moving"
            s_was_moving = usv.state == "moving"
            u_upd, s_upd = pv5.plan_cmv_joint_v5(
                uav, usv, P, uav_cov_plan, usv_cov_plan, X, Y, cfg,
                cov_uav, cov_usv, cur_t, v5cfg,
                use_gnav=spec.use_gnav, is_cooperative=is_cooperative,
            )
            if u_upd:
                if u_was_moving:
                    replan_count_uav += 1
                _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
            if s_upd:
                if s_was_moving:
                    replan_count_usv += 1
                _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)
        else:
            # Clean MV with partner reservation fix
            if cfg.midcourseReplanEnabled:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                if pv5.maybe_midcourse_replan_mv_v5(
                    uav, P, uav_cov_plan, X, Y, cfg, res_u, (usv.x, usv.y), cov_uav, cur_t, v5cfg,
                    use_gnav=spec.use_gnav, is_cooperative=is_cooperative,
                ):
                    replan_count_uav += 1
                    _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
                if pv5.maybe_midcourse_replan_mv_v5(
                    usv, P, usv_cov_plan, X, Y, cfg, res_s, (uav.x, uav.y), cov_usv, cur_t, v5cfg,
                    use_gnav=False, is_cooperative=is_cooperative,
                ):
                    replan_count_usv += 1
                    _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

            if uav.state == "idle" and uav.active:
                res_u = [[usv.targetX, usv.targetY]] if (not np.isnan(usv.targetX) and usv.state != "idle") else []
                if pv5.plan_mv_agent_v5(
                    uav, P, uav_cov_plan, X, Y, cfg, res_u, (usv.x, usv.y), cov_uav, cur_t, v5cfg,
                    use_gnav=spec.use_gnav, is_cooperative=is_cooperative,
                ):
                    _set_engine_target(E, uav.targetX, uav.targetY, uav.x, uav.y, is_uav=True)

            if usv.state == "idle" and usv.active:
                res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
                if pv5.plan_mv_agent_v5(
                    usv, P, usv_cov_plan, X, Y, cfg, res_s, (uav.x, uav.y), cov_usv, cur_t, v5cfg,
                    use_gnav=False, is_cooperative=is_cooperative,
                ):
                    _set_engine_target(E.partner, usv.targetX, usv.targetY, usv.x, usv.y, is_uav=False)

        uav_true_prev, usv_true_prev = uav_true, usv_true

    bel_sum = float(believed_cov.sum())
    false_cov_pct = 100.0 * float(np.maximum(believed_cov - true_cov, 0.0).sum()) / max(bel_sum, 1e-9)
    gnav_active_pct = (100.0 * uav_gnav_active_steps / uav_plan_steps) if uav_plan_steps > 0 else 0.0
    uav_crashed = bool((uav_min_alt_m <= 1.0) or (uav_max_tilt_deg >= 85.0))
    return {
        "seed": int(seed),
        "filter": filter_key,
        "mode": mode_name,
        "off_min": float(off_min),
        "on_min": float(on_min),
        "planner_type": spec.planner_type,
        "cov_update": "cov_aware_v3" if spec.use_cov_update else "standard",
        "use_gnav": bool(spec.use_gnav),
        "gnav_active_pct": round(float(gnav_active_pct), 2),
        "found": bool(found),
        "found_by": found_by,
        "tfind_min": round(float(found_time_min), 3) if found else None,
        "nav_miss_events": int(nav_miss_events),
        "ghost_clear_events": int(ghost_clear_events),
        "ghost_cleared_mass": round(float(ghost_cleared_mass), 6),
        "false_cov_pct": round(float(false_cov_pct), 2),
        "mean_uav_nav_err_m": round(float(np.mean(uav_nav_errs)) if uav_nav_errs else 0.0, 2),
        "max_uav_nav_err_m": round(float(np.max(uav_nav_errs)) if uav_nav_errs else 0.0, 2),
        "mean_usv_nav_err_m": round(float(np.mean(usv_nav_errs)) if usv_nav_errs else 0.0, 2),
        "mean_alpha_uav": round(float(np.mean(alpha_uav_hist)) if alpha_uav_hist else 1.0, 4),
        "mean_alpha_usv": round(float(np.mean(alpha_usv_hist)) if alpha_usv_hist else 1.0, 4),
        "uav_dwells": int(uav.searchCount),
        "usv_dwells": int(usv.searchCount),
        "replan_count_uav": int(replan_count_uav),
        "replan_count_usv": int(replan_count_usv),
        "uav_min_alt_m": round(float(uav_min_alt_m), 2),
        "uav_max_tilt_deg": round(float(uav_max_tilt_deg), 2),
        "uav_crashed": bool(uav_crashed),
        "wall_s": round(time.time() - t_wall0, 2),
    }


def summarize_v5(rows: List[Dict], search_min: float) -> Dict:
    """Summarize all `(filter, mode)` cells with detection rate, Tfind, nav error, ghost clearing, and crashes."""
    out: Dict[str, Dict] = {}
    for fk in FILTER_LEVELS:
        for mn in modes_for_filter(fk):
            sub = [r for r in rows if r["filter"] == fk and r["mode"] == mn]
            if not sub:
                continue
            n = len(sub)
            n_found = sum(1 for r in sub if bool(r["found"]))
            n_crash = sum(1 for r in sub if bool(r.get("uav_crashed", False)))
            t_found = [float(r["tfind_min"]) for r in sub if bool(r["found"]) and r["tfind_min"] is not None]
            t_pen = [float(r["tfind_min"]) if (bool(r["found"]) and r["tfind_min"] is not None) else float(search_min) for r in sub]
            out[f"{fk}__{mn}"] = {
                "filter": fk,
                "mode": mn,
                "n": n,
                "found_n": n_found,
                "found_pct": round(100.0 * n_found / n, 1),
                "crash_n": n_crash,
                "median_tfind_min": round(float(np.median(t_found)), 2) if t_found else None,
                "mean_tfind_pen_min": round(float(np.mean(t_pen)), 2),
                "mean_ghost_events": round(float(np.mean([float(r["ghost_clear_events"]) for r in sub])), 2),
                "mean_ghost_mass": round(float(np.mean([float(r["ghost_cleared_mass"]) for r in sub])), 6),
                "mean_uav_err_m": round(float(np.mean([float(r["mean_uav_nav_err_m"]) for r in sub])), 1),
                "mean_replan_uav": round(float(np.mean([float(r["replan_count_uav"]) for r in sub])), 1),
            }
    return out
