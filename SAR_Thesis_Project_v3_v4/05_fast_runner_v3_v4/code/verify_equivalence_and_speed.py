#!/usr/bin/env python3
"""verify_equivalence_and_speed.py -- Strict Lossless Verification & Measured Speedup.

Runs the untouched original engine vs. fast_accel engine on identical seeds/filters
and asserts exact equivalence on every output metric (found, tfind_min, nav_miss_events,
ghost_clear_events, ghost_cleared_mass_victim, false_coverage_pct, mean_uav_nav_err_m,
mean_usv_nav_err_m, mean_alpha_uav, mean_alpha_usv), then reports the measured speedup.
"""
from __future__ import annotations

import copy
import os
import sys
import time
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
LAB_DIR = os.path.join(PROJ_ROOT, "01_original_and_previous_work", "kalman_lab")
SAR_DIR = os.path.join(PROJ_ROOT, "01_original_and_previous_work", "sar_search")
V3_DIR = os.path.join(PROJ_ROOT, "03_update_v3_cov_aware", "code")
for d in (THIS_DIR, V3_DIR, LAB_DIR, SAR_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import sar_nav_closed_loop_v3_v4 as base
import studio_engine as se
import SAR_V6_Bayes_Scaled as sar
import ocean_currents as oc
import cov_aware_v3 as cab
import planner_v4 as pv4
import fast_accel as fa


def _make_setup(seed: int, search_min: float):
    base._patch_deepcopy_safety()
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode="sar_v6", nc_path=None)
    cfg, p_arrival = base._build_sar_env(sar, dx=40.0, search_min=search_min)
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
    se_cfg["filter"]["eskf"] = 1
    E_warm = se.Engine(se_cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E_warm.partner.W.current_field = oc.make_current_field(
        "sar_v6", sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None
    )
    E_warm.partner.W.flow_wrap = None
    E_warm.partner.W.set_current(True)
    E_warm.move(140.0)
    return cfg, p_arrival, truth, srand, E_warm


def main():
    seed = 1
    search_min = 2.0
    cfg, p_arrival, truth, srand, E_warm = _make_setup(seed, search_min)
    v4cfg = pv4.PlannerV4Config()
    test_cases = [("oracle", "standard"), ("coop", "v4_smart_planner"), ("purple", "cov_aware_v3")]

    orig_rows = {}
    for fk, um in test_cases:
        E_run = copy.deepcopy(E_warm)
        row = base._run_one_closed_loop(E_run, fk, um, seed, sar, cab, pv4, v4cfg, cfg, p_arrival, truth, srand, 10.0, 5.0)
        orig_rows[(fk, um)] = row

    numba_on = fa.install_fast_engine_patches(use_numba=True)
    print(f"fast_accel installed (numba_active={numba_on})")

    check_keys = [
        "found", "found_by", "tfind_min", "nav_miss_events", "ghost_clear_events",
        "ghost_cleared_mass_victim", "false_coverage_pct",
        "mean_uav_nav_err_m", "mean_usv_nav_err_m", "mean_alpha_uav", "mean_alpha_usv",
    ]

    tot_orig = 0.0
    tot_fast = 0.0
    for fk, um in test_cases:
        E_run = copy.deepcopy(E_warm)
        fa.configure_fast_engine(E_run, fk)
        fast_row = base._run_one_closed_loop(E_run, fk, um, seed, sar, cab, pv4, v4cfg, cfg, p_arrival, truth, srand, 10.0, 5.0)
        orig_row = orig_rows[(fk, um)]
        for k in check_keys:
            assert orig_row[k] == fast_row[k], f"MISMATCH on ({fk}, {um}) key={k}: orig={orig_row[k]} vs fast={fast_row[k]}"
        sp = orig_row["wall_s"] / max(fast_row["wall_s"], 1e-6)
        tot_orig += orig_row["wall_s"]
        tot_fast += fast_row["wall_s"]
        print(f"  [EXACT MATCH] {fk:6s} | {um:16s}: orig={orig_row['wall_s']:5.1f}s -> fast={fast_row['wall_s']:5.1f}s (speedup={sp:.2f}x)")

    print(f"OVERALL MEASURED SPEEDUP (3 cases): {tot_orig:.1f}s -> {tot_fast:.1f}s ({tot_orig / max(tot_fast, 1e-6):.2f}x) — ZERO DIFFERENCE IN ALL METRICS.")


if __name__ == "__main__":
    main()
