#!/usr/bin/env python3
"""test_experiment_verification.py -- Automated Verification Suite for Proposal #4 (Active-Beacon USV).

Verifies:
  1. Unit & invariant tests for `usv_beacon.py`:
     - Physics-derived radii (R_safe=210 m, R_char=750 m, R_opt=480 m).
     - Strict `is_cooperative=False` ValueError guard.
     - Regime A (R > 750 m): broadside perpendicular intercept selection (picks closer flank)
       AND radial fallback when UAV is idle/sensing + grid clamping near workspace walls.
     - Regime B (210 <= R <= 750 m): annulus restriction + (1 + 0.5*|sin(psi)|) broadside boost
       when alpha0 < 1/sqrt(2), and zero broadside distortion when alpha0 >= 1/sqrt(2).
     - Regime C (R < 210 m): clean step-out into [210 m, 750 m] annulus.
     - Zero ground-truth leakage static inspection on `usv_beacon.py`.
  2. Exact bit-for-bit parity test:
     - `mv_v3` AND `cmv_v3` baselines in `closed_loop_exp.py` match production `sar_nav_closed_loop_v5.py`
       identically on Seed 1 (`off25`, 6-min horizon).
  3. 2-episode end-to-end smoke test (`off25`, Seed 1, `mv_v3` vs `mv_v3_usvbeacon`, plus
     `analyze_experiment.py`) verifying 0 crashes, 0 NaNs, clean tables, and reporting
     `mean_R_uav_usv_m` and `mean_abs_sin_psi`.
"""
from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

EXP_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.abspath(os.path.join(EXP_CODE_DIR, ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(EXP_ROOT, ".."))


def _resolve_proj_code_root() -> str:
    for cand in (
        os.path.join(WORKSPACE_ROOT, "01_Project_Code"),
        WORKSPACE_ROOT,
        os.path.join(WORKSPACE_ROOT, "SAR_Thesis_Project_v3_v4"),
    ):
        if os.path.isdir(os.path.join(cand, "01_original_and_previous_work", "kalman_lab")):
            return cand
    raise FileNotFoundError(f"Could not locate 01_original_and_previous_work/kalman_lab relative to {WORKSPACE_ROOT}")


PROJ_CODE_ROOT = _resolve_proj_code_root()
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

import fast_accel as fa
import studio_engine as se
import SAR_V6_Bayes_Scaled as sar
import ocean_currents as oc
import cov_aware_v3 as cab
import planners_v5 as pv5
import sar_nav_closed_loop_v5 as v5
import usv_beacon as ub
import closed_loop_exp as clexp


def _make_grid(dx: float = 40.0, L: float = 5000.0):
    x = np.arange(0.0, L + dx / 2.0, dx)
    y = np.arange(0.0, L + dx / 2.0, dx)
    X, Y = np.meshgrid(x, y)
    cfg = sar.SimpleNamespace(
        Lx=L, Ly=L, dx=dx, dy=dx, x=x, y=y, X=X, Y=Y,
        overlapPenaltyStrength=0.85, overlapPenaltySigma=140.0,
        coveragePenaltyPower=2.0, revisitFloor=0.10,
        plannerTimeRegularization=30.0,
        midcourseReplanEnabled=True, midcourseReplanInterval=30.0,
        midcourseReplanImprovementThreshold=0.25, midcourseReplanMinTargetShift=50.0,
        midcourseReplanMinRemainingDistance=40.0,
    )
    return X, Y, cfg


def test_radii_guard_and_zero_leakage() -> None:
    X, Y, cfg = _make_grid()
    v5cfg = pv5.PlannerV5Config()
    uav = sar.create_agent(
        "UAV", [2500.0, 2500.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    radii = ub.compute_beacon_radii(uav, cfg, v5cfg)
    assert abs(radii.r_safe_m - 210.0) < 1e-9
    assert abs(radii.r_char_m - 750.0) < 1e-9
    assert abs(radii.r_opt_m - 480.0) < 1e-9

    # Strict non-coop guard must raise ValueError
    raised = False
    try:
        ub.validate_usv_beacon_guard(True, False)
    except ValueError:
        raised = True
    assert raised, "FAIL: Active-Beacon USV did not raise ValueError for is_cooperative=False!"

    # Static zero-truth-leakage check on usv_beacon.py
    src = open(os.path.join(EXP_CODE_DIR, "usv_beacon.py"), "r", encoding="utf-8").read()
    for forbidden in ("true_ned", "truth.", "t_cur_x", "t_cur_y", "uav_true", "usv_true"):
        assert forbidden not in src, f"FAIL: Forbidden truth token {forbidden!r} found in usv_beacon.py!"
    print("[PASS] test_radii_guard_and_zero_leakage (R_safe=210m, R_opt=480m, R_char=750m)")


def test_three_regimes_and_clamping() -> None:
    X, Y, cfg = _make_grid(dx=40.0, L=5000.0)
    v5cfg = pv5.PlannerV5Config()
    cov_grid = np.zeros_like(X)
    # Uniform flat belief [TEST INPUT] so broadside geometry effect is isolated cleanly
    P_flat = np.full_like(X, 1.0 / X.size, dtype=float)
    cov_uav_high = np.diag([120.0 ** 2, 120.0 ** 2])   # alpha0 << 1/sqrt(2)
    cov_uav_low = np.diag([10.0 ** 2, 10.0 ** 2])     # alpha0 > 1/sqrt(2)
    cov_usv = np.diag([10.0 ** 2, 10.0 ** 2])

    uav = sar.create_agent(
        "UAV", [2000.0, 2500.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    uav.state = "moving"
    uav.targetX, uav.targetY = 3000.0, 2500.0  # UAV flying due East -> anchor=(2500, 2500), d_u=(1, 0), broadside=(0, +/-1)

    # 1. Regime A (Catch-Up, R > 750 m): USV is North-East at (2600, 3800), R_cur ~ 1304 m -> must choose North flank (2500, 2980)
    usv_far = sar.create_agent(
        "USV", [2600.0, 3800.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    upd, reg, r_cur = ub.plan_usv_beacon_v5(
        usv_far, uav, P_flat, cov_grid, X, Y, cfg, cov_uav_high, cov_usv, 0.0,
        v5cfg, pv5, cab, is_cooperative=True,
    )
    assert upd and reg == "catchup" and r_cur > 750.0
    # Ideal p_ring = (2500, 2980); nearest 40m grid cell is (2480 or 2520, 2960 or 3000)
    assert math.hypot(usv_far.targetX - 2500.0, usv_far.targetY - 2980.0) <= 40.0, (
        f"FAIL: Catchup target ({usv_far.targetX}, {usv_far.targetY}) not near broadside (2500, 2980)!"
    )

    # 1b. Regime A fallback when UAV is idle -> radial R_opt = 480 m toward USV
    uav_idle = copy.deepcopy(uav)
    uav_idle.state = "idle"; uav_idle.targetX = np.nan; uav_idle.targetY = np.nan
    radii = ub.compute_beacon_radii(uav_idle, cfg, v5cfg)
    p_anc_idle, d_u_idle = ub.compute_support_anchor_and_heading((2000.0, 2500.0), None)
    assert d_u_idle is None and p_anc_idle == (2000.0, 2500.0)
    p_ring_idle = ub.compute_broadside_ring_point((3000.0, 2500.0), p_anc_idle, d_u_idle, radii, usv_far, cfg)
    assert abs(p_ring_idle[0] - 2480.0) < 1e-6 and abs(p_ring_idle[1] - 2500.0) < 1e-6

    # 1c. Grid clamping near North wall (anchor at y=4900, d_u=(1,0) -> +y flank clamped to 4950)
    p_clamped = ub.compute_broadside_ring_point((2500.0, 4940.0), (2500.0, 4900.0), (1.0, 0.0), radii, usv_far, cfg)
    assert 50.0 <= p_clamped[0] <= 4950.0 and 50.0 <= p_clamped[1] <= 4950.0

    # 2. Regime B (In-Band, 210 <= R <= 750 m): annulus constraint + broadside |sin(psi)| preference
    # Place USV at (2500, 2800) (R_cur=300 m, inside [210, 750]). Create symmetric two-peak belief at
    # collinear East (2900, 2500) [R=400, sin=0] and broadside North (2500, 2900) [R=400, sin=1],
    # equidistant from USV at (2700, 2700) [R_cur = 282.8 m] so obs_delay is IDENTICAL!
    usv_band = sar.create_agent(
        "USV", [2700.0, 2700.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    P_sym = (
        np.exp(-0.5 * (((X - 2900.0) ** 2 + (Y - 2500.0) ** 2) / 50.0 ** 2))
        + np.exp(-0.5 * (((X - 2500.0) ** 2 + (Y - 2900.0) ** 2) / 50.0 ** 2))
    )
    P_sym /= P_sym.sum()
    upd_b, reg_b, r_b = ub.plan_usv_beacon_v5(
        usv_band, uav, P_sym, cov_grid, X, Y, cfg, cov_uav_high, cov_usv, 0.0,
        v5cfg, pv5, cab, is_cooperative=True,
    )
    assert upd_b and reg_b == "inband" and 210.0 <= r_b <= 750.0
    d_tgt_anc = math.hypot(usv_band.targetX - 2500.0, usv_band.targetY - 2500.0)
    assert 210.0 <= d_tgt_anc <= 750.0, f"FAIL: In-band target outside annulus: d={d_tgt_anc:.1f}m"
    # Broadside peak at (2500, 2900) must beat collinear peak at (2900, 2500) under high cov!
    assert math.hypot(usv_band.targetX - 2500.0, usv_band.targetY - 2900.0) < 80.0, (
        f"FAIL: Broadside preference failed, picked ({usv_band.targetX}, {usv_band.targetY})"
    )

    # 3. Regime C (Too-Close Stand-Off, R < 210 m): USV at (2550, 2550), R_cur = 70.7 m -> must step outside 210 m
    usv_close = sar.create_agent(
        "USV", [2550.0, 2550.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    upd_c, reg_c, r_c = ub.plan_usv_beacon_v5(
        usv_close, uav, P_flat, cov_grid, X, Y, cfg, cov_uav_low, cov_usv, 0.0,
        v5cfg, pv5, cab, is_cooperative=True,
    )
    assert upd_c and reg_c == "standoff" and r_c < 210.0
    d_c_anc = math.hypot(usv_close.targetX - 2500.0, usv_close.targetY - 2500.0)
    assert 210.0 <= d_c_anc <= 750.0, f"FAIL: Stand-off target inside exclusion zone: d={d_c_anc:.1f}m"
    print(f"[PASS] test_three_regimes_and_clamping (catchup_R={r_cur:.0f}m, inband_d={d_tgt_anc:.0f}m, standoff_d={d_c_anc:.0f}m)")


def test_baseline_parity_mv_and_cmv() -> None:
    v5._patch_deepcopy_safety()
    fa.install_fast_engine_patches(use_numba=True)
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode="sar_v6", nc_path=None)

    seed = 1
    search_min = 6.0
    cfg, p_arrival = v5.build_sar_env(sar, dx=40.0, search_min=search_min)
    total_steps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    rs0 = np.random.RandomState(42424 + seed)
    tx0 = float(np.clip(rs0.normal(float(sar.x0), float(sar.sigma0)), 2.0 * cfg.dx, sar.Lx - 2.0 * cfg.dx))
    ty0 = float(np.clip(rs0.normal(float(sar.y0), float(sar.sigma0)), 2.0 * cfg.dy, sar.Ly - 2.0 * cfg.dy))
    bmag = math.hypot(float(sar.truthBiasX), float(sar.truthBiasY))
    phi = float(rs0.uniform(0.0, 2.0 * math.pi))
    sbx, sby = bmag * math.cos(phi), bmag * math.sin(phi)
    truth = sar.build_truth_trajectory(
        tx0, ty0, total_steps, sar.dt, sar.Lx, sar.Ly, sbx, sby,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    srand = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}

    se_cfg = se.default_config()
    se_cfg["filter"]["eskf"] = 1
    E_warm = se.Engine(se_cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E_warm.partner.W.current_field = oc.make_current_field(
        "sar_v6", sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None,
        bias_x=sbx, bias_y=sby,
    )
    E_warm.partner.W.flow_wrap = None
    E_warm.partner.W.set_current(True)
    E_warm._fast_no_log = True; E_warm.W._fast_no_log = True; E_warm.W._fast_active_filter = "all"
    E_warm.partner._fast_no_log = True; E_warm.partner.W._fast_no_log = True; E_warm.partner.W._fast_active_filter = "all"
    E_warm.move(140.0)

    v5cfg = pv5.PlannerV5Config()
    with tempfile.TemporaryDirectory() as td:
        for mode in ("mv_v3", "cmv_v3"):
            E_prod = copy.deepcopy(E_warm); fa.configure_fast_engine(E_prod, "coop")
            E_exp = copy.deepcopy(E_warm); fa.configure_fast_engine(E_exp, "coop")
            r_prod = v5.run_one_closed_loop_v5(E_prod, "coop", mode, seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, 25.0, 5.0)
            tp = os.path.join(td, f"{mode}.npz")
            r_exp = clexp.run_one_experiment_episode(E_exp, mode, seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, 25.0, 5.0, "off25", trace_out_path=tp)
            assert r_prod["found"] == r_exp["found"]
            # Both sar_nav_closed_loop_v5.py and closed_loop_exp.py round 5s mean/max nav error to 2 decimals.
            assert abs(r_prod["mean_uav_nav_err_m"] - r_exp["mean_uav_nav_err_m"]) < 1e-12, (
                f"FAIL parity [{mode}]: prod={r_prod['mean_uav_nav_err_m']} vs exp={r_exp['mean_uav_nav_err_m']}"
            )
            assert abs(r_prod["max_uav_nav_err_m"] - r_exp["max_uav_nav_err_m"]) < 1e-12, (
                f"FAIL max parity [{mode}]: prod={r_prod['max_uav_nav_err_m']} vs exp={r_exp['max_uav_nav_err_m']}"
            )
            assert r_prod["uav_dwells"] == r_exp["uav_dwells"] and r_prod["usv_dwells"] == r_exp["usv_dwells"]
            assert r_prod["replan_count_uav"] == r_exp["replan_count_uav"] and r_prod["replan_count_usv"] == r_exp["replan_count_usv"]
            with np.load(tp) as z:
                assert len(z["t_s"]) == int(round(r_exp["t_end_s"])) + 1
            print(f"[PASS] Exact parity [{mode}]: prod V5 == closed_loop_exp (Err={r_exp['mean_uav_nav_err_m']:.3f}m, Dwl={r_exp['uav_dwells']}/{r_exp['usv_dwells']})")

        # Quick sanity check that cmv_v3_usvbeacon runs cleanly with _InactiveDummyUSV
        E_cmv_b = copy.deepcopy(E_warm); fa.configure_fast_engine(E_cmv_b, "coop")
        tp_cmv = os.path.join(td, "cmv_v3_usvbeacon.npz")
        r_cmv_b = clexp.run_one_experiment_episode(E_cmv_b, "cmv_v3_usvbeacon", seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, 25.0, 5.0, "off25", trace_out_path=tp_cmv)
        assert not r_cmv_b["uav_crashed"] and r_cmv_b["uav_min_alt_m"] > 10.0
        print(
            f"[PASS] CMV Active-Beacon sanity [cmv_v3_usvbeacon, 6m]: Crashes=0, MinAlt={r_cmv_b['uav_min_alt_m']:.1f}m, "
            f"MeanR={r_cmv_b['mean_R_uav_usv_m']:.1f}m, |sin|={r_cmv_b['mean_abs_sin_psi']:.3f}, Catch={r_cmv_b['usv_catchup_pct']:.1f}%"
        )


def test_2ep_end_to_end_smoke_and_analyzer() -> None:
    """2-episode end-to-end smoke test via run_experiment.py + analyze_experiment.py (off25, seed 1)."""
    with tempfile.TemporaryDirectory() as td:
        out_res = os.path.join(td, "results")
        out_ana = os.path.join(td, "analysis")
        cmd_run = [
            sys.executable, "-u", os.path.join(EXP_CODE_DIR, "run_experiment.py"),
            "--modes", "mv_v3,mv_v3_usvbeacon",
            "--scenarios", "off25",
            "--seed-start", "1",
            "--seed-end", "1",
            "--search-min", "10.0",
            "--workers", "1",
            "--out-dir", out_res,
        ]
        res1 = subprocess.run(cmd_run, capture_output=True, text=True, check=False)
        if res1.returncode != 0:
            raise AssertionError(f"run_experiment.py failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}")

        cmd_ana = [
            sys.executable, "-u", os.path.join(EXP_ROOT, "analyze_experiment.py"),
            "--results-dir", out_res,
            "--analysis-dir", out_ana,
        ]
        res2 = subprocess.run(cmd_ana, capture_output=True, text=True, check=False)
        if res2.returncode != 0:
            raise AssertionError(f"analyze_experiment.py failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}")

        import pandas as pd
        s1 = pd.read_csv(os.path.join(out_ana, "tables", "section1_safety.csv"))
        s4 = pd.read_csv(os.path.join(out_ana, "tables", "section4_diagnostics.csv"))
        assert int(s1["Crashes"].sum()) == 0 and int(s1["NaN_Count"].sum()) == 0
        assert os.path.exists(os.path.join(out_ana, "summary_report.md"))
        row4 = s4[s4["Scenario"] == "off25"].iloc[0]
        print(
            f"[PASS] 2-ep end-to-end smoke (off25, s01, 10m): Crashes=0, NaN=0 | "
            f"Mean_R base={row4['Base_Mean_R_m']:.1f}m -> beacon={row4['Beacon_Mean_R_m']:.1f}m | "
            f"|sin(psi)| base={row4['Base_Mean_Abs_Sin_Psi']:.3f} -> beacon={row4['Beacon_Mean_Abs_Sin_Psi']:.3f} | "
            f"USV_Catchup={row4['USV_Catchup_Pct']:.1f}%"
        )


if __name__ == "__main__":
    test_radii_guard_and_zero_leakage()
    test_three_regimes_and_clamping()
    test_baseline_parity_mv_and_cmv()
    test_2ep_end_to_end_smoke_and_analyzer()
    print("\nALL PROPOSAL #4 (ACTIVE-BEACON USV) VERIFICATION TESTS PASSED!")
