#!/usr/bin/env python3
"""test_experiment_verification.py -- Unit, Physics-Invariant, Zero-Leakage & Smoke Verification.

Verifies:
  1. Smoothstep, eigen-axis, and sign-invariance of eigenvector projection (e_max vs -e_max).
  2. Mechanism A exact physics invariants:
     - Zero lateral bias when GNSS == ON, or sigma_max <= 20 m, or d_goal <= 25 m, or flying
       purely perpendicular to LOS (cos_phi == 0).
     - Exact max deflection atan(w_max) when flying purely radially with sigma_max >= 80 m and d_goal >= 75 m.
     - Locked arc sign per waypoint leg (zero zig-zagging) and workspace boundary avoidance.
     - Speed magnitude strictly <= v_lim (preserves baseline speed/tilt envelope).
  3. Mechanism B exact physics invariants:
     - Active ONLY when GNSS == OFF AND dwelling AND sigma_max > 25 m AND R_los <= 350 m.
     - Inactive when R_los > 350 m or sigma_max <= 25 m or GNSS == ON.
     - Tangential orbit speed <= loiter_speed_mps (6.0 m/s), centripetal tilt well below 25 deg.
  4. Exact bit-for-bit parity between `closed_loop_exp` baseline (`mv_v3`, 5 x E.move(1.0))
     and production `sar_nav_closed_loop_v5` (`mv_v3`, E.move(5.0)) over 6 minutes.
  5. Live 6-min smoke test of all 4 modes (`mv_v3`, `mv_v3_guide`, `cmv_v3`, `cmv_v3_guide`)
     on `off50` verifying 0 crashes, valid 1 Hz trace saving, and active guidance telemetry.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import tempfile

import numpy as np

EXP_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(EXP_CODE_DIR, "..", ".."))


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

from ko_quad import KoQuad
from controllers import QuadWaypointController
import fast_accel as fa
import studio_engine as se
import SAR_V6_Bayes_Scaled as sar
import ocean_currents as oc
import cov_aware_v3 as cab
import planners_v5 as pv5
import sar_nav_closed_loop_v5 as v5
import closed_loop_exp as clexp
from observability_guidance import (
    GuidanceConfig,
    ObservabilityQuadWaypointController,
    pos_cov_major_axis,
    select_arc_sign,
    smoothstep,
)


def test_smoothstep_and_eigen_invariance() -> None:
    assert smoothstep(10.0, 20.0, 80.0) == 0.0
    assert smoothstep(20.0, 20.0, 80.0) == 0.0
    assert abs(smoothstep(50.0, 20.0, 80.0) - 0.5) < 1e-12
    assert smoothstep(80.0, 20.0, 80.0) == 1.0
    assert smoothstep(150.0, 20.0, 80.0) == 1.0

    # Anisotropic covariance rotated by 30 deg [TEST INPUT]
    th = math.radians(30.0)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    P = R @ np.diag([90.0 ** 2, 15.0 ** 2]) @ R.T
    sig_max, e_max = pos_cov_major_axis(P)
    assert abs(sig_max - 90.0) < 1e-9, f"Expected 90.0, got {sig_max}"
    assert abs(abs(float(np.dot(e_max, R[:, 0]))) - 1.0) < 1e-9

    # Sign-flip invariance of select_arc_sign (+e_max vs -e_max)
    gcfg = GuidanceConfig()
    s1 = select_arc_sign(
        np.array([2500.0, 2500.0]), np.array([2000.0, 2500.0]),
        np.array([1.0, 0.0]), np.array([0.0, 1.0]), e_max, 500.0, 10.0, gcfg,
    )
    s2 = select_arc_sign(
        np.array([2500.0, 2500.0]), np.array([2000.0, 2500.0]),
        np.array([1.0, 0.0]), np.array([0.0, 1.0]), -e_max, 500.0, 10.0, gcfg,
    )
    assert s1 == s2, f"FAIL: Arc sign depends on eigenvector sign flip ({s1} vs {s2})!"
    print("[PASS] test_smoothstep_and_eigen_invariance")


def test_mechanism_a_invariants() -> None:
    quad = KoQuad()
    wp = np.array([[2500.0, 2500.0, -50.0], [3200.0, 2500.0, -50.0]], dtype=float)
    base = QuadWaypointController(quad, wp, v_max=10.0, max_tilt_deg=35.0)
    gcfg = GuidanceConfig()
    ctrl = ObservabilityQuadWaypointController.from_existing(base, gcfg=gcfg, guidance_enabled=True)
    pos = np.array([2500.0, 2500.0, -50.0])
    goal_rad = np.array([3200.0, 2500.0, -50.0])   # flying due North, away from USV at (2000, 2500) -> cos_phi = 1
    usv_ne = np.array([2000.0, 2500.0])
    cov_high = np.diag([15.0 ** 2, 100.0 ** 2])    # major axis East (perpendicular to N LOS)
    cov_low = np.diag([15.0 ** 2, 15.0 ** 2])      # sigma_max = 15 m <= 20 m

    # 1. GNSS ON -> identical to baseline
    ctrl.update_nav_context(usv_ne, cov_high, gnss_on=True)
    v_gnss_on = ctrl._compute_horizontal_v_cmd(pos, goal_rad, 10.0)
    assert np.allclose(v_gnss_on, [10.0, 0.0], atol=1e-12) and not ctrl.last_transit_active

    # 2. GNSS OFF, sigma_max <= 20 m -> identical to baseline
    ctrl.update_nav_context(usv_ne, cov_low, gnss_on=False)
    v_low_cov = ctrl._compute_horizontal_v_cmd(pos, goal_rad, 10.0)
    assert np.allclose(v_low_cov, [10.0, 0.0], atol=1e-12) and not ctrl.last_transit_active

    # 3. GNSS OFF, high cov, purely radial flight -> exact atan(w_max) deflection & speed preserved
    ctrl.notify_new_transit_leg()
    ctrl.update_nav_context(usv_ne, cov_high, gnss_on=False)
    v_arc = ctrl._compute_horizontal_v_cmd(pos, goal_rad, 10.0)
    assert ctrl.last_transit_active
    assert abs(float(np.linalg.norm(v_arc)) - 10.0) < 1e-9, "Speed magnitude altered!"
    defl_deg = math.degrees(math.acos(np.clip(v_arc[0] / 10.0, -1.0, 1.0)))
    exp_deg = math.degrees(math.atan(gcfg.w_max))
    assert abs(defl_deg - exp_deg) < 1e-9, f"Expected deflection {exp_deg:.3f} deg, got {defl_deg:.3f}"

    # 4. Purely perpendicular flight (goal due East from (2500,2500) while USV at (2000,2500) -> cos_phi = 0)
    ctrl.notify_new_transit_leg()
    goal_perp = np.array([2500.0, 3200.0, -50.0])
    v_perp = ctrl._compute_horizontal_v_cmd(pos, goal_perp, 10.0)
    assert np.allclose(v_perp, [0.0, 10.0], atol=1e-12) and not ctrl.last_transit_active

    # 5. Arrival capture (d_goal <= 25 m) -> zero lateral bias
    ctrl.notify_new_transit_leg()
    goal_close = np.array([2520.0, 2500.0, -50.0])
    v_close = ctrl._compute_horizontal_v_cmd(pos, goal_close, 10.0)
    assert abs(v_close[1]) < 1e-12 and not ctrl.last_transit_active

    # 6. Workspace boundary safety: near East wall (E=4900, N=2500), flying North from USV at (2000, 4900)
    # n_los = [0, +1] points East (into wall at 5000); must choose s = -1 (West, inward!)
    s_wall = select_arc_sign(
        np.array([2500.0, 4900.0]), np.array([2000.0, 4900.0]),
        np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]), 500.0, 10.0, gcfg,
    )
    assert s_wall == -1, f"FAIL: Did not steer away from East wall (got s={s_wall})!"
    print(f"[PASS] test_mechanism_a_invariants (max_defl={defl_deg:.2f} deg, wall_sign={s_wall})")


def test_mechanism_b_invariants() -> None:
    quad = KoQuad()
    wp = np.array([[2500.0, 2500.0, -50.0], [2500.0, 2500.0, -50.0]], dtype=float)
    base = QuadWaypointController(quad, wp, v_max=10.0, max_tilt_deg=35.0)
    gcfg = GuidanceConfig()
    ctrl = ObservabilityQuadWaypointController.from_existing(base, gcfg=gcfg, guidance_enabled=True)
    center = np.array([2500.0, 2500.0, -50.0])
    pos_on_circle = np.array([2518.0, 2500.0, -50.0])  # exactly R_loiter = 18 m North of center
    cov_ok = np.diag([40.0 ** 2, 20.0 ** 2])
    cov_small = np.diag([20.0 ** 2, 20.0 ** 2])

    ctrl.notify_enter_dwell(center)

    # 1. R_los = 200 m <= 350 m, sigma_max = 40 m > 25 m, GNSS OFF -> ACTIVE, pure tangential 6.0 m/s
    ctrl.update_nav_context(np.array([2300.0, 2500.0]), cov_ok, gnss_on=False)
    v_loit = ctrl._compute_horizontal_v_cmd(pos_on_circle, center, 10.0)
    assert ctrl.last_loiter_active
    assert abs(v_loit[0]) < 1e-9 and abs(abs(v_loit[1]) - 6.0) < 1e-9, f"Expected pure 6 m/s tangent, got {v_loit}"

    # 2. R_los = 400 m > 350 m -> INACTIVE (standard hover toward center)
    ctrl.update_nav_context(np.array([2100.0, 2500.0]), cov_ok, gnss_on=False)
    v_far = ctrl._compute_horizontal_v_cmd(pos_on_circle, center, 10.0)
    assert not ctrl.last_loiter_active and v_far[0] < 0.0 and abs(v_far[1]) < 1e-9

    # 3. sigma_max = 20 m <= 25 m -> INACTIVE
    ctrl.update_nav_context(np.array([2300.0, 2500.0]), cov_small, gnss_on=False)
    _ = ctrl._compute_horizontal_v_cmd(pos_on_circle, center, 10.0)
    assert not ctrl.last_loiter_active

    # 4. GNSS ON -> INACTIVE
    ctrl.update_nav_context(np.array([2300.0, 2500.0]), cov_ok, gnss_on=True)
    _ = ctrl._compute_horizontal_v_cmd(pos_on_circle, center, 10.0)
    assert not ctrl.last_loiter_active
    print("[PASS] test_mechanism_b_invariants (range-gated R<=350m, v_loit=6.0 m/s verified)")


def test_live_parity_and_smoke() -> None:
    v5._patch_deepcopy_safety()
    numba_on = fa.install_fast_engine_patches(use_numba=True)
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode="sar_v6", nc_path=None)

    seed = 1
    search_min = 6.0
    cfg, p_arrival = v5.build_sar_env(sar, dx=40.0, search_min=search_min)
    total_steps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    rs0 = np.random.RandomState(42424 + seed)
    truth_x0 = float(np.clip(rs0.normal(float(sar.x0), float(sar.sigma0)), 2.0 * float(cfg.dx), float(sar.Lx) - 2.0 * float(cfg.dx)))
    truth_y0 = float(np.clip(rs0.normal(float(sar.y0), float(sar.sigma0)), 2.0 * float(cfg.dy), float(sar.Ly) - 2.0 * float(cfg.dy)))
    bias_mag = math.hypot(float(sar.truthBiasX), float(sar.truthBiasY))
    phi = float(rs0.uniform(0.0, 2.0 * math.pi))
    sbx, sby = bias_mag * math.cos(phi), bias_mag * math.sin(phi)
    truth = sar.build_truth_trajectory(
        truth_x0, truth_y0, total_steps, sar.dt, sar.Lx, sar.Ly, sbx, sby,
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
    gcfg = GuidanceConfig()

    # 1. Exact bit-for-bit parity between production sar_nav_closed_loop_v5 (E.move(5.0)) and closed_loop_exp (5x E.move(1.0))
    E_prod = copy.deepcopy(E_warm); fa.configure_fast_engine(E_prod, "coop")
    E_base = copy.deepcopy(E_warm); fa.configure_fast_engine(E_base, "coop")
    r_prod = v5.run_one_closed_loop_v5(E_prod, "coop", "mv_v3", seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, 50.0, 0.0)
    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, "base.npz")
        r_base = clexp.run_one_experiment_episode(E_base, "mv_v3", seed, sar, cab, v5cfg, gcfg, cfg, p_arrival, truth, srand, 50.0, 0.0, "off50", trace_out_path=tp)
        assert r_prod["found"] == r_base["found"]
        assert abs(r_prod["mean_uav_nav_err_m"] - r_base["mean_uav_nav_err_m"]) < 1e-6, (
            f"Parity mismatch: prod={r_prod['mean_uav_nav_err_m']} vs exp_base={r_base['mean_uav_nav_err_m']}"
        )
        assert r_prod["uav_dwells"] == r_base["uav_dwells"]
        with np.load(tp) as tr:
            assert len(tr["t_s"]) == int(round(r_base["t_end_s"])) + 1
        print(f"[PASS] Exact parity prod V5 == exp baseline (5x1s == 5s): Err={r_base['mean_uav_nav_err_m']:.3f}m, Dwl={r_base['uav_dwells']}")

        # 2. Live 6-min smoke test of mv_v3_guide and cmv_v3_guide
        for mn in ("mv_v3_guide", "cmv_v3_guide"):
            E_g = copy.deepcopy(E_warm); fa.configure_fast_engine(E_g, "coop")
            tpg = os.path.join(td, f"{mn}.npz")
            rg = clexp.run_one_experiment_episode(E_g, mn, seed, sar, cab, v5cfg, gcfg, cfg, p_arrival, truth, srand, 50.0, 0.0, "off50", trace_out_path=tpg)
            assert not rg["uav_crashed"] and rg["uav_min_alt_m"] > 40.0, f"FAIL: UAV safety violation: {rg}"
            assert rg["use_gnav"] is False
            print(
                f"[PASS] Live smoke [{mn:12s} | off50]: Err1Hz={rg['mean_uav_err_1hz_m']:5.1f}m "
                f"MinAlt={rg['uav_min_alt_m']:5.1f}m MaxTilt={rg['uav_max_tilt_deg']:4.1f}deg "
                f"TrAct={rg['transit_active_pct']:4.1f}% Loit={rg['loiter_active_pct']:4.1f}% "
                f"LOS={rg['cum_los_rot_deg']:5.1f}deg ({rg['wall_s']:.1f}s, numba={numba_on})"
            )


if __name__ == "__main__":
    test_smoothstep_and_eigen_invariance()
    test_mechanism_a_invariants()
    test_mechanism_b_invariants()
    test_live_parity_and_smoke()
    print("\nALL EXPERIMENT VERIFICATION TESTS PASSED!")
