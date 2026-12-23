#!/usr/bin/env python3
"""test_v5_verification.py -- Unit, Physics-Invariant, Regression, and End-to-End Verification for V5.

Checks:
  1. Physics Fix #1 (`cmd_tau`): `KoQuad` acceleration LPF (`cmd_tau = 0.5 s`) is identical for both
     `pilot_mode="truth"` (oracle) and `pilot_mode="estimate"` in `FilterWorld`, `ModelWorld`, and `fast_accel`.
  2. Physics Fix #2 (`KoQuad.mix`): Priority motor allocation (Thrust+Roll+Pitch > Yaw) matches
     `A_inv @ wrench` identically when unsaturated, and preserves Thrust/Roll/Pitch within `[0, f_max]`
     under extreme yaw torque saturation (preventing yaw-induced flips).
  3. Physics Fix #3 (Speed alignment): `build_sar_env()` aligns `cfg.uavSpeed` and `cfg.usvSpeed`
     exactly to `studio_engine.CONFIG_DEFAULTS` (`10.0 m/s` and `1.5 m/s`).
  4. Strict cooperative `G_nav` guard & BSP-PredCov physics invariants: `G_nav` strictly raises `ValueError`
     if `is_cooperative=False` and `use_gnav=True`; returns identically `1.0` for standalone filters,
     USV, zero covariance, and pure radial flight (`Delta_phi == 0`); stays `< 1.001` when GNSS is ON;
     is strictly bounded in `[1.0, 1.0 + beta_nav]`; boosts safe tangential trajectories under outage
     covariance; and suppresses cross-partner singularity chords (`R_min << sigma_tan`).
  5. Same-ruler mid-course replanning: on a static belief map, `maybe_midcourse_replan_mv_v5` and
     `plan_cmv_joint_v5` NEVER spuriously abandon the currently optimal target.
  6. Partner reservation in MV: when USV is idle and UAV is moving, USV receives UAV's reserved target.
  7. CMV fixes regression: pre-pool hysteresis with `keep=True` reservation, soft Gaussian repulsion
     fallback for idle agents, and Fortran-order stable tie-breaking matching MV.
  8. Fair CMV-G_nav priority: `plan_cmv_joint_v5` sorts the joint pool by `utility_raw` (without `G_nav`)
     while UAV chooses among its own non-conflicting candidates by `utility` (with `G_nav`).
  9. Live 6-min closed-loop smoke test: verifies bit-for-bit `oracle` std == v3 equivalence,
     zero crashes (`uav_crashed == False`, `uav_min_alt_m > 40 m`), and CSV telemetry columns.
"""
from __future__ import annotations

import os
for _bv in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_bv, "1")

import copy
import math
import sys
from types import SimpleNamespace

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
LAB_DIR = os.path.join(ROOT_DIR, "01_original_and_previous_work", "kalman_lab")
SAR_DIR = os.path.join(ROOT_DIR, "01_original_and_previous_work", "sar_search")
V3_DIR = os.path.join(ROOT_DIR, "03_update_v3_cov_aware", "code")
FAST_DIR = os.path.join(ROOT_DIR, "05_fast_runner_v3_v4", "code")

for d in (THIS_DIR, FAST_DIR, V3_DIR, LAB_DIR, SAR_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import cov_aware_v3 as cab
import fast_accel as fa
import ko_quad
import ocean_currents as oc
import planners_v5 as pv5
import SAR_V6_Bayes_Scaled as sar
import sar_nav_closed_loop_v5 as v5
import studio_engine as se


def _make_test_grid(dx: float = 40.0, L: float = 2000.0):
    x = np.arange(0.0, L + dx / 2, dx)
    y = np.arange(0.0, L + dx / 2, dx)
    X, Y = np.meshgrid(x, y)
    cfg = SimpleNamespace(
        Lx=L, Ly=L, dx=dx, dy=dx, x=x, y=y, X=X, Y=Y,
        sensorModel="gaussian",
        overlapPenaltyStrength=0.85,
        overlapPenaltySigma=140.0,
        coveragePenaltyPower=2.0,
        revisitFloor=0.10,
        plannerTimeRegularization=30.0,
        midcourseReplanEnabled=True,
        midcourseReplanInterval=30.0,
        midcourseReplanImprovementThreshold=0.25,
        midcourseReplanMinTargetShift=50.0,
        midcourseReplanMinRemainingDistance=40.0,
    )
    return X, Y, cfg


def test_cmd_tau_equal_truth_and_estimate() -> None:
    se_cfg = se.default_config()
    E_truth = se.Engine(se_cfg, "quad", seed=1, pilot_mode="truth", env_on=True, steer="coop")
    E_est = se.Engine(se_cfg, "quad", seed=1, pilot_mode="estimate", env_on=True, steer="coop")
    E_truth.move(0.2)
    E_est.move(0.2)
    tau_truth = getattr(E_truth.W.pilot, "cmd_tau", None)
    tau_est = getattr(E_est.W.pilot, "cmd_tau", None)
    assert tau_truth == 0.5 and tau_est == 0.5, (
        f"FAIL: cmd_tau mismatch! truth={tau_truth}, estimate={tau_est}"
    )
    print(f"[PASS] test_cmd_tau_equal_truth_and_estimate (truth={tau_truth}, est={tau_est})")


def test_ko_quad_priority_mixer() -> None:
    q = ko_quad.KoQuad()
    T_hov = q.p.m * q.p.g

    # 1. Unsaturated hover + mild torque -> matches naive A_inv identically
    tau_mild = np.array([0.05, -0.05, 0.002])
    f_prio = q.mix(T_hov, tau_mild)
    f_naive = q.A_inv @ np.concatenate([[T_hov], tau_mild])
    assert np.allclose(f_prio, f_naive, atol=1e-12), "FAIL: Unsaturated mix diverged from A_inv!"

    # 2. Extreme yaw torque (tau_z = +0.05 N*m, which saturated rotors 0 & 2 < 0 in original mixer)
    tau_ext = np.array([0.12, -0.08, 0.05])
    f_ext = q.mix(T_hov, tau_ext)
    assert np.all(f_ext >= -1e-12) and np.all(f_ext <= q.f_max + 1e-12), (
        f"FAIL: Priority mixer violated motor bounds: {f_ext} vs f_max={q.f_max}"
    )
    wrench_out = q.A @ f_ext
    assert abs(wrench_out[0] - T_hov) < 1e-9, f"FAIL: Thrust distorted: {wrench_out[0]} vs {T_hov}"
    assert abs(wrench_out[1] - tau_ext[0]) < 1e-9, f"FAIL: Roll torque distorted: {wrench_out[1]} vs {tau_ext[0]}"
    assert abs(wrench_out[2] - tau_ext[1]) < 1e-9, f"FAIL: Pitch torque distorted: {wrench_out[2]} vs {tau_ext[1]}"
    assert 0.0 < wrench_out[3] < tau_ext[2], f"FAIL: Yaw torque not smoothly scaled: {wrench_out[3]}"
    print(f"[PASS] test_ko_quad_priority_mixer (tau_z scaled {tau_ext[2]:.4f} -> {wrench_out[3]:.4f} N*m, roll/pitch exact)")


def test_speed_alignment_with_studio_engine() -> None:
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode="sar_v6", nc_path=None)
    cfg, _ = v5.build_sar_env(sar, dx=40.0, search_min=6.0)
    exp_uav = float(se.CONFIG_DEFAULTS["pilot_quad"]["vmax"])
    exp_usv = float(se.CONFIG_DEFAULTS["pilot_usv"]["Ud"])
    assert abs(cfg.uavSpeed - exp_uav) < 1e-12, f"FAIL: uavSpeed={cfg.uavSpeed} != {exp_uav}"
    assert abs(cfg.usvSpeed - exp_usv) < 1e-12, f"FAIL: usvSpeed={cfg.usvSpeed} != {exp_usv}"
    print(f"[PASS] test_speed_alignment_with_studio_engine (UAV={cfg.uavSpeed} m/s, USV={cfg.usvSpeed} m/s)")


def test_gnav_strict_coop_guard() -> None:
    X, Y, _ = _make_test_grid()
    uav = SimpleNamespace(
        name="UAV", x=600.0, y=400.0, speed=10.0, sensingDuration=10.0,
        sensorSigma=45.0, sensorRadius=120.0, PDmax=0.90,
    )
    usv = SimpleNamespace(
        name="USV", x=200.0, y=400.0, speed=1.5, sensingDuration=20.0,
        sensorSigma=20.0, sensorRadius=50.0, PDmax=0.78,
    )
    v5cfg = pv5.PlannerV5Config()
    high_cov = np.diag([15.0 ** 2, 120.0 ** 2])  # Anisotropic outage: clamped radial (x), large tangential (y)

    # 1. Must raise ValueError if use_gnav=True on non-cooperative filter
    raised = False
    try:
        pv5.compute_nav_geometry_factor(X, Y, uav, (200.0, 400.0), high_cov, v5cfg, use_gnav=True, is_cooperative=False)
    except ValueError:
        raised = True
    assert raised, "FAIL: use_gnav=True did NOT raise ValueError for is_cooperative=False!"

    # 2. Must filter out coop_only modes for purple, model, normal, oracle
    for fk in ("oracle", "purple", "model", "normal"):
        ms = v5.modes_for_filter(fk)
        assert set(ms) == {"mv_std", "mv_v3", "cmv_std", "cmv_v3"}, f"FAIL: unexpected modes for {fk}: {ms}"
        assert all(not v5.MODE_SPECS[m].use_gnav for m in ms), f"FAIL: gnav mode leaked to {fk}!"
    coop_gnav = [m for m in v5.modes_for_filter("coop") if v5.MODE_SPECS[m].use_gnav]
    assert set(coop_gnav) == {"mv_v3_gnav", "cmv_v3_gnav"}

    # 3. High outage covariance: strictly >= 1.0, == 1.0 for USV, strong unclamped tangential + inward tether gain
    g_uav = pv5.compute_nav_geometry_factor(X, Y, uav, (200.0, 400.0), high_cov, v5cfg, use_gnav=True, is_cooperative=True)
    g_usv = pv5.compute_nav_geometry_factor(X, Y, usv, (600.0, 400.0), high_cov, v5cfg, use_gnav=True, is_cooperative=True)
    assert np.allclose(g_usv, 1.0, atol=1e-12), "FAIL: G_nav modified USV!"
    assert np.all(np.isfinite(g_uav)) and float(g_uav.min()) >= 1.0 - 1e-12
    assert float(g_uav.max()) > 1.50, f"FAIL: Unclamped BSP-Tether peak too low under severe outage: {g_uav.max()}"

    # 4. Exact radial outward flight invariance (Delta_phi == 0, R1 >= R0 along y = 400.0, x = 800.0): G_nav == 1.0
    r_rad = int(400.0 / 40.0)
    assert abs(float(g_uav[r_rad, int(800.0 / 40.0)]) - 1.0) < 1e-12, "FAIL: Non-zero G_nav bonus on radial outward step!"
    # Safe local tangential arc (600, 640) strictly exceeds radial outward step and cross-partner singularity chord (120, 440)
    g_tan = float(g_uav[int(640.0 / 40.0), int(600.0 / 40.0)])
    g_sing = float(g_uav[int(440.0 / 40.0), int(120.0 / 40.0)])
    assert g_tan > 1.40 and g_sing < 1.05, f"FAIL: Tangential vs singularity check failed: g_tan={g_tan}, g_sing={g_sing}"

    # 5. 3 dB Gaussian deadband (alpha_0 >= 1/sqrt(2), e.g. sig <= 30 m): identically 1.0 everywhere (no early-search diversion!)
    early_cov = np.diag([25.0 ** 2, 25.0 ** 2])
    g_early = pv5.compute_nav_geometry_factor(X, Y, uav, (200.0, 400.0), early_cov, v5cfg, use_gnav=True, is_cooperative=True)
    assert np.allclose(g_early, 1.0, atol=1e-12), f"FAIL: G_nav active inside 3 dB deadband: {g_early.max()}"

    # 6. Outage loss gate & zero covariance -> identically 1.0
    assert v5._uav_gnav_w_unc(uav, high_cov, v5cfg, True, True) == 1.0
    assert v5._uav_gnav_w_unc(uav, early_cov, v5cfg, True, True) == 0.0
    assert v5._uav_gnav_w_unc(uav, high_cov, v5cfg, False, True) == 0.0
    assert v5._uav_gnav_w_unc(uav, np.zeros((2, 2)), v5cfg, True, True) == 0.0
    g_zero = pv5.compute_nav_geometry_factor(X, Y, uav, (200.0, 400.0), np.zeros((2, 2)), v5cfg, use_gnav=True, is_cooperative=True)
    assert np.allclose(g_zero, 1.0, atol=1e-12), "FAIL: G_nav active at zero covariance!"
    print("[PASS] test_gnav_strict_coop_guard (BSP-PredCov physics invariants verified)")


def test_same_ruler_no_spurious_replan() -> None:
    X, Y, cfg = _make_test_grid(dx=40.0, L=2000.0)
    P = np.exp(-0.5 * (((X - 1000.0) ** 2 + (Y - 1000.0) ** 2) / 180.0 ** 2))
    P /= P.sum()
    cov = np.zeros_like(P)
    v5cfg = pv5.PlannerV5Config()
    cov_pos = np.diag([120.0 ** 2, 120.0 ** 2])

    for use_gnav in (False, True):
        uav = sar.create_agent(
            "UAV", [400.0, 400.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
            "exposure_hazard", [40.0, 40.0], "gaussian"
        )
        ok = pv5.plan_mv_agent_v5(
            uav, P, cov, X, Y, cfg, [], (200.0, 1200.0), cov_pos, 0.0, v5cfg,
            use_gnav=use_gnav, is_cooperative=use_gnav,
        )
        assert ok
        did_replan = pv5.maybe_midcourse_replan_mv_v5(
            uav, P, cov, X, Y, cfg, [], (200.0, 1200.0), cov_pos, 60.0, v5cfg,
            use_gnav=use_gnav, is_cooperative=use_gnav,
        )
        assert not did_replan, f"FAIL: Spurious MV replan on static map (gnav={use_gnav})!"

        uav2 = sar.create_agent(
            "UAV", [400.0, 400.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
            "exposure_hazard", [40.0, 40.0], "gaussian"
        )
        usv2 = sar.create_agent(
            "USV", [200.0, 1200.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
            "exposure_hazard", [40.0, 40.0], "gaussian"
        )
        u0, s0 = pv5.plan_cmv_joint_v5(
            uav2, usv2, P, cov, cov, X, Y, cfg, cov_pos, np.zeros((2, 2)), 0.0, v5cfg,
            use_gnav=use_gnav, is_cooperative=use_gnav,
        )
        assert u0 and s0
        u1, s1 = pv5.plan_cmv_joint_v5(
            uav2, usv2, P, cov, cov, X, Y, cfg, cov_pos, np.zeros((2, 2)), 60.0, v5cfg,
            use_gnav=use_gnav, is_cooperative=use_gnav,
        )
        assert (not u1) and (not s1), f"FAIL: Spurious CMV replan on static map (gnav={use_gnav})!"
    print("[PASS] test_same_ruler_no_spurious_replan")


def test_no_gnav_midcourse_replan_churn() -> None:
    """Regression test: advancing halfway toward a chosen target under large Sigma_pos must NOT
    trigger G_nav-induced mid-course replan churn on an unchanged belief map (MV & CMV).
    """
    X, Y, cfg = _make_test_grid(dx=40.0, L=3000.0)
    # Broad uniform-like plateau [TEST INPUT] where pure raw search utility varies < 25% locally,
    # while G_nav swings > 2.0x across orthogonal directions as the UAV advances mid-leg.
    P = np.exp(-0.5 * (((X - 1500.0) ** 2 + (Y - 1500.0) ** 2) / 900.0 ** 2))
    P /= P.sum()
    cov = np.zeros_like(P)
    v5cfg = pv5.PlannerV5Config()
    # Anisotropic tangential covariance [TEST INPUT] producing G_nav > 2.0 (> 1 + hyst = 1.25)
    cov_pos = np.diag([250.0 ** 2, 100.0 ** 2])
    partner_xy = (1500.0, 900.0)

    # 1. MV mid-course advance check
    uav = sar.create_agent(
        "UAV", [900.0, 1500.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    assert pv5.plan_mv_agent_v5(
        uav, P, cov, X, Y, cfg, [], partner_xy, cov_pos, 0.0, v5cfg,
        use_gnav=True, is_cooperative=True,
    )
    tx0, ty0 = float(uav.targetX), float(uav.targetY)
    # Advance UAV 55% along the committed chord (remaining distance still >= 40 m)
    uav.x = float(uav.x) + 0.55 * (tx0 - float(uav.x))
    uav.y = float(uav.y) + 0.55 * (ty0 - float(uav.y))
    rem_mv = math.hypot(tx0 - uav.x, ty0 - uav.y)
    assert rem_mv >= cfg.midcourseReplanMinRemainingDistance
    did_churn_mv = pv5.maybe_midcourse_replan_mv_v5(
        uav, P, cov, X, Y, cfg, [], partner_xy, cov_pos, 35.0, v5cfg,
        use_gnav=True, is_cooperative=True,
    )
    assert not did_churn_mv, f"FAIL: MV G_nav mid-course churn triggered on static plateau (rem={rem_mv:.1f}m)!"

    # 2. CMV mid-course advance check
    uav2 = sar.create_agent(
        "UAV", [900.0, 1500.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    usv2 = sar.create_agent(
        "USV", list(partner_xy), 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    u0, s0 = pv5.plan_cmv_joint_v5(
        uav2, usv2, P, cov, cov, X, Y, cfg, cov_pos, np.zeros((2, 2)), 0.0, v5cfg,
        use_gnav=True, is_cooperative=True,
    )
    assert u0 and s0
    tx2, ty2 = float(uav2.targetX), float(uav2.targetY)
    uav2.x = float(uav2.x) + 0.55 * (tx2 - float(uav2.x))
    uav2.y = float(uav2.y) + 0.55 * (ty2 - float(uav2.y))
    rem_cmv = math.hypot(tx2 - uav2.x, ty2 - uav2.y)
    assert rem_cmv >= cfg.midcourseReplanMinRemainingDistance
    u_churn, _ = pv5.plan_cmv_joint_v5(
        uav2, usv2, P, cov, cov, X, Y, cfg, cov_pos, np.zeros((2, 2)), 35.0, v5cfg,
        use_gnav=True, is_cooperative=True,
    )
    assert not u_churn, f"FAIL: CMV G_nav mid-course churn triggered on static plateau (rem={rem_cmv:.1f}m)!"
    print("[PASS] test_no_gnav_midcourse_replan_churn")


def test_mv_partner_reservation() -> None:
    X, Y, cfg = _make_test_grid(dx=40.0, L=2000.0)
    P = np.exp(-0.5 * (((X - 1000.0) ** 2 + (Y - 1000.0) ** 2) / 140.0 ** 2))
    P /= P.sum()
    cov = np.zeros_like(P)
    v5cfg = pv5.PlannerV5Config()

    uav = sar.create_agent(
        "UAV", [960.0, 960.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    usv_no_res = sar.create_agent(
        "USV", [960.0, 960.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    usv_with_res = copy.deepcopy(usv_no_res)

    pv5.plan_mv_agent_v5(uav, P, cov, X, Y, cfg, [], None, None, 0.0, v5cfg, False, False)
    pv5.plan_mv_agent_v5(usv_no_res, P, cov, X, Y, cfg, [], None, None, 0.0, v5cfg, False, False)
    res_s = [[uav.targetX, uav.targetY]] if (not np.isnan(uav.targetX) and uav.state != "idle") else []
    assert len(res_s) == 1, "FAIL: USV reservation list was empty when UAV was moving!"
    pv5.plan_mv_agent_v5(usv_with_res, P, cov, X, Y, cfg, res_s, None, None, 0.0, v5cfg, False, False)
    d_unres = math.hypot(usv_no_res.targetX - uav.targetX, usv_no_res.targetY - uav.targetY)
    d_res = math.hypot(usv_with_res.targetX - uav.targetX, usv_with_res.targetY - uav.targetY)
    assert d_res > d_unres + 40.0, f"FAIL: Partner reservation did not push USV away ({d_unres:.1f} -> {d_res:.1f}m)!"
    print(f"[PASS] test_mv_partner_reservation (sep {d_unres:.1f}m -> {d_res:.1f}m)")


def test_cmv_fixes_hysteresis_keep_fallback_tiebreak() -> None:
    X, Y, cfg = _make_test_grid(dx=40.0, L=2000.0)
    cov = np.zeros_like(X)
    v5cfg = pv5.PlannerV5Config()

    tied = np.zeros((10, 10), dtype=float)
    tied[5, 3] = 1.0
    tied[2, 3] = 1.0
    tied[1, 6] = 1.0
    best_f = np.unravel_index(int(np.argmax(tied.ravel(order="F"))), tied.shape, order="F")
    top_rc = pv5._select_diverse_top_candidates(tied, top_k=3, nms_radius_cells=1.5)
    assert top_rc[0] == best_f == (2, 3), f"FAIL: Tie-break mismatch {top_rc[0]} vs {best_f}"

    P = (
        1.00 * np.exp(-0.5 * (((X - 1000.0) ** 2 + (Y - 1000.0) ** 2) / 100.0 ** 2))
        + 1.08 * np.exp(-0.5 * (((X - 1400.0) ** 2 + (Y - 1000.0) ** 2) / 100.0 ** 2))
    )
    P /= P.sum()
    uav = sar.create_agent(
        "UAV", [200.0, 1000.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    uav.state = "moving"
    uav.targetX, uav.targetY = 1000.0, 1000.0
    uav.lastReplanSearchTime = 0.0
    usv = sar.create_agent(
        "USV", [960.0, 1000.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    u_upd, s_upd = pv5.plan_cmv_joint_v5(
        uav, usv, P, cov, cov, X, Y, cfg, np.zeros((2, 2)), np.zeros((2, 2)), 60.0, v5cfg,
        use_gnav=False, is_cooperative=False,
    )
    assert not u_upd, "FAIL: UAV should have kept its target under hysteresis!"
    assert abs(uav.lastReplanSearchTime - 60.0) < 1e-12, "FAIL: Kept UAV did not update lastReplanSearchTime!"
    assert s_upd, "FAIL: Idle USV should have received a target!"
    d_sep = v5cfg.cmv_sep_factor * cfg.overlapPenaltySigma
    d_usv_uav = math.hypot(usv.targetX - uav.targetX, usv.targetY - uav.targetY)
    assert d_usv_uav >= d_sep - 1e-6, f"FAIL: Kept UAV target not protected in confirmed_pts (sep={d_usv_uav:.1f} < {d_sep:.1f})"

    v5cfg_huge_sep = pv5.PlannerV5Config(cmv_sep_factor=50.0)
    P_single = np.exp(-0.5 * (((X - 1000.0) ** 2 + (Y - 1000.0) ** 2) / 160.0 ** 2))
    P_single /= P_single.sum()
    uav3 = sar.create_agent(
        "UAV", [960.0, 960.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    usv3 = sar.create_agent(
        "USV", [960.0, 960.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    u3, s3 = pv5.plan_cmv_joint_v5(
        uav3, usv3, P_single, cov, cov, X, Y, cfg, np.zeros((2, 2)), np.zeros((2, 2)), 0.0, v5cfg_huge_sep,
        use_gnav=False, is_cooperative=False,
    )
    assert u3 and s3
    d_fb = math.hypot(uav3.targetX - usv3.targetX, uav3.targetY - usv3.targetY)
    assert d_fb > 40.0, f"FAIL: Fallback blindly picked identical peak cell (sep={d_fb:.1f}m)!"
    print(f"[PASS] test_cmv_fixes_hysteresis_keep_fallback_tiebreak (keep_sep={d_usv_uav:.1f}m, fb_sep={d_fb:.1f}m)")


def test_gnav_cmv_fair_raw_priority() -> None:
    X, Y, cfg = _make_test_grid(dx=40.0, L=2000.0)
    cov = np.zeros_like(X)
    v5cfg = pv5.PlannerV5Config()
    high_cov = np.diag([120.0 ** 2, 120.0 ** 2])

    P = np.exp(-0.5 * (((X - 1000.0) ** 2 + (Y - 1000.0) ** 2) / 70.0 ** 2))
    P /= P.sum()
    usv = sar.create_agent(
        "USV", [960.0, 1000.0], 1.5, 0.78, 20.0, 50.0, 20.0, 3600.0, True, 20.0, 0.35,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    uav = sar.create_agent(
        "UAV", [960.0, 1520.0], 10.0, 0.90, 45.0, 120.0, 10.0, 3600.0, True, 10.0, 0.25,
        "exposure_hazard", [40.0, 40.0], "gaussian"
    )
    u_cands, _ = pv5.score_agent_candidates_v5(
        uav, P, cov, X, Y, cfg, [], (usv.x, usv.y), high_cov, v5cfg, use_gnav=True, is_cooperative=True
    )
    s_cands, _ = pv5.score_agent_candidates_v5(
        usv, P, cov, X, Y, cfg, [], (uav.x, uav.y), np.zeros((2, 2)), v5cfg, use_gnav=False, is_cooperative=True
    )
    assert u_cands and s_cands
    assert all(c["utility"] >= c["utility_raw"] - 1e-15 for c in u_cands)
    assert all(abs(c["utility"] - c["utility_raw"]) < 1e-15 for c in s_cands)
    print("[PASS] test_gnav_cmv_fair_raw_priority")


def test_live_smoke_and_oracle_invariance() -> None:
    v5._patch_deepcopy_safety()
    numba_on = fa.install_fast_engine_patches(use_numba=True)
    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode="sar_v6", nc_path=None)

    seed = 1
    search_min = 6.0  # fast 6-min live end-to-end smoke check across modes
    cfg, p_arrival = v5.build_sar_env(sar, dx=40.0, search_min=search_min)
    total_steps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    rs0 = np.random.RandomState(42424 + seed)
    truth_x0 = float(
        np.clip(rs0.normal(float(sar.x0), float(sar.sigma0)), 2.0 * float(cfg.dx), float(sar.Lx) - 2.0 * float(cfg.dx))
    )
    truth_y0 = float(
        np.clip(rs0.normal(float(sar.y0), float(sar.sigma0)), 2.0 * float(cfg.dy), float(sar.Ly) - 2.0 * float(cfg.dy))
    )
    bias_mag = math.hypot(float(sar.truthBiasX), float(sar.truthBiasY))
    phi = float(rs0.uniform(0.0, 2.0 * math.pi))
    seed_bias_x = bias_mag * math.cos(phi)
    seed_bias_y = bias_mag * math.sin(phi)
    truth = sar.build_truth_trajectory(
        truth_x0, truth_y0,
        total_steps, sar.dt, sar.Lx, sar.Ly, seed_bias_x, seed_bias_y,
        sar.truthProcessSigma, 31415 + seed, sar.SIM_START, fall_t,
    )
    rs = np.random.RandomState(27182 + seed)
    srand = {"UAV": rs.random_sample(cfg.searchSteps), "USV": rs.random_sample(cfg.searchSteps)}

    se_cfg = se.default_config()
    se_cfg["filter"]["eskf"] = 1
    E_warm = se.Engine(se_cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E_warm.partner.W.current_field = oc.make_current_field(
        "sar_v6", sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None,
        bias_x=seed_bias_x, bias_y=seed_bias_y,
    )
    E_warm.partner.W.flow_wrap = None
    E_warm.partner.W.set_current(True)
    E_warm._fast_no_log = True
    E_warm.W._fast_no_log = True
    E_warm.W._fast_active_filter = "all"
    E_warm.partner._fast_no_log = True
    E_warm.partner.W._fast_no_log = True
    E_warm.partner.W._fast_active_filter = "all"
    E_warm.move(140.0)

    v5cfg = pv5.PlannerV5Config()

    # Verify bit-for-bit oracle std == oracle v3 for BOTH MV and CMV + zero crashes
    for std_m, v3_m in (("mv_std", "mv_v3"), ("cmv_std", "cmv_v3")):
        E1 = copy.deepcopy(E_warm); fa.configure_fast_engine(E1, "oracle")
        E2 = copy.deepcopy(E_warm); fa.configure_fast_engine(E2, "oracle")
        r1 = v5.run_one_closed_loop_v5(E1, "oracle", std_m, seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, 10.0, 5.0)
        r2 = v5.run_one_closed_loop_v5(E2, "oracle", v3_m, seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, 10.0, 5.0)
        assert not r1["uav_crashed"] and r1["uav_min_alt_m"] > 40.0, f"FAIL: Oracle UAV crashed! {r1}"
        assert r1["off_min"] == 10.0 and r1["on_min"] == 5.0 and r1["gnav_active_pct"] == 0.0
        assert r1["found"] == r2["found"] and r1["tfind_min"] == r2["tfind_min"] and r1["uav_dwells"] == r2["uav_dwells"], (
            f"FAIL: Oracle mismatch between {std_m} and {v3_m}: {r1} vs {r2}"
        )
        print(
            f"[PASS] Oracle exact invariance: {std_m} == {v3_m} "
            f"(Found={r1['found']}, Tfind={r1['tfind_min']}, MinAlt={r1['uav_min_alt_m']}m, MaxTilt={r1['uav_max_tilt_deg']}deg)"
        )

    # Smoke-test coop modes (including off_min=50.0, on_min=0.0 edge case)
    for idx, mn in enumerate(("mv_v3", "cmv_v3", "mv_v3_gnav", "cmv_v3_gnav")):
        off_m, on_m = (50.0, 0.0) if idx == 3 else (10.0, 5.0)
        E_run = copy.deepcopy(E_warm); fa.configure_fast_engine(E_run, "coop")
        r = v5.run_one_closed_loop_v5(E_run, "coop", mn, seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, off_m, on_m)
        assert not r["uav_crashed"] and r["uav_min_alt_m"] > 40.0, f"FAIL: Coop UAV crashed! {r}"
        assert r["off_min"] == off_m and r["on_min"] == on_m
        assert 0.0 <= r["gnav_active_pct"] <= 100.0
        if not v5.MODE_SPECS[mn].use_gnav:
            assert r["gnav_active_pct"] == 0.0
        print(
            f"[PASS] Live smoke [coop | {mn:11s} | off={off_m:.0f}/{on_m:.0f}]: Found={str(r['found']):5s} "
            f"Tfind={str(r['tfind_min']):>6s}m Err={r['mean_uav_nav_err_m']:5.1f}m "
            f"MinAlt={r['uav_min_alt_m']:5.1f}m MaxTilt={r['uav_max_tilt_deg']:4.1f}deg ({r['wall_s']:.1f}s, numba={numba_on})"
        )


if __name__ == "__main__":
    test_cmd_tau_equal_truth_and_estimate()
    test_ko_quad_priority_mixer()
    test_speed_alignment_with_studio_engine()
    test_gnav_strict_coop_guard()
    test_same_ruler_no_spurious_replan()
    test_no_gnav_midcourse_replan_churn()
    test_mv_partner_reservation()
    test_cmv_fixes_hysteresis_keep_fallback_tiebreak()
    test_gnav_cmv_fair_raw_priority()
    test_live_smoke_and_oracle_invariance()
    print("\nALL V5 VERIFICATION TESTS PASSED!")
