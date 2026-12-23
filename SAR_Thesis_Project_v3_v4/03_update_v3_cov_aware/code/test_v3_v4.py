#!/usr/bin/env python3
"""Unit verification tests for cov_aware_v3.py and planner_v4.py."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SAR_DIR = os.path.abspath(os.path.join(THIS_DIR, "../../01_original_and_previous_work/sar_search"))
for p in (THIS_DIR, SAR_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import cov_aware_v3 as cab
import planner_v4 as pv4
import SAR_V6_Bayes_Scaled as sar


def test_oracle_identity_and_hard_cutoff():
    # [TEST INPUT] Synthetic 20x20 grid (dx = 40 m) and nominal UAV parameters
    x = np.arange(0.0, 800.0, 40.0)
    X, Y = np.meshgrid(x, x)
    P = np.ones_like(X) / X.size
    cfg = SimpleNamespace(sensorModel="gaussian", detectionMode="exposure_hazard", detectionIntegrationSubsteps=5)
    ag = sar.create_agent("UAV", [400.0, 400.0], 18.0, 0.85, 80.0, 200.0, 10.0, 3600.0, True, 10.0, 0.5, "exposure_hazard", [40.0, 40.0], "gaussian")
    ag.dwellExposureSeconds = 10.0

    # Zero covariance -> alpha == 1.0 and pd_bayes == pd_nom to machine precision
    _, pd_b0, pd_n0, _, a0 = cab.apply_v3_scheduled_negative_update(P, X, Y, ag, cfg, np.zeros((2, 2)), sar)
    assert abs(a0 - 1.0) < 1e-12
    assert np.allclose(pd_b0, pd_n0, atol=1e-12)

    # Nonzero covariance -> strictly 0 outside sensorRadius (zero tail leakage)
    big_cov = np.array([[100.0 ** 2, 0.0], [0.0, 50.0 ** 2]])
    _, pd_b1, pd_n1, _, a1 = cab.apply_v3_scheduled_negative_update(P, X, Y, ag, cfg, big_cov, sar)
    assert 0.0 < a1 < 1.0
    d = np.hypot(X - ag.x, Y - ag.y)
    assert float(pd_b1[d > ag.sensorRadius].max()) == 0.0
    assert np.allclose(pd_b1, a1 * pd_n1, atol=1e-12)


def test_precision_gated_cooldown():
    pg = cab.PrecisionGatedCoverage((5, 5), cooldown_s=120.0)
    pd = np.zeros((5, 5))
    pd[2, 2] = 0.8
    pg.update(pd, alpha_visit=0.5, cur_time_s=100.0)

    # Immediately at t=100s, cooldown prevents immediate revisit oscillation
    c_now = pg.effective_coverage(alpha_now=1.0, cur_time_s=100.0)
    assert abs(c_now[2, 2] - 0.8) < 1e-9

    # Long after cooldown (t=1000s), cell unlocks proportionally to 0.5/1.0 = 0.5 -> 0.4
    c_later = pg.effective_coverage(alpha_now=1.0, cur_time_s=1000.0)
    assert abs(c_later[2, 2] - 0.4) < 1e-3


def test_v4_geometry_and_turn_penalty():
    x = np.arange(0.0, 1000.0, 40.0)
    X, Y = np.meshgrid(x, x)
    v4cfg = pv4.PlannerV4Config()
    ag = SimpleNamespace(name="UAV", x=480.0, y=480.0, speed=20.0, sensorSigma=80.0)

    # Oracle (zero cov) -> G_nav == 1.0 everywhere
    g0 = pv4._compute_nav_geometry_factor(X, Y, ag, (480.0, 0.0), np.zeros((2, 2)), v4cfg)
    assert np.allclose(g0, 1.0, atol=1e-12)

    # High cov with USV due South -> East cell (perpendicular) scores higher than North cell (collinear)
    g1 = pv4._compute_nav_geometry_factor(X, Y, ag, (480.0, 0.0), np.eye(2) * (80.0 ** 2), v4cfg)
    assert g1[12, 20] > g1[20, 12]

    # Turn-angle penalty: heading East (0 rad) -> East cell (12, 17) has 1.0x, West cell (12, 7) has (1 + c_turn)x
    _, t_eff = pv4._compute_effective_travel_time(X, Y, ag, 0.0, v4cfg)
    d_e = abs(X[12, 17] - ag.x)
    d_w = abs(X[12, 7] - ag.x)
    assert abs(t_eff[12, 17] - d_e / ag.speed) < 1e-9
    assert abs(t_eff[12, 7] - (1.0 + v4cfg.c_turn_uav) * d_w / ag.speed) < 1e-9


if __name__ == "__main__":
    test_oracle_identity_and_hard_cutoff()
    test_precision_gated_cooldown()
    test_v4_geometry_and_turn_penalty()
    print("ALL V3 & V4 UNIT TESTS PASSED.")
