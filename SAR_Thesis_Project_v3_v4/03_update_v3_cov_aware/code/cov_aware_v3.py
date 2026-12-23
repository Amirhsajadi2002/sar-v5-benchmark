#!/usr/bin/env python3
"""cov_aware_v3.py -- Covariance-Aware Bayesian Search Update (V3).

Computes precision-attenuated negative Bayesian belief updates strictly within
the finite sensor cutoff radius R_s, coupled with precision-gated coverage
memory and recency cooldown for planner revisit alignment:

  1. Analytical 2D Gaussian peak attenuation factor [REF:R1; REF:R2]:
         alpha(Sigma_pos) = s^2 / sqrt(det(s^2 * I_2 + Sigma_pos))  in (0, 1]
     where s is the sensor Gaussian kernel width [m] and Sigma_pos is the 2x2
     horizontal ENU position error covariance [m^2] from the navigation filter.
  2. Local hard-cutoff expected detection probability:
         P_D,eff(x; p_hat, Sigma_pos) = alpha(Sigma_pos) * P_D,nom(x; p_hat)
     with P_D,nom(x; p_hat) = 0 strictly for ||x - p_hat|| > R_s.
     - At Sigma_pos = 0 (Oracle): alpha = 1.0 -> matches Standard identically.
     - As Sigma_pos grows: alpha decreases monotonically, preventing ghost
       clearing of unvisited victim probability mass without lateral smearing.
  3. PrecisionGatedCoverage:
     Tracks nominal hard-cutoff sweep coverage C_raw(x, y), peak observed
     precision alpha_best(x, y), and last visit timestamp t_last(x, y) [s].
     Effective planner coverage:
         C_eff(x, y) = C_raw * max(min(1, alpha_best / alpha_now),
                                   exp(-max(0, t_now - t_last) / tau_cool))

Coordinate Frame & Units:
  - Internal grid coordinates (X, Y): ENU [m].
  - Navigation filter covariance P_ned: NED [m^2], converted to ENU via
    extract_enu_pos_cov().
  - All times in seconds [s]; probabilities dimensionless in [0, 1].

References:
  - [R1] Bourgault, Furukawa & Durrant-Whyte (2003), Optimal Search for a Lost
    Target in a Bayesian World, Field and Service Robotics.
  - [R2] Stone, Royset & Washburn (2016), Optimal Search for Moving Targets,
    Springer.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def sanitize_pos_cov(sigma_pos: np.ndarray) -> np.ndarray:
    """Return a symmetric positive-semidefinite 2x2 horizontal covariance [m^2]."""
    cov = np.asarray(sigma_pos, dtype=float)
    if cov.shape != (2, 2):
        raise ValueError(f"Expected 2x2 position covariance, got shape {cov.shape}")
    if not np.all(np.isfinite(cov)):
        raise ValueError("Position covariance contains NaN or Inf")
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    return (vecs * vals) @ vecs.T


def extract_enu_pos_cov(P_ned: np.ndarray) -> np.ndarray:
    """Extract 2x2 ENU [E, N] horizontal position covariance [m^2] from NED P.

    In kalman_lab, state index 0 is North (y_enu) and index 1 is East (x_enu).
    """
    P_arr = np.asarray(P_ned, dtype=float)
    if P_arr.ndim != 2 or P_arr.shape[0] < 2 or P_arr.shape[1] < 2:
        raise ValueError(f"Expected at least 2x2 covariance matrix, got {P_arr.shape}")
    p_nn = float(P_arr[0, 0])
    p_ne = float(P_arr[0, 1])
    p_en = float(P_arr[1, 0])
    p_ee = float(P_arr[1, 1])
    return sanitize_pos_cov(np.array([[p_ee, p_en], [p_ne, p_nn]], dtype=float))


def precision_alpha(sensor_sigma: float, sigma_pos: np.ndarray) -> float:
    """Analytical 2D Gaussian convolution peak-attenuation factor alpha in (0, 1].

    Equation [REF:R1; R2]:
        alpha(Sigma_pos) = s^2 / sqrt(det(s^2 * I_2 + Sigma_pos))

    Args:
        sensor_sigma: Sensor Gaussian footprint standard deviation s [m] (> 0).
        sigma_pos: 2x2 ENU horizontal position error covariance [m^2] (PSD).

    Returns:
        Dimensionless precision factor alpha in (0, 1].
    """
    if sensor_sigma <= 0.0 or not math.isfinite(sensor_sigma):
        raise ValueError(f"sensor_sigma must be positive and finite, got {sensor_sigma}")
    cov = sanitize_pos_cov(sigma_pos)
    s2 = float(sensor_sigma) ** 2
    det_eff = (s2 + cov[0, 0]) * (s2 + cov[1, 1]) - cov[0, 1] ** 2
    return float(min(1.0, max(0.0, s2 / math.sqrt(max(det_eff, 1e-18)))))


class PrecisionGatedCoverage:
    """Precision-gated coverage memory with recency cooldown for planner alignment.

    Separates belief updating (P) from planner coverage memory (cov_raw, best_alpha,
    last_visit_s):
      - cov_raw accumulates nominal hard-cutoff sweep coverage (zero leakage > R_s).
      - best_alpha tracks the highest precision alpha at which each cell was swept.
      - last_visit_s tracks the most recent sweep timestamp [s] so an agent does
        not immediately oscillate back onto a cell swept within cooldown_s.
    """

    def __init__(self, shape: Tuple[int, int], cooldown_s: float):
        if cooldown_s < 0.0 or not math.isfinite(cooldown_s):
            raise ValueError(f"cooldown_s must be finite and >= 0, got {cooldown_s}")
        self.cov_raw = np.zeros(shape, dtype=float)
        self.best_alpha = np.zeros(shape, dtype=float)
        self.last_visit_s = np.full(shape, -1e9, dtype=float)
        self.cooldown_s = float(cooldown_s)

    def update(self, pd_nominal_hard: np.ndarray, alpha_visit: float, cur_time_s: float = 0.0) -> None:
        """Update nominal coverage, best precision, and visit timestamp on swept cells."""
        pd_n = np.clip(np.asarray(pd_nominal_hard, dtype=float), 0.0, 1.0)
        a = float(min(1.0, max(0.0, alpha_visit)))
        self.cov_raw = 1.0 - (1.0 - self.cov_raw) * (1.0 - pd_n)
        swept = pd_n > 1e-4  # [DERIVED] numerical threshold excluding untouched cells
        if np.any(swept):
            self.best_alpha[swept] = np.maximum(self.best_alpha[swept], a)
            self.last_visit_s[swept] = float(cur_time_s)

    def effective_coverage(self, alpha_now: float, cur_time_s: float = 0.0) -> np.ndarray:
        """Return effective coverage map [0, 1] for planner at precision alpha_now."""
        a_now = float(min(1.0, max(1e-6, alpha_now)))
        ratio = np.minimum(1.0, self.best_alpha / a_now)
        if self.cooldown_s > 0.0:
            age_s = np.maximum(0.0, float(cur_time_s) - self.last_visit_s)
            recency = np.exp(-age_s / self.cooldown_s)
            eff_factor = np.maximum(ratio, recency)
        else:
            eff_factor = ratio
        return np.clip(self.cov_raw * eff_factor, 0.0, 1.0)


def apply_v3_transit_negative_update(
    P: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    agent_prev_x: float,
    agent_prev_y: float,
    agent,
    prev_state: str,
    cfg,
    dt: float,
    sigma_pos: np.ndarray,
    sar_mod,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """V3 transit NOT-FOUND Bayes update using local peak-attenuated hard cutoff.

    Matches `standard` to machine precision when sigma_pos == 0 (alpha == 1.0),
    and scales local pd_nom by alpha(sigma_pos) strictly inside R_s.

    Returns: (P_new, pd_bayes, pd_nominal_hard, removed_mass, alpha).
    """
    zero = np.zeros_like(P)
    if (
        getattr(cfg, "detectionMode", "exposure_hazard").lower() != "exposure_hazard"
        or prev_state != "moving"
        or not agent.transitDetectionEnabled
        or dt <= 0.0
    ):
        return P, zero, zero, 0.0, 1.0

    n_sub = int(getattr(cfg, "detectionIntegrationSubsteps", 5))
    ax, ay, tau, sub_dt, efficiency = sar_mod.sensor_exposure_quadrature(
        agent_prev_x, agent_prev_y, agent.x, agent.y, agent, prev_state, dt, n_sub
    )
    if tau.size == 0:
        return P, zero, zero, 0.0, 1.0

    lam = float(sar_mod.sensor_hazard_rate(agent)) * float(efficiency)
    alpha = precision_alpha(agent.sensorSigma, sigma_pos)
    sig_s = float(agent.sensorSigma)
    r_max = float(agent.sensorRadius)
    sensor_model = getattr(cfg, "sensorModel", "gaussian")

    haz = np.zeros_like(P, dtype=float)
    for j in range(tau.size):
        dmap = np.hypot(X - ax[j], Y - ay[j])
        w = sar_mod.sensor_spatial_weight(dmap, sig_s, r_max, sensor_model)
        haz += lam * sub_dt * w
    pd_nom = np.clip(-np.expm1(-haz), 0.0, 1.0)
    pd_bayes = np.clip(alpha * pd_nom, 0.0, 1.0)

    p_new, removed_mass = sar_mod.negative_belief_update(P, pd_bayes)
    return p_new, pd_bayes, pd_nom, float(removed_mass), float(alpha)


def apply_v3_scheduled_negative_update(
    P: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    agent,
    cfg,
    sigma_pos: np.ndarray,
    sar_mod,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """V3 dwell NOT-FOUND Bayes update using local peak-attenuated hard cutoff.

    Returns: (P_new, pd_bayes, pd_nominal_hard, removed_mass, alpha).
    """
    exposure_s = float(agent.dwellExposureSeconds)
    lam0 = float(sar_mod.sensor_hazard_rate(agent))
    lam_dt = lam0 * exposure_s
    alpha = precision_alpha(agent.sensorSigma, sigma_pos)

    dmap = np.hypot(X - agent.x, Y - agent.y)
    w = sar_mod.sensor_spatial_weight(
        dmap, float(agent.sensorSigma), float(agent.sensorRadius), getattr(cfg, "sensorModel", "gaussian")
    )
    pd_nom = np.clip(-np.expm1(-(lam_dt * w)), 0.0, 1.0)
    pd_nom[dmap > float(agent.sensorRadius)] = 0.0
    pd_bayes = np.clip(alpha * pd_nom, 0.0, 1.0)

    p_new, removed_mass = sar_mod.negative_belief_update(P, pd_bayes)
    return p_new, pd_bayes, pd_nom, float(removed_mass), float(alpha)
