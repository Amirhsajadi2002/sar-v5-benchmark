"""cov_aware_bayes.py -- Parameter-Free Covariance-Aware Bayesian Negative Map Update.

Implements exact Bayesian marginalization of the sensor detection likelihood over the
navigation filter's 2D horizontal Gaussian position posterior p ~ N(p_hat, Sigma_pos),
following the Law of Total Probability in Bayesian Search Theory (Stone, Royset &
Washburn 2016; Bourgault, Furukawa & Durrant-Whyte 2006):

    w_bar(x | p_hat, Sigma_pos)
        = E_{p ~ N(p_hat, Sigma_pos)}[ exp(-||x - p||^2 / (2 * sigma_s^2)) ]
        = sqrt(det(Sigma_s) / det(Sigma_s + Sigma_pos))
          * exp(-0.5 * (x - p_hat)^T (Sigma_s + Sigma_pos)^{-1} (x - p_hat))

where Sigma_s = sigma_s^2 * I_2. Zero arbitrary tuning constants or heuristic cutoffs.

Also provides Unscented Sigma-Point expectation (Julier & Uhlmann 1997, n=2, kappa=1)
for exact nonlinear marginalization of P_D(x | p) including the hard sensor radius R_s.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

_ZERO_COV_TOL = 1e-12


def sanitize_pos_cov(sigma_pos: np.ndarray) -> np.ndarray:
    """Validate, symmetrize, and project a 2x2 horizontal position covariance onto PSD."""
    cov = np.asarray(sigma_pos, dtype=float)
    if cov.shape != (2, 2):
        raise ValueError(f"Expected 2x2 position covariance matrix, got shape {cov.shape}.")
    if not np.isfinite(cov).all():
        raise ValueError("Position covariance matrix contains NaN or Inf values.")
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals.min() < 0.0:
        eigvals = np.maximum(eigvals, 0.0)
        cov = (eigvecs * eigvals) @ eigvecs.T
        cov = 0.5 * (cov + cov.T)
    return cov


def extract_enu_pos_cov(p_ned_full: np.ndarray, rotate_rad: float = 0.0) -> np.ndarray:
    """Extract 2x2 ENU [E, N] horizontal position covariance from NED filter P matrix.

    kalman_lab state indices [0, 1] are [North, East]; SAR_V6 grid axes are ENU [East, North]:
        Sigma_enu = [[P_EE, P_EN], [P_EN, P_NN]] = [[P[1,1], P[1,0]], [P[0,1], P[0,0]]].
    """
    p_mat = np.asarray(p_ned_full, dtype=float)
    if p_mat.ndim != 2 or p_mat.shape[0] < 2 or p_mat.shape[1] < 2:
        raise ValueError(f"Expected at least 2x2 covariance matrix, got {p_mat.shape}.")
    sigma_enu = np.array(
        [[p_mat[1, 1], p_mat[1, 0]], [p_mat[0, 1], p_mat[0, 0]]],
        dtype=float,
    )
    sigma_enu = sanitize_pos_cov(sigma_enu)
    if abs(rotate_rad) > 0.0:
        c, s = math.cos(rotate_rad), math.sin(rotate_rad)
        rot = np.array([[c, -s], [s, c]], dtype=float)
        sigma_enu = rot @ sigma_enu @ rot.T
        sigma_enu = 0.5 * (sigma_enu + sigma_enu.T)
    return sigma_enu


def gaussian_convolved_weight(
    X: np.ndarray,
    Y: np.ndarray,
    px: float,
    py: float,
    sensor_sigma: float,
    sensor_radius: float,
    sigma_pos: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute parameter-free exact 2D Gaussian-convolved spatial sensor weight w_bar(X, Y).

    Returns (w_bar, alpha) where alpha = sigma_s^2 / sqrt(det(Sigma_s + Sigma_pos)) in (0, 1].
    When Sigma_pos = 0, reduces identically (< 1e-12) to SAR_V6 sensor_spatial_weight.
    """
    if sensor_sigma <= 0.0 or sensor_radius <= 0.0:
        raise ValueError("sensor_sigma and sensor_radius must be strictly positive.")

    cov = sanitize_pos_cov(sigma_pos)
    s2 = float(sensor_sigma) ** 2
    dx = X - float(px)
    dy = Y - float(py)

    # Exact zero-covariance path: identical to SAR_V6_Bayes_Scaled.sensor_spatial_weight
    if float(np.trace(cov)) <= _ZERO_COV_TOL:
        d = np.hypot(dx, dy)
        w = np.exp(-0.5 * (d * d) / s2)
        return np.where(d > sensor_radius, 0.0, w), 1.0

    # Exact analytical 2D Gaussian convolution: Sigma_eff = Sigma_s + Sigma_pos
    a = s2 + cov[0, 0]
    b = cov[0, 1]
    d_val = s2 + cov[1, 1]
    det_eff = a * d_val - b * b
    if det_eff <= 0.0:
        raise ValueError(f"Effective covariance determinant non-positive: {det_eff}")

    alpha = min(1.0, max(0.0, s2 / math.sqrt(det_eff)))

    inv_det = 1.0 / det_eff
    inv00 = d_val * inv_det
    inv01 = -b * inv_det
    inv11 = a * inv_det

    quad = inv00 * (dx * dx) + 2.0 * inv01 * (dx * dy) + inv11 * (dy * dy)
    w_bar = alpha * np.exp(-0.5 * quad)
    return w_bar, float(alpha)


def sigma_point_expected_pd(
    X: np.ndarray,
    Y: np.ndarray,
    px: float,
    py: float,
    sensor_sigma: float,
    sensor_radius: float,
    lam_dt: float,
    sigma_pos: np.ndarray,
) -> np.ndarray:
    """Compute E_{p ~ N(p_hat, Sigma_pos)}[1 - exp(-lam_dt * w_0(x | p))] via 2D Unscented Transform.

    Uses standard textbook symmetric sigma points for n=2 (kappa=1, Julier & Uhlmann 1997).
    """
    if lam_dt < 0.0:
        raise ValueError("lam_dt must be non-negative.")
    cov = sanitize_pos_cov(sigma_pos)
    s2 = float(sensor_sigma) ** 2

    def _pd_at(cx: float, cy: float) -> np.ndarray:
        d = np.hypot(X - cx, Y - cy)
        w = np.where(d > sensor_radius, 0.0, np.exp(-0.5 * (d * d) / s2))
        return -np.expm1(-(lam_dt * w))

    if float(np.trace(cov)) <= _ZERO_COV_TOL:
        return _pd_at(px, py)

    n_dim = 2
    kappa = 1.0  # Standard Julier-Uhlmann n=2 setting: n + kappa = 3
    scale = math.sqrt(n_dim + kappa)
    try:
        chol = np.linalg.cholesky(cov + _ZERO_COV_TOL * np.eye(2))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        chol = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)))

    w0 = kappa / (n_dim + kappa)
    wi = 0.5 / (n_dim + kappa)

    pd_exp = w0 * _pd_at(px, py)
    for col in range(n_dim):
        step = scale * chol[:, col]
        pd_exp = pd_exp + wi * _pd_at(px + step[0], py + step[1])
        pd_exp = pd_exp + wi * _pd_at(px - step[0], py - step[1])
    return np.clip(pd_exp, 0.0, 1.0)


def apply_cov_aware_scheduled_negative_update(
    P: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    agent,
    truth_x: float,
    truth_y: float,
    cfg,
    sigma_pos: np.ndarray,
    sar_mod,
    mode: str = "gaussian_convolution",
):
    """Parameter-free covariance-aware dwell NOT-FOUND Bayes update."""
    exposure_s = float(agent.dwellExposureSeconds)
    lam0 = float(sar_mod.sensor_hazard_rate(agent))
    lam_dt = lam0 * exposure_s

    if mode == "gaussian_convolution":
        w_bar, alpha = gaussian_convolved_weight(
            X, Y, agent.x, agent.y, agent.sensorSigma, agent.sensorRadius, sigma_pos
        )
        pd_map = -np.expm1(-(lam_dt * w_bar))
    elif mode == "sigma_point":
        cov = sanitize_pos_cov(sigma_pos)
        pd_map = sigma_point_expected_pd(
            X, Y, agent.x, agent.y, agent.sensorSigma, agent.sensorRadius, lam_dt, cov
        )
        s2 = float(agent.sensorSigma) ** 2
        det_eff = (s2 + cov[0, 0]) * (s2 + cov[1, 1]) - cov[0, 1] ** 2
        alpha = min(1.0, s2 / math.sqrt(max(det_eff, 1e-18)))
    else:
        raise ValueError(f"Unknown cov_aware mode: {mode}")

    pd_map = np.clip(pd_map, 0.0, 1.0)
    truth_dist = math.hypot(truth_x - agent.x, truth_y - agent.y)
    wt = float(sar_mod.sensor_spatial_weight(truth_dist, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel))
    pd_truth = 1.0 - math.exp(-lam0 * wt * exposure_s)

    p_new, removed_mass = sar_mod.negative_belief_update(P, pd_map)
    return p_new, pd_map, removed_mass, pd_truth, truth_dist, float(alpha)


def apply_cov_aware_transit_negative_update(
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
    mode: str = "gaussian_convolution",
):
    """Parameter-free covariance-aware transit NOT-FOUND Bayes update."""
    p_new = P
    pd_map = np.zeros_like(P)
    removed_mass = 0.0
    alpha_mean = 1.0

    if (
        cfg.detectionMode.lower() != "exposure_hazard"
        or prev_state != "moving"
        or not agent.transitDetectionEnabled
    ):
        return p_new, pd_map, removed_mass, alpha_mean

    ax, ay, tau, sub_dt, efficiency = sar_mod.sensor_exposure_quadrature(
        agent_prev_x, agent_prev_y, agent.x, agent.y, agent, prev_state, dt, cfg.detectionIntegrationSubsteps
    )
    if tau.size == 0:
        return p_new, pd_map, removed_mass, alpha_mean

    lam = float(sar_mod.sensor_hazard_rate(agent)) * float(efficiency)

    if mode == "gaussian_convolution":
        integrated_hazard = np.zeros_like(P)
        alphas = []
        for j in range(tau.size):
            w_bar, alpha = gaussian_convolved_weight(
                X, Y, ax[j], ay[j], agent.sensorSigma, agent.sensorRadius, sigma_pos
            )
            integrated_hazard = integrated_hazard + lam * sub_dt * w_bar
            alphas.append(alpha)
        alpha_mean = float(np.mean(alphas))
        pd_map = -np.expm1(-integrated_hazard)
    elif mode == "sigma_point":
        cov = sanitize_pos_cov(sigma_pos)
        surv = np.ones_like(P)
        for j in range(tau.size):
            pd_j = sigma_point_expected_pd(
                X, Y, ax[j], ay[j], agent.sensorSigma, agent.sensorRadius, lam * sub_dt, cov
            )
            surv = surv * (1.0 - pd_j)
        pd_map = np.clip(1.0 - surv, 0.0, 1.0)
        s2 = float(agent.sensorSigma) ** 2
        det_eff = (s2 + cov[0, 0]) * (s2 + cov[1, 1]) - cov[0, 1] ** 2
        alpha_mean = min(1.0, s2 / math.sqrt(max(det_eff, 1e-18)))
    else:
        raise ValueError(f"Unknown cov_aware mode: {mode}")

    pd_map = np.clip(pd_map, 0.0, 1.0)
    p_new, removed_mass = sar_mod.negative_belief_update(P, pd_map)
    return p_new, pd_map, removed_mass, alpha_mean
