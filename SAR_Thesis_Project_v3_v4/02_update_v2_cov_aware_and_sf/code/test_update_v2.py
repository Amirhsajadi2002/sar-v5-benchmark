"""test_update_v2.py -- Unit and integration tests for Update V2 (Option 1 & Option 2)."""
import math
import os
import sys
import unittest
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
def _find_base_dir(start_dir):
    for rel in (os.path.join("..", "..", "01_original_and_previous_work"), os.path.join("..", "01_original_and_previous_work"), "..", os.path.join("..", "work_v2_base")):
        cand = os.path.abspath(os.path.join(start_dir, rel))
        if os.path.isdir(os.path.join(cand, "sar_search")) and os.path.isdir(os.path.join(cand, "kalman_lab")):
            return cand
    raise FileNotFoundError("Could not locate sar_search/ and kalman_lab/ base directories.")

BASE_DIR = _find_base_dir(THIS_DIR)
SAR_DIR = os.path.join(BASE_DIR, "sar_search")
LAB_DIR = os.path.join(BASE_DIR, "kalman_lab")

for p in (THIS_DIR, SAR_DIR, LAB_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import cov_aware_bayes as cab
import SAR_V6_Bayes_Scaled as sar


class TestCovAwareBayes(unittest.TestCase):
    def setUp(self):
        x = np.arange(0.0, 1001.0, 20.0)
        y = np.arange(0.0, 1001.0, 20.0)
        self.X, self.Y = np.meshgrid(x, y)
        self.P0 = np.exp(-0.5 * (((self.X - 500.0) ** 2 + (self.Y - 500.0) ** 2) / 120.0 ** 2))
        self.P0 /= self.P0.sum()

    def test_zero_covariance_reduces_identically_to_standard_bayes(self):
        """Known-answer test: Sigma_pos = 0 must match SAR_V6 sensor_spatial_weight to <1e-12."""
        sigma_s, r_s = 60.0, 180.0
        w_bar, alpha = cab.gaussian_convolved_weight(
            self.X, self.Y, 500.0, 500.0, sigma_s, r_s, np.zeros((2, 2))
        )
        d = np.hypot(self.X - 500.0, self.Y - 500.0)
        w_ref = sar.sensor_spatial_weight(d, sigma_s, r_s, "gaussian")
        self.assertAlmostEqual(alpha, 1.0, places=12)
        np.testing.assert_allclose(w_bar, w_ref, atol=1e-12)

    def test_analytical_peak_attenuation_matches_closed_form(self):
        """Known-answer test: isotropic Sigma_pos = sigma_p^2 I gives alpha = s^2 / (s^2 + sp^2)."""
        sigma_s, sigma_p = 60.0, 80.0
        cov = np.diag([sigma_p ** 2, sigma_p ** 2])
        w_bar, alpha = cab.gaussian_convolved_weight(
            self.X, self.Y, 500.0, 500.0, sigma_s, 180.0, cov
        )
        expected_alpha = (sigma_s ** 2) / (sigma_s ** 2 + sigma_p ** 2)
        self.assertAlmostEqual(alpha, expected_alpha, places=10)
        self.assertAlmostEqual(float(w_bar[25, 25]), expected_alpha, places=10)

    def test_gaussian_convolution_matches_monte_carlo_expectation(self):
        """Verify analytical formula against 10,000-sample MC integration of Gaussian kernel."""
        sigma_s = 60.0
        cov = np.array([[50.0 ** 2, 400.0], [400.0, 30.0 ** 2]])
        pts_x = np.array([[500.0, 560.0]])
        pts_y = np.array([[500.0, 520.0]])
        w_bar, _ = cab.gaussian_convolved_weight(
            pts_x, pts_y, 500.0, 500.0, sigma_s, 1000.0, cov
        )
        rng = np.random.default_rng(42)
        samples = rng.multivariate_normal([500.0, 500.0], cov, size=10000)
        mc_vals = []
        for tx, ty in ((500.0, 500.0), (560.0, 520.0)):
            d2 = (tx - samples[:, 0]) ** 2 + (ty - samples[:, 1]) ** 2
            mc_vals.append(float(np.mean(np.exp(-0.5 * d2 / (sigma_s ** 2)))))
        np.testing.assert_allclose(w_bar[0], mc_vals, atol=0.015)

    def test_extreme_uncertainty_suppresses_ghost_clearing(self):
        """When filter position std = 500m (lost INS), negative update should barely erase belief."""
        sigma_s, r_s = 60.0, 180.0
        cov_huge = np.diag([500.0 ** 2, 500.0 ** 2])
        w_bar, alpha = cab.gaussian_convolved_weight(
            self.X, self.Y, 500.0, 500.0, sigma_s, r_s, cov_huge
        )
        self.assertLess(alpha, 0.02)
        pd_map = -np.expm1(-(2.0 * w_bar))
        p_new, removed = sar.negative_belief_update(self.P0, pd_map)
        self.assertLess(removed, 0.03)
        self.assertTrue((p_new >= 0.0).all())
        self.assertLessEqual(float(p_new.sum()), 1.0 + 1e-12)

    def test_extract_enu_pos_cov_and_rotation(self):
        """NED [N, E] = [0, 1] maps to ENU [E, N] = [1, 0], and 90-deg rotation swaps variances."""
        p_ned = np.diag([100.0, 400.0, 9.0])
        cov_enu = cab.extract_enu_pos_cov(p_ned, rotate_rad=0.0)
        np.testing.assert_allclose(cov_enu, np.diag([400.0, 100.0]), atol=1e-12)
        cov_rot = cab.extract_enu_pos_cov(p_ned, rotate_rad=math.pi / 2.0)
        np.testing.assert_allclose(cov_rot, np.diag([100.0, 400.0]), atol=1e-10)

    def test_sigma_point_mode_consistency(self):
        """Unscented sigma-point expected PD lies in [0, 1] and is <= Jensen upper bound near peak."""
        cov = np.diag([40.0 ** 2, 40.0 ** 2])
        pd_ut = cab.sigma_point_expected_pd(self.X, self.Y, 500.0, 500.0, 60.0, 180.0, 1.5, cov)
        self.assertTrue((pd_ut >= 0.0).all() and (pd_ut <= 1.0).all())
        self.assertLess(float(pd_ut[25, 25]), 1.0 - math.exp(-1.5))

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            cab.sanitize_pos_cov(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            cab.sanitize_pos_cov(np.array([[np.nan, 0.0], [0.0, 1.0]]))
        with self.assertRaises(ValueError):
            cab.gaussian_convolved_weight(self.X, self.Y, 0, 0, -10.0, 100.0, np.zeros((2, 2)))


class TestImuScaleFactorInjection(unittest.TestCase):
    def test_zero_ppm_matches_baseline_and_nonzero_scales_measurements(self):
        import studio_engine as se
        from build_cov_nav_bank import apply_imu_scale_factor

        cfg = se.default_config()
        eng0 = se.Engine(cfg, "usv", seed=7, pilot_mode="truth", env_on=True)
        eng_zero = se.Engine(cfg, "usv", seed=7, pilot_mode="truth", env_on=True)
        apply_imu_scale_factor(eng_zero, 0.0)

        eng0.advance(2.0)
        eng_zero.advance(2.0)
        np.testing.assert_allclose(eng0.W.kfo.x, eng_zero.W.kfo.x, atol=1e-12)
        np.testing.assert_allclose(eng0.partner.W.kfo.x, eng_zero.partner.W.kfo.x, atol=1e-12)

        eng_sf = se.Engine(cfg, "usv", seed=7, pilot_mode="truth", env_on=True)
        apply_imu_scale_factor(eng_sf, 5000.0)
        self.assertGreater(float(np.linalg.norm(eng_sf.W.suite["accel"].sf)), 0.0)
        self.assertGreater(float(np.linalg.norm(eng_sf.partner.W.suite["gyro"].sf)), 0.0)

        with self.assertRaises(ValueError):
            apply_imu_scale_factor(eng_sf, -10.0)


    def test_crn_preserved_between_zero_and_nonzero_scale_factor(self):
        """Regression test: white-noise & bias RNG streams must remain bit-identical across 0 and >0 ppm."""
        import studio_engine as se
        from build_cov_nav_bank import apply_imu_scale_factor

        cfg = se.default_config()
        e0 = se.Engine(cfg, "usv", seed=3, pilot_mode="truth", env_on=True)
        e1 = se.Engine(cfg, "usv", seed=3, pilot_mode="truth", env_on=True)
        apply_imu_scale_factor(e0, 0.0)
        apply_imu_scale_factor(e1, 2500.0)

        # Draw identical truth=[0,0,0] so (1+sf)*0 = 0: measurements must be bit-identical if CRN holds!
        m0 = e0.W.suite["accel"].sample(0.0, np.zeros(3))
        m1 = e1.W.suite["accel"].sample(0.0, np.zeros(3))
        np.testing.assert_allclose(m0, m1, atol=1e-15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
