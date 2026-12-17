"""
test_eskf_all.py -- Verification tests for full Error-State Kalman Filter (ESKF) support
across ALL navigation filters (Normal, Model-Only/Green, Model+Flow/Purple, Cooperative/Teal)
for both USV (boat) and UAV (quadrotor), plus Studio Engine integration and SAR search runner.

References:
    [Sola2017] J. Sola (2017), Quaternion kinematics for the error-state Kalman filter, arXiv:1711.02508.
    [Shin2001] E.-H. Shin (2001), Accuracy Improvement of Low Cost INS/GPS for Land Applications, M.Sc. Thesis.
    [Groves2013] P. D. Groves (2013), Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems, 2nd ed.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import studio_engine as se
from nav_filter import BoatESKF, QuadINSEKF
from studio_model_filters import (
    StudioBoatESKF,
    StudioQuadESKF,
    StudioCoopBoatESKF,
    StudioCoopQuadESKF,
)


def _assert_spd(P: np.ndarray, label: str) -> None:
    sym_err = float(np.max(np.abs(P - P.T)))
    eig_min = float(np.min(np.linalg.eigvalsh(0.5 * (P + P.T))))
    assert sym_err < 1e-10, f"{label}: P not symmetric (max diff={sym_err})"
    assert eig_min > -1e-12, f"{label}: P not PSD (min eig={eig_min})"


class TestESKFAllFilters(unittest.TestCase):
    def test_studio_engine_usv_all_eskf_classes_and_invariants(self):
        """USV Engine with eskf=1 must instantiate ESKF for normal, green, purple, and coop + partner UAV."""
        cfg = se.default_config()
        cfg["filter"]["eskf"] = 1
        cfg["filter"]["coop_on"] = 1
        E = se.Engine(cfg, "usv", seed=1, pilot_mode="truth", env_on=True, steer="coop")

        self.assertEqual(E.filter_type(), "eskf")
        self.assertTrue(E.has_model and E.has_flow and E.has_coop)
        self.assertIsInstance(E.W.kf, BoatESKF)
        self.assertIsInstance(E.W.kfm, StudioBoatESKF)
        self.assertIsInstance(E.W.kfc, StudioBoatESKF)
        self.assertIsInstance(E.W.kfo, StudioCoopBoatESKF)

        # Partner (UAV) must also be ESKF across all 4 filters
        self.assertIsNotNone(E.partner)
        self.assertEqual(E.partner.filter_type(), "eskf")
        self.assertIsInstance(E.partner.W.kf, QuadINSEKF)
        self.assertIsInstance(E.partner.W.kfm, StudioQuadESKF)
        self.assertIsInstance(E.partner.W.kfc, StudioQuadESKF)
        self.assertIsInstance(E.partner.W.kfo, StudioCoopQuadESKF)

        # Advance 30 s with GNSS on, then 30 s outage on UAV
        E.move(30.0)
        E.set_gnss(False, who="partner")
        E.move(30.0)

        for name, kf in [("usv_kf", E.W.kf), ("usv_kfm", E.W.kfm), ("usv_kfc", E.W.kfc), ("usv_kfo", E.W.kfo)]:
            _assert_spd(kf.P, name)
            self.assertTrue(np.all(np.isfinite(kf.x)))
        for name, kf in [("uav_kf", E.partner.W.kf), ("uav_kfm", E.partner.W.kfm),
                         ("uav_kfc", E.partner.W.kfc), ("uav_kfo", E.partner.W.kfo)]:
            _assert_spd(kf.P, name)
            q_norm_err = abs(float(np.linalg.norm(kf.q)) - 1.0)
            self.assertLess(q_norm_err, 1e-12, f"{name}: unit quaternion norm drift {q_norm_err}")

    def test_usv_eskf_matches_ekf_to_machine_precision(self):
        """Planar 2-D errors are additive (G=I), so USV ESKF must match USV EKF across all filters."""
        cfg_ekf = se.default_config()
        cfg_ekf["filter"]["eskf"] = 0
        cfg_ekf["filter"]["coop_on"] = 1
        E_ekf = se.Engine(cfg_ekf, "usv", seed=2, pilot_mode="truth", env_on=True, steer="normal")

        cfg_eskf = se.default_config()
        cfg_eskf["filter"]["eskf"] = 1
        cfg_eskf["filter"]["coop_on"] = 1
        E_eskf = se.Engine(cfg_eskf, "usv", seed=2, pilot_mode="truth", env_on=True, steer="normal")

        E_ekf.move(25.0)
        E_eskf.move(25.0)
        E_ekf.set_gnss(False, who="own")
        E_eskf.set_gnss(False, who="own")
        E_ekf.move(25.0)
        E_eskf.move(25.0)

        for which in ("normal", "model", "current"):
            diff = float(np.linalg.norm(E_ekf.est_ned(which)[:2] - E_eskf.est_ned(which)[:2]))
            self.assertLess(diff, 1e-11, f"USV {which}: EKF vs ESKF diff = {diff}")

    def test_uav_eskf_coop_range_off_equals_purple(self):
        """With radio range OFF, UAV CoopQuadESKF must match StudioQuadESKF (purple) identically."""
        cfg = se.default_config()
        cfg["filter"]["eskf"] = 1
        cfg["filter"]["coop_on"] = 1
        cfg["radio"]["range_on"] = 0
        E = se.Engine(cfg, "quad", seed=1, pilot_mode="truth", env_on=True, steer="normal")

        E.move(30.0)
        E.set_gnss(False, who="own")
        E.move(30.0)

        p_purple = E.W.kfc.p
        p_coop = E.W.kfo.p
        diff = float(np.linalg.norm(p_purple - p_coop))
        # Derived float64 bound over 6000 steps (35x35 vs 26x26 matmul) [Higham2002]: 1e-8 m
        self.assertLess(diff, 1e-8, f"UAV ESKF coop(range=OFF) vs purple diff = {diff}")

    def test_uav_eskf_vs_ekf_consistency_and_restart_toggle(self):
        """Toggling eskf 0 -> 1 + reset() must rebuild all filters cleanly and keep UAV ESKF close to EKF."""
        cfg = se.default_config()
        cfg["filter"]["eskf"] = 0
        cfg["filter"]["coop_on"] = 1
        E = se.Engine(cfg, "quad", seed=3, pilot_mode="truth", env_on=True, steer="coop")
        E.move(30.0)
        E.set_gnss(False, who="own")
        E.move(30.0)
        p_ekf_coop = E.W.kfo.p.copy()
        self.assertIn("EKF", E.filter_name("coop"))

        # Toggle ESKF ON and restart
        cfg["filter"]["eskf"] = 1
        E.reset()
        self.assertIn("ESKF", E.filter_name("coop"))
        self.assertIn("ESKF", E.filter_name("current"))
        self.assertIn("ESKF", E.filter_name("model"))
        self.assertIn("ESKF", E.filter_name("normal"))
        self.assertEqual(E.W.kf.nx, 20)
        E.move(30.0)
        E.set_gnss(False, who="own")
        E.move(30.0)
        p_eskf_coop = E.W.kfo.p.copy()

        # Both EKF and ESKF track the same truth closely (within a few meters after 30 s outage)
        diff = float(np.linalg.norm(p_ekf_coop[:2] - p_eskf_coop[:2]))
        self.assertLess(diff, 5.0, f"UAV coop EKF vs ESKF diverged unexpectedly: {diff:.2f} m")
        _assert_spd(E.W.kfo.P, "uav_coop_eskf")
        self.assertLess(abs(float(np.linalg.norm(E.W.kfo.q)) - 1.0), 1e-12)

    def test_search_runner_v3_with_eskf_end_to_end(self):
        """End-to-end smoke test of sar_nav_closed_loop_v3.py with --filter-type eskf."""
        proj_root = LAB_DIR.parents[1]
        v3_script = proj_root / "03_update_v3_cov_aware_fixed" / "code" / "sar_nav_closed_loop_v3.py"
        sar_dir = proj_root / "01_original_and_previous_work" / "sar_search"
        with tempfile.TemporaryDirectory() as td:
            out_json = os.path.join(td, "test_eskf.json")
            out_csv = os.path.join(td, "test_eskf.csv")
            cmd = [
                sys.executable, str(v3_script),
                "--seed-start", "1", "--seeds", "1",
                "--search-min", "2", "--off-min", "10", "--on-min", "5", "--dx", "40",
                "--current-mode", "sar_v6",
                "--filter-type", "eskf",
                "--filters", "coop",
                "--lab-dir", str(LAB_DIR),
                "--sar-dir", str(sar_dir),
                "--workers", "1",
                "--out-json", out_json,
                "--out-csv", out_csv,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertTrue(os.path.exists(out_json))
            self.assertTrue(os.path.exists(out_csv))
            import json
            with open(out_json, encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["meta"]["filter_type"], "eskf")
            self.assertEqual(len(data["rows"]), 2)
            for row in data["rows"]:
                self.assertEqual(row["filter_type"], "eskf")


if __name__ == "__main__":
    unittest.main(verbosity=2)
