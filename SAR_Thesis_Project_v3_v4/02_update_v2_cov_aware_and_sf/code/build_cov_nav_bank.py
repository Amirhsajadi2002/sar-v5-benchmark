#!/usr/bin/env python3
"""build_cov_nav_bank.py -- Generate real 6-DOF UAV + 3-DOF USV GNSS-outage trajectories
recording BOTH position errors (ex, ey) AND filter ENU 2x2 position covariance (Pxx, Pxy, Pyy)
for Covariance-Aware Bayesian SAR evaluation (Option 1) and IMU scale-factor tests (Option 2).

Leaves all original kalman_lab and sar_search files strictly untouched.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_REGIONS: List[Tuple[int, float, float, str]] = [
    (1, 1200.0, 1200.0, "SW upstream approach"),
    (2, 2000.0, 1900.0, "Tanh bifurcation core"),
    (3, 2200.0, 2600.0, "North bifurcation branch"),
    (4, 2200.0, 1500.0, "South bifurcation branch"),
    (5, 3000.0, 2200.0, "Downstream dual-peak zone"),
    (6, 1600.0, 2400.0, "NW search corridor"),
]

FILTER_KEYS = ("coop", "purple", "model", "normal")


_SF_RNG_SEED_OFFSET = 999991


def apply_imu_scale_factor(engine, sf_ppm: float) -> None:
    """Inject fractional IMU scale-factor std (in ppm) on gyro & accel of both vehicles.

    Uses an independent RNG stream (seed + _SF_RNG_SEED_OFFSET) so Common Random Numbers
    (white noise and bias realizations) remain 100% aligned between 0 ppm and >0 ppm runs
    without modifying the original sensors.py module.
    """
    if sf_ppm < 0.0:
        raise ValueError(f"sf_ppm must be non-negative, got {sf_ppm}")
    sf_frac = float(sf_ppm) * 1e-6
    for world in (engine.W, engine.partner.W):
        for key in ("gyro", "accel"):
            sens = world.suite[key]
            sens.scale_factor_std = 0.0
            sens.reset()
            if sf_frac > 0.0:
                sf_rng = np.random.default_rng(sens.seed + _SF_RNG_SEED_OFFSET)
                sens.sf = sf_frac * sf_rng.standard_normal(sens.n)
            else:
                sens.sf = np.zeros(sens.n, dtype=float)


class _SARCurrentAdapter:
    """Adapter mapping SAR_V6 ENU nonlinear current + mismatch into studio_engine NED."""

    def __init__(self, sar_mod, x0_enu: float, y0_enu: float, t0: float = 1500.0):
        self.sar = sar_mod
        self.x0 = float(x0_enu)
        self.y0 = float(y0_enu)
        self.t0 = float(t0)
        self.mean = np.zeros(2)
        self.amp = 0.0

    def __call__(self, x_n: float, y_e: float, t: float) -> np.ndarray:
        sar = self.sar
        x_enu = float(np.clip(self.x0 + y_e, 0.0, sar.Lx))
        y_enu = float(np.clip(self.y0 + x_n, 0.0, sar.Ly))
        tt = self.t0 + float(t)
        vx, vy = sar.nonlinear_current_field_reference(x_enu, y_enu, tt, sar.Lx, sar.Ly)
        dvx, dvy = sar.true_current_mismatch(x_enu, y_enu, tt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY)
        return np.array([float(vy + dvy), float(vx + dvx)], dtype=float)


def _run_one_trajectory(args) -> Dict:
    seed, x0_enu, y0_enu, region_name, lab_dir, sar_dir, warmup_s, dur_s, dt_s, sf_ppm = args
    for p in (THIS_DIR, lab_dir, sar_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    import cov_aware_bayes as cab

    t0_wall = time.time()
    cfg = se.default_config()
    eng = se.Engine(cfg, "usv", seed=seed, pilot_mode="truth", env_on=True)
    if sf_ppm > 0.0:
        apply_imu_scale_factor(eng, sf_ppm)

    eng.W.current_field = _SARCurrentAdapter(sar, x0_enu=x0_enu, y0_enu=y0_enu, t0=sar.deploymentDelay - float(warmup_s))
    eng.W.flow_wrap = None
    eng.W.set_current(True)

    # GNSS-ON warm-up followed by simultaneous BOTH GNSS-OFF outage
    eng.advance(float(warmup_s))
    eng.set_gnss(False, who="both")

    n_steps = int(round(dur_s / dt_s))

    def _rec_init():
        return {
            fk: {"ex": [], "ey": [], "Pxx": [], "Pxy": [], "Pyy": []}
            for fk in FILTER_KEYS
        }

    uav_rec = _rec_init()
    usv_rec = _rec_init()

    def _append():
        pu = eng.true_ned()
        for fk, kf in (("coop", eng.W.kfo), ("purple", eng.W.kfc), ("model", eng.W.kfm), ("normal", eng.W.kf)):
            usv_rec[fk]["ex"].append(round(float(kf.x[1] - pu[1]), 4))
            usv_rec[fk]["ey"].append(round(float(kf.x[0] - pu[0]), 4))
            cov = cab.extract_enu_pos_cov(kf.P)
            usv_rec[fk]["Pxx"].append(round(float(cov[0, 0]), 3))
            usv_rec[fk]["Pxy"].append(round(float(cov[0, 1]), 3))
            usv_rec[fk]["Pyy"].append(round(float(cov[1, 1]), 3))

        pq = eng.partner.true_ned()
        for fk, kf in (
            ("coop", eng.partner.W.kfo),
            ("purple", eng.partner.W.kfc),
            ("model", eng.partner.W.kfm),
            ("normal", eng.partner.W.kf),
        ):
            uav_rec[fk]["ex"].append(round(float(kf.x[1] - pq[1]), 4))
            uav_rec[fk]["ey"].append(round(float(kf.x[0] - pq[0]), 4))
            cov = cab.extract_enu_pos_cov(kf.P)
            uav_rec[fk]["Pxx"].append(round(float(cov[0, 0]), 3))
            uav_rec[fk]["Pxy"].append(round(float(cov[0, 1]), 3))
            uav_rec[fk]["Pyy"].append(round(float(cov[1, 1]), 3))

    _append()
    for _ in range(n_steps):
        eng.advance(float(dt_s))
        _append()

    uav_coop_rmse = float(np.sqrt(np.mean(np.square(uav_rec["coop"]["ex"]) + np.square(uav_rec["coop"]["ey"]))))
    usv_coop_rmse = float(np.sqrt(np.mean(np.square(usv_rec["coop"]["ex"]) + np.square(usv_rec["coop"]["ey"]))))
    uav_std_end = float(np.sqrt(uav_rec["coop"]["Pxx"][-1] + uav_rec["coop"]["Pyy"][-1]))
    print(
        f"  [Seed {seed} | {region_name} | sf={sf_ppm:.0f}ppm] "
        f"UAV_coop_RMSE={uav_coop_rmse:.1f}m (end_sig={uav_std_end:.1f}m), "
        f"USV_coop_RMSE={usv_coop_rmse:.1f}m ({time.time() - t0_wall:.1f}s)",
        flush=True,
    )

    return {
        "seed": seed,
        "region": region_name,
        "x0_enu": x0_enu,
        "y0_enu": y0_enu,
        "dt_s": dt_s,
        "dur_s": dur_s,
        "sf_ppm": sf_ppm,
        "uav": uav_rec,
        "usv": usv_rec,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 600s GNSS-outage bank with filter 2x2 position covariance P.")
    ap.add_argument("--lab-dir", type=str, required=True, help="Path to kalman_lab directory")
    ap.add_argument("--sar-dir", type=str, required=True, help="Path to sar_search directory")
    ap.add_argument("--n-regions", type=int, default=4, help="Number of regions/seeds to generate (1..6)")
    ap.add_argument("--warmup-s", type=float, default=140.0, help="GNSS-ON warm-up duration [s]")
    ap.add_argument("--dur-s", type=float, default=600.0, help="Simultaneous GNSS-OFF outage duration [s]")
    ap.add_argument("--dt-s", type=float, default=5.0, help="Sampling interval [s]")
    ap.add_argument("--sf-ppm", type=float, default=0.0, help="IMU gyro+accel scale factor std [ppm]")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    ap.add_argument("--out-json", type=str, default="nav_error_bank_600s_with_cov.json")
    args = ap.parse_args()

    regions = DEFAULT_REGIONS[: max(1, min(args.n_regions, len(DEFAULT_REGIONS)))]
    tasks = [
        (s, x0, y0, rname, args.lab_dir, args.sar_dir, args.warmup_s, args.dur_s, args.dt_s, args.sf_ppm)
        for (s, x0, y0, rname) in regions
    ]

    t0 = time.time()
    print(
        f"Building covariance-augmented nav bank: {len(tasks)} trajectories "
        f"(warmup={args.warmup_s:.0f}s, outage={args.dur_s:.0f}s, sf={args.sf_ppm:.0f}ppm, workers={args.workers})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        trajs = list(ex.map(_run_one_trajectory, tasks))

    out = {
        "meta": {
            "description": "Real 6-DOF UAV + 3-DOF USV simultaneous GNSS-outage trajectories with filter ENU 2x2 position covariance (Pxx, Pxy, Pyy).",
            "current_model": "SAR_V6_Bayes_Scaled.nonlinear_current_field_reference + true_current_mismatch",
            "warmup_s": args.warmup_s,
            "outage_s": args.dur_s,
            "dt_s": args.dt_s,
            "sf_ppm": args.sf_ppm,
            "n_trajectories": len(trajs),
            "wall_time_s": round(time.time() - t0, 1),
        },
        "trajectories": trajs,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Saved {args.out_json} ({len(trajs)} trajectories) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
