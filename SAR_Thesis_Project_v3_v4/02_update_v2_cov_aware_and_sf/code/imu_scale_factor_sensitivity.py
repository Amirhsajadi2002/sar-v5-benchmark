#!/usr/bin/env python3
"""imu_scale_factor_sensitivity.py -- Option 2: Monte Carlo IMU Scale-Factor Sensitivity Study.

Evaluates filter resilience across realistic MEMS/tactical IMU scale-factor error levels:
  0 ppm (nominal), 500 ppm (tactical MEMS), 1000 ppm (industrial MEMS),
  2500 ppm (mid-grade MEMS), 5000 ppm (uncalibrated low-cost MEMS, e.g., MPU-9265/6050).

Injects scale_factor_std into gyro & accel of both UAV and USV at t=0 without modifying
any original kalman_lab file, runs simultaneous GNSS-outage simulations under the unified
SAR_V6 ocean current field, and computes UAV/USV position RMSE, max error, and 2D ANEES.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

FILTER_KEYS = ("coop", "purple", "model", "normal")


def _run_one_sf_case(args) -> List[Dict]:
    seed, sf_ppm, lab_dir, sar_dir, warmup_s, outage_s, dt_s = args
    for p in (THIS_DIR, lab_dir, sar_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    from build_cov_nav_bank import apply_imu_scale_factor, _SARCurrentAdapter

    t0_wall = time.time()
    cfg = se.default_config()
    eng = se.Engine(cfg, "usv", seed=seed, pilot_mode="truth", env_on=True)
    apply_imu_scale_factor(eng, sf_ppm)

    eng.W.current_field = _SARCurrentAdapter(sar, x0_enu=2000.0, y0_enu=1900.0, t0=sar.deploymentDelay - float(warmup_s))
    eng.W.flow_wrap = None
    eng.W.set_current(True)

    eng.advance(float(warmup_s))
    eng.set_gnss(False, who="both")

    n_steps = int(round(outage_s / dt_s))
    errs = {ag: {fk: [] for fk in FILTER_KEYS} for ag in ("uav", "usv")}
    nees = {ag: {fk: [] for fk in FILTER_KEYS} for ag in ("uav", "usv")}

    def _record():
        for ag_key, world, true_p in (
            ("usv", eng.W, eng.true_ned()),
            ("uav", eng.partner.W, eng.partner.true_ned()),
        ):
            for fk, kf in (("coop", world.kfo), ("purple", world.kfc), ("model", world.kfm), ("normal", world.kf)):
                e2 = np.array([float(kf.x[0] - true_p[0]), float(kf.x[1] - true_p[1])], dtype=float)
                errs[ag_key][fk].append(float(np.hypot(e2[0], e2[1])))
                p2 = 0.5 * (kf.P[0:2, 0:2] + kf.P[0:2, 0:2].T)
                try:
                    n_val = float(e2 @ np.linalg.solve(p2 + 1e-9 * np.eye(2), e2))
                except np.linalg.LinAlgError:
                    n_val = float("nan")
                nees[ag_key][fk].append(n_val)

    _record()
    for _ in range(n_steps):
        eng.advance(float(dt_s))
        _record()

    rows = []
    for fk in FILTER_KEYS:
        uav_e = np.asarray(errs["uav"][fk], dtype=float)
        usv_e = np.asarray(errs["usv"][fk], dtype=float)
        rows.append({
            "seed": seed,
            "sf_ppm": float(sf_ppm),
            "filter": fk,
            "uav_rmse_m": round(float(np.sqrt(np.mean(uav_e ** 2))), 2),
            "uav_max_err_m": round(float(np.max(uav_e)), 2),
            "uav_anees_2d": round(float(np.nanmean(nees["uav"][fk])), 3),
            "usv_rmse_m": round(float(np.sqrt(np.mean(usv_e ** 2))), 2),
            "usv_max_err_m": round(float(np.max(usv_e)), 2),
            "usv_anees_2d": round(float(np.nanmean(nees["usv"][fk])), 3),
        })

    print(
        f"  [Seed {seed} | sf={sf_ppm:5.0f}ppm] "
        f"UAV_coop={rows[0]['uav_rmse_m']:5.1f}m, UAV_norm={rows[3]['uav_rmse_m']:6.1f}m | "
        f"USV_coop={rows[0]['usv_rmse_m']:5.1f}m, USV_norm={rows[3]['usv_rmse_m']:6.1f}m "
        f"({time.time() - t0_wall:.1f}s)",
        flush=True,
    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Option 2: IMU Scale-Factor Sensitivity Sweep")
    ap.add_argument("--lab-dir", type=str, required=True)
    ap.add_argument("--sar-dir", type=str, required=True)
    ap.add_argument("--seeds", type=int, default=3, help="Number of Monte Carlo seeds per sf level")
    ap.add_argument("--sf-levels", type=str, default="0,500,1000,2500,5000", help="Comma-separated ppm levels")
    ap.add_argument("--warmup-s", type=float, default=140.0)
    ap.add_argument("--outage-s", type=float, default=300.0, help="GNSS outage duration [s]")
    ap.add_argument("--dt-s", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-json", type=str, default="imu_scale_factor_sensitivity.json")
    ap.add_argument("--out-csv", type=str, default="imu_scale_factor_sensitivity.csv")
    args = ap.parse_args()

    sf_list = [float(x.strip()) for x in args.sf_levels.split(",") if x.strip()]
    tasks = [
        (seed, sf_ppm, args.lab_dir, args.sar_dir, args.warmup_s, args.outage_s, args.dt_s)
        for sf_ppm in sf_list
        for seed in range(1, args.seeds + 1)
    ]

    t0 = time.time()
    print(
        f"Running IMU scale-factor sensitivity: {len(sf_list)} levels {sf_list} ppm x {args.seeds} seeds = "
        f"{len(tasks)} full 6-DOF/3-DOF runs (outage={args.outage_s:.0f}s, workers={args.workers})...",
        flush=True,
    )

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(_run_one_sf_case, tasks):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_csv, index=False)

    summary = {}
    for sf_ppm in sf_list:
        k_sf = f"{int(sf_ppm)}ppm"
        summary[k_sf] = {}
        for fk in FILTER_KEYS:
            sub = df[(df["sf_ppm"] == sf_ppm) & (df["filter"] == fk)]
            summary[k_sf][fk] = {
                "N": int(len(sub)),
                "uav_rmse_mean_m": round(float(sub["uav_rmse_m"].mean()), 2),
                "uav_max_err_mean_m": round(float(sub["uav_max_err_m"].mean()), 2),
                "uav_anees_mean": round(float(sub["uav_anees_2d"].mean()), 3),
                "usv_rmse_mean_m": round(float(sub["usv_rmse_m"].mean()), 2),
                "usv_max_err_mean_m": round(float(sub["usv_max_err_m"].mean()), 2),
                "usv_anees_mean": round(float(sub["usv_anees_2d"].mean()), 3),
            }

    out_obj = {
        "meta": {
            "sf_levels_ppm": sf_list,
            "seeds": args.seeds,
            "warmup_s": args.warmup_s,
            "outage_s": args.outage_s,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "rows": all_rows,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print("\n=== IMU SCALE-FACTOR SENSITIVITY SUMMARY ===")
    for sf_ppm in sf_list:
        k_sf = f"{int(sf_ppm)}ppm"
        print(f"--- {k_sf} ---")
        for fk in FILTER_KEYS:
            s = summary[k_sf][fk]
            print(
                f"  {fk:7s} | UAV RMSE={s['uav_rmse_mean_m']:6.2f}m (ANEES={s['uav_anees_mean']:6.2f}) "
                f"| USV RMSE={s['usv_rmse_mean_m']:6.2f}m (ANEES={s['usv_anees_mean']:6.2f})"
            )
    print(f"Saved {args.out_json} and {args.out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
