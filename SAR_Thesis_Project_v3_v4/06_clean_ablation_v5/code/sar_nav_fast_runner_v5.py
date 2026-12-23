#!/usr/bin/env python3
"""sar_nav_fast_runner_v5.py -- Fast, Lossless, Per-(Seed, Filter) Resumable Runner for V5 Ablation.

Reuses `05_fast_runner_v3_v4/code/fast_accel.py` (active-filter-only + headless no-log + Numba JIT)
and `03_update_v3_cov_aware/code/cov_aware_v3.py`.

Checkpointing & Timeout Safety:
  - Chunks work per `(seed, filter)` so every completed chunk flushes atomically to JSON & CSV.
  - Supports `--max-wall-min` (e.g., 660 min for Kaggle's 12 h limit) to exit gracefully before timeout.
  - Exact zero-error Oracle equivalence: on `filter == "oracle"`, `mv_v3` copies `mv_std`
    and `cmv_v3` copies `cmv_std` (verified bit-for-bit in `test_v5_verification.py`).
"""
from __future__ import annotations

import os
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)


def _atomic_save(out_json: str, out_csv: str, rows: List[Dict], summary: Dict, meta: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    tmp_j = out_json + ".tmp"
    tmp_c = out_csv + ".tmp"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary, "rows": rows}, f, indent=2)
    os.replace(tmp_j, out_json)
    pd.DataFrame(rows).to_csv(tmp_c, index=False)
    os.replace(tmp_c, out_csv)


def _worker_seed_filter_chunk(args):
    """Run all pending modes for a single `(seed, filter_key)` sharing one 140 s warm-up."""
    (
        seed, filter_key, mode_list, lab_dir, sar_dir, v3_dir, fast_dir,
        dx, search_min, off_min, on_min, current_mode, filter_type, use_numba,
    ) = args
    for d in (THIS_DIR, fast_dir, v3_dir, lab_dir, sar_dir):
        if d not in sys.path:
            sys.path.insert(0, d)

    import fast_accel as fa
    import sar_nav_closed_loop_v5 as v5
    import planners_v5 as pv5
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    import ocean_currents as oc
    import cov_aware_v3 as cab

    v5._patch_deepcopy_safety()
    numba_on = fa.install_fast_engine_patches(use_numba=use_numba)

    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode=current_mode, nc_path=None)

    cfg, p_arrival = v5.build_sar_env(sar, dx=dx, search_min=search_min)
    total_steps = cfg.deploymentSteps + cfg.searchSteps
    fall_t = sar.sample_incident_time(16180 + seed)
    # Unbiased prior sampling + isotropic random-direction ocean current bias with per-seed CRN RNG [USER]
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
    se_cfg["filter"]["eskf"] = 1 if filter_type == "eskf" else 0
    E_warm = se.Engine(se_cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E_warm.partner.W.current_field = oc.make_current_field(
        current_mode, sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None,
        bias_x=seed_bias_x, bias_y=seed_bias_y,
    )
    E_warm.partner.W.flow_wrap = None
    E_warm.partner.W.set_current(True)
    # Warm-up runs ALL filters so all 4 filters initialize identically before gating
    E_warm._fast_no_log = True
    E_warm.W._fast_no_log = True
    E_warm.W._fast_active_filter = "all"
    E_warm.partner._fast_no_log = True
    E_warm.partner.W._fast_no_log = True
    E_warm.partner.W._fast_active_filter = "all"
    E_warm.move(140.0)

    v5cfg = pv5.PlannerV5Config()
    out_rows: List[Dict] = []

    # Oracle exact-copy pairs: (base_std, equivalent_v3)
    oracle_copy_map = {
        "mv_std": "mv_v3",
        "cmv_std": "cmv_v3",
    }
    skip_oracle_v3 = set()
    if filter_key == "oracle":
        for std_m, v3_m in oracle_copy_map.items():
            if std_m in mode_list and v3_m in mode_list:
                skip_oracle_v3.add(v3_m)

    for mn in mode_list:
        if mn in skip_oracle_v3:
            continue
        E_run = copy.deepcopy(E_warm)
        fa.configure_fast_engine(E_run, filter_key)
        row = v5.run_one_closed_loop_v5(
            E_run, filter_key, mn, seed, sar, cab, v5cfg, cfg, p_arrival, truth, srand, off_min, on_min
        )
        row["filter_type"] = filter_type
        row["numba_accel"] = bool(numba_on)
        out_rows.append(row)
        print(
            f"  [Seed {seed:2d} | {filter_key:6s} | {mn:11s}] Found={str(row['found']):5s} "
            f"Tfind={str(row['tfind_min']):>6s}m Ghost={row['ghost_clear_events']:2d} "
            f"UAV_err={row['mean_uav_nav_err_m']:6.1f}m MinAlt={row['uav_min_alt_m']:5.1f}m "
            f"GnavAct={row['gnav_active_pct']:5.1f}% Replan={row['replan_count_uav']:2d} ({row['wall_s']:.1f}s)",
            flush=True,
        )
        if filter_key == "oracle" and mn in oracle_copy_map:
            eq_m = oracle_copy_map[mn]
            if eq_m in skip_oracle_v3:
                r_eq = dict(row)
                r_eq["mode"] = eq_m
                r_eq["cov_update"] = "cov_aware_v3"
                out_rows.append(r_eq)

    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast Lossless V5 Factorial Ablation Runner")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--search-min", type=float, default=50.0)
    ap.add_argument("--off-min", type=float, default=10.0)
    ap.add_argument("--on-min", type=float, default=5.0)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--current-mode", type=str, default="sar_v6")
    ap.add_argument("--filter-type", choices=["ekf", "eskf"], default="eskf")
    ap.add_argument("--lab-dir", type=str, required=True)
    ap.add_argument("--sar-dir", type=str, required=True)
    ap.add_argument("--v3-dir", type=str, required=True, help="Path to 03_update_v3_cov_aware/code")
    ap.add_argument("--fast-dir", type=str, required=True, help="Path to 05_fast_runner_v3_v4/code")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-numba", action="store_true")
    ap.add_argument("--max-wall-min", type=float, default=0.0, help="Graceful stop budget in minutes (0 = unlimited)")
    ap.add_argument("--filters", type=str, default="")
    ap.add_argument("--modes", type=str, default="")
    ap.add_argument("--out-json", type=str, default="methodA_v5_clean_ablation.json")
    ap.add_argument("--out-csv", type=str, default="methodA_v5_clean_ablation.csv")
    args = ap.parse_args()

    import sar_nav_closed_loop_v5 as v5

    t0 = time.time()
    rows: List[Dict] = []
    done_keys = set()
    if args.resume:
        if os.path.exists(args.out_csv):
            df_prev = pd.read_csv(args.out_csv)
            rows = df_prev.to_dict(orient="records")
            done_keys = {(int(r["seed"]), str(r["filter"]), str(r["mode"])) for r in rows}
            print(f"Resuming from CSV: {len(done_keys)} completed runs loaded.", flush=True)
        elif os.path.exists(args.out_json):
            with open(args.out_json, "r", encoding="utf-8") as f:
                rows = json.load(f).get("rows", [])
            done_keys = {(int(r["seed"]), str(r["filter"]), str(r["mode"])) for r in rows}
            print(f"Resuming from JSON: {len(done_keys)} completed runs loaded.", flush=True)

    active_f = [x.strip() for x in args.filters.split(",") if x.strip()] if args.filters else list(v5.FILTER_LEVELS)
    req_m = [x.strip() for x in args.modes.split(",") if x.strip()] if args.modes else list(v5.ALL_MODES)

    tasks: List[Tuple] = []
    for s in range(args.seed_start, args.seed_start + args.seeds):
        for fk in active_f:
            valid_m = v5.modes_for_filter(fk, req_m)
            pending_m = [mn for mn in valid_m if (s, fk, mn) not in done_keys]
            if pending_m:
                tasks.append(
                    (
                        s, fk, pending_m, args.lab_dir, args.sar_dir, args.v3_dir, args.fast_dir,
                        args.dx, args.search_min, args.off_min, args.on_min,
                        args.current_mode, args.filter_type, not args.no_numba,
                    )
                )

    print(f"Dispatching {len(tasks)} (seed, filter) chunks across {args.workers} workers...", flush=True)
    if tasks:
        max_wall_s = float(args.max_wall_min) * 60.0 if args.max_wall_min > 0 else 0.0
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            pending = list(tasks)
            in_flight = {}
            while pending or in_flight:
                elapsed = time.time() - t0
                budget_ok = (max_wall_s <= 0.0) or (elapsed < max_wall_s)
                while pending and budget_ok and len(in_flight) < args.workers:
                    item = pending.pop(0)
                    fut = ex.submit(_worker_seed_filter_chunk, item)
                    in_flight[fut] = (item[0], item[1])
                if not in_flight:
                    print(f"Reached --max-wall-min ({args.max_wall_min} min); stopping cleanly for --resume.", flush=True)
                    break
                done_futs = []
                for fut in as_completed(list(in_flight.keys())):
                    done_futs.append(fut)
                    break
                for fut in done_futs:
                    in_flight.pop(fut)
                    new_rows = fut.result()
                    rows.extend(new_rows)
                    summary = v5.summarize_v5(rows, args.search_min)
                    meta = {
                        "version": "v5_clean_ablation_final",
                        "seeds": len({int(r["seed"]) for r in rows}),
                        "total_runs": len(rows),
                        "dx_m": args.dx,
                        "search_min": args.search_min,
                        "gnss_off_min": args.off_min,
                        "gnss_on_min": args.on_min,
                        "current_mode": args.current_mode,
                        "filter_type": args.filter_type,
                        "wall_time_s": round(time.time() - t0, 1),
                    }
                    _atomic_save(args.out_json, args.out_csv, rows, summary, meta)

    print(f"Finished V5 batch: {len(rows)} total rows saved to {args.out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
