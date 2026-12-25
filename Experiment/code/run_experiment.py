#!/usr/bin/env python3
"""run_experiment.py -- Paired 30-Seed Resumable Runner for Guidance-Layer Active Observability.

Runs strictly on `filter == "coop"` with `V3` covariance-aware search and `use_gnav == False`:
  - Scenarios: off10 (10/5 min), off25 (25/5 min), off50 (50/0 min)
  - Seeds: 1..30 (keeps seeds 31..60 strictly untouched as held-out confirmation set)
  - Modes: mv_v3, mv_v3_guide, cmv_v3, cmv_v3_guide (4 modes x 3 scenarios x 30 seeds = 360 episodes)

Saves:
  - Per-episode summary CSV & JSON: `Experiment/results/experiment_summary.csv` (.json)
  - Per-episode 1 Hz compressed trace: `Experiment/results/traces/{scenario}_s{seed:02d}_{mode}.npz`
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

EXP_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.abspath(os.path.join(EXP_CODE_DIR, ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(EXP_ROOT, ".."))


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

if EXP_CODE_DIR not in sys.path:
    sys.path.insert(0, EXP_CODE_DIR)

SCENARIO_SPECS: Dict[str, Tuple[float, float]] = {
    "off10": (10.0, 5.0),
    "off25": (25.0, 5.0),
    "off50": (50.0, 0.0),
}


def _atomic_save(out_json: str, out_csv: str, rows: List[Dict], meta: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    tmp_j = out_json + ".tmp"
    tmp_c = out_csv + ".tmp"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
    os.replace(tmp_j, out_json)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["scenario", "seed", "mode"]).reset_index(drop=True)
    df.to_csv(tmp_c, index=False)
    os.replace(tmp_c, out_csv)


def _worker_scenario_seed_chunk(args):
    """Run all pending modes for one `(scenario, seed)` sharing one 140 s warm-up."""
    (
        scenario_name, off_min, on_min, seed, mode_list,
        trace_dir, dx, search_min, current_mode, filter_type, use_numba, w_max,
    ) = args

    for d in (
        EXP_CODE_DIR,
        os.path.join(PROJ_CODE_ROOT, "06_clean_ablation_v5", "code"),
        os.path.join(PROJ_CODE_ROOT, "05_fast_runner_v3_v4", "code"),
        os.path.join(PROJ_CODE_ROOT, "03_update_v3_cov_aware", "code"),
        os.path.join(PROJ_CODE_ROOT, "01_original_and_previous_work", "kalman_lab"),
        os.path.join(PROJ_CODE_ROOT, "01_original_and_previous_work", "sar_search"),
    ):
        if d not in sys.path:
            sys.path.insert(0, d)

    import fast_accel as fa
    import sar_nav_closed_loop_v5 as v5
    import planners_v5 as pv5
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    import ocean_currents as oc
    import cov_aware_v3 as cab
    import closed_loop_exp as clexp
    from observability_guidance import GuidanceConfig

    v5._patch_deepcopy_safety()
    numba_on = fa.install_fast_engine_patches(use_numba=use_numba)

    sar.MAKE_VIDEO = False
    sar.SHOW_FIGURES = False
    oc.bind_sar_module_current(sar, mode=current_mode, nc_path=None)

    cfg, p_arrival = v5.build_sar_env(sar, dx=dx, search_min=search_min)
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
    se_cfg["filter"]["eskf"] = 1 if filter_type == "eskf" else 0
    E_warm = se.Engine(se_cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="coop")
    E_warm.partner.W.current_field = oc.make_current_field(
        current_mode, sar, x0_enu=0.0, y0_enu=0.0, t0_abs=sar.deploymentDelay - 140.0, nc_path=None,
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
    gcfg = GuidanceConfig(w_max=float(w_max), workspace_north_m=float(sar.Ly), workspace_east_m=float(sar.Lx))

    out_rows: List[Dict] = []
    for mn in mode_list:
        E_run = copy.deepcopy(E_warm)
        fa.configure_fast_engine(E_run, "coop")
        trace_path = os.path.join(trace_dir, f"{scenario_name}_s{seed:02d}_{mn}.npz")
        row = clexp.run_one_experiment_episode(
            E_run, mn, seed, sar, cab, v5cfg, gcfg, cfg, p_arrival, truth, srand,
            off_min, on_min, scenario_name, trace_out_path=trace_path,
        )
        row["filter_type"] = filter_type
        row["numba_accel"] = bool(numba_on)
        out_rows.append(row)
        print(
            f"  [{scenario_name} | s{seed:02d} | {mn:12s}] Found={str(row['found']):5s} "
            f"Tfind={str(row['tfind_min']):>6s}m Err1Hz={row['mean_uav_err_1hz_m']:6.1f}m "
            f"MinAlt={row['uav_min_alt_m']:5.1f}m TrAct={row['transit_active_pct']:4.1f}% "
            f"Loit={row['loiter_active_pct']:4.1f}% LOS={row['cum_los_rot_deg']:6.1f}deg "
            f"Dwl={row['uav_dwells']:3d} Rpl={row['replan_count_uav']:2d} ({row['wall_s']:.1f}s)",
            flush=True,
        )

    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 30-seed paired Guidance-Layer Active Observability experiment")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--scenarios", type=str, default="off10,off25,off50")
    ap.add_argument("--modes", type=str, default="mv_v3,mv_v3_guide,cmv_v3,cmv_v3_guide")
    ap.add_argument("--search-min", type=float, default=50.0)
    ap.add_argument("--dx", type=float, default=40.0)
    ap.add_argument("--current-mode", type=str, default="sar_v6")
    ap.add_argument("--filter-type", choices=["ekf", "eskf"], default="eskf")
    ap.add_argument("--w-max", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-numba", action="store_true")
    ap.add_argument("--results-dir", type=str, default=os.path.join(EXP_ROOT, "results"))
    args = ap.parse_args()

    out_csv = os.path.join(args.results_dir, "experiment_summary.csv")
    out_json = os.path.join(args.results_dir, "experiment_summary.json")
    trace_dir = os.path.join(args.results_dir, "traces")
    os.makedirs(trace_dir, exist_ok=True)

    rows: List[Dict] = []
    done_keys = set()
    if args.resume and os.path.exists(out_csv):
        df_prev = pd.read_csv(out_csv)
        rows = df_prev.to_dict(orient="records")
        for r in rows:
            tf = os.path.join(trace_dir, str(r.get("trace_file", "")))
            if os.path.exists(tf):
                done_keys.add((str(r["scenario"]), int(r["seed"]), str(r["mode"])))
        # Keep only rows whose trace files exist
        rows = [r for r in rows if (str(r["scenario"]), int(r["seed"]), str(r["mode"])) in done_keys]
        print(f"Resuming: {len(done_keys)} completed episodes with verified 1 Hz traces loaded.", flush=True)

    sc_list = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]

    tasks = []
    for sc in sc_list:
        if sc not in SCENARIO_SPECS:
            raise ValueError(f"Unknown scenario {sc!r}; valid: {list(SCENARIO_SPECS)}")
        off_m, on_m = SCENARIO_SPECS[sc]
        for s in range(args.seed_start, args.seed_start + args.seeds):
            pending_m = [mn for mn in mode_list if (sc, s, mn) not in done_keys]
            if pending_m:
                tasks.append((
                    sc, off_m, on_m, s, pending_m,
                    trace_dir, args.dx, args.search_min, args.current_mode,
                    args.filter_type, not args.no_numba, args.w_max,
                ))

    t0 = time.time()
    print(f"Dispatching {len(tasks)} (scenario, seed) chunks across {args.workers} workers...", flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_worker_scenario_seed_chunk, item) for item in tasks]
            completed_chunks = 0
            for fut in as_completed(futs):
                new_rows = fut.result()
                rows.extend(new_rows)
                completed_chunks += 1
                meta = {
                    "experiment": "guidance_layer_active_observability",
                    "w_max": args.w_max,
                    "filter_type": args.filter_type,
                    "search_min": args.search_min,
                    "completed_episodes": len(rows),
                    "wall_time_s": round(time.time() - t0, 1),
                }
                _atomic_save(out_json, out_csv, rows, meta)
                if completed_chunks % 5 == 0 or completed_chunks == len(tasks):
                    print(
                        f"=== Progress: {completed_chunks}/{len(tasks)} chunks "
                        f"({len(rows)} episodes) elapsed={time.time()-t0:.1f}s ===",
                        flush=True,
                    )

    print(f"Experiment finished: {len(rows)} total episodes saved to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
