#!/usr/bin/env python3
"""run_persian_gulf_benchmark.py -- Build 600s Persian Gulf navigation error bank and run
50 paired seeds (250 full 50-min SAR runs) in unified Persian Gulf current mode.
"""
import json
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

LAB = "/working_dir/c_5124921eabadf32c/work_sim/kalman_lab"
SAR = "/working_dir/c_5124921eabadf32c/user_uploaded_files/ttl=63d/user_uploaded"
OUT = "/working_dir/c_5124921eabadf32c/artifacts/file_generation/ttl=63d/output"
INTER = "/working_dir/c_5124921eabadf32c/artifacts/file_generation/ttl=63d/intermediate"


def _run_pg(args):
    seed, x0, y0, name = args
    for d in (LAB, SAR, OUT):
        if d not in sys.path:
            sys.path.insert(0, d)
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar
    import ocean_currents as oc

    cfg = se.default_config()
    eng = se.Engine(cfg, "usv", seed=seed, pilot_mode="truth", env_on=True)
    eng.W.current_field = oc.make_current_field("persian_gulf", sar, x0_enu=x0, y0_enu=y0, t0_abs=sar.deploymentDelay)
    eng.W.flow_wrap = None
    eng.W.set_current(True)
    eng.advance(140.0)
    eng.set_gnss(False, who="both")

    uav_rec = {fk: {"ex": [], "ey": []} for fk in ("coop", "purple", "model", "normal")}
    usv_rec = {fk: {"ex": [], "ey": []} for fk in ("coop", "purple", "model", "normal")}

    def _cap():
        pu = eng.true_ned()
        for fk, kf in (("coop", eng.W.kfo), ("purple", eng.W.kfc), ("model", eng.W.kfm), ("normal", eng.W.kf)):
            usv_rec[fk]["ex"].append(round(float(kf.x[1] - pu[1]), 4))
            usv_rec[fk]["ey"].append(round(float(kf.x[0] - pu[0]), 4))
        pq = eng.partner.true_ned()
        for fk, kf in (("coop", eng.partner.W.kfo), ("purple", eng.partner.W.kfc), ("model", eng.partner.W.kfm), ("normal", eng.partner.W.kf)):
            uav_rec[fk]["ex"].append(round(float(kf.x[1] - pq[1]), 4))
            uav_rec[fk]["ey"].append(round(float(kf.x[0] - pq[0]), 4))

    _cap()
    for _ in range(120):
        eng.advance(5.0)
        _cap()
    return {"seed": seed, "region": name, "x0_enu": x0, "y0_enu": y0, "dt_s": 5, "dur_s": 600, "uav": uav_rec, "usv": usv_rec}


def main():
    t0 = time.time()
    regions = [(1, 1500.0, 1500.0, "Persian Gulf NW"), (2, 3000.0, 2500.0, "Persian Gulf SE")]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as ex:
        trajs = list(ex.map(_run_pg, regions))
    bank_path = os.path.join(INTER, "nav_error_bank_600s_persian_gulf.json")
    json.dump({"meta": {"current_model": "persian_gulf (CMEMS/ICC + M2/K1)", "n_trajectories": 2}, "trajectories": trajs}, open(bank_path, "w"))
    print(f"Built Persian Gulf 600s bank ({len(trajs)} trajectories) in {time.time()-t0:.1f}s", flush=True)

    for d in (SAR, OUT, INTER):
        if d not in sys.path:
            sys.path.insert(0, d)
    import SAR_V6_Bayes_Scaled as sar
    import ocean_currents as oc
    import sar_nav_coupled_eval as base
    import run_methodB_unified_fast200 as fast200

    oc.bind_sar_module_current(sar, mode="persian_gulf")
    cfg, Parrival = base._build_sar_env(sar, dx=40.0, use_forecast=False)
    u_init, s_init, u_tpl, s_tpl, steps, end_st = fast200.record_deterministic_world(cfg, Parrival)
    rows = []
    for s in range(1, 51):
        rows.extend(fast200.eval_seed_against_world(s, cfg, trajs, u_init, s_init, u_tpl, s_tpl, steps, end_st))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(INTER, "sar_nav_50seed_persian_gulf_results.csv"), index=False)
    print("\n=== METHOD B PERSIAN GULF CURRENT (50 PAIRED SEEDS = 250 FULL 50-MIN RUNS) ===")
    for fk in base.FILTER_LEVELS:
        sub = df[df["filter"] == fk]
        print(
            f"{fk:7s} | Found={int(sub['found'].sum()):2d}/50 ({100*sub['found'].mean():5.1f}%) "
            f"| Tfind_pen={sub['tfind_min'].fillna(50.0).mean():5.2f}m "
            f"| Ghost={int(sub['ghost_clear_events'].sum()):3d} "
            f"| FalseCov={sub['false_coverage_pct'].mean():5.2f}% (U:{sub['uav_false_coverage_pct'].mean():5.2f}% / S:{sub['usv_false_coverage_pct'].mean():5.2f}%) "
            f"| NavErr U:{sub['mean_uav_nav_err_m'].mean():6.1f}m / S:{sub['mean_usv_nav_err_m'].mean():5.1f}m"
        )


if __name__ == "__main__":
    main()
