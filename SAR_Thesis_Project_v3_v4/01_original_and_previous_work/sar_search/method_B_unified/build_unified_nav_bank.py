#!/usr/bin/env python3
"""build_unified_nav_bank.py -- Generate 6 real 6-DOF/3-DOF 600s GNSS-outage error
trajectories where the USV experiences the exact SAR_V6_Bayes_Scaled nonlinear
ocean current field (nonlinear_current_field_reference + true_current_mismatch).
"""
import json
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

LAB_DIR = "/working_dir/c_5124921eabadf32c/work_sim/kalman_lab"
SAR_DIR = "/working_dir/c_5124921eabadf32c/user_uploaded_files/ttl=63d/user_uploaded"
OUT_PATH = "/working_dir/c_5124921eabadf32c/artifacts/file_generation/ttl=63d/intermediate/nav_error_bank_600s_unified_sar.json"

REGIONS = [
    (1, 1200.0, 1200.0, "SW upstream approach"),
    (2, 2000.0, 1900.0, "Tanh bifurcation core"),
    (3, 2200.0, 2600.0, "North bifurcation branch"),
    (4, 2200.0, 1500.0, "South bifurcation branch"),
    (5, 3000.0, 2200.0, "Downstream dual-peak zone"),
    (6, 1600.0, 2400.0, "NW search corridor"),
]


class SARCurrentField:
    """Adapter mapping SAR_V6 ENU nonlinear current + mismatch into studio_engine NED."""
    def __init__(self, sar, x0_enu, y0_enu, t0=1500.0):
        self.sar = sar
        self.x0 = float(x0_enu)
        self.y0 = float(y0_enu)
        self.t0 = float(t0)
        self.mean = np.zeros(2)
        self.amp = 0.0

    def __call__(self, x_N, y_E, t):
        sar = self.sar
        X = float(np.clip(self.x0 + y_E, 0.0, sar.Lx))
        Y = float(np.clip(self.y0 + x_N, 0.0, sar.Ly))
        tt = self.t0 + float(t)
        vx, vy = sar.nonlinear_current_field_reference(X, Y, tt, sar.Lx, sar.Ly)
        dvx, dvy = sar.true_current_mismatch(X, Y, tt, sar.Lx, sar.Ly, sar.truthBiasX, sar.truthBiasY)
        # Return [Vn, Ve] in NED
        return np.array([float(vy + dvy), float(vx + dvx)], dtype=float)


def _run_one(args):
    seed, x0_enu, y0_enu, region_name = args
    if LAB_DIR not in sys.path:
        sys.path.insert(0, LAB_DIR)
    if SAR_DIR not in sys.path:
        sys.path.insert(0, SAR_DIR)
    import studio_engine as se
    import SAR_V6_Bayes_Scaled as sar

    t0_wall = time.time()
    cfg = se.default_config()
    eng = se.Engine(cfg, "usv", seed=seed, pilot_mode="truth", env_on=True)
    # Inject unified SAR_V6 nonlinear current field into USV physics
    eng.W.current_field = SARCurrentField(sar, x0_enu=x0_enu, y0_enu=y0_enu, t0=sar.deploymentDelay)
    eng.W.flow_wrap = None
    eng.W.set_current(True)

    # 140s GNSS-ON calibration warm-up (both agents)
    eng.advance(140.0)
    # 600s simultaneous BOTH GNSS-OFF outage
    eng.set_gnss(False, who="both")

    dt_s = 5
    dur_s = 600
    n_steps = dur_s // dt_s  # 120 steps -> 121 samples (t=0..600)

    def _rec_init():
        return {fk: {"ex": [], "ey": []} for fk in ("coop", "purple", "model", "normal")}

    uav_rec = _rec_init()
    usv_rec = _rec_init()

    def _append_sample():
        # USV (NED -> ENU error: ex = e_East, ey = e_North)
        pu = eng.true_ned()
        for fk, kf in (("coop", eng.W.kfo), ("purple", eng.W.kfc), ("model", eng.W.kfm), ("normal", eng.W.kf)):
            usv_rec[fk]["ex"].append(round(float(kf.x[1] - pu[1]), 4))
            usv_rec[fk]["ey"].append(round(float(kf.x[0] - pu[0]), 4))
        # UAV partner
        pq = eng.partner.true_ned()
        for fk, kf in (("coop", eng.partner.W.kfo), ("purple", eng.partner.W.kfc), ("model", eng.partner.W.kfm), ("normal", eng.partner.W.kf)):
            uav_rec[fk]["ex"].append(round(float(kf.x[1] - pq[1]), 4))
            uav_rec[fk]["ey"].append(round(float(kf.x[0] - pq[0]), 4))

    _append_sample()
    for _ in range(n_steps):
        eng.advance(float(dt_s))
        _append_sample()

    # Summary RMSE for logging
    usv_coop_rmse = float(np.sqrt(np.mean(np.square(usv_rec["coop"]["ex"]) + np.square(usv_rec["coop"]["ey"]))))
    uav_coop_rmse = float(np.sqrt(np.mean(np.square(uav_rec["coop"]["ex"]) + np.square(uav_rec["coop"]["ey"]))))
    usv_mod_rmse = float(np.sqrt(np.mean(np.square(usv_rec["model"]["ex"]) + np.square(usv_rec["model"]["ey"]))))
    print(f"  Seed {seed} ({region_name}): USV_coop_RMSE={usv_coop_rmse:.1f}m, USV_model_RMSE={usv_mod_rmse:.1f}m, UAV_coop_RMSE={uav_coop_rmse:.1f}m ({time.time()-t0_wall:.1f}s)", flush=True)

    return {
        "seed": seed,
        "region": region_name,
        "x0_enu": x0_enu,
        "y0_enu": y0_enu,
        "dt_s": dt_s,
        "dur_s": dur_s,
        "uav": uav_rec,
        "usv": usv_rec,
    }


def main():
    t0 = time.time()
    print("Generating 6 unified SAR_V6-current 600s GNSS-outage trajectories (2 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        trajs = list(ex.map(_run_one, REGIONS))

    out = {
        "meta": {
            "description": "6 real 6-DOF UAV + 3-DOF USV 600s simultaneous GNSS-outage trajectories using the unified SAR_V6_Bayes_Scaled nonlinear ocean current field + true_current_mismatch.",
            "current_model": "SAR_V6_Bayes_Scaled.nonlinear_current_field_reference + true_current_mismatch",
            "t0_s": 1500.0,
            "warmup_s": 140.0,
            "outage_s": 600.0,
            "dt_s": 5.0,
            "n_trajectories": len(trajs),
            "wall_time_s": round(time.time() - t0, 1),
        },
        "trajectories": trajs,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f)
    print(f"Saved unified bank to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
