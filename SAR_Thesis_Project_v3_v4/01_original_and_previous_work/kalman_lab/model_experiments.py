"""
model_experiments.py -- The comparison runs of the report (fixed model + adaptive trust).

E1  The claim of Ko et al. (2019): with a calibrated model and NO wind/current, the model
    limits the drift of the INS for a short time. Vehicle (boat, drone) x model error
    (0, 5, 10, 20 %) x seeds; one GNSS outage of 120 s; the pilot steers with the TRUE state
    (so all filters see exactly the same motion and sensor data).
E2  Current/wind off and on, model error 10 %: normal filter, model-based with FIXED trust
    (adaptive off), model-based with ADAPTIVE trust, model-based + current/wind (adaptive).
E3  Closed loop: each filter steers its own vehicle (current/wind off and on, model error
    10 %, outage 120 s). How far does the TRUE vehicle leave the planned path, how much
    does it jerk when GNSS returns?

Run:   python model_experiments.py [n_seeds] [usv,quad] [out.json]   -> model_results.json
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import model_world as _mw; _mw.ModelWorld.LEGACY = True     # this old script tests the OLD model filters

from model_world import ModelWorld, outage_numbers, gorska_table, gorska_jerk
from model_nav import ModelAidSettings
from filter_world import smoothness

T0 = {"usv": 300.0, "quad": 200.0}
DUR = 120.0
MARKS = (30, 60, 120)


def _errs(w, hist_other, t0, dur):
    """Error numbers of a second/third filter's history (same layout as outage_numbers)."""
    h = w.hist.arrays(); hx = hist_other.arrays()
    n = min(len(h["t"]), len(hx["t"]))
    t = h["t"][:n]
    e = np.hypot(hx["eN"][:n] - h["pN"][:n], hx["eE"][:n] - h["pE"][:n])
    r2 = 2 * np.hypot(hx["sN"][:n], hx["sE"][:n])
    out = (t > t0) & (t <= t0 + dur + 1e-6)
    on = (t > 60) & (t <= t0)
    o = {str(mk): float(e[int(np.flatnonzero(t <= t0 + mk - 1e-6)[-1])]) for mk in MARKS}
    o.update(max=float(e[out].max()), inside=float(np.mean(e[out] <= r2[out])),
             r2_end=float(r2[int(np.flatnonzero(t <= t0 + dur - 1e-6)[-1])]),
             rmse_on=float(np.sqrt(np.mean(e[on] ** 2))))
    return o, hx


def run(veh, env, eps, seed, adaptive=True, third=False, steer="normal", pilot="truth"):
    ad = ModelAidSettings(veh); ad.adaptive = adaptive
    t0 = T0[veh]
    w = ModelWorld(seed=seed, vehicle=veh, steer=steer, pilot_mode=pilot, current_on=env, model_error=eps,
                   aid=ad, third=third)
    w.advance(t0)
    sb_before = w.kfm.model_state()["sb"]
    w.start_timed_outage(DUR)
    w.advance(DUR + 30)
    res = {}
    on = outage_numbers(w, t0, DUR, marks=MARKS)
    h = w.hist.arrays()
    k = (h["t"] > 60) & (h["t"] <= t0)
    e_n = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
    res["normal"] = {**{str(mk): on[mk]["normal"] for mk in MARKS}, "max": on["max_normal"],
                     "inside": on["inside_normal"], "r2_end": on[DUR]["r2_normal"],
                     "rmse_on": float(np.sqrt(np.mean(e_n[k] ** 2)))}
    res["model"], hm = _errs(w, w.hm, t0, DUR)
    res["model"]["sb"] = sb_before
    if third:
        res["current"], hc = _errs(w, w.hc, t0, DUR)
        res["current"]["sb"] = w.kfc.model_state()["sb"]
        j = int(np.flatnonzero(hc["t"] <= t0)[-1])
        res["current"]["flow_err"] = float(np.hypot(hc["fN"][j] - hc["fN_true"][j], hc["fE"][j] - hc["fE_true"][j]))
        res["current"]["flow_true"] = float(np.hypot(hc["fN_true"][j], hc["fE_true"][j]))
    # smoothness after GNSS returns (estimated paths), Gorska & Theotokatos
    a0, a1 = t0 + DUR, t0 + DUR + 30
    res["normal"]["J_est_after"] = gorska_jerk(h["t"], h["eN"], h["eE"], a0, a1)[0]
    res["model"]["J_est_after"] = gorska_jerk(hm["t"], hm["eN"], hm["eE"], a0, a1)[0]
    if third:
        res["current"]["J_est_after"] = gorska_jerk(hc["t"], hc["eN"], hc["eE"], a0, a1)[0]
    sm = smoothness(w, t0, a1)
    jt = gorska_table(w, a0, a1)
    true = dict(xte_max=sm["xte_max"], J_true_after=jt["true"][0])
    return res, true


def e1(a):
    veh, eps, seed = a
    r, _ = run(veh, False, eps, seed)
    return dict(exp="E1", vehicle=veh, eps=eps, seed=seed, res=r)


def e2(a):
    veh, env, adaptive, seed = a
    r, _ = run(veh, env, 0.1, seed, adaptive=adaptive, third=adaptive)
    return dict(exp="E2", vehicle=veh, env=env, adaptive=adaptive, seed=seed, res=r)


def e3(a):
    veh, env, steer, seed = a
    r, true = run(veh, env, 0.1, seed, third=True, steer=steer, pilot="estimate")
    return dict(exp="E3", vehicle=veh, env=env, steer=steer, seed=seed, res=r, true=true)


def main():
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    vehicles = sys.argv[2].split(",") if len(sys.argv) > 2 else ["usv", "quad"]
    outfile = sys.argv[3] if len(sys.argv) > 3 else "model_results.json"
    seeds = range(1, ns + 1)
    jobs = ([(e1, (v, e, s)) for v in vehicles for e in (0.0, 0.05, 0.1, 0.2) for s in seeds] +
            [(e2, (v, env, ad, s)) for v in vehicles for env in (False, True) for ad in (False, True) for s in seeds] +
            [(e3, (v, env, st, s)) for v in vehicles for env in (False, True) for st in ("normal", "model", "current")
             for s in range(1, min(ns, 3) + 1)])
    t = time.time()
    with Pool(4) as p:
        out = p.starmap(_call, jobs, chunksize=1)
    print(f"{len(out)} runs in {time.time() - t:.0f} s", flush=True)
    with open(outfile, "w") as f:
        json.dump(out, f, indent=1, default=float)


def _call(fn, a):
    return fn(a)


if __name__ == "__main__":
    main()
