"""
ekf_eskf_compare.py -- EKF and ESKF on the same sensor data, for the boat and for the drone.

Accuracy: model_world.ModelWorld with second="alt": the EKF and the ESKF run side by side and see
          exactly the same sensor samples. The pilot steers with the TRUE state, so the true path is
          the same for both. One GNSS outage of 120 s; current/wind off and on; several seeds.
Cost:     the sensor samples of one run are recorded and fed again to each filter alone (3 repeats);
          time per IMU step for the prediction and for the corrections.

Run:  python ekf_eskf_compare.py [n_seeds]    -> ekf_eskf_results.json
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from model_world import run_pair, outage_numbers
from nav_filter import FILTER_CLASSES, FilterSettings, QuadFilterSettings
from filter_world import FilterWorld

T0 = {"usv": 300.0, "quad": 200.0}
DUR = 120.0


def nees_2d(h, eN, eE, sN, sE, sNE):
    dN, dE = eN - h["pN"][:len(eN)], eE - h["pE"][:len(eE)]
    det = sN ** 2 * sE ** 2 - sNE ** 2
    return (sE ** 2 * dN ** 2 - 2 * sNE * dN * dE + sN ** 2 * dE ** 2) / det


def accuracy(args):
    veh, env, seed = args
    t0 = T0[veh]
    w = run_pair(seed=seed, vehicle=veh, second="alt", filter_type="ekf", pilot_mode="truth", current_on=env,
                 t_end=t0 + DUR + 30, outage=(t0, DUR))
    o = outage_numbers(w, t0, DUR, marks=(30, 60, 120))
    h, hm, errm = w.errors_model()
    _, err = w.errors()
    n = len(errm); t = h["t"][:n]; err = err[:n]
    on = (t > 60) & (t <= t0)
    after = t > 30
    ne = nees_2d(h, h["eN"][:n], h["eE"][:n], h["sN"][:n], h["sE"][:n], h["sNE"][:n])
    ns = nees_2d(h, hm["eN"][:n], hm["eE"][:n], hm["sN"][:n], hm["sE"][:n], hm["sNE"][:n])
    yaw_e = np.angle(np.exp(1j * (h["epsi"][:n] - h["psi"][:n])))
    yaw_s = np.angle(np.exp(1j * (hm["epsi"][:n] - h["psi"][:n])))
    diff = np.hypot(h["eN"][:n] - hm["eN"][:n], h["eE"][:n] - hm["eE"][:n])
    # error curve during the outage (for the figure), every 1 s
    m = (t >= t0 - 20) & (t <= t0 + DUR + 20)
    return dict(vehicle=veh, env=env, seed=seed,
                ekf={k: o[k]["normal"] for k in (30, 60, 120)}, eskf={k: o[k]["model"] for k in (30, 60, 120)},
                max_ekf=o["max_normal"], max_eskf=o["max_model"],
                inside_ekf=o["inside_normal"], inside_eskf=o["inside_model"],
                rmse_on_ekf=float(np.sqrt(np.mean(err[on] ** 2))), rmse_on_eskf=float(np.sqrt(np.mean(errm[on] ** 2))),
                nees_ekf=float(np.mean(ne[after])), nees_eskf=float(np.mean(ns[after])),
                yaw_rms_ekf=float(np.degrees(np.sqrt(np.mean(yaw_e[after] ** 2)))),
                yaw_rms_eskf=float(np.degrees(np.sqrt(np.mean(yaw_s[after] ** 2)))),
                max_diff=float(diff[after].max()),
                curve_t=(t[m][::10] - t0).tolist(), curve_ekf=err[m][::10].tolist(), curve_eskf=errm[m][::10].tolist())


class Recorder:
    """Records every call the world makes to its filter, to replay them later on another filter."""

    def __init__(self, kf):
        self.kf, self.calls = kf, []
        for name in ("initialize", "predict", "update_gnss", "update_mag", "update_baro"):
            if hasattr(kf, name):
                setattr(self, name, self._wrap(name))

    def _wrap(self, name):
        f = getattr(self.kf, name)

        def g(*a):
            self.calls.append((name, [np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in a]))
            return f(*a)
        return g

    def __getattr__(self, k):
        return getattr(self.kf, k)


def cost(veh, t_end=180.0, repeats=7):
    """Time of the same recorded calls on each filter. The two forms are run in turn (EKF, ESKF, EKF, ...)
    and the FASTEST repeat is kept, the usual way to measure time on a busy computer."""
    w = FilterWorld(seed=1, vehicle=veh, pilot_mode="truth", current_on=False, filter_type="ekf")
    rec = Recorder(w.kf)
    w.kf = rec
    w.advance(t_end)
    calls = rec.calls
    best = {f: dict(tp=np.inf, tu=np.inf) for f in ("ekf", "eskf")}
    info = {}
    for _ in range(repeats):
        for form in ("ekf", "eskf"):
            cls = FILTER_CLASSES[(veh, form)]
            kf = cls(FilterSettings() if veh == "usv" else QuadFilterSettings())
            tp = tu = 0.0
            n_p = n_u = 0
            for name, a in calls:
                c0 = time.perf_counter()
                getattr(kf, name)(*a)
                dt = time.perf_counter() - c0
                if name == "predict":
                    tp += dt; n_p += 1
                elif name != "initialize":
                    tu += dt; n_u += 1
            best[form]["tp"] = min(best[form]["tp"], tp)
            best[form]["tu"] = min(best[form]["tu"], tu)
            info[form] = (cls.__name__, kf.nx, n_p, n_u,
                          kf.p.tolist() if veh == "quad" else kf.x[:2].tolist())
    out = {}
    for form in ("ekf", "eskf"):
        name, nx, n_p, n_u, pos = info[form]
        tp, tu = best[form]["tp"], best[form]["tu"]
        out[form] = dict(cls=name, nx=nx, predict_us=1e6 * tp / n_p, update_us=1e6 * tu / max(n_u, 1),
                         per_step_us=1e6 * (tp + tu) / n_p, n_updates_per_step=n_u / n_p,
                         P_numbers=nx * nx, final_pos=pos)
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "cost":          # only the timing part again
        R = json.load(open("ekf_eskf_results.json"))
        R["cost"] = {v: cost(v) for v in ("usv", "quad")}
        print(json.dumps(R["cost"], indent=1))
        json.dump(R, open("ekf_eskf_results.json", "w"), indent=1, default=float)
        return
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(v, e, s) for v in ("usv", "quad") for e in (False, True) for s in range(1, ns + 1)]
    with Pool(2) as p:
        acc = p.map(accuracy, jobs, chunksize=1)
    print("accuracy done", flush=True)
    cst = {v: cost(v) for v in ("usv", "quad")}
    print(json.dumps(cst, indent=1))
    json.dump(dict(accuracy=acc, cost=cst), open("ekf_eskf_results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
