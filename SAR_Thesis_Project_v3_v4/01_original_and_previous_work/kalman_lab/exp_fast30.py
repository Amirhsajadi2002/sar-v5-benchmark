"""30-seed outage test, fast form: ONE run with a 600-s outage per seed; the errors at 200 / 400 / 600 s are the
same numbers the Experiments tab gives for 200 / 400 / 600-s outages (identical runs up to that moment)."""
import sys, csv, time, copy
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def job(a):
    vehicle, lost, seed = a
    import studio_engine as se
    t0 = 240.0 if vehicle == "usv" else 140.0
    E = se.Engine(se.default_config(), vehicle, seed=seed, pilot_mode="truth", env_on=True, steer="normal")
    E.move(t0); E.start_outage(600.0, lost); E.move(600.0)
    W = E.W; h = W.hist.arrays(); rows = []
    srcs = dict(normal=h, model=W.hm.arrays(), current=W.hc.arrays(), coop=W.ho.arrays())
    for dur in (200.0, 400.0, 600.0):
        for m, hh in srcs.items():
            n = len(hh["t"]); t = h["t"][:n]
            ok = np.flatnonzero((t > t0) & (t <= t0 + dur + 1e-6) & (h["gnss"][:n] < 0.5))
            j = ok[-1]
            err = float(np.hypot(hh["eN"][j] - h["pN"][j], hh["eE"][j] - h["pE"][j]))
            r2 = float(2 * np.hypot(hh["sN"][j], hh["sE"][j]))
            rows.append(dict(method=m, dur=dur, seed=seed, end_err=err, end_2drms=r2, inside=float(err <= r2)))
    return rows

if __name__ == "__main__":
    vehicle, lost, out = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = list(range(1, int(sys.argv[4]) + 1)) if len(sys.argv) > 4 else list(range(1, 31))
    rows = []; t0 = time.time()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for k, r in enumerate(ex.map(job, [(vehicle, lost, s) for s in seeds])):
            rows += r; print(k + 1, "%.0f s" % (time.time() - t0), flush=True)
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
