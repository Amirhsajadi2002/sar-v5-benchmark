"""
flow_change_test.py -- two tests of the current / wind options of model lab 2 (architecture A).
    python flow_change_test.py [out.csv]

1. The current (boat) / wind (drone) CHANGES at the moment the GNSS is lost, suddenly or slowly over the whole
   120 s outage. The purple filter keeps the value it learned before: how much does its position error grow?
2. Drone: the default gust model (Gauss-Markov) against the Dryden model.
Per run: error of each filter at the END of the 120 s outage, the largest error, and the share of the outage
during which the purple error stayed inside its own 2DRMS ("honest").
"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from m2_world import run_case, FILTERS

DUR = 120.0
T0 = {"usv": 400.0, "quad": 300.0}
CASES = []
for seed in (1, 2, 3):
    CASES.append(("usv", "markov", 0.0, 0.0, seed))
    for frac in (1 / 6, 1 / 3, 2 / 3):                 # 0.05, 0.10, 0.20 m/s with the 0.3 m/s mean current
        for ramp in (0.0, DUR):
            CASES.append(("usv", "markov", frac, ramp, seed))
    for ramp in (0.0, DUR):
        CASES.append(("quad", "markov", 1 / 3, ramp, seed))   # about 1.3 m/s of the 3.8 m/s wind at 50 m
for seed in (1, 2, 3, 4, 5):
    CASES.append(("quad", "markov", 0.0, 0.0, seed))
    CASES.append(("quad", "dryden", 0.0, 0.0, seed))


def job(c):
    veh, gust, frac, ramp, seed = c
    w = run_case(veh, "A", True, "Off", 0.10, seed=seed, t_out=T0[veh], dur=DUR, t_after=0.0,
                 gust=gust, flow_step=frac, flow_step_delay=0.0, flow_step_ramp=ramp)
    a = w.arrays()
    off = a["gnss"] < 0.5
    row = dict(vehicle=veh, gust=gust, frac=round(frac, 3), ramp=ramp, seed=seed,
               step_ms=float(np.hypot(*w.field.delta)) if hasattr(w.field, "delta") else 0.0)
    for k in FILTERS:
        e = a[f"{k}_err"][off]
        row[f"{k}_end"], row[f"{k}_max"] = float(e[-1]), float(e.max())
    row["purple_in"] = float(np.mean(a["purple_err"][off] < a["purple_s2d"][off]) * 100)
    return row


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "flow_change_results.csv"
    rows = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, CASES):
            rows.append(r)
            print(r["vehicle"], r["gust"], r["frac"], r["ramp"], r["seed"],
                  " ".join(f"{k[0]}={r[k + '_end']:.1f}" for k in FILTERS), flush=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print("\nMEAN over seeds: error at the end of the 120 s outage [m] (largest error), purple honesty")
    keys = sorted({(r["vehicle"], r["gust"], r["frac"], r["ramp"]) for r in rows})
    for key in keys:
        rr = [r for r in rows if (r["vehicle"], r["gust"], r["frac"], r["ramp"]) == key]
        print(f"{key[0]:4s} {key[1]:6s} change {np.mean([r['step_ms'] for r in rr]):.2f} m/s "
              f"{'sudden' if key[3] == 0 else 'slow  '} n={len(rr)} | " +
              " | ".join(f"{k} {np.mean([r[k + '_end'] for r in rr]):6.1f} ({np.mean([r[k + '_max'] for r in rr]):6.1f})"
                         for k in FILTERS) + f" | honest {np.mean([r['purple_in'] for r in rr]):3.0f}%")
