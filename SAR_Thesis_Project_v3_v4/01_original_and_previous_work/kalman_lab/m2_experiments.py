"""
m2_experiments.py -- batch runs of the second model lab (used for the report).
    python m2_experiments.py [out.csv]

Every run: GNSS for t0 seconds (filters learn), then a 120 s GNSS outage.
Recorded per filter: horizontal error at 30, 60 and 120 s into the outage, the largest error,
honesty (share of outage time inside the filter's own 2DRMS), and the current / wind error at the start.
Cases
    main      : model error 10 %, seeds 1-5, boat and drone, architecture A and B, current / wind off and on
    perfect   : model error 0 %, seeds 1-3 (what the method can do with a perfect model)
    waves     : boat, current on, Low and Medium waves, seeds 1-3
Seed 1 of the main case also stores the full time series (runs/*.npz) for the figures.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

from m2_world import run_case, FILTERS
from m2_filters import M2Settings

DUR = 120.0
T0 = {"usv": 400.0, "quad": 300.0}
CASES = []
for veh in ("usv", "quad"):
    for arch in ("A", "B"):
        for flow in (0, 1):
            for seed in (1, 2, 3, 4, 5):
                CASES.append((veh, arch, flow, "Off", 0.10, seed))
            for seed in (1, 2, 3):
                CASES.append((veh, arch, flow, "Off", 0.0, seed))
for arch in ("A", "B"):
    for sea in ("Low", "Medium"):
        for seed in (1, 2, 3):
            CASES.append(("usv", arch, 1, sea, 0.10, seed))


def job(c):
    veh, arch, flow, sea, eps, seed = c
    cfg = M2Settings(veh)
    t0 = T0[veh]
    w = run_case(veh, arch, bool(flow), sea, eps, seed=seed, t_out=t0, dur=DUR, t_after=0.0, cfg=cfg)
    a = w.arrays()
    off = a["gnss"] < 0.5
    t_off = a["t"][off] - a["t"][off][0]
    row = dict(vehicle=veh, arch=arch, flow=flow, sea=sea, eps=eps, seed=seed, t0=t0)
    for k in FILTERS:
        e, s = a[f"{k}_err"][off], a[f"{k}_s2d"][off]
        for tt in (30, 60, 120):
            row[f"{k}_e{tt}"] = float(np.interp(tt, t_off, e))
        row[f"{k}_max"] = float(e.max())
        row[f"{k}_in"] = float(np.mean(e < s) * 100)
    i0 = np.flatnonzero(off)[0]
    row["flow_err"] = float(np.hypot(a["purple_fN"][i0] - a["flowN"][i0], a["purple_fE"][i0] - a["flowE"][i0]))
    row["flow_true"] = float(np.hypot(a["flowN"][i0], a["flowE"][i0]))
    if seed == 1 and sea == "Off":
        os.makedirs("runs", exist_ok=True)
        np.savez_compressed(f"runs/{veh}_{arch}_f{flow}_e{int(eps * 100)}.npz", **a)
    return row


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "m2_results.csv"
    only = sys.argv[2] if len(sys.argv) > 2 else None          # e.g. "quad": run one vehicle only
    if only and only != "all":
        CASES = [c for c in CASES if c[0] == only]
    if len(sys.argv) > 3 and sys.argv[3] != "all":                                     # e.g. 0.1: only runs with this model error
        CASES = [c for c in CASES if abs(c[4] - float(sys.argv[3])) < 1e-9]
    if len(sys.argv) > 4:                                     # e.g. B: only this architecture
        CASES = [c for c in CASES if c[1] == sys.argv[4]]
    rows = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, CASES):
            rows.append(r)
            print(r["vehicle"], r["arch"], r["flow"], r["sea"], r["eps"], r["seed"],
                  " ".join(f"{k[0]}={r[k + '_max']:.1f}" for k in FILTERS), flush=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print("\nMEAN (max error in the 120 s outage [m], honesty %)")
    keys = sorted({(r["vehicle"], r["arch"], r["flow"], r["sea"], r["eps"]) for r in rows})
    for key in keys:
        rr = [r for r in rows if (r["vehicle"], r["arch"], r["flow"], r["sea"], r["eps"]) == key]
        print(f"{key[0]:4s} {key[1]} flow={key[2]} sea={key[3]:6s} eps={key[4]:.2f} n={len(rr)} | " +
              " | ".join(f"{k} {np.mean([r[k + '_max'] for r in rr]):6.1f} ({np.mean([r[k + '_in'] for r in rr]):3.0f}%)"
                         for k in FILTERS) + f" | flow err {np.mean([r['flow_err'] for r in rr]):.2f}")
