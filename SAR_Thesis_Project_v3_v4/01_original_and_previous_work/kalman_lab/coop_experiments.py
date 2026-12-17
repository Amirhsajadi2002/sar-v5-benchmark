"""
coop_experiments.py -- batch runs of model lab 3 (boat + drone + radio range).
    python coop_experiments.py [out.csv] [seeds] [durations]
    e.g.  python coop_experiments.py coop_results.csv 1,2,3 120,300

Every run: both agents with GNSS for T0 s (filters learn), then a GNSS outage of the drone only, the boat
only, or both. Recorded per agent and filter (normal, purple alone, coop): error at the end of the outage,
largest error, and honesty (share of the outage time with the error inside the filter's own 2DRMS).
Also one control run per seed with the radio range switched OFF: coop must then equal purple exactly.
"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from coop_world import CoopWorld, COOP
from coop_filters import CoopSettings

T0 = 300.0
FILT = ("normal", "purple", COOP)


def job(c):
    who, dur, seed, range_on = c
    cs = CoopSettings()
    cs.range_on = range_on
    w = CoopWorld(seed=seed, ccfg=cs)
    w.advance(T0)
    w.start_timed_outage(who, dur)
    w.advance(dur - 1.0)                      # radio steps are 1 s: stop 1 s before the GNSS returns
    row = dict(outage=who, dur=dur, seed=seed, range_on=int(range_on))
    for ag in ("usv", "quad"):
        a = w.arrays(ag)
        sel = (a["t"] > T0) & (a["t"] <= T0 + dur - 0.5)       # only the outage window
        for k in FILT:
            e, s = a[f"{k}_err"][sel], a[f"{k}_s2d"][sel]
            name = "coop" if k == COOP else k
            row[f"{ag}_{name}_end"] = float(e[-1])
            row[f"{ag}_{name}_max"] = float(e.max())
            row[f"{ag}_{name}_in"] = float(np.mean(e < s) * 100)
    row["dist_end"] = float(w.rlog["true"][-1])
    return row


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "coop_results.csv"
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "1,2,3").split(",")]
    durs = [float(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "120,300").split(",")]
    cases = [(who, d, s, True) for who in ("quad", "usv", "both") for d in durs for s in seeds]
    cases += [("quad", durs[-1], s, False) for s in seeds]
    rows = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, cases):
            rows.append(r)
            print(r["outage"], r["dur"], r["seed"], "range" if r["range_on"] else "NO RANGE",
                  " | ".join(f"{ag} " + " ".join(f"{k[0]}={r[f'{ag}_{k}_end']:.1f}" for k in ("normal", "purple", "coop"))
                             for ag in ("usv", "quad")), flush=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print("\nMEAN over seeds: error at the end of the outage [m] (honesty %)")
    for key in sorted({(r["outage"], r["dur"], r["range_on"]) for r in rows}):
        rr = [r for r in rows if (r["outage"], r["dur"], r["range_on"]) == key]
        print(f"outage {key[0]:4s} {key[1]:5.0f} s {'range' if key[2] else 'NO RANGE'} n={len(rr)} | " + " | ".join(
            f"{ag}: " + " ".join(f"{k} {np.mean([r[f'{ag}_{k}_end'] for r in rr]):6.1f} ({np.mean([r[f'{ag}_{k}_in'] for r in rr]):3.0f}%)"
                                 for k in ("normal", "purple", "coop")) for ag in ("usv", "quad")))
