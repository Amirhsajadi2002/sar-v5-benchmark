"""
model_tuning.py -- Two side studies for the report.

T1  Drone: how large must the model uncertainty q_model_acc be so that the model-based
    filter stays honest (error inside its 2DRMS) when the model is 10-20 % wrong?
T2  Boat with the water current on: does a weaker model aid (larger r_vel) save the
    model-based filter? (It should not: the error is a bias, not noise.)

Run:  python model_tuning.py   -> model_tuning.json
"""
import json
from multiprocessing import Pool

import numpy as np
import model_world as _mw; _mw.ModelWorld.LEGACY = True     # this old script tests the OLD model filters

from model_nav import ModelAidSettings
from model_world import run_pair, outage_numbers


def t1(args):
    q, eps, seed = args
    aid = ModelAidSettings("quad"); aid.q_model_acc = np.array([q, q, q])
    w = run_pair(seed=seed, vehicle="quad", current_on=False, model_error=eps, t_end=540, outage=(200, 300), aid=aid)
    o = outage_numbers(w, 200, 300)
    return dict(exp="T1", q=q, eps=eps, seed=seed, e120=o[120]["model"], e300=o[300]["model"],
                n120=o[120]["normal"], inside=o["inside_model"], rmse_on=None)


def t2(args):
    r, seed = args
    aid = ModelAidSettings("usv"); aid.r_vel = r
    w = run_pair(seed=seed, vehicle="usv", current_on=True, model_error=0.1, t_end=450, outage=(300, 120), aid=aid)
    o = outage_numbers(w, 300, 120, marks=(120,))
    h, hm, errm = w.errors_model(); _, errn = w.errors()
    t = h["t"][:len(errm)]; k = (t > 60) & (t <= 300)
    return dict(exp="T2", r=r, seed=seed, e120=o[120]["model"], n120=o[120]["normal"], inside=o["inside_model"],
                rmse_on=float(np.sqrt(np.mean(errm[k] ** 2))))


if __name__ == "__main__":
    j1 = [(q, e, s) for q in (0.3, 0.6) for e in (0.0, 0.1, 0.2) for s in range(1, 7)]
    j2 = [(r, s) for r in (0.15, 0.5) for s in range(1, 4)]
    with Pool(2) as p:
        out = p.map(t1, j1, chunksize=1) + p.map(t2, j2, chunksize=1)
    json.dump(out, open("model_tuning.json", "w"), indent=1, default=float)
    print("done")
