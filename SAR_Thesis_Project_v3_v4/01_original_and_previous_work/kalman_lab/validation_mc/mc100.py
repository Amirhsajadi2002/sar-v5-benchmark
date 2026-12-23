"""100-run Monte Carlo of the studio (version 14), with per-second error and NEES of BOTH vehicles.
mode "noise": only the random seed changes (sensor noise, sensor biases, gust realisation, model-error signs).
mode "dryden": truth gusts from the Dryden model, filter unchanged (sensitivity to model mismatch).
mode "disp" : in addition, the environment and the outage time are dispersed per run (scenario Monte Carlo):
              wind speed U(1,6) m/s from U(0,360) deg, current speed U(0.1,0.5) m/s towards U(0,360) deg,
              outage start = base + U(0,200) s."""
import sys, os, time, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # the code folder
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def job(a):
    mode, vehicle, lost, seed = a
    import studio_engine as se
    cfg = se.default_config()
    t0 = 240.0 if vehicle == "usv" else 140.0
    disp = {}
    if mode == "disp":
        r = np.random.default_rng(100000 + seed)
        disp = dict(wind_speed=r.uniform(1, 6), wind_from=r.uniform(0, 360), cur_speed=r.uniform(0.1, 0.5),
                    cur_to=r.uniform(0, 360), dt0=r.uniform(0, 200))
        cfg["wind"]["speed"], cfg["wind"]["dirFrom"] = disp["wind_speed"], disp["wind_from"]
        cfg["current"]["speed"], cfg["current"]["dirTo"] = disp["cur_speed"], disp["cur_to"]
        t0 += disp["dt0"]
    if mode == "dryden":                     # truth-model mismatch: true gusts from the Dryden spectrum (MIL-F-8785C),
        cfg["wind"]["dryden"] = 1            # the filter keeps its Gauss-Markov gust model (15 %, 10 s)
    E = se.Engine(cfg, vehicle, seed=seed, pilot_mode="truth", env_on=True, steer="normal")
    E.move(t0); E.start_outage(600.0, lost)
    rec = {k: np.zeros((600, 2)) for k in ("own_cur", "own_coop", "par_cur", "par_coop")}   # [:,0]=err, [:,1]=NEES
    d = np.zeros(600)
    for i in range(600):
        E.move(1.0)
        po = E.true_ned()[:2]; pp = E.partner.true_ned()[:2]; d[i] = np.hypot(*(po - pp))
        for tag, eng, tp in (("own", E, po), ("par", E.partner, pp)):
            for nm, k in (("cur", eng.W.kfc), ("coop", eng.W.kfo)):
                e = np.asarray(k.x[0:2], float) - tp
                rec["%s_%s" % (tag, nm)][i] = (np.hypot(*e), float(e @ np.linalg.solve(k.P[0:2, 0:2], e)))
    W = E.W; h = W.hist.arrays(); ends = {}
    for m, hh in dict(normal=h, model=W.hm.arrays(), current=W.hc.arrays(), coop=W.ho.arrays()).items():
        n = len(hh["t"]); t = h["t"][:n]
        for dur in (200.0, 400.0, 600.0):
            ok = np.flatnonzero((t > t0) & (t <= t0 + dur + 1e-6) & (h["gnss"][:n] < 0.5)); j = ok[-1]
            ends[(m, dur)] = (float(np.hypot(hh["eN"][j] - h["pN"][j], hh["eE"][j] - h["pE"][j])),
                              float(2 * np.hypot(hh["sN"][j], hh["sE"][j])))
    return dict(seed=seed, mode=mode, vehicle=vehicle, lost=lost, disp=disp, rec=rec, dist=d, ends=ends)

if __name__ == "__main__":
    mode, vehicle, lost, out = sys.argv[1:5]
    s0, s1 = int(sys.argv[5]), int(sys.argv[6])
    res = []; t0 = time.time()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for k, r in enumerate(ex.map(job, [(mode, vehicle, lost, s) for s in range(s0, s1 + 1)])):
            res.append(r); print(k + 1, "%.0f s" % (time.time() - t0), flush=True)
            if (k + 1) % 10 == 0 or k + 1 == s1 - s0 + 1: pickle.dump(res, open(out, "wb"))
