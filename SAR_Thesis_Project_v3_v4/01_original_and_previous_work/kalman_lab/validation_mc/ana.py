"""Analysis of the Monte Carlo pickles -> mc_results.json (numbers used by the validation report and its figures).
Sets: A = noise-only (same scenario, only the seed changes), B = dispersed scenario, C = Dryden truth-model mismatch."""
import pickle, json, sys, os, glob
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"A": ["A1.pkl", "A2.pkl"], "B": ["B1.pkl"], "C": ["C1.pkl"]}
TIMES = (200, 400, 600)


def load(files):
    res = []
    for f in files:
        p = os.path.join(HERE, f)
        if os.path.exists(p): res += pickle.load(open(p, "rb"))
    seen = {}; [seen.setdefault(r["seed"], r) for r in res]
    return [seen[k] for k in sorted(seen)]


def anees_bounds(N, n=2, a=0.05):
    return float(stats.chi2.ppf(a / 2, N * n) / N), float(stats.chi2.ppf(1 - a / 2, N * n) / N)


def analyse(res):
    N = len(res); out = dict(N=N)
    lo, hi = anees_bounds(N); out["bounds"] = [lo, hi]
    for veh, tag in (("drone", "own"), ("boat", "par")):
        cur = np.array([r["rec"][tag + "_cur"][:599] for r in res])      # N x 599 x 2 (sample i is at t0+i+1 s; 600 s = GNSS back)
        coo = np.array([r["rec"][tag + "_coop"][:599] for r in res])
        d = {}
        for t in TIMES:
            a, b = cur[:, t - 2, 0], coo[:, t - 2, 0]          # last sample before t (t=600: last one without GNSS)
            diff = a - b
            p = float(stats.wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
            d[str(t)] = dict(med_cur=float(np.median(a)), med_coop=float(np.median(b)),
                             rmse_cur=float(np.sqrt(np.mean(a ** 2))), rmse_coop=float(np.sqrt(np.mean(b ** 2))),
                             p95_cur=float(np.percentile(a, 95)), p95_coop=float(np.percentile(b, 95)),
                             wins=int(np.sum(b < a)), worse_max=float(max(0.0, np.max(b - a))),
                             n_worse=int(np.sum(b > a)), p=p,
                             ratio_med=float(np.median(b / a)))
        for nm, arr in (("cur", cur), ("coop", coo)):
            nees = arr[:, :, 1]
            an = nees.mean(axis=0)                                   # ANEES(t) over runs
            d["anees_" + nm] = an.tolist()
            d["anees_" + nm + "_inside"] = float(np.mean((an >= lo) & (an <= hi)))
            d["anees_" + nm + "_above"] = float(np.mean(an > hi))
            d["anees_" + nm + "_below"] = float(np.mean(an < lo))
            d["anees_" + nm + "_tavg"] = float(an.mean())
            d["anees_" + nm + "_end"] = float(an[-1])                                     # 599 s
            rm = nees.mean(axis=1); worst = int(np.argmax(rm))                             # per-run time-mean NEES
            d["worst_" + nm] = dict(seed=int(res[worst]["seed"]), mean_nees=float(rm[worst]), err_end=float(arr[worst, -1, 0]),
                                    disp=res[worst].get("disp", {}))
            keep = np.arange(len(res)) != worst
            an2 = nees[keep].mean(axis=0); lo2, hi2 = anees_bounds(int(keep.sum()))
            d["anees_" + nm + "_tavg_wo_worst"] = float(an2.mean())
            d["anees_" + nm + "_above_wo_worst"] = float(np.mean(an2 > hi2))
            d["runmean_" + nm] = rm.tolist()
            d["nees_" + nm + "_end_frac_gt_chi2_95"] = float(np.mean(nees[:, -1] > stats.chi2.ppf(0.95, 2)))
            d["nees_" + nm + "_median_all"] = float(np.median(nees))   # chi2(2) median = 1.386
            d["nees_" + nm + "_frac_gt_chi2_95"] = float(np.mean(nees > stats.chi2.ppf(0.95, 2)))   # expected 0.05
            d["rmse_" + nm + "_t"] = np.sqrt((arr[:, :, 0] ** 2).mean(axis=0)).tolist()
            d["med_" + nm + "_t"] = np.median(arr[:, :, 0], axis=0).tolist()
        out[veh] = d
    # same-run relation: boat coop error vs drone gain (600 s)
    dc = np.array([r["rec"]["own_cur"][598, 0] for r in res]); do = np.array([r["rec"]["own_coop"][598, 0] for r in res])
    bo = np.array([r["rec"]["par_coop"][598, 0] for r in res]); bc = np.array([r["rec"]["par_cur"][598, 0] for r in res])
    rho, p = stats.spearmanr(bo, do / dc); out["sp_boatcoop_droneratio"] = [float(rho), float(p)]
    rho, p = stats.spearmanr(bc, do / dc); out["sp_boatcur_droneratio"] = [float(rho), float(p)]
    out["dist_med"] = float(np.median([np.median(r["dist"]) for r in res]))
    if res[0].get("disp"):
        ws = np.array([r["disp"]["wind_speed"] for r in res]); cs = np.array([r["disp"]["cur_speed"] for r in res])
        for k, v in (("wind", ws), ("cur", cs)):
            rho, p = stats.spearmanr(v, dc); out["sp_%s_dronecur" % k] = [float(rho), float(p)]
            rho, p = stats.spearmanr(v, do / dc); out["sp_%s_droneratio" % k] = [float(rho), float(p)]
            rho, p = stats.spearmanr(v, bc); out["sp_%s_boatcur" % k] = [float(rho), float(p)]
            for nm in ("cur", "coop"):
                rho, p = stats.spearmanr(v, out["drone"]["runmean_" + nm]); out["sp_%s_dronenees_%s" % (k, nm)] = [float(rho), float(p)]
    # 2DRMS check from the engine histories (drone, coop and current)
    for m in ("current", "coop"):
        out["inside2drms_" + m] = {str(int(dur)): int(sum(r["ends"][(m, dur)][0] <= r["ends"][(m, dur)][1] for r in res))
                                   for dur in (200.0, 400.0, 600.0)}
    return out


if __name__ == "__main__":
    J = {}
    for k, files in SETS.items():
        res = load(files)
        if res: J[k] = analyse(res); print(k, J[k]["N"], "runs")
    # paired comparison C (Dryden truth) vs A (Gauss-Markov truth) on the same seeds
    if "A" in J and "C" in J:
        a = {r["seed"]: r for r in load(SETS["A"])}; c = load(SETS["C"]); cmp = {}
        for veh, tag in (("drone", "own"), ("boat", "par")):
            for nm in ("cur", "coop"):
                xa = np.array([a[r["seed"]]["rec"][tag + "_" + nm][598, 0] for r in c]); xc = np.array([r["rec"][tag + "_" + nm][598, 0] for r in c])
                cmp[veh + "_" + nm] = dict(med_A=float(np.median(xa)), med_C=float(np.median(xc)), p=float(stats.wilcoxon(xa, xc).pvalue) if np.any(xa != xc) else 1.0)
        J["CvsA"] = cmp; print("C vs A same seeds (600 s):", {k: (round(v["med_A"], 1), round(v["med_C"], 1), "%.2g" % v["p"]) for k, v in cmp.items()})
    json.dump(J, open(os.path.join(HERE, "mc_results.json"), "w"))
    for k, v in J.items():
        if k == "CvsA": continue
        print("==", k, "N", v["N"], "bounds %.2f-%.2f" % tuple(v["bounds"]), "dist %.0f" % v["dist_med"])
        for veh in ("drone", "boat"):
            d = v[veh]
            for t in TIMES:
                x = d[str(t)]
                print("  %s %d: med %.1f->%.1f rmse %.1f->%.1f wins %d/%d worse_max %.1f p=%.2g" % (
                    veh, t, x["med_cur"], x["med_coop"], x["rmse_cur"], x["rmse_coop"], x["wins"], v["N"], x["worse_max"], x["p"]))
            for nm in ("cur", "coop"):
                print("  %s %s ANEES tavg %.2f inside %.2f above %.2f below %.2f | NEES med %.2f frac>chi95 %.3f" % (
                    veh, nm, d["anees_%s_tavg" % nm], d["anees_%s_inside" % nm], d["anees_%s_above" % nm],
                    d["anees_%s_below" % nm], d["nees_%s_median_all" % nm], d["nees_%s_frac_gt_chi2_95" % nm]))
        print("  spearman boat coop vs drone ratio", v["sp_boatcoop_droneratio"], "boat cur", v["sp_boatcur_droneratio"])
        print("  inside 2DRMS", v["inside2drms_current"], v["inside2drms_coop"])
        for kk in [x for x in v if x.startswith("sp_wind") or x.startswith("sp_cur")]: print("  ", kk, v[kk])
