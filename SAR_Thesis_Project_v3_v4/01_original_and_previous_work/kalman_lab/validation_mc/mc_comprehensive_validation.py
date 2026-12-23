"""mc_comprehensive_validation.py -- Non-destructive comprehensive validation suite (copy & extension of mc100.py).

Leaves mc100.py and all original project files untouched. Implements six literature-backed
simulation validation suites on the wind-scaled v14 cooperative UAV-USV navigation system:
  1. Radio Operating Envelope (sigma_r = 3, 6, 10 m; outlier_p = 1%, 5%; packet loss = 0%, 40%)
  2. Ablation Study (Normal INS -> Model-Only -> Purple Model+Flow -> Coop No-Schmidt -> Full Coop)
  3. Surface Waves Robustness (Pierson-Moskowitz Hs = 0.3 m Low & 0.6 m Medium in truth, calm filter)
  4. Path Geometry / LOS Rotation (Standard Lawnmower vs. Orbiting UAV, Along-LOS vs. Cross-LOS error)
  5. Out-of-Sample Dispersed Scenario Test B (unseen seeds 31+, wind U(1,6) m/s, current U(0.1,0.5) m/s)
  6. Real-Time Computational Cost Benchmark (ms per 100 Hz step & per 1 Hz radio tick)

Usage (default thesis-scale run):
    python3 mc_comprehensive_validation.py --seeds 50 --b-seeds 50 --dur 600 --out comprehensive_val_results.json
"""
import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
from scipy.stats import chi2, wilcoxon

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)


def _patch_deepcopy_safety():
    """Allow copy.deepcopy on CourseYawController without modifying ko_quad.py."""
    import ko_quad
    orig_getattr = ko_quad.CourseYawController.__getattr__

    def _safe_getattr(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if "c" not in self.__dict__:
            raise AttributeError(name)
        return orig_getattr(self, name)

    ko_quad.CourseYawController.__getattr__ = _safe_getattr


def _set_radio_params(E, sigma_r=None, outlier_p=None, loss=None, schmidt=None):
    """Update radio and cooperative filter settings consistently on an existing Engine."""
    targets = [E.radio.ccfg]
    for eng in (E, E.partner):
        for attr in ("ccfg", "coop_cfg"):
            if hasattr(eng.W.kfo, attr):
                targets.append(getattr(eng.W.kfo, attr))
    seen = set()
    for c in targets:
        if id(c) in seen or c is None:
            continue
        seen.add(id(c))
        if sigma_r is not None:
            c.sigma_r = float(sigma_r)
        if outlier_p is not None:
            c.outlier_p = float(outlier_p)
        if loss is not None:
            c.loss = float(loss)
        if schmidt is not None:
            c.range_schmidt = bool(schmidt)
            c.schmidt_all = bool(schmidt)


def _make_orbit_waypoints(center_N, center_E, alt=-50.0, radius=400.0, n_pts=16, laps=6):
    """Create circular orbiting waypoints around (center_N, center_E) to rotate the LOS vector."""
    wps = []
    for _ in range(laps):
        for k in range(n_pts):
            ang = 2.0 * np.pi * k / n_pts
            wps.append([float(center_N + radius * np.cos(ang)),
                        float(center_E + radius * np.sin(ang)),
                        float(alt)])
    return np.asarray(wps, dtype=float)


def _run_outage_and_collect(E, dur_s, record_all_filters=False):
    """Advance Engine E through dur_s seconds of pure outage and collect accuracy/NEES/LOS/CPU stats."""
    dur_i = int(round(dur_s))
    rec = {k: np.zeros((dur_i, 2)) for k in ("drone_cur", "drone_coop", "boat_cur", "boat_coop")}
    los_err = np.zeros((dur_i, 2))   # [along_los, cross_los] for drone_coop
    los_angles = np.zeros(dur_i)
    dist = np.zeros(dur_i)
    in_2drms = {k: np.zeros(dur_i) for k in ("drone_cur", "drone_coop", "boat_cur", "boat_coop")}

    # Instrument 1 Hz cooperative radio update timing without modifying coop_filters.py
    radio_timer = [0.0, 0]
    orig_coop_step = E.W.kfo.coop_step

    def _timed_coop_step(*args, **kwargs):
        t0 = time.perf_counter()
        res = orig_coop_step(*args, **kwargs)
        radio_timer[0] += time.perf_counter() - t0
        radio_timer[1] += 1
        return res

    E.W.kfo.coop_step = _timed_coop_step

    t_wall0 = time.perf_counter()
    c_filt0 = E.W.cpu_filter
    n_filt0 = E.W.n_filter_steps

    try:
        for i in range(dur_i):
            E.move(1.0)
            po = E.true_ned()[:2]
            pp = E.partner.true_ned()[:2]
            dvec = po - pp
            dnorm = float(np.hypot(dvec[0], dvec[1]))
            dist[i] = dnorm
            u_los = dvec / max(dnorm, 1e-6)
            u_perp = np.array([-u_los[1], u_los[0]])
            los_angles[i] = float(np.arctan2(dvec[1], dvec[0]))

            for tag, eng, tp in (("drone", E, po), ("boat", E.partner, pp)):
                for nm, k in (("cur", eng.W.kfc), ("coop", eng.W.kfo)):
                    e = np.asarray(k.x[0:2], float) - tp
                    P2 = np.asarray(k.P[0:2, 0:2], float)
                    err = float(np.hypot(e[0], e[1]))
                    nees = float(e @ np.linalg.solve(P2, e))
                    r2 = float(2.0 * np.sqrt(max(P2[0, 0] + P2[1, 1], 0.0)))
                    key = f"{tag}_{nm}"
                    rec[key][i] = (err, nees)
                    in_2drms[key][i] = float(err <= r2)
                    if key == "drone_coop":
                        los_err[i, 0] = abs(float(e @ u_los))
                        los_err[i, 1] = abs(float(e @ u_perp))
    finally:
        E.W.kfo.coop_step = orig_coop_step

    wall_s = time.perf_counter() - t_wall0
    cpu_filt_ms = 1000.0 * (E.W.cpu_filter - c_filt0) / max(E.W.n_filter_steps - n_filt0, 1)
    cpu_radio_ms = 1000.0 * radio_timer[0] / max(radio_timer[1], 1)

    unwrapped = np.unwrap(los_angles)
    los_sweep_deg = float(np.degrees(np.max(unwrapped) - np.min(unwrapped)))

    out = {
        "end_err": {k: float(rec[k][-1, 0]) for k in rec},
        "rmse": {k: float(np.sqrt(np.mean(rec[k][:, 0] ** 2))) for k in rec},
        "mean_nees": {k: float(np.mean(rec[k][:, 1])) for k in rec},
        "end_nees": {k: float(rec[k][-1, 1]) for k in rec},
        "honest_end": {k: float(in_2drms[k][-1]) for k in in_2drms},
        "honest_frac": {k: float(np.mean(in_2drms[k])) for k in in_2drms},
        "drone_coop_along_los_end": float(los_err[-1, 0]),
        "drone_coop_cross_los_end": float(los_err[-1, 1]),
        "drone_coop_along_los_rms": float(np.sqrt(np.mean(los_err[:, 0] ** 2))),
        "drone_coop_cross_los_rms": float(np.sqrt(np.mean(los_err[:, 1] ** 2))),
        "los_sweep_deg": los_sweep_deg,
        "dist_mean": float(np.mean(dist)),
        "wall_s": float(wall_s),
        "cpu_filt_ms_per_step": float(cpu_filt_ms),
        "cpu_radio_ms_per_tick": float(cpu_radio_ms),
        "radio_ticks": int(radio_timer[1]),
    }

    if record_all_filters:
        po = E.true_ned()[:2]
        pp = E.partner.true_ned()[:2]
        out["all_filters_end_err"] = {
            "drone_normal": float(np.hypot(*(np.asarray(E.W.kf.x[0:2], float) - po))),
            "drone_model": float(np.hypot(*(np.asarray(E.W.kfm.x[0:2], float) - po))),
            "drone_purple": out["end_err"]["drone_cur"],
            "drone_coop": out["end_err"]["drone_coop"],
            "boat_normal": float(np.hypot(*(np.asarray(E.partner.W.kf.x[0:2], float) - pp))),
            "boat_model": float(np.hypot(*(np.asarray(E.partner.W.kfm.x[0:2], float) - pp))),
            "boat_purple": out["end_err"]["boat_cur"],
            "boat_coop": out["end_err"]["boat_coop"],
        }
    return out


def _worker_shared_suites(args):
    """Run Suites 1-4 (Radio, Ablation, Waves, Geometry) for one seed sharing the t=0..140s prefix."""
    seed, dur = args
    _patch_deepcopy_safety()
    import studio_engine as se
    from waves import WaveUSV, WaveField

    cfg = se.default_config()
    E_base = se.Engine(cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="normal")
    E_base.move(140.0)
    # Add +10s buffer so GNSS remains strictly OFF at the final recorded step t = t0 + dur
    E_base.start_outage(float(dur) + 10.0, "both")

    results = {"seed": seed, "dur": dur, "cases": {}}

    # 1. Baseline (also supplies Normal/Model/Purple/FullCoop for Ablation & Runtime)
    E = copy.deepcopy(E_base)
    results["cases"]["baseline"] = _run_outage_and_collect(E, dur, record_all_filters=True)

    # 2. Radio Operating Envelope
    for name, kw in (
        ("radio_sigma6", dict(sigma_r=6.0)),
        ("radio_sigma10", dict(sigma_r=10.0)),
        ("radio_outlier5", dict(outlier_p=0.05)),
        ("radio_loss40", dict(loss=0.40)),
    ):
        E = copy.deepcopy(E_base)
        _set_radio_params(E, **kw)
        results["cases"][name] = _run_outage_and_collect(E, dur)

    # 3. Ablation: Cooperative without Schmidt consider update
    E = copy.deepcopy(E_base)
    _set_radio_params(E, schmidt=False)
    results["cases"]["ablation_no_schmidt"] = _run_outage_and_collect(E, dur)

    # 4. Surface Waves Robustness (Low Hs=0.3 m & Medium Hs=0.6 m in truth, calm filter)
    for name, hs in (("wave_low_0.3m", 0.3), ("wave_med_0.6m", 0.6)):
        E = copy.deepcopy(E_base)
        E.partner.W.usv = WaveUSV(E.partner.W.usv.p, WaveField(hs, seed=seed))
        results["cases"][name] = _run_outage_and_collect(E, dur)

    # 5. Path Geometry: Orbiting UAV around USV to accelerate LOS rotation
    E = copy.deepcopy(E_base)
    boat_pos = E.partner.true_ned()[:2]
    E.W.pilot.wp = _make_orbit_waypoints(boat_pos[0], boat_pos[1], alt=-50.0, radius=400.0)
    E.W.pilot.idx = 0
    results["cases"]["geometry_orbit"] = _run_outage_and_collect(E, dur)

    return results


def _worker_disp_oos(args):
    """Run Suite 5: Out-of-Sample Dispersed Scenario Test B (wind-scaled v14) on unseen seeds."""
    seed, dur = args
    import studio_engine as se

    cfg = se.default_config()
    r = np.random.default_rng(100000 + seed)
    disp = dict(
        wind_speed=float(r.uniform(1.0, 6.0)),
        wind_from=float(r.uniform(0.0, 360.0)),
        cur_speed=float(r.uniform(0.1, 0.5)),
        cur_to=float(r.uniform(0.0, 360.0)),
        dt0=float(r.uniform(0.0, 200.0)),
    )
    cfg["wind"]["speed"] = disp["wind_speed"]
    cfg["wind"]["dirFrom"] = disp["wind_from"]
    cfg["current"]["speed"] = disp["cur_speed"]
    cfg["current"]["dirTo"] = disp["cur_to"]

    t0 = 140.0 + disp["dt0"]
    E = se.Engine(cfg, "quad", seed=seed, pilot_mode="truth", env_on=True, steer="normal")
    E.move(t0)
    # Add +10s buffer so GNSS remains strictly OFF at the final recorded step t = t0 + dur
    E.start_outage(float(dur) + 10.0, "both")
    res = _run_outage_and_collect(E, dur, record_all_filters=True)
    res["seed"] = seed
    res["disp"] = disp
    return res


def _summarize_case(items):
    """Compute robust summary stats (median, mean, p90, ANEES, 95% chi2 bounds, 2DRMS honesty, Wilcoxon)."""
    n = len(items)
    lo = float(chi2.ppf(0.025, 2 * n) / n)
    hi = float(chi2.ppf(0.975, 2 * n) / n)
    out = {"N": n, "anees_bounds_95": [round(lo, 3), round(hi, 3)]}
    for key in ("drone_cur", "drone_coop", "boat_cur", "boat_coop"):
        errs = np.array([it["end_err"][key] for it in items], float)
        rmses = np.array([it["rmse"][key] for it in items], float)
        nees = np.array([it["mean_nees"][key] for it in items], float)
        hon_end = np.array([it["honest_end"][key] for it in items], float)
        hon_frac = np.array([it["honest_frac"][key] for it in items], float)
        out[key] = {
            "end_err_median": float(np.median(errs)),
            "end_err_mean": float(np.mean(errs)),
            "end_err_p90": float(np.percentile(errs, 90)),
            "rmse_median": float(np.median(rmses)),
            "anees": float(np.mean(nees)),
            "honest_end_pct": float(100.0 * np.mean(hon_end)),
            "honest_time_pct": float(100.0 * np.mean(hon_frac)),
        }
    d_cur = np.array([it["end_err"]["drone_cur"] for it in items], float)
    d_coop = np.array([it["end_err"]["drone_coop"] for it in items], float)
    ratio = d_coop / np.maximum(d_cur, 1e-9)
    out["drone_reduction_pct_median"] = float(100.0 * (1.0 - np.median(ratio)))
    out["drone_wins"] = int(np.sum(d_coop < d_cur))
    if n >= 5 and np.any(d_cur != d_coop):
        out["drone_wilcoxon_p"] = float(wilcoxon(d_cur, d_coop).pvalue)
    else:
        out["drone_wilcoxon_p"] = None
    out["along_los_end_median"] = float(np.median([it["drone_coop_along_los_end"] for it in items]))
    out["cross_los_end_median"] = float(np.median([it["drone_coop_cross_los_end"] for it in items]))
    out["los_sweep_deg_mean"] = float(np.mean([it["los_sweep_deg"] for it in items]))
    out["cpu_filt_ms_mean"] = float(np.mean([it["cpu_filt_ms_per_step"] for it in items]))
    out["cpu_radio_ms_mean"] = float(np.mean([it["cpu_radio_ms_per_tick"] for it in items]))
    return out


def main():
    ap = argparse.ArgumentParser(description="Comprehensive Monte Carlo validation suite (non-destructive copy of mc100.py)")
    ap.add_argument("--seeds", type=int, default=50, help="Number of seeds for Suites 1-4 (default: 50)")
    ap.add_argument("--seed-start", type=int, default=1, help="First seed for Suites 1-4 (default: 1)")
    ap.add_argument("--b-seeds", type=int, default=50, help="Number of unseen seeds (31+) for Suite 5 Test B (default: 50)")
    ap.add_argument("--b-start", type=int, default=31, help="First seed for Suite 5 Test B (default: 31)")
    ap.add_argument("--part", choices=("all", "shared", "disp"), default="all", help="Which part to execute")
    ap.add_argument("--dur", type=float, default=600.0, help="Outage duration in seconds (default: 600)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes (default: 2)")
    ap.add_argument("--out", type=str, default="comprehensive_val_results.json", help="Output JSON path")
    args = ap.parse_args()

    t_start = time.time()
    shared_raw = []
    disp_raw = []

    if args.part in ("all", "shared") and args.seeds > 0:
        s_list = list(range(args.seed_start, args.seed_start + args.seeds))
        print(f"[1/2] Running Suites 1-4: seeds {s_list[0]}..{s_list[-1]} x {args.dur:.0f}s outage...", flush=True)
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
            for k, r in enumerate(ex.map(_worker_shared_suites, [(s, args.dur) for s in s_list]), 1):
                shared_raw.append(r)
                print(f"  shared seed {r['seed']} done ({k}/{len(s_list)}) elapsed={time.time()-t_start:.1f}s", flush=True)

    if args.part in ("all", "disp") and args.b_seeds > 0:
        b_list = list(range(args.b_start, args.b_start + args.b_seeds))
        print(f"[2/2] Running Suite 5 (Out-of-Sample Dispersed Test B): seeds {b_list[0]}..{b_list[-1]} x {args.dur:.0f}s...", flush=True)
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
            for k, r in enumerate(ex.map(_worker_disp_oos, [(s, args.dur) for s in b_list]), 1):
                disp_raw.append(r)
                print(f"  disp seed {r['seed']} (wind={r['disp']['wind_speed']:.2f} m/s) done ({k}/{len(b_list)}) elapsed={time.time()-t_start:.1f}s", flush=True)

    case_names = list(shared_raw[0]["cases"].keys()) if shared_raw else []
    summary = {
        "meta": {
            "seeds_shared": len(shared_raw),
            "seeds_disp_oos": len(disp_raw),
            "outage_dur_s": args.dur,
            "total_runs_executed": len(shared_raw) * len(case_names) + len(disp_raw),
            "wall_time_s": round(time.time() - t_start, 1),
        },
        "suites": {cn: _summarize_case([r["cases"][cn] for r in shared_raw]) for cn in case_names},
        "disp_oos": _summarize_case(disp_raw) if disp_raw else {},
        "ablation_all_filters_median": {},
        "raw_shared": shared_raw,
        "raw_disp_oos": disp_raw,
    }

    if shared_raw:
        for fk in shared_raw[0]["cases"]["baseline"]["all_filters_end_err"]:
            summary["ablation_all_filters_median"][fk] = float(
                np.median([r["cases"]["baseline"]["all_filters_end_err"][fk] for r in shared_raw])
            )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved comprehensive validation results to {args.out} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
