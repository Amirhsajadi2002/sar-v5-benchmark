#!/usr/bin/env python3
"""merge_and_analyze_v5.py -- Merge V5 batch CSVs and run paired McNemar, Wilcoxon & Bootstrap CI statistics.

Reports:
  1. Overall Filter x Mode summary table (detection %, penalized time, mean & median UAV nav error,
     ghost clearing, false coverage %, UAV dwells, UAV replans, crashes, and min altitude).
  2. Paired factorial comparisons (exact binomial McNemar on binary detection, Wilcoxon signed-rank on
     penalized time-to-find and UAV navigation error, 95% paired bootstrap CI on navigation error delta,
     median error delta, and the unconfounded full-horizon subset where neither mode terminated early).
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

# Number of bootstrap resamples for 95% paired percentile confidence intervals [DERIVED: standard MC SE < 0.003 at alpha=0.05]
N_BOOTSTRAP_RESAMPLES: int = 5000
BOOTSTRAP_RNG_SEED: int = 0  # [MATH: fixed deterministic seed for reproducible reporting]


def _paired_bootstrap_ci(diff: np.ndarray, n_boot: int = N_BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_RNG_SEED) -> Tuple[float, float]:
    """Return deterministic 95% percentile bootstrap CI [lo, hi] for the paired mean difference."""
    d = np.asarray(diff, dtype=float)
    if d.size == 0:
        return (float("nan"), float("nan"))
    if np.all(np.abs(d) <= 1e-12):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _safe_wilcoxon_p(diff: np.ndarray) -> float:
    d = np.asarray(diff, dtype=float)
    if d.size == 0 or np.all(np.abs(d) <= 1e-9):
        return 1.0
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def _paired_comparison(df: pd.DataFrame, filter_key: str, mode_a: str, mode_b: str, search_min: float) -> str:
    sub = df[df["filter"] == filter_key]
    a = sub[sub["mode"] == mode_a].set_index("seed")
    b = sub[sub["mode"] == mode_b].set_index("seed")
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return f"  [{filter_key:6s}] {mode_a:11s} vs {mode_b:11s} : NO COMMON SEEDS"
    a, b = a.loc[common], b.loc[common]
    fa = a["found"].astype(bool).values
    fb = b["found"].astype(bool).values
    n = len(common)
    n01 = int(np.sum((~fa) & fb))   # B found, A missed
    n10 = int(np.sum(fa & (~fb)))   # A found, B missed
    p_mcn = float(binomtest(n01, n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0

    ta = np.where(fa, a["tfind_min"].fillna(search_min).values, search_min)
    tb = np.where(fb, b["tfind_min"].fillna(search_min).values, search_min)
    p_wt = _safe_wilcoxon_p(tb - ta)

    ea = a["mean_uav_nav_err_m"].to_numpy(dtype=float)
    eb = b["mean_uav_nav_err_m"].to_numpy(dtype=float)
    de = eb - ea
    p_we = _safe_wilcoxon_p(de)
    ci_lo, ci_hi = _paired_bootstrap_ci(de)
    med_de = float(np.median(de))

    # Unconfounded full-horizon subset (neither mode terminated early upon detection)
    nf = (~fa) & (~fb)
    n_nf = int(np.sum(nf))
    if n_nf > 0:
        ea_nf = ea[nf]
        eb_nf = eb[nf]
        de_nf = eb_nf - ea_nf
        p_we_nf = _safe_wilcoxon_p(de_nf)
        ci_nf_lo, ci_nf_hi = _paired_bootstrap_ci(de_nf)
        nf_str = (
            f"Full{search_min:.0f}m(N={n_nf:2d}): Err {ea_nf.mean():5.1f}->{eb_nf.mean():5.1f}m "
            f"(Med {np.median(ea_nf):5.1f}->{np.median(eb_nf):5.1f}m, CI95[{ci_nf_lo:+5.1f},{ci_nf_hi:+5.1f}], p={p_we_nf:.4f})"
        )
    else:
        nf_str = f"Full{search_min:.0f}m(N= 0): N/A"

    ga = float(a["ghost_cleared_mass"].mean())
    gb = float(b["ghost_cleared_mass"].mean())
    rpl_a = float(a["replan_count_uav"].mean()) if "replan_count_uav" in a.columns else float("nan")
    rpl_b = float(b["replan_count_uav"].mean()) if "replan_count_uav" in b.columns else float("nan")
    dwl_a = float(a["uav_dwells"].mean()) if "uav_dwells" in a.columns else float("nan")
    dwl_b = float(b["uav_dwells"].mean()) if "uav_dwells" in b.columns else float("nan")

    line1 = (
        f"  [{filter_key:6s} | N={n:2d}] {mode_a:11s} ({100*fa.mean():5.1f}%, Tpen={ta.mean():5.2f}m) "
        f"-> {mode_b:11s} ({100*fb.mean():5.1f}%, Tpen={tb.mean():5.2f}m) | "
        f"dFound={100*(fb.mean()-fa.mean()):+5.1f}% (+{n01}/-{n10} p={p_mcn:.4f}) | "
        f"dTpen={tb.mean()-ta.mean():+5.2f}m (p={p_wt:.4f})"
    )
    line2 = (
        f"      ErrAll: Mean {ea.mean():5.1f}->{eb.mean():5.1f}m, Med {np.median(ea):5.1f}->{np.median(eb):5.1f}m, "
        f"MedDiff={med_de:+5.1f}m, CI95[{ci_lo:+5.1f},{ci_hi:+5.1f}], p={p_we:.4f} | {nf_str} | "
        f"Dwl {dwl_a:4.1f}->{dwl_b:4.1f} Rpl {rpl_a:4.1f}->{rpl_b:4.1f} GhostM {ga:.5f}->{gb:.5f}"
    )
    return line1 + "\n" + line2


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge and statistically analyze V5 ablation CSVs")
    ap.add_argument("--input-glob", type=str, required=True)
    ap.add_argument("--out-csv", type=str, required=True)
    ap.add_argument("--out-txt", type=str, required=True)
    ap.add_argument("--search-min", type=float, default=50.0)
    args = ap.parse_args()

    files = sorted(glob.glob(args.input_glob, recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files matched {args.input_glob!r}")

    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    dedup_cols = [c for c in ("seed", "off_min", "on_min", "filter", "mode") if c in df.columns]
    df = df.drop_duplicates(subset=dedup_cols, keep="last")
    df = df.sort_values(dedup_cols).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    lines: List[str] = []
    lines.append(f"V5 CLEAN FACTORIAL ABLATION SUMMARY ({len(df)} unique rows, {df['seed'].nunique()} seeds)")
    lines.append("=" * 120)

    lines.append("\n1. OVERALL TABLE (Filter x Mode)")
    agg_dict = dict(
        n=("found", "count"),
        found_pct=("found", lambda s: 100.0 * s.astype(bool).mean()),
        tpen=("tfind_min", lambda s: float(s.fillna(args.search_min).mean())),
        uav_err_mean=("mean_uav_nav_err_m", "mean"),
        uav_err_med=("mean_uav_nav_err_m", "median"),
        false_cov=("false_cov_pct", "mean"),
        ghost_ev=("ghost_clear_events", "mean"),
        ghost_m=("ghost_cleared_mass", "mean"),
        dwells=("uav_dwells", "mean"),
        replans=("replan_count_uav", "mean"),
    )
    if "uav_crashed" in df.columns:
        agg_dict["crashes"] = ("uav_crashed", lambda s: int(s.astype(bool).sum()))
    if "uav_min_alt_m" in df.columns:
        agg_dict["min_alt"] = ("uav_min_alt_m", "min")
    grp = df.groupby(["filter", "mode"]).agg(**agg_dict)
    lines.append(grp.to_string(float_format=lambda v: f"{v:.3f}"))

    lines.append("\n2. HYPOTHESIS 2: Covariance-Aware V3 vs Standard (MV & CMV)")
    for fk in ("oracle", "coop", "purple", "model", "normal"):
        lines.append(_paired_comparison(df, fk, "mv_std", "mv_v3", args.search_min))
        lines.append(_paired_comparison(df, fk, "cmv_std", "cmv_v3", args.search_min))

    lines.append("\n3. PLANNER COMPARISON: MV vs Wen-2026 CMV (Std & V3)")
    for fk in ("oracle", "coop", "purple", "model", "normal"):
        lines.append(_paired_comparison(df, fk, "mv_std", "cmv_std", args.search_min))
        lines.append(_paired_comparison(df, fk, "mv_v3", "cmv_v3", args.search_min))
    if "mv_v3_gnav" in df["mode"].values and "cmv_v3_gnav" in df["mode"].values:
        lines.append(_paired_comparison(df, "coop", "mv_v3_gnav", "cmv_v3_gnav", args.search_min))

    lines.append("\n4. INNOVATION #3 (G_nav): Strictly on COOP across MV & CMV")
    for m_off, m_on in (
        ("mv_v3", "mv_v3_gnav"),
        ("cmv_v3", "cmv_v3_gnav"),
    ):
        lines.append(_paired_comparison(df, "coop", m_off, m_on, args.search_min))

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_txt)), exist_ok=True)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
