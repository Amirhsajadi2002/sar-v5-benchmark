#!/usr/bin/env python3
"""merge_and_analyze_v5.py -- Merge V5 batch CSVs and run paired McNemar & Wilcoxon statistics."""
from __future__ import annotations

import argparse
import glob
import os
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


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
    p_mcn = binomtest(n01, n01 + n10, 0.5).pvalue if (n01 + n10) > 0 else 1.0

    ta = np.where(fa, a["tfind_min"].fillna(search_min).values, search_min)
    tb = np.where(fb, b["tfind_min"].fillna(search_min).values, search_min)
    diff_t = tb - ta
    p_wt = wilcoxon(diff_t).pvalue if np.any(np.abs(diff_t) > 1e-9) else 1.0

    err_a = float(a["mean_uav_nav_err_m"].mean())
    err_b = float(b["mean_uav_nav_err_m"].mean())
    ga = float(a["ghost_cleared_mass"].mean())
    gb = float(b["ghost_cleared_mass"].mean())

    return (
        f"  [{filter_key:6s} | N={n:2d}] {mode_a:11s} ({100*fa.mean():5.1f}%, Tpen={ta.mean():5.2f}m, Err={err_a:5.1f}m) "
        f"-> {mode_b:11s} ({100*fb.mean():5.1f}%, Tpen={tb.mean():5.2f}m, Err={err_b:5.1f}m) | "
        f"dFound={100*(fb.mean()-fa.mean()):+5.1f}% (+{n01}/-{n10} p={p_mcn:.4f}) | "
        f"dTpen={tb.mean()-ta.mean():+5.2f}m (p={p_wt:.4f}) | GhostM {ga:.5f}->{gb:.5f}"
    )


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
    lines.append("=" * 110)

    lines.append("\n1. OVERALL TABLE (Filter x Mode)")
    agg_dict = dict(
        n=("found", "count"),
        found_pct=("found", lambda s: 100.0 * s.astype(bool).mean()),
        tpen=("tfind_min", lambda s: float(s.fillna(args.search_min).mean())),
        uav_err=("mean_uav_nav_err_m", "mean"),
        ghost_ev=("ghost_clear_events", "mean"),
        ghost_m=("ghost_cleared_mass", "mean"),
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

    lines.append("\n4. INNOVATION #3 (G_nav): Strictly on COOP across MV & CMV")
    for m_off, m_on in (
        ("mv_v3", "mv_v3_gnav"),
        ("cmv_v3", "cmv_v3_gnav"),
    ):
        lines.append(_paired_comparison(df, "coop", m_off, m_on, args.search_min))

    report = "\n".join(lines)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
