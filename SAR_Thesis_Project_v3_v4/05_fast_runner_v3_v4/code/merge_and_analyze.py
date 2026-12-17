#!/usr/bin/env python3
"""merge_and_analyze.py -- Deduplicate, merge shard CSVs, and compute paired statistics."""
from __future__ import annotations

import argparse
import glob
import os
import pandas as pd
import numpy as np
from scipy import stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge shard CSVs and run paired McNemar/Wilcoxon tests")
    ap.add_argument("--input-dir", type=str, required=True)
    ap.add_argument("--out-csv", type=str, default="methodA_v3_v4_eskf_50min_MERGED_ALL.csv")
    ap.add_argument("--out-summary", type=str, default="methodA_v3_v4_eskf_50min_SUMMARY.txt")
    args = ap.parse_args()

    csv_files = sorted(glob.glob(os.path.join(args.input_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise SystemExit(f"No CSV files found under {args.input_dir}")

    dfs = [pd.read_csv(f) for f in csv_files if os.path.getsize(f) > 0]
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["seed", "filter", "update_mode"], keep="last")
    df = df.sort_values(["seed", "filter", "update_mode"]).reset_index(drop=True)
    df.to_csv(args.out_csv, index=False)

    df["found_bool"] = df["found"].astype(str).str.strip().str.lower() == "true"
    n_modes = df["update_mode"].nunique()
    n_filters = df["filter"].nunique()
    expected_per_seed = n_modes * n_filters
    sc = df.groupby("seed").size()
    complete = sorted(sc[sc == expected_per_seed].index.tolist())
    dfc = df[df["seed"].isin(complete)].copy()
    N = len(complete)

    lines = [
        f"Merged {len(csv_files)} CSV files -> {len(df)} unique rows.",
        f"Complete paired seeds ({expected_per_seed}/{expected_per_seed}): N = {N}",
    ]
    for flt in ["oracle", "coop", "purple", "normal", "model"]:
        if flt not in dfc["filter"].unique():
            continue
        lines.append(f"\n=== {flt.upper()} (N={N}) ===")
        for m in ["standard", "cov_aware_v3", "v4_smart_planner"]:
            g = dfc[(dfc["filter"] == flt) & (dfc["update_mode"] == m)]
            if g.empty:
                continue
            fn = int(g["found_bool"].sum())
            tmed = g.loc[g["found_bool"], "tfind_min"].median()
            tmed_s = "None" if pd.isna(tmed) else f"{tmed:.2f}m"
            lines.append(
                f"  {m:18s}: Found={fn:2d}/{N} ({100*fn/N:5.1f}%), Tmed={tmed_s:>6s}, "
                f"GhostM={g['ghost_cleared_mass_victim'].mean():.6f}, UAV_err={g['mean_uav_nav_err_m'].mean():5.1f}m"
            )
        if "standard" in dfc["update_mode"].unique():
            b = dfc[(dfc["filter"] == flt) & (dfc["update_mode"] == "standard")].set_index("seed").loc[complete]
            for m_new in ["cov_aware_v3", "v4_smart_planner"]:
                if m_new not in dfc["update_mode"].unique():
                    continue
                a = dfc[(dfc["filter"] == flt) & (dfc["update_mode"] == m_new)].set_index("seed").loc[complete]
                a_only = int((a["found_bool"] & ~b["found_bool"]).sum())
                b_only = int((~a["found_bool"] & b["found_bool"]).sum())
                p_mc = stats.binomtest(a_only, a_only + b_only, 0.5).pvalue if (a_only + b_only) > 0 else 1.0
                diff_g = a["ghost_cleared_mass_victim"].values - b["ghost_cleared_mass_victim"].values
                p_g = 1.0 if np.all(diff_g == 0) else stats.wilcoxon(diff_g).pvalue
                lines.append(f"  [{m_new} vs standard] McNemar: +{a_only}/-{b_only} (p={p_mc:.4f}) | Ghost Wilcoxon p={p_g:.4e}")

    report = "\n".join(lines)
    with open(args.out_summary, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
