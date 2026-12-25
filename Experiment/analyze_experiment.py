#!/usr/bin/env python3
"""analyze_experiment.py -- Rigorous, Non-Confounded 4-Section Evaluation for Guidance-Layer Active Observability.

Reads:
  - `Experiment/results/experiment_summary.csv`
  - `Experiment/results/traces/{scenario}_s{seed:02d}_{mode}.npz` (1 Hz traces)

Writes:
  - `Experiment/analysis/summary_report.md`
  - `Experiment/analysis/tables/section1_safety.csv`
  - `Experiment/analysis/tables/section2a_search_overall.csv`
  - `Experiment/analysis/tables/section2b_mutually_found_tfind.csv`
  - `Experiment/analysis/tables/section3a_common_prefix_nav.csv`
  - `Experiment/analysis/tables/section3b_full50m_and_all_nav.csv`
  - `Experiment/analysis/tables/section4_diagnostics.csv`

Formatting Invariants:
  - Every metric occupies its own dedicated column (NO `->` or `/` combined cells).
  - Detection rates are always reported in percent (`%`).
  - Comparisons are strictly paired (`mv_v3` vs `mv_v3_guide`, `cmv_v3` vs `cmv_v3_guide`)
    per scenario (`off10`, `off25`, `off50`) and pooled `LONG (off25+off50)`.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

EXP_ROOT = os.path.dirname(os.path.abspath(__file__))
N_BOOT: int = 5000     # [DERIVED] standard 95% paired bootstrap MC SE < 0.003
BOOT_SEED: int = 0     # [MATH] deterministic seed for exact reproducibility
SEARCH_MIN: float = 50.0  # [REF: SAR_V6_Bayes_Scaled / V5 benchmark 50-min search horizon]


def _mcnemar_p(fa: np.ndarray, fb: np.ndarray) -> float:
    fa = np.asarray(fa, dtype=bool)
    fb = np.asarray(fb, dtype=bool)
    n01 = int(np.sum((~fa) & fb))
    n10 = int(np.sum(fa & (~fb)))
    if (n01 + n10) == 0:
        return 1.0
    return float(binomtest(n01, n01 + n10, 0.5).pvalue)


def _wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if d.size == 0 or np.all(np.abs(d) <= 1e-9):
        return 1.0
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def _bootstrap_ci95(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if d.size == 0:
        return (float("nan"), float("nan"))
    if np.all(np.abs(d) <= 1e-12):
        return (0.0, 0.0)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _load_trace(trace_dir: str, fname: str) -> Dict[str, np.ndarray]:
    fp = os.path.join(trace_dir, fname)
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Missing 1 Hz trace file: {fp}")
    with np.load(fp) as z:
        return {k: z[k].copy() for k in z.files}


def _common_prefix_metrics(tr_base: Dict[str, np.ndarray], tr_guide: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute strictly de-confounded metrics over common prefix t in [0, min(T_end_base, T_end_guide)]."""
    n_com = min(len(tr_base["t_s"]), len(tr_guide["t_s"]))
    # Index 0 is t=0; active simulation samples are indices 1 .. n_com-1
    eb = tr_base["uav_err_m"][1:n_com].astype(float)
    eg = tr_guide["uav_err_m"][1:n_com].astype(float)
    los_b = np.unwrap(tr_base["los_rad_true"][:n_com].astype(float))
    los_g = np.unwrap(tr_guide["los_rad_true"][:n_com].astype(float))
    rot_b = float(np.degrees(np.sum(np.abs(np.diff(los_b))))) if n_com >= 2 else 0.0
    rot_g = float(np.degrees(np.sum(np.abs(np.diff(los_g))))) if n_com >= 2 else 0.0
    path_b = float(np.sum(np.hypot(np.diff(tr_base["uav_true_x"][:n_com]), np.diff(tr_base["uav_true_y"][:n_com])))) if n_com >= 2 else 0.0
    path_g = float(np.sum(np.hypot(np.diff(tr_guide["uav_true_x"][:n_com]), np.diff(tr_guide["uav_true_y"][:n_com])))) if n_com >= 2 else 0.0
    overhead_pct = 100.0 * (path_g - path_b) / max(path_b, 1e-6)
    return {
        "n_sec_common": int(max(n_com - 1, 0)),
        "base_common_mean_err_m": float(np.mean(eb)) if eb.size else 0.0,
        "guide_common_mean_err_m": float(np.mean(eg)) if eg.size else 0.0,
        "base_common_los_rot_deg": rot_b,
        "guide_common_los_rot_deg": rot_g,
        "base_common_path_m": path_b,
        "guide_common_path_m": path_g,
        "common_path_overhead_pct": overhead_pct,
    }


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    vals.append("N/A")
                elif c.endswith("_p") or c == "Wilcoxon_p" or c == "McNemar_p":
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Guidance-Layer Active Observability experiment")
    ap.add_argument("--results-dir", type=str, default=os.path.join(EXP_ROOT, "results"))
    ap.add_argument("--analysis-dir", type=str, default=os.path.join(EXP_ROOT, "analysis"))
    args = ap.parse_args()

    csv_path = os.path.join(args.results_dir, "experiment_summary.csv")
    trace_dir = os.path.join(args.results_dir, "traces")
    tables_dir = os.path.join(args.analysis_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df["found"] = df["found"].astype(bool)
    df["tpen_min"] = np.where(df["found"], df["tfind_min"].fillna(SEARCH_MIN), SEARCH_MIN)

    # Pre-compute common-prefix trace metrics for every (scenario, planner, seed) pair
    pair_records = []
    scenarios_present = [s for s in ("off10", "off25", "off50") if s in set(df["scenario"])]
    for sc in scenarios_present:
        for planner, m_base, m_guide in (("MV", "mv_v3", "mv_v3_guide"), ("CMV", "cmv_v3", "cmv_v3_guide")):
            b_df = df[(df["scenario"] == sc) & (df["mode"] == m_base)].set_index("seed")
            g_df = df[(df["scenario"] == sc) & (df["mode"] == m_guide)].set_index("seed")
            common_seeds = sorted(set(b_df.index) & set(g_df.index))
            for sd in common_seeds:
                rb, rg = b_df.loc[sd], g_df.loc[sd]
                tr_b = _load_trace(trace_dir, str(rb["trace_file"]))
                tr_g = _load_trace(trace_dir, str(rg["trace_file"]))
                cp = _common_prefix_metrics(tr_b, tr_g)
                pair_records.append({
                    "scenario": sc,
                    "planner": planner,
                    "seed": int(sd),
                    "base_found": bool(rb["found"]),
                    "guide_found": bool(rg["found"]),
                    "base_tfind_min": float(rb["tfind_min"]) if rb["found"] else float("nan"),
                    "guide_tfind_min": float(rg["tfind_min"]) if rg["found"] else float("nan"),
                    "base_tpen_min": float(rb["tpen_min"]),
                    "guide_tpen_min": float(rg["tpen_min"]),
                    "base_all_mean_err_m": float(rb["mean_uav_err_1hz_m"]),
                    "guide_all_mean_err_m": float(rg["mean_uav_err_1hz_m"]),
                    "base_all_max_err_m": float(rb["max_uav_err_1hz_m"]),
                    "guide_all_max_err_m": float(rg["max_uav_err_1hz_m"]),
                    "base_dwells": int(rb["uav_dwells"]),
                    "guide_dwells": int(rg["uav_dwells"]),
                    "base_replans": int(rb["replan_count_uav"]),
                    "guide_replans": int(rg["replan_count_uav"]),
                    "transit_active_pct": float(rg["transit_active_pct"]),
                    "loiter_active_pct": float(rg["loiter_active_pct"]),
                    **cp,
                })
    pdf = pd.DataFrame(pair_records)

    # ---- SECTION 1: Flight Safety & Integrity Gate ----
    s1_rows = []
    for sc in scenarios_present:
        for mode in ("mv_v3", "mv_v3_guide", "cmv_v3", "cmv_v3_guide"):
            sub = df[(df["scenario"] == sc) & (df["mode"] == mode)]
            if sub.empty:
                continue
            nan_cnt = int(
                sub["found"].isna().sum()
                + sub["mean_uav_err_1hz_m"].isna().sum()
                + sub["uav_min_alt_m"].isna().sum()
                + sub["uav_max_tilt_deg"].isna().sum()
            )
            s1_rows.append({
                "Mode": mode,
                "Scenario": sc,
                "N": int(len(sub)),
                "Crashes": int(sub["uav_crashed"].astype(bool).sum()),
                "Min_Alt_m": float(sub["uav_min_alt_m"].min()),
                "Max_Tilt_deg": float(sub["uav_max_tilt_deg"].max()),
                "NaN_Count": nan_cnt,
            })
    df_s1 = pd.DataFrame(s1_rows)

    # Groups to report across Sections 2, 3, 4: per-scenario (MV, CMV) + pooled LONG (off25+off50) for MV, CMV, and MV+CMV
    eval_slices: List[Tuple[str, str, pd.DataFrame]] = []
    for sc in scenarios_present:
        for pl in ("MV", "CMV"):
            eval_slices.append((sc, pl, pdf[(pdf["scenario"] == sc) & (pdf["planner"] == pl)]))
    long_df = pdf[pdf["scenario"].isin(["off25", "off50"])]
    if not long_df.empty:
        for pl in ("MV", "CMV"):
            eval_slices.append(("LONG (off25+off50)", pl, long_df[long_df["planner"] == pl]))
        eval_slices.append(("LONG (off25+off50)", "MV+CMV", long_df))

    s2a_rows, s2b_rows, s3a_rows, s3b_rows, s4_rows = [], [], [], [], []
    for sc_lbl, pl_lbl, sub in eval_slices:
        if sub.empty:
            continue
        n = int(len(sub))
        fb = sub["base_found"].to_numpy(dtype=bool)
        fg = sub["guide_found"].to_numpy(dtype=bool)
        b_fp = 100.0 * float(fb.mean())
        g_fp = 100.0 * float(fg.mean())
        tp_b = sub["base_tpen_min"].to_numpy(dtype=float)
        tp_g = sub["guide_tpen_min"].to_numpy(dtype=float)

        s2a_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "Base_Found_Pct": b_fp,
            "Guide_Found_Pct": g_fp,
            "Delta_Found_Pct": g_fp - b_fp,
            "McNemar_p": _mcnemar_p(fb, fg),
            "Base_Tpen_min": float(tp_b.mean()),
            "Guide_Tpen_min": float(tp_g.mean()),
            "Delta_Tpen_min": float(tp_g.mean() - tp_b.mean()),
            "Tpen_Wilcoxon_p": _wilcoxon_p(tp_b, tp_g),
        })

        both = fb & fg
        n_both = int(both.sum())
        if n_both > 0:
            tf_b = sub.loc[both, "base_tfind_min"].to_numpy(dtype=float)
            tf_g = sub.loc[both, "guide_tfind_min"].to_numpy(dtype=float)
            s2b_rows.append({
                "Scenario": sc_lbl,
                "Planner": pl_lbl,
                "N_Both_Found": n_both,
                "Base_tfind_Med_min": float(np.median(tf_b)),
                "Guide_tfind_Med_min": float(np.median(tf_g)),
                "Paired_Med_Diff_min": float(np.median(tf_g - tf_b)),
                "Wilcoxon_p": _wilcoxon_p(tf_b, tf_g),
            })
        else:
            s2b_rows.append({
                "Scenario": sc_lbl,
                "Planner": pl_lbl,
                "N_Both_Found": 0,
                "Base_tfind_Med_min": float("nan"),
                "Guide_tfind_Med_min": float("nan"),
                "Paired_Med_Diff_min": float("nan"),
                "Wilcoxon_p": 1.0,
            })

        # Section 3A: Common-Prefix Nav Error
        cb = sub["base_common_mean_err_m"].to_numpy(dtype=float)
        cg = sub["guide_common_mean_err_m"].to_numpy(dtype=float)
        ci_lo, ci_hi = _bootstrap_ci95(cb, cg)
        pct_chg = 100.0 * (float(cg.mean()) - float(cb.mean())) / max(float(cb.mean()), 1e-9)
        s3a_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "N": n,
            "Base_Common_MeanErr_m": float(cb.mean()),
            "Guide_Common_MeanErr_m": float(cg.mean()),
            "Pct_Change": pct_chg,
            "Paired_Med_Diff_m": float(np.median(cg - cb)),
            "CI95_Low_m": ci_lo,
            "CI95_High_m": ci_hi,
            "Wilcoxon_p": _wilcoxon_p(cb, cg),
        })

        # Section 3B: Full50m Paired Subset + Full-Episode Reference
        nf = (~fb) & (~fg)
        n_nf = int(nf.sum())
        if n_nf > 0:
            f50_b = sub.loc[nf, "base_all_mean_err_m"].to_numpy(dtype=float)
            f50_g = sub.loc[nf, "guide_all_mean_err_m"].to_numpy(dtype=float)
            f50_pct = 100.0 * (float(f50_g.mean()) - float(f50_b.mean())) / max(float(f50_b.mean()), 1e-9)
            f50_p = _wilcoxon_p(f50_b, f50_g)
            f50_bm, f50_gm = float(f50_b.mean()), float(f50_g.mean())
        else:
            f50_bm = f50_gm = f50_pct = float("nan")
            f50_p = 1.0

        s3b_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "N_Full50m": n_nf,
            "Base_Full50m_MeanErr_m": f50_bm,
            "Guide_Full50m_MeanErr_m": f50_gm,
            "Full50m_Pct_Change": f50_pct,
            "Full50m_Wilcoxon_p": f50_p,
            "Base_All_MeanErr_m": float(sub["base_all_mean_err_m"].mean()),
            "Guide_All_MeanErr_m": float(sub["guide_all_mean_err_m"].mean()),
            "Base_All_MaxErr_m": float(sub["base_all_max_err_m"].mean()),
            "Guide_All_MaxErr_m": float(sub["guide_all_max_err_m"].mean()),
        })

        # Section 4: Guidance Mechanism Diagnostics
        s4_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "Base_Dwells": float(sub["base_dwells"].mean()),
            "Guide_Dwells": float(sub["guide_dwells"].mean()),
            "Base_Replans": float(sub["base_replans"].mean()),
            "Guide_Replans": float(sub["guide_replans"].mean()),
            "Transit_Active_Pct": float(sub["transit_active_pct"].mean()),
            "Loiter_Active_Pct": float(sub["loiter_active_pct"].mean()),
            "Base_Mean_LOS_Rot_deg": float(sub["base_common_los_rot_deg"].mean()),
            "Guide_Mean_LOS_Rot_deg": float(sub["guide_common_los_rot_deg"].mean()),
            "Common_Path_Overhead_Pct": float(sub["common_path_overhead_pct"].mean()),
        })

    df_s2a = pd.DataFrame(s2a_rows)
    df_s2b = pd.DataFrame(s2b_rows)
    df_s3a = pd.DataFrame(s3a_rows)
    df_s3b = pd.DataFrame(s3b_rows)
    df_s4 = pd.DataFrame(s4_rows)

    # Save CSV tables
    df_s1.to_csv(os.path.join(tables_dir, "section1_safety.csv"), index=False)
    df_s2a.to_csv(os.path.join(tables_dir, "section2a_search_overall.csv"), index=False)
    df_s2b.to_csv(os.path.join(tables_dir, "section2b_mutually_found_tfind.csv"), index=False)
    df_s3a.to_csv(os.path.join(tables_dir, "section3a_common_prefix_nav.csv"), index=False)
    df_s3b.to_csv(os.path.join(tables_dir, "section3b_full50m_and_all_nav.csv"), index=False)
    df_s4.to_csv(os.path.join(tables_dir, "section4_diagnostics.csv"), index=False)

    # Go / No-Go Gate Evaluation
    total_crashes = int(df_s1["Crashes"].sum())
    long_nav_row = df_s3a[(df_s3a["Scenario"] == "LONG (off25+off50)") & (df_s3a["Planner"] == "MV+CMV")]
    long_srch_row = df_s2a[(df_s2a["Scenario"] == "LONG (off25+off50)") & (df_s2a["Planner"] == "MV+CMV")]

    if not long_nav_row.empty and not long_srch_row.empty:
        ln = long_nav_row.iloc[0]
        ls = long_srch_row.iloc[0]
        nav_sig_better = bool((ln["Pct_Change"] < 0.0) and (ln["Wilcoxon_p"] < 0.05))
        no_found_degrade = bool(ls["Delta_Found_Pct"] >= 0.0)
        safe_ok = bool(total_crashes == 0)
        verdict = "PASS (GO)" if (nav_sig_better and no_found_degrade and safe_ok) else "NO-GO (FAIL)"
        verdict_details = (
            f"- Safety Gate (`Crashes == 0`): {'PASS' if safe_ok else 'FAIL'} (`Crashes = {total_crashes}`)\n"
            f"- Navigation Gate (`LONG off25+off50` Common-Prefix MeanErr decreases with `p < 0.05`): "
            f"{'PASS' if nav_sig_better else 'FAIL'} (`Base = {ln['Base_Common_MeanErr_m']:.2f} m`, "
            f"`Guide = {ln['Guide_Common_MeanErr_m']:.2f} m`, `Pct_Change = {ln['Pct_Change']:+.2f}%`, "
            f"`Wilcoxon_p = {ln['Wilcoxon_p']:.4f}`, `CI95 = [{ln['CI95_Low_m']:+.2f}, {ln['CI95_High_m']:+.2f}] m`)\n"
            f"- Search Mission Gate (`LONG off25+off50` `Found_Pct` does not degrade): "
            f"{'PASS' if no_found_degrade else 'FAIL'} (`Base = {ls['Base_Found_Pct']:.2f}%`, "
            f"`Guide = {ls['Guide_Found_Pct']:.2f}%`, `Delta = {ls['Delta_Found_Pct']:+.2f}%`, "
            f"`McNemar_p = {ls['McNemar_p']:.4f}`)"
        )
    else:
        verdict = "INCOMPLETE"
        verdict_details = "Missing LONG (off25+off50) slices."

    md_parts = [
        "# Guidance-Layer Active Observability — Experiment Summary Report",
        "",
        f"- Total Episodes Analyzed: `{len(df)}` (`coop` ESKF + `V3`, `use_gnav = False`)",
        f"- Verdict: **{verdict}**",
        "",
        "## Go / No-Go Gate Breakdown",
        verdict_details,
        "",
        "## Section 1 — Flight Safety & Integrity Gate",
        _df_to_md(df_s1),
        "",
        "## Section 2 — Search Mission Effectiveness (All 30 Paired Seeds)",
        "### Table 2A — Overall Search",
        _df_to_md(df_s2a),
        "",
        "### Table 2B — Unbiased `tfind` on Mutually Found Pairs ONLY",
        _df_to_md(df_s2b),
        "",
        "## Section 3 — Navigation Accuracy (De-confounded from Early Termination)",
        "### Table 3A — PRIMARY: Unbiased Common-Prefix Navigation Error (`t in [0, min(T_end_base, T_end_guide)]`)",
        _df_to_md(df_s3a),
        "",
        "### Table 3B — SECONDARY: `Full50m` Paired Subset + Full-Episode Reference",
        _df_to_md(df_s3b),
        "",
        "## Section 4 — Guidance Mechanism Diagnostics (Verify Physics & Overhead)",
        _df_to_md(df_s4),
        "",
    ]
    report_txt = "\n".join(md_parts)
    out_md = os.path.join(args.analysis_dir, "summary_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report_txt)

    print(report_txt)
    print(f"\nSaved report to: {out_md}")
    print(f"Saved 6 CSV tables to: {tables_dir}")


if __name__ == "__main__":
    main()
