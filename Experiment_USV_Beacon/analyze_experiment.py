#!/usr/bin/env python3
"""analyze_experiment.py -- Non-Confounded 4-Section Statistical Analyzer for Proposal #4 (Active-Beacon USV).

Reads:
  - `<results-dir>/experiment_summary.csv`
  - `<results-dir>/traces/{scenario}_s{seed:02d}_{mode}.npz` (1 Hz traces)

Writes:
  - `<analysis-dir>/summary_report.md`
  - `<analysis-dir>/tables/section1_safety.csv`
  - `<analysis-dir>/tables/section2a_search_overall.csv`
  - `<analysis-dir>/tables/section2b_mutually_found_tfind.csv`
  - `<analysis-dir>/tables/section3a_common_prefix_nav.csv`
  - `<analysis-dir>/tables/section3b_full50m_and_all_nav.csv`
  - `<analysis-dir>/tables/section4_diagnostics.csv`

Formatting Invariants:
  - Every metric has its own dedicated column (NO `->` or `/` inside cells).
  - Detection rates are reported strictly in percent (`%`).
  - Paired comparisons ONLY: `mv_v3` vs `mv_v3_usvbeacon`, and `cmv_v3` vs `cmv_v3_usvbeacon`,
    reported per scenario (`off10`, `off25`, `off50`) and pooled `LONG (off25+off50)` for
    `MV`, `CMV`, and `MV+CMV`.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

EXP_ROOT = os.path.dirname(os.path.abspath(__file__))
N_BOOT: int = 5000        # [DERIVED] 95% paired bootstrap MC SE < 0.003
BOOT_SEED: int = 0        # [MATH] fixed deterministic seed for reproducibility
SEARCH_MIN: float = 50.0  # [REF: SAR_V6_Bayes_Scaled / V5 benchmark 50-min search horizon]
R_SAFE_M: float = 210.0   # [DERIVED: 1.5 * 140.0 m]
R_CHAR_M: float = 750.0   # [DERIVED: (10.0 / 0.60) * 45.0 m]
REGIME_CATCHUP: int = 1   # [REF: usv_beacon.py REGIME_CATCHUP]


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


def _common_prefix_metrics(tr_base: Dict[str, np.ndarray], tr_beacon: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute strictly de-confounded metrics over common prefix t in [0, min(T_end_base, T_end_beacon)]."""
    n_com = min(len(tr_base["t_s"]), len(tr_beacon["t_s"]))
    sl = slice(1, n_com) if n_com > 1 else slice(0, n_com)

    eb = tr_base["uav_nav_err"][sl].astype(float)
    eg = tr_beacon["uav_nav_err"][sl].astype(float)
    usb = tr_base["usv_nav_err"][sl].astype(float)
    usg = tr_beacon["usv_nav_err"][sl].astype(float)
    rb = tr_base["R_uav_usv_true"][sl].astype(float)
    rg = tr_beacon["R_uav_usv_true"][sl].astype(float)
    spb = tr_base["abs_sin_psi"][sl].astype(float)
    spg = tr_beacon["abs_sin_psi"][sl].astype(float)
    regg = tr_beacon["usv_beacon_regime"][sl]

    los_b = np.unwrap(tr_base["los_rad_true"][:n_com].astype(float))
    los_g = np.unwrap(tr_beacon["los_rad_true"][:n_com].astype(float))
    rot_b = float(np.degrees(np.sum(np.abs(np.diff(los_b))))) if n_com >= 2 else 0.0
    rot_g = float(np.degrees(np.sum(np.abs(np.diff(los_g))))) if n_com >= 2 else 0.0

    return {
        "n_sec_common": int(max(n_com - 1, 0)),
        "base_common_mean_err_m": float(np.mean(eb)) if eb.size else 0.0,
        "beacon_common_mean_err_m": float(np.mean(eg)) if eg.size else 0.0,
        "base_common_usv_err_m": float(np.mean(usb)) if usb.size else 0.0,
        "beacon_common_usv_err_m": float(np.mean(usg)) if usg.size else 0.0,
        "base_common_mean_R_m": float(np.mean(rb)) if rb.size else 0.0,
        "beacon_common_mean_R_m": float(np.mean(rg)) if rg.size else 0.0,
        "base_common_med_R_m": float(np.median(rb)) if rb.size else 0.0,
        "beacon_common_med_R_m": float(np.median(rg)) if rg.size else 0.0,
        "base_common_pct_R_le_750": 100.0 * float(np.mean(rb <= R_CHAR_M)) if rb.size else 0.0,
        "beacon_common_pct_R_le_750": 100.0 * float(np.mean(rg <= R_CHAR_M)) if rg.size else 0.0,
        "base_common_pct_R_lt_210": 100.0 * float(np.mean(rb < R_SAFE_M)) if rb.size else 0.0,
        "beacon_common_pct_R_lt_210": 100.0 * float(np.mean(rg < R_SAFE_M)) if rg.size else 0.0,
        "base_common_mean_sin_psi": float(np.mean(spb)) if spb.size else 0.0,
        "beacon_common_mean_sin_psi": float(np.mean(spg)) if spg.size else 0.0,
        "beacon_common_catchup_pct": 100.0 * float(np.mean(regg == REGIME_CATCHUP)) if regg.size else 0.0,
        "base_common_los_rot_deg": rot_b,
        "beacon_common_los_rot_deg": rot_g,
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
                elif c.endswith("_p") or c in ("Wilcoxon_p", "McNemar_p"):
                    vals.append(f"{v:.4f}")
                elif "Sin_Psi" in c:
                    vals.append(f"{v:.3f}")
                else:
                    vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Proposal #4 Active-Beacon USV experiment")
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

    pair_records = []
    scenarios_present = [s for s in ("off10", "off25", "off50") if s in set(df["scenario"])]
    for sc in scenarios_present:
        for planner, m_base, m_beacon in (
            ("MV", "mv_v3", "mv_v3_usvbeacon"),
            ("CMV", "cmv_v3", "cmv_v3_usvbeacon"),
        ):
            b_df = df[(df["scenario"] == sc) & (df["mode"] == m_base)].set_index("seed")
            g_df = df[(df["scenario"] == sc) & (df["mode"] == m_beacon)].set_index("seed")
            for sd in sorted(set(b_df.index) & set(g_df.index)):
                rb, rg = b_df.loc[sd], g_df.loc[sd]
                tr_b = _load_trace(trace_dir, str(rb["trace_file"]))
                tr_g = _load_trace(trace_dir, str(rg["trace_file"]))
                cp = _common_prefix_metrics(tr_b, tr_g)
                pair_records.append({
                    "scenario": sc,
                    "planner": planner,
                    "seed": int(sd),
                    "base_found": bool(rb["found"]),
                    "beacon_found": bool(rg["found"]),
                    "base_tfind_min": float(rb["tfind_min"]) if rb["found"] else float("nan"),
                    "beacon_tfind_min": float(rg["tfind_min"]) if rg["found"] else float("nan"),
                    "base_tpen_min": float(rb["tpen_min"]),
                    "beacon_tpen_min": float(rg["tpen_min"]),
                    "base_all_mean_err_m": float(rb["mean_uav_err_1hz_m"]),
                    "beacon_all_mean_err_m": float(rg["mean_uav_err_1hz_m"]),
                    "base_all_max_err_m": float(rb["max_uav_err_1hz_m"]),
                    "beacon_all_max_err_m": float(rg["max_uav_err_1hz_m"]),
                    "base_false_cov_pct": float(rb["false_cov_pct"]),
                    "beacon_false_cov_pct": float(rg["false_cov_pct"]),
                    "base_nav_miss": int(rb["nav_miss_events"]),
                    "beacon_nav_miss": int(rg["nav_miss_events"]),
                    **cp,
                })
    pdf = pd.DataFrame(pair_records)

    # ---- SECTION 1: Gate 1 (Safety & Integrity) ----
    s1_rows = []
    for sc in scenarios_present:
        for mode in ("mv_v3", "mv_v3_usvbeacon", "cmv_v3", "cmv_v3_usvbeacon"):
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
        fg = sub["beacon_found"].to_numpy(dtype=bool)
        b_fp = 100.0 * float(fb.mean())
        g_fp = 100.0 * float(fg.mean())
        tp_b = sub["base_tpen_min"].to_numpy(dtype=float)
        tp_g = sub["beacon_tpen_min"].to_numpy(dtype=float)

        s2a_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "Base_Found_Pct": b_fp,
            "Beacon_Found_Pct": g_fp,
            "Delta_Found_Pct": g_fp - b_fp,
            "McNemar_p": _mcnemar_p(fb, fg),
            "Base_Tpen_min": float(tp_b.mean()),
            "Beacon_Tpen_min": float(tp_g.mean()),
            "Delta_Tpen_min": float(tp_g.mean() - tp_b.mean()),
            "Tpen_Wilcoxon_p": _wilcoxon_p(tp_b, tp_g),
        })

        both = fb & fg
        n_both = int(both.sum())
        if n_both > 0:
            tf_b = sub.loc[both, "base_tfind_min"].to_numpy(dtype=float)
            tf_g = sub.loc[both, "beacon_tfind_min"].to_numpy(dtype=float)
            s2b_rows.append({
                "Scenario": sc_lbl,
                "Planner": pl_lbl,
                "N_Both_Found": n_both,
                "Base_tfind_Med_min": float(np.median(tf_b)),
                "Beacon_tfind_Med_min": float(np.median(tf_g)),
                "Paired_Med_Diff_min": float(np.median(tf_g - tf_b)),
                "Wilcoxon_p": _wilcoxon_p(tf_b, tf_g),
            })
        else:
            s2b_rows.append({
                "Scenario": sc_lbl,
                "Planner": pl_lbl,
                "N_Both_Found": 0,
                "Base_tfind_Med_min": float("nan"),
                "Beacon_tfind_Med_min": float("nan"),
                "Paired_Med_Diff_min": float("nan"),
                "Wilcoxon_p": 1.0,
            })

        # Gate 3A: Common-Prefix Nav Error
        cb = sub["base_common_mean_err_m"].to_numpy(dtype=float)
        cg = sub["beacon_common_mean_err_m"].to_numpy(dtype=float)
        ci_lo, ci_hi = _bootstrap_ci95(cb, cg)
        pct_chg = 100.0 * (float(cg.mean()) - float(cb.mean())) / max(float(cb.mean()), 1e-9)
        s3a_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "N": n,
            "Base_Common_MeanErr_m": float(cb.mean()),
            "Beacon_Common_MeanErr_m": float(cg.mean()),
            "Pct_Change": pct_chg,
            "Paired_Med_Diff_m": float(np.median(cg - cb)),
            "CI95_Low_m": ci_lo,
            "CI95_High_m": ci_hi,
            "Wilcoxon_p": _wilcoxon_p(cb, cg),
        })

        # Gate 3B: Full50m Paired Subset + Full-Episode Reference
        nf = (~fb) & (~fg)
        n_nf = int(nf.sum())
        if n_nf > 0:
            f50_b = sub.loc[nf, "base_all_mean_err_m"].to_numpy(dtype=float)
            f50_g = sub.loc[nf, "beacon_all_mean_err_m"].to_numpy(dtype=float)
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
            "Beacon_Full50m_MeanErr_m": f50_gm,
            "Full50m_Pct_Change": f50_pct,
            "Full50m_Wilcoxon_p": f50_p,
            "Base_All_MeanErr_m": float(sub["base_all_mean_err_m"].mean()),
            "Beacon_All_MeanErr_m": float(sub["beacon_all_mean_err_m"].mean()),
            "Base_All_MaxErr_m": float(sub["base_all_max_err_m"].mean()),
            "Beacon_All_MaxErr_m": float(sub["beacon_all_max_err_m"].mean()),
        })

        # Section 4: Mechanism Diagnostics (strictly single-value dedicated columns)
        s4_rows.append({
            "Scenario": sc_lbl,
            "Planner": pl_lbl,
            "Base_Mean_R_m": float(sub["base_common_mean_R_m"].mean()),
            "Beacon_Mean_R_m": float(sub["beacon_common_mean_R_m"].mean()),
            "Base_Med_R_m": float(sub["base_common_med_R_m"].mean()),
            "Beacon_Med_R_m": float(sub["beacon_common_med_R_m"].mean()),
            "Base_Pct_R_le_750m": float(sub["base_common_pct_R_le_750"].mean()),
            "Beacon_Pct_R_le_750m": float(sub["beacon_common_pct_R_le_750"].mean()),
            "Base_Pct_R_lt_210m": float(sub["base_common_pct_R_lt_210"].mean()),
            "Beacon_Pct_R_lt_210m": float(sub["beacon_common_pct_R_lt_210"].mean()),
            "Base_Mean_Abs_Sin_Psi": float(sub["base_common_mean_sin_psi"].mean()),
            "Beacon_Mean_Abs_Sin_Psi": float(sub["beacon_common_mean_sin_psi"].mean()),
            "USV_Catchup_Pct": float(sub["beacon_common_catchup_pct"].mean()),
            "Base_Cum_LOS_Rot_deg": float(sub["base_common_los_rot_deg"].mean()),
            "Beacon_Cum_LOS_Rot_deg": float(sub["beacon_common_los_rot_deg"].mean()),
            "Base_USV_Err_m": float(sub["base_common_usv_err_m"].mean()),
            "Beacon_USV_Err_m": float(sub["beacon_common_usv_err_m"].mean()),
            "Base_False_Cov_Pct": float(sub["base_false_cov_pct"].mean()),
            "Beacon_False_Cov_Pct": float(sub["beacon_false_cov_pct"].mean()),
            "Base_Nav_Miss": float(sub["base_nav_miss"].mean()),
            "Beacon_Nav_Miss": float(sub["beacon_nav_miss"].mean()),
        })

    df_s2a = pd.DataFrame(s2a_rows)
    df_s2b = pd.DataFrame(s2b_rows)
    df_s3a = pd.DataFrame(s3a_rows)
    df_s3b = pd.DataFrame(s3b_rows)
    df_s4 = pd.DataFrame(s4_rows)

    df_s1.to_csv(os.path.join(tables_dir, "section1_safety.csv"), index=False)
    df_s2a.to_csv(os.path.join(tables_dir, "section2a_search_overall.csv"), index=False)
    df_s2b.to_csv(os.path.join(tables_dir, "section2b_mutually_found_tfind.csv"), index=False)
    df_s3a.to_csv(os.path.join(tables_dir, "section3a_common_prefix_nav.csv"), index=False)
    df_s3b.to_csv(os.path.join(tables_dir, "section3b_full50m_and_all_nav.csv"), index=False)
    df_s4.to_csv(os.path.join(tables_dir, "section4_diagnostics.csv"), index=False)

    # Explicit GO / NO-GO Gate Verdict
    total_crashes = int(df_s1["Crashes"].sum())
    total_nans = int(df_s1["NaN_Count"].sum())
    min_alt_all = float(df_s1["Min_Alt_m"].min()) if not df_s1.empty else 0.0
    long_nav_row = df_s3a[(df_s3a["Scenario"] == "LONG (off25+off50)") & (df_s3a["Planner"] == "MV+CMV")]
    long_srch_row = df_s2a[(df_s2a["Scenario"] == "LONG (off25+off50)") & (df_s2a["Planner"] == "MV+CMV")]

    if not long_nav_row.empty and not long_srch_row.empty:
        ln = long_nav_row.iloc[0]
        ls = long_srch_row.iloc[0]
        gate1_ok = bool((total_crashes == 0) and (total_nans == 0) and (min_alt_all > 10.0))
        gate2_ok = bool(ls["Delta_Found_Pct"] >= 0.0)
        gate3_ok = bool((ln["Pct_Change"] < 0.0) and (ln["Wilcoxon_p"] < 0.05))
        verdict = "GO (PASS)" if (gate1_ok and gate2_ok and gate3_ok) else "NO-GO (FAIL)"
        verdict_details = (
            f"- Gate 1 (Safety & Integrity): {'PASS' if gate1_ok else 'FAIL'} "
            f"(`Crashes = {total_crashes}`, `NaN_Count = {total_nans}`, `Min_Alt_m = {min_alt_all:.2f} m`)\n"
            f"- Gate 2 (Search Effectiveness, `LONG off25+off50` `MV+CMV`): {'PASS' if gate2_ok else 'FAIL'} "
            f"(`Base_Found_Pct = {ls['Base_Found_Pct']:.2f}%`, `Beacon_Found_Pct = {ls['Beacon_Found_Pct']:.2f}%`, "
            f"`Delta_Found_Pct = {ls['Delta_Found_Pct']:+.2f}%`, `McNemar_p = {ls['McNemar_p']:.4f}`)\n"
            f"- Gate 3 (Unconfounded Common-Prefix Nav Error, `LONG off25+off50` `MV+CMV`): {'PASS' if gate3_ok else 'FAIL'} "
            f"(`Base = {ln['Base_Common_MeanErr_m']:.2f} m`, `Beacon = {ln['Beacon_Common_MeanErr_m']:.2f} m`, "
            f"`Pct_Change = {ln['Pct_Change']:+.2f}%`, `Wilcoxon_p = {ln['Wilcoxon_p']:.4f}`, "
            f"`CI95 = [{ln['CI95_Low_m']:+.2f}, {ln['CI95_High_m']:+.2f}] m`)"
        )
    else:
        verdict = "INCOMPLETE"
        verdict_details = "Missing LONG (off25+off50) slices."

    md_parts = [
        "# Proposal #4 — Active-Beacon USV Experiment Summary Report",
        "",
        f"- Total Episodes Analyzed: `{len(df)}` (`coop` ESKF + `V3`, `use_gnav = False`, UAV 100% untouched)",
        f"- Verdict: **{verdict}**",
        "",
        "## Go / No-Go Gate Breakdown",
        verdict_details,
        "",
        "## Section 1 — Gate 1: Flight Safety & Integrity",
        _df_to_md(df_s1),
        "",
        "## Section 2 — Gate 2: Search Mission Effectiveness",
        "### Table 2A — Overall Search",
        _df_to_md(df_s2a),
        "",
        "### Table 2B — Unbiased `tfind` on Mutually Found Pairs ONLY",
        _df_to_md(df_s2b),
        "",
        "## Section 3 — Gate 3: Navigation Accuracy (De-confounded from Early Termination)",
        "### Table 3A — PRIMARY: Common-Prefix Navigation Error (`t <= min(T_end_base, T_end_beacon)`)",
        _df_to_md(df_s3a),
        "",
        "### Table 3B — SECONDARY: `Full50m` Paired Subset + Full-Episode Reference",
        _df_to_md(df_s3b),
        "",
        "## Section 4 — Active-Beacon USV Mechanism Diagnostics (Common Prefix + Episode Metrics)",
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
