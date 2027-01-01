"""Exp 08: Two-Sided Supply Ecosystem, Veteran Expert Retention, & AI-Style Answer Drift.

Analyzes the SUPPLY side of the 17 Stack Exchange communities (Answers, Response Latency,
Zero-Leakage Pre-ChatGPT Core Experts, Answer Formatting/AI-Style Drift, Downvote Pushback,
and Explicit AI Mentions in Comments).

Includes:
  1. Full causal battery (Full-Rank TWFE + Wild Bootstrap G=14 + Exact 210-combo Alg-4 SDID
     + Deseasonalized Event Study + 2020/2021 Placebos) on all supply & expert outcomes.
  2. Three-regime temporal split: Early AI Wave (2022-12..2023-04) vs. Moderator Strike
     (2023-05..2023-08) vs. Post-Strike Enforcement (2023-09..2024-02) to separate the
     LLM-answer influx from community moderation equilibrium.
  3. Within-Answerer Longitudinal Fixed Effects (>=2 answers pre & >=2 answers post),
     stratified by Core Veteran Experts (top-10% pre-treatment answerers) vs. Non-Core.
  4. Companion Educator & Academia descriptive AI-friction trajectory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402
from exp06_corrected_sdid_and_heterogeneity import conley_taber_single_site_did  # noqa: E402
from exp07_novelty_and_governance import run_causal_battery  # noqa: E402


def fit_three_regime_twfe(panel: pd.DataFrame, outcome: str) -> Dict[str, object]:
    """Separate Post-ChatGPT into Early Wave (22-12..23-04), Strike (23-05..23-08), Post-Strike (23-09..24-02)."""
    sub = panel.dropna(subset=[outcome]).copy()
    sub["tr_early"] = ((sub["treated"] == 1) & (sub["ym"] >= "2022-12") & (sub["ym"] <= "2023-04")).astype(float)
    sub["tr_strike"] = ((sub["treated"] == 1) & (sub["ym"] >= "2023-05") & (sub["ym"] <= "2023-08")).astype(float)
    sub["tr_post_strike"] = ((sub["treated"] == 1) & (sub["ym"] >= "2023-09")).astype(float)

    X, _ = _build_fullrank_fe_matrix(sub, ["tr_early", "tr_strike", "tr_post_strike"], include_site_month=True)
    y = sub[outcome].to_numpy(dtype=np.float64)
    fit_cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub["site"].to_numpy()})
    res = {}
    for idx, name in enumerate(["early_wave_2212_2304", "strike_2305_2308", "post_strike_2309_2402"]):
        res[name] = {
            "coef": round(float(fit_cl.params[idx]), 5),
            "se_cluster": round(float(fit_cl.bse[idx]), 5),
            "p_cluster": round(float(fit_cl.pvalues[idx]), 4),
        }
    return res


def analyze_within_answerers(df_wa: pd.DataFrame) -> Dict[str, object]:
    main = df_wa[df_wa["treated"].isin([0, 1])].copy()
    out = {}
    for stratum_name, sub in [
        ("all_answerers", main),
        ("core_veteran_experts", main[main["is_core_expert"] == 1]),
        ("non_core_answerers", main[main["is_core_expert"] == 0]),
    ]:
        s_res = {}
        stem = sub[sub["treated"] == 1]
        ctrl = sub[sub["treated"] == 0]
        for col in ["delta_log_words", "delta_list_rate", "delta_bold_hdr_rate"]:
            sv = stem[col].dropna().to_numpy()
            cv = ctrl[col].dropna().to_numpy()
            _, p_s = stats.wilcoxon(sv) if len(sv) >= 10 else (np.nan, np.nan)
            _, p_c = stats.wilcoxon(cv) if len(cv) >= 10 else (np.nan, np.nan)
            _, p_mwu = stats.mannwhitneyu(sv, cv, alternative="two-sided") if (len(sv) >= 5 and len(cv) >= 5) else (np.nan, np.nan)
            s_res[col] = {
                "n_stem": int(len(sv)),
                "n_ctrl": int(len(cv)),
                "stem_mean_delta": round(float(sv.mean()), 5),
                "stem_wilcoxon_p": float(p_s),
                "ctrl_mean_delta": round(float(cv.mean()), 5),
                "ctrl_wilcoxon_p": float(p_c),
                "diff_in_deltas": round(float(sv.mean() - cv.mean()), 5),
                "mwu_p": float(p_mwu),
            }
        # Downvote share change among answerers with votes in both pre & post
        sub_dn = sub.dropna(subset=["pre_down_share", "post_down_share"]).copy()
        sub_dn["delta_down_share"] = sub_dn["post_down_share"] - sub_dn["pre_down_share"]
        sv = sub_dn.loc[sub_dn["treated"] == 1, "delta_down_share"].to_numpy()
        cv = sub_dn.loc[sub_dn["treated"] == 0, "delta_down_share"].to_numpy()
        _, p_mwu = stats.mannwhitneyu(sv, cv, alternative="two-sided") if (len(sv) >= 5 and len(cv) >= 5) else (np.nan, np.nan)
        s_res["delta_down_share"] = {
            "n_stem": int(len(sv)),
            "n_ctrl": int(len(cv)),
            "stem_mean_delta": round(float(sv.mean()), 5) if len(sv) else None,
            "ctrl_mean_delta": round(float(cv.mean()), 5) if len(cv) else None,
            "diff_in_deltas": round(float(sv.mean() - cv.mean()), 5) if (len(sv) and len(cv)) else None,
            "mwu_p": float(p_mwu) if np.isfinite(p_mwu) else None,
        }
        out[stratum_name] = s_res
    return out


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_m = pd.read_parquet(v2_dir / "v2_monthly_ecosystem_panel.parquet")
    df_wa = pd.read_parquet(v2_dir / "v2_within_answerer_panel.parquet")

    main_m = df_m[df_m["treated"].isin([0, 1])].copy()
    control_sites = sorted(main_m.loc[main_m["treated"] == 0, "site"].unique())
    stem_sites = sorted(main_m.loc[main_m["treated"] == 1, "site"].unique())

    print("=== EXP 08: SUPPLY-SIDE, EXPERT RETENTION & AI-ANSWER CAUSAL BATTERY ===", flush=True)
    supply_outcomes = [
        ("log_answers", "Log Monthly Answer Volume"),
        ("answers_per_question", "Answers per Question Ratio"),
        ("mean_log_first_ans_hr", "Log(1 + Hours to First Answer)"),
        ("median_first_ans_hr", "Median Hours to First Answer"),
        ("ans_mean_log_words", "Answer Mean Log Word Count"),
        ("ans_list_rate", "Answer Bullet/Numbered List Rate"),
        ("ans_bold_hdr_rate", "Answer Bold/Header Markdown Rate"),
        ("ans_ai_style_index", "Answer Composite AI-Style Index"),
        ("ans_downvote_share_14d", "14d Answer Downvote Share"),
        ("ans_comm_ai_mention_rate_14d", "14d Answer Comment Explicit AI Mention Rate"),
        ("log_active_answerers", "Log Monthly Active Answerers"),
        ("log_active_core_experts", "Log Monthly Active Pre-Period Core Experts"),
        ("core_expert_answer_share", "Share of Answers by Core Veteran Experts"),
    ]
    causal_res = {}
    for col, lbl in supply_outcomes:
        causal_res[col] = run_causal_battery(main_m, col, lbl, n_boot=999)

    # Strictly right-censoring-free 90-day Core Expert Retention (ym <= 2023-12)
    ret_panel = main_m[main_m["ym"] <= "2023-12"].copy()
    causal_res["core_expert_retention_90d"] = run_causal_battery(
        ret_panel, "core_expert_retention_90d", "Core Veteran Expert 90-Day Retention (<=2023-12)", n_boot=999
    )

    print("\n=== THREE-REGIME SPLIT (EARLY AI WAVE vs STRIKE vs POST-STRIKE) ===", flush=True)
    regime_res = {}
    for col in [
        "ans_ai_style_index",
        "ans_list_rate",
        "ans_bold_hdr_rate",
        "ans_downvote_share_14d",
        "ans_comm_ai_mention_rate_14d",
        "q_comm_ai_mention_rate_14d",
        "mean_log_first_ans_hr",
        "log_active_core_experts",
        "core_expert_answer_share",
    ]:
        regime_res[col] = fit_three_regime_twfe(main_m, col)
        r = regime_res[col]
        print(
            f"  [{col:28s}] Early={r['early_wave_2212_2304']['coef']:+.4f} (p={r['early_wave_2212_2304']['p_cluster']:.3f}) | "
            f"Strike={r['strike_2305_2308']['coef']:+.4f} (p={r['strike_2305_2308']['p_cluster']:.3f}) | "
            f"PostStrike={r['post_strike_2309_2402']['coef']:+.4f} (p={r['post_strike_2309_2402']['p_cluster']:.3f})",
            flush=True,
        )

    # Per-discipline Conley-Taber heterogeneity for key supply outcomes
    supply_het = {}
    for col in ["ans_ai_style_index", "mean_log_first_ans_hr", "core_expert_answer_share", "ans_comm_ai_mention_rate_14d"]:
        supply_het[col] = {}
        for s in stem_sites:
            supply_het[col][s] = conley_taber_single_site_did(main_m, s, col, control_sites)

    # Within-Answerer Longitudinal Analysis
    wa_res = analyze_within_answerers(df_wa)
    print("\n=== WITHIN-ANSWERER LONGITUDINAL SUMMARY ===")
    for st, vals in wa_res.items():
        print(f"  [{st}] d_log_words diff={vals['delta_log_words']['diff_in_deltas']:+.4f} (p={vals['delta_log_words']['mwu_p']:.3e}), "
              f"d_list diff={vals['delta_list_rate']['diff_in_deltas']:+.4f} (p={vals['delta_list_rate']['mwu_p']:.3e})")

    # Companion Educator & Academia sites descriptive summary
    comp_m = df_m[df_m["treated"] == -1].copy()
    comp_summary = {}
    for s, sdf in comp_m.groupby("site"):
        pre = sdf[sdf["post_chatgpt"] == 0]
        post = sdf[sdf["post_chatgpt"] == 1]
        comp_summary[s] = {
            "q_ai_mention_pre": round(float(pre["q_comm_ai_mention_rate_14d"].mean()), 5),
            "q_ai_mention_post": round(float(post["q_comm_ai_mention_rate_14d"].mean()), 5),
            "ans_ai_mention_pre": round(float(pre["ans_comm_ai_mention_rate_14d"].mean()), 5),
            "ans_ai_mention_post": round(float(post["ans_comm_ai_mention_rate_14d"].mean()), 5),
            "close_dup_pre": round(float(pre["close_dup_rate_14d"].mean()), 5),
            "close_dup_post": round(float(post["close_dup_rate_14d"].mean()), 5),
            "core_expert_share_pre": round(float(pre["core_expert_answer_share"].mean()), 5),
            "core_expert_share_post": round(float(post["core_expert_answer_share"].mean()), 5),
        }

    out_payload = {
        "experiment": "exp08_supply_experts_and_ai_answers",
        "elapsed_sec": round(time.time() - t0, 2),
        "supply_panel_causal": causal_res,
        "three_regime_split": regime_res,
        "supply_conley_taber": supply_het,
        "within_answerer_longitudinal": wa_res,
        "companion_educator_descriptive": comp_summary,
    }
    out_path = ROOT / "experiments" / "exp08_supply_experts_and_ai_answers_metrics.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} ({out_payload['elapsed_sec']}s)")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
