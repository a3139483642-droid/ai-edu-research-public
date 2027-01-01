"""Exp 07: Governance Close-Reason Decomposition & Zero-Leakage Rolling Archive-NN Semantic Novelty.

Tests the core causal mechanism behind the v1 Complexity Ratchet:
  Does generative AI divert routine/textbook/near-duplicate questions out of STEM Q&A
  communities (lowering Duplicate & Off-Topic/Homework closures while raising out-of-distribution
  Semantic Novelty to the prior historical archive), OR is the complexity rise merely verbose
  LLM-generated slop (which would raise Unclear closures & Downvote shares instead)?

Zero-Leakage & Anti-Confounding Contracts:
  1. Verifies frozen MANIFEST.sha256 before and after execution.
  2. Governance metrics use strict 14-day post-creation windows (zero right-censoring).
  3. Archive-NN Semantic Novelty:
     - TF-IDF vocabulary & IDF weights fitted STRICTLY on pre-ChatGPT questions (< 2022-12) per site.
     - For every month t in [2019-07 .. 2024-02], compares questions in month t against a
       FIXED-LENGTH rolling 18-month prior window [t-18, t-1] subsampled to a FIXED site-specific
       reference size M_s = min(1500, min_t |A_{s, [t-18, t-1]}|). This completely eliminates
       mechanical nearest-neighbor distance shrinkage from growing archive size!
     - Runs both site-month causal inference (Full-Rank TWFE + Wild Bootstrap + Exact 210-combo
       Alg-4 SDID + Event Study) AND question-level Within-User + Top-100 Tag-FE regressions
       controlling explicitly for log_words (ruling out length artifacts).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import (  # noqa: E402
    _build_fullrank_fe_matrix,
    _fit_fullrank_did_with_bootstrap,
    run_event_study,
)
from exp06_corrected_sdid_and_heterogeneity import (  # noqa: E402
    conley_taber_single_site_did,
    fit_sdid_alg4_exact,
)


def run_causal_battery(panel: pd.DataFrame, outcome: str, label: str, n_boot: int = 500) -> Dict[str, object]:
    sub = panel.dropna(subset=[outcome]).copy()
    sub["did"] = (sub["treated"] * sub["post_chatgpt"]).astype(np.float64)
    sub["tr_strike"] = (sub["treated"] * sub["is_strike"]).astype(np.float64)
    twfe = _fit_fullrank_did_with_bootstrap(
        sub, outcome, ["did", "tr_strike"], term="did", include_site_month=True, n_boot=n_boot, seed=42
    )
    sdid = fit_sdid_alg4_exact(sub, outcome, treat_ym="2022-12", n_placebo=210)
    avail_post = len([m for m in sorted(sub["ym"].unique()) if m > "2022-11"])
    es = run_event_study(sub, outcome, ref_ym="2022-11", min_k=-12, max_k=min(14, avail_post))
    post_pts = [pt["coef"] for pt in es["curve"] if pt["k"] >= 1]
    post_mean = float(np.mean(post_pts)) if post_pts else np.nan

    # Pre-period placebos (strictly < 2022-12)
    pre_only = sub[sub["ym"] < "2022-12"].copy()
    placebos = {}
    for p_ym in ("2020-12", "2021-12"):
        p_df = pre_only.copy()
        p_df["did"] = ((p_df["treated"] == 1) & (p_df["ym"] >= p_ym)).astype(np.float64)
        p_res = _fit_fullrank_did_with_bootstrap(
            p_df, outcome, ["did"], term="did", include_site_month=True, n_boot=300, seed=42
        )
        placebos[p_ym] = {
            "estimate": round(p_res["estimate"], 5),
            "se_cluster": round(p_res["se_cluster"], 5),
            "p_boot": round(p_res["p_boot"], 4),
        }

    # Means pre vs post for STEM vs Control
    means = {}
    for tr, gname in [(1, "stem"), (0, "control")]:
        for po, pname in [(0, "pre"), (1, "post")]:
            v = sub.loc[(sub["treated"] == tr) & (sub["post_chatgpt"] == po), outcome]
            means[f"{gname}_{pname}"] = round(float(v.mean()), 5)

    out = {
        "outcome": outcome,
        "label": label,
        "means": means,
        "twfe": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in twfe.items()},
        "sdid_alg4_exact": sdid,
        "event_study_pretrend_p": round(float(es["pre_trends_wald_p_hc3"]), 4),
        "event_study_pretrend_chi2": round(float(es["pre_trends_wald_stat_hc3"]), 4),
        "event_study_post_mean": round(post_mean, 5),
        "event_study_series": es["curve"],
        "placebos": placebos,
    }
    print(
        f"[{outcome:28s}] TWFE={twfe['estimate']:+.5f} (p_cl={twfe['p_cluster']:.4f}, p_boot={twfe['p_boot']:.4f}) | "
        f"SDID={sdid['tau_sdid']:+.5f} (p_ex={sdid['p_exact_randomization']:.4f}) | "
        f"PreTrend p={es['pre_trends_wald_p_hc3']:.4f}",
        flush=True,
    )
    return out


def compute_rolling_archive_novelty(df_q: pd.DataFrame, lookback_months: int = 18, max_ref: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly zero-leakage, fixed-window, fixed-M_s Archive-NN Semantic Novelty."""
    rng = np.random.default_rng(seed)
    main_q = df_q[df_q["treated"].isin([0, 1])].copy()
    all_yms = sorted(main_q["ym"].unique())
    ym_to_idx = {ym: i for i, ym in enumerate(all_yms)}
    main_q["ym_idx"] = main_q["ym"].map(ym_to_idx)

    # Evaluation starts at index == lookback_months (i.e. 2019-07 when panel starts 2018-01)
    eval_yms = all_yms[lookback_months:]
    monthly_records: List[dict] = []
    q_nov_chunks: List[pd.DataFrame] = []

    print(f"\nComputing Zero-Leakage Rolling {lookback_months}m Archive-NN Novelty across 14 sites ({len(eval_yms)} months)...", flush=True)
    for site, sdf in main_q.groupby("site"):
        t0 = time.time()
        sdf = sdf.reset_index(drop=True)
        treated = int(sdf["treated"].iloc[0])
        group = str(sdf["group"].iloc[0])

        # Fit TF-IDF STRICTLY on pre-ChatGPT questions (< 2022-12) for zero vocabulary/IDF leakage!
        pre_texts = sdf.loc[sdf["ym"] < "2022-12", "text_clean"].fillna("").tolist()
        vec = TfidfVectorizer(
            max_features=20000,
            min_df=3,
            max_df=0.85,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
            token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
        )
        vec.fit(pre_texts)
        X_all = vec.transform(sdf["text_clean"].fillna("").tolist()).tocsr()

        # Precompute indices per ym_idx
        idx_by_m: Dict[int, np.ndarray] = {}
        for m_idx, grp_idx in sdf.groupby("ym_idx").groups.items():
            idx_by_m[int(m_idx)] = np.asarray(grp_idx, dtype=np.int64)

        # Determine FIXED site-specific reference bank size M_s across all eval months
        # (ensures zero mechanical drift from changing archive size!)
        win_sizes = []
        for ym in eval_yms:
            mi = ym_to_idx[ym]
            cnt = sum(len(idx_by_m.get(j, ())) for j in range(mi - lookback_months, mi))
            win_sizes.append(cnt)
        M_s = min(max_ref, min(win_sizes))
        if M_s < 100:
            print(f"  [WARN] {site} small window M_s={M_s}", flush=True)

        nn1_arr = np.full(len(sdf), np.nan, dtype=np.float64)
        nn5_arr = np.full(len(sdf), np.nan, dtype=np.float64)

        for ym in eval_yms:
            mi = ym_to_idx[ym]
            q_idx = idx_by_m.get(mi)
            if q_idx is None or len(q_idx) == 0:
                continue
            ref_pool = np.concatenate([idx_by_m[j] for j in range(mi - lookback_months, mi) if j in idx_by_m])
            if len(ref_pool) > M_s:
                ref_idx = rng.choice(ref_pool, size=M_s, replace=False)
            else:
                ref_idx = ref_pool

            X_q = X_all[q_idx]
            X_r = X_all[ref_idx]
            # Exact sparse cosine similarity (both rows are L2-normalized)
            # Process in chunks of 512 to keep peak RAM tiny
            n_q = X_q.shape[0]
            q_nn1 = np.empty(n_q, dtype=np.float64)
            q_nn5 = np.empty(n_q, dtype=np.float64)
            X_r_T = X_r.T.tocsc()
            for start in range(0, n_q, 512):
                end = min(start + 512, n_q)
                sims = (X_q[start:end] @ X_r_T).toarray()
                # Top-5 cosine similarities per question
                if sims.shape[1] >= 5:
                    top5 = np.partition(sims, -5, axis=1)[:, -5:]
                    q_nn1[start:end] = 1.0 - top5.max(axis=1)
                    q_nn5[start:end] = 1.0 - top5.mean(axis=1)
                else:
                    q_nn1[start:end] = 1.0 - sims.max(axis=1)
                    q_nn5[start:end] = 1.0 - sims.mean(axis=1)

            nn1_arr[q_idx] = q_nn1
            nn5_arr[q_idx] = q_nn5
            monthly_records.append({
                "site": site,
                "group": group,
                "treated": treated,
                "ym": ym,
                "year": int(ym[:4]),
                "month": int(ym[5:7]),
                "post_chatgpt": 1 if ym >= "2022-12" else 0,
                "is_strike": 1 if ym in {"2023-05", "2023-06", "2023-07", "2023-08"} else 0,
                "M_ref": int(M_s),
                "n_q": int(n_q),
                "mean_nn1_novelty": float(np.mean(q_nn1)),
                "mean_nn5_novelty": float(np.mean(q_nn5)),
                "p90_nn1_novelty": float(np.percentile(q_nn1, 90)),
            })

        sdf["nn1_novelty"] = nn1_arr
        sdf["nn5_novelty"] = nn5_arr
        keep_cols = [
            "site", "group", "treated", "post_id", "ym", "owner_user_id",
            "log_words", "has_code", "has_latex", "top_tag", "has_hw_tag",
            "answered_14d", "closed_14d", "closed_dup_14d", "closed_offtopic_14d",
            "nn1_novelty", "nn5_novelty",
        ]
        q_nov_chunks.append(sdf.loc[sdf["nn1_novelty"].notna(), keep_cols].copy())
        print(
            f"  [{site:12s}] M_s={M_s:4d}, eval_Q={int(sdf['nn1_novelty'].notna().sum()):6d}, "
            f"mean_nn1={float(np.nanmean(nn1_arr)):.4f}, {time.time() - t0:.1f}s",
            flush=True,
        )

    df_nov_m = pd.DataFrame(monthly_records)
    df_nov_q = pd.concat(q_nov_chunks, ignore_index=True)
    return df_nov_m, df_nov_q


def run_question_level_novelty_tests(df_nov_q: pd.DataFrame) -> Dict[str, object]:
    """Within-User Novelty & Top-100 Tag-FE Novelty controlling explicitly for log_words."""
    df = df_nov_q.copy()
    df["post"] = (df["ym"] >= "2022-12").astype(np.float64)
    df["strike"] = df["ym"].isin(["2023-05", "2023-06", "2023-07", "2023-08"]).astype(np.float64)

    # 1. Within-User Semantic Novelty (>=2 questions pre & >=2 questions post, valid owner_user_id > 0)
    valid_u = df[df["owner_user_id"] > 0]
    g = valid_u.groupby(["site", "treated", "owner_user_id", "post"]).agg(
        n=("post_id", "size"),
        nn1=("nn1_novelty", "mean"),
        nn5=("nn5_novelty", "mean"),
        lw=("log_words", "mean"),
    ).reset_index()
    piv = g.pivot(index=["site", "treated", "owner_user_id"], columns="post", values=["n", "nn1", "nn5", "lw"])
    piv = piv.dropna()
    piv = piv[(piv[("n", 0.0)] >= 2) & (piv[("n", 1.0)] >= 2)].copy()

    d_nn1 = (piv[("nn1", 1.0)] - piv[("nn1", 0.0)]).to_numpy()
    d_nn5 = (piv[("nn5", 1.0)] - piv[("nn5", 0.0)]).to_numpy()
    d_lw = (piv[("lw", 1.0)] - piv[("lw", 0.0)]).to_numpy()
    tr_mask = piv.index.get_level_values("treated").to_numpy() == 1

    wu_res = {}
    for name, arr in [("nn1_novelty", d_nn1), ("nn5_novelty", d_nn5)]:
        s_vals = arr[tr_mask]
        c_vals = arr[~tr_mask]
        _, p_s = stats.wilcoxon(s_vals)
        _, p_c = stats.wilcoxon(c_vals)
        _, p_diff = stats.mannwhitneyu(s_vals, c_vals, alternative="two-sided")
        # Also regression-adjusted for within-user delta_log_words!
        X_adj = sm.add_constant(np.column_stack([tr_mask.astype(float), d_lw]))
        fit_adj = sm.OLS(arr, X_adj).fit(cov_type="HC3")
        wu_res[name] = {
            "n_stem_users": int(tr_mask.sum()),
            "n_ctrl_users": int((~tr_mask).sum()),
            "stem_delta_mean": round(float(s_vals.mean()), 5),
            "stem_wilcoxon_p": float(p_s),
            "ctrl_delta_mean": round(float(c_vals.mean()), 5),
            "ctrl_wilcoxon_p": float(p_c),
            "diff_in_deltas": round(float(s_vals.mean() - c_vals.mean()), 5),
            "mwu_p": float(p_diff),
            "diff_controlling_delta_log_words": round(float(fit_adj.params[1]), 5),
            "diff_ctrl_lw_se_hc3": round(float(fit_adj.bse[1]), 5),
            "diff_ctrl_lw_p_hc3": float(fit_adj.pvalues[1]),
        }

    # 2. Within-Tag-Month FE on STEM questions (Top-100 tags per STEM site) controlling for log_words!
    stem_q = df[df["treated"] == 1].copy()
    keep_pairs = []
    for s, gdf in stem_q.groupby("site"):
        top_tags = gdf["top_tag"].value_counts().head(100).index
        keep_pairs.append(gdf[gdf["top_tag"].isin(top_tags)])
    sub_tag = pd.concat(keep_pairs, ignore_index=True)
    sub_tag["month"] = sub_tag["ym"].str.slice(5, 7).astype(int)
    sub_tag["cell"] = sub_tag["site"] + "|" + sub_tag["top_tag"] + "|" + sub_tag["month"].astype(str)
    # Keep cells with both pre and post observations
    cell_post_var = sub_tag.groupby("cell")["post"].nunique()
    valid_cells = cell_post_var[cell_post_var == 2].index
    sub_tag = sub_tag[sub_tag["cell"].isin(valid_cells)].copy()
    sub_tag["site_ym"] = sub_tag["site"] + "|" + sub_tag["ym"]

    # Within-cell demeaning (exact Frisch-Waugh-Lovell for absorbed Tag x Site x Month FE)
    tag_fe_res = {}
    for col in ["nn1_novelty", "nn5_novelty"]:
        # Model 1: pure post + strike; Model 2: post + strike + log_words + has_code + has_latex
        for mname, xcols in [
            ("base", ["post", "strike"]),
            ("ctrl_length_struct", ["post", "strike", "log_words", "has_code", "has_latex"]),
        ]:
            cols = [col] + xcols
            demeaned = sub_tag[cols] - sub_tag.groupby("cell")[cols].transform("mean")
            y = demeaned[col].to_numpy(dtype=np.float64)
            X = demeaned[xcols].to_numpy(dtype=np.float64)
            fit_cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub_tag["site_ym"].to_numpy()})
            tag_fe_res[f"{col}_{mname}"] = {
                "n_obs": int(len(sub_tag)),
                "n_cells": int(len(valid_cells)),
                "n_clusters_site_ym": int(sub_tag["site_ym"].nunique()),
                "post_coef": round(float(fit_cl.params[0]), 5),
                "se_site_ym_cluster": round(float(fit_cl.bse[0]), 5),
                "p_site_ym_cluster": float(fit_cl.pvalues[0]),
            }

    return {
        "within_user_novelty": wu_res,
        "stem_tag_fe_novelty": tag_fe_res,
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_m = pd.read_parquet(v2_dir / "v2_monthly_ecosystem_panel.parquet")
    df_q = pd.read_parquet(v2_dir / "v2_questions_2018_2024.parquet")

    main_m = df_m[df_m["treated"].isin([0, 1])].copy()
    control_sites = sorted(main_m.loc[main_m["treated"] == 0, "site"].unique())
    stem_sites = sorted(main_m.loc[main_m["treated"] == 1, "site"].unique())

    print("=== PART A: GOVERNANCE & CLOSE-REASON CAUSAL DECOMPOSITION (14 SITES, 2018-01..2024-02) ===", flush=True)
    gov_outcomes = [
        ("close_rate_14d", "Overall 14d Closure Rate"),
        ("close_dup_rate_14d", "Duplicate Closure Rate (Reason 101)"),
        ("close_offtopic_rate_14d", "Off-Topic / Homework Closure Rate (Reason 102)"),
        ("close_unclear_rate_14d", "Unclear / Needs Details Closure Rate (Reason 103)"),
        ("close_broad_rate_14d", "Too Broad / Needs Focus Closure Rate (Reason 104)"),
        ("dup_link_rate_14d", "Duplicate Link Rate (PostLinks Type 3)"),
        ("edit_rate_14d", "14d Question Edit Rate"),
        ("q_downvote_share_14d", "14d Question Downvote Share"),
        ("q_comm_ai_mention_rate_14d", "14d Question Comment Explicit AI Mention Rate"),
    ]
    gov_results = {}
    for col, lbl in gov_outcomes:
        gov_results[col] = run_causal_battery(main_m, col, lbl, n_boot=999)

    # Per-discipline Conley-Taber heterogeneity for key governance outcomes
    gov_het = {}
    for col in ["close_dup_rate_14d", "close_offtopic_rate_14d", "q_downvote_share_14d"]:
        gov_het[col] = {}
        for s in stem_sites:
            gov_het[col][s] = conley_taber_single_site_did(main_m, s, col, control_sites)

    print("\n=== PART B: ZERO-LEAKAGE ROLLING 18M ARCHIVE-NN SEMANTIC NOVELTY ===", flush=True)
    df_nov_m, df_nov_q = compute_rolling_archive_novelty(df_q, lookback_months=18, max_ref=1500, seed=42)
    df_nov_m.to_parquet(v2_dir / "v2_monthly_semantic_novelty.parquet", index=False)
    df_nov_q[["site", "post_id", "nn1_novelty", "nn5_novelty"]].to_parquet(
        v2_dir / "v2_question_semantic_novelty.parquet", index=False
    )

    nov_causal = {}
    for col, lbl in [
        ("mean_nn1_novelty", "Archive-NN1 Semantic Novelty (Rolling 18m Fixed-M)"),
        ("mean_nn5_novelty", "Archive-NN5 Semantic Novelty (Rolling 18m Fixed-M)"),
        ("p90_nn1_novelty", "Archive-NN1 90th-Percentile Tail Novelty"),
    ]:
        nov_causal[col] = run_causal_battery(df_nov_m, col, lbl, n_boot=999)

    nov_het = {}
    for s in stem_sites:
        nov_het[s] = conley_taber_single_site_did(df_nov_m, s, "mean_nn5_novelty", control_sites)

    nov_micro = run_question_level_novelty_tests(df_nov_q)
    print("\n--- Micro-Level Novelty Summary ---")
    print("Within-User NN5:", nov_micro["within_user_novelty"]["nn5_novelty"])
    print("STEM Tag-FE NN5 (base):", nov_micro["stem_tag_fe_novelty"]["nn5_novelty_base"])
    print("STEM Tag-FE NN5 (+length/struct):", nov_micro["stem_tag_fe_novelty"]["nn5_novelty_ctrl_length_struct"])

    out_payload = {
        "experiment": "exp07_novelty_and_governance",
        "elapsed_sec": round(time.time() - t0, 2),
        "governance_panel_causal": gov_results,
        "governance_conley_taber": gov_het,
        "semantic_novelty_panel_causal": nov_causal,
        "semantic_novelty_conley_taber": nov_het,
        "semantic_novelty_micro": nov_micro,
    }
    out_path = ROOT / "experiments" / "exp07_novelty_and_governance_metrics.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} ({out_payload['elapsed_sec']}s)")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
