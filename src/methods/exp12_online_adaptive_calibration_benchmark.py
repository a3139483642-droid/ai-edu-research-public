"""Exp 12: Strictly Delay-Aware Online Adaptive Recalibration & Subgroup Fairness Benchmark.

Phase 3 engineering extension of Pillar 6 (Exp 09 / 09B) on the chronological STEM
14-day answerability benchmark (N = 207,242 STEM questions, 2019-07..2024-02, zero
modification to MANIFEST.sha256 frozen files):

  1. Enforces exact 14-day label maturation embargo: when predicting questions in test
     month m (starting at day_1(m)), ONLY historical questions with
     `creation_ts <= day_1(m) - 14 days` have realized `answered_14d` labels.
  2. Benchmarks 7 strictly causal protocols on frozen Pre-AI Zero-OOV Hash-Novelty HistGBDT:
     - M0: Static Pre-AI (no recalibration)
     - M1: Static Q1 Platt (Phase 2 baseline, fit 2022-12..2023-02, evaluated 2023-03..2024-02)
     - M2: Delay-Aware Online Global Prior-Odds Shift (trailing 60d matured window)
     - M3: Delay-Aware Online Global Platt Scaling (trailing 60d matured window)
     - M4: Delay-Aware Online Per-Site Platt Scaling (trailing 90d matured window)
     - M5: Delay-Aware Online Per-Site EWMA Prior Shift (30d half-life, O(1) streaming)
     - M6: Expensive Quarterly Full HistGBDT Retraining (trailing 24-month matured window)
  3. Audits Subgroup Calibration Fairness (ECE & Signed Overconfidence Bias E[p]-E[y]) across:
     - All 4 STEM disciplines (cs, chemistry, stats, physics)
     - Strictly causal User Tenure (First-Time/Low-Tenure vs Experienced askers)
     - Question Complexity Quartiles (Q1 Short vs Q4 Long/Elaborate)
     - Moderation Regimes (Pre-AI, Early Wave, Strike, Post-Strike)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp09_temporal_concept_drift_ml import compute_ece  # noqa: E402


def make_gbdt_pipe(feat_cols: List[str], cat_cols: List[str]) -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", feat_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])),
        ("clf", HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.06, min_samples_leaf=50, random_state=42
        )),
    ])


def eval_summary(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "n": int(len(y)),
        "pos_rate": round(float(y.mean()), 5),
        "mean_pred": round(float(p_c.mean()), 5),
        "signed_bias": round(float(p_c.mean() - y.mean()), 5),
        "roc_auc": round(float(roc_auc_score(y, p_c)), 5) if len(np.unique(y)) > 1 else None,
        "brier": round(float(brier_score_loss(y, p_c)), 5),
        "log_loss": round(float(log_loss(y, p_c)), 5),
        "ece": round(compute_ece(y, p_c), 5),
    }


def paired_boot_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, metric_fn, n_boot: int = 400, seed: int = 42) -> Dict[str, float]:
    """Paired bootstrap of metric(p_a) - metric(p_b); negative means p_a has lower error."""
    obs = float(metric_fn(y, p_a) - metric_fn(y, p_b))
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = float(metric_fn(y[idx], p_a[idx]) - metric_fn(y[idx], p_b[idx]))
    se = float(diffs.std(ddof=1))
    pv = float(2.0 * (1.0 - norm.cdf(abs(obs / se)))) if se > 1e-12 else 1.0
    return {
        "diff": round(obs, 5),
        "se": round(se, 5),
        "ci95": [round(float(np.quantile(diffs, 0.025)), 5), round(float(np.quantile(diffs, 0.975)), 5)],
        "p_value": float(f"{pv:.3e}"),
    }


def fit_platt(z_cal: np.ndarray, y_cal: np.ndarray, z_test: np.ndarray, min_n: int = 60) -> np.ndarray:
    if len(y_cal) < min_n or len(np.unique(y_cal)) < 2:
        # Fallback to prior-odds shift if window is tiny
        pi_hat = float(np.clip(expit(z_cal).mean(), 1e-4, 1.0 - 1e-4))
        pi_true = float(np.clip(y_cal.mean(), 1e-4, 1.0 - 1e-4))
        return expit(z_test + (logit(pi_true) - logit(pi_hat)))
    lr = LogisticRegression(C=10.0, max_iter=300)
    lr.fit(z_cal.reshape(-1, 1), y_cal)
    return lr.predict_proba(z_test.reshape(-1, 1))[:, 1]


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(
        v2_dir / "v2_questions_2018_2024.parquet",
        columns=[
            "site", "treated", "post_id", "ym", "creation_ts", "owner_user_id",
            "log_words", "has_code", "has_latex", "n_tags",
            "has_hw_tag", "has_hw_cue", "has_att_cue", "answered_14d",
        ],
    )
    df_h = pd.read_parquet(v2_dir / "v2_question_hash_novelty.parquet")

    # Compute strictly causal prior post count per user on full 2018-01..2024-02 STEM history BEFORE merging 2019-07+
    stem_all = df_q[df_q["treated"] == 1].copy()
    stem_all["ts"] = pd.to_datetime(stem_all["creation_ts"], utc=True)
    stem_all = stem_all.sort_values(["site", "ts", "post_id"]).reset_index(drop=True)
    stem_all["uid_key"] = stem_all["site"] + "_" + stem_all["owner_user_id"].astype(str)
    # Cumulative prior posts strictly before current post (anonymous users set to -1)
    prior_cnt = stem_all.groupby("uid_key").cumcount()
    stem_all["prior_posts_causal"] = np.where(stem_all["owner_user_id"] > 0, prior_cnt, -1)

    df = stem_all.merge(df_h[["site", "post_id", "hash_nn1_novelty", "hash_nn5_novelty"]], on=["site", "post_id"], how="inner")
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df = df.sort_values(["ts", "post_id"]).reset_index(drop=True)

    feat_cols = [
        "log_words", "has_code", "has_latex", "n_tags",
        "has_hw_tag", "has_hw_cue", "has_att_cue",
        "month_sin", "month_cos", "hash_nn1_novelty", "hash_nn5_novelty",
    ]
    cat_cols = ["site"]

    tr = df[(df["ym"] >= "2019-07") & (df["ym"] <= "2021-12")].copy()
    vp = df[(df["ym"] >= "2022-01") & (df["ym"] <= "2022-11")].copy()
    tp = df[(df["ym"] >= "2022-12") & (df["ym"] <= "2024-02")].copy()

    # Fit frozen Pre-AI base model once
    print(f"[Fit] Training Frozen Pre-AI Zero-OOV Hash-Novelty HistGBDT (n={len(tr)})...", flush=True)
    base_pipe = make_gbdt_pipe(feat_cols, cat_cols)
    base_pipe.fit(tr[feat_cols + cat_cols], tr["answered_14d"].to_numpy(dtype=np.int32))

    # Score all 2022-01..2024-02 posts with frozen Pre-AI model
    eval_pool = df[df["ym"] >= "2022-01"].copy().reset_index(drop=True)
    eval_pool["p_raw"] = np.clip(base_pipe.predict_proba(eval_pool[feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)
    eval_pool["z_raw"] = logit(eval_pool["p_raw"].to_numpy())

    # Post-ChatGPT test months: 2022-12 .. 2024-02 (15 months)
    post_yms = sorted(tp["ym"].unique())
    eval_pool["p_m0_static"] = eval_pool["p_raw"]
    eval_pool["p_m1_static_q1_platt"] = np.nan
    eval_pool["p_m2_online_prior_60d"] = np.nan
    eval_pool["p_m3_online_platt_60d"] = np.nan
    eval_pool["p_m4_online_site_platt_90d"] = np.nan
    eval_pool["p_m5_online_ewma_site_30d"] = np.nan
    eval_pool["p_m6_quarterly_retrain"] = np.nan

    # Fit M1 (Static Q1 Platt) strictly on matured Q1 labels (creation_ts <= 2023-03-01 - 14d = 2023-02-15)
    q1_cutoff = pd.Timestamp("2023-03-01", tz="UTC") - pd.Timedelta(days=14)
    q1_cal = eval_pool[(eval_pool["ym"] >= "2022-12") & (eval_pool["ts"] <= q1_cutoff)]
    later_mask = eval_pool["ym"] >= "2023-03"
    eval_pool.loc[later_mask, "p_m1_static_q1_platt"] = fit_platt(
        q1_cal["z_raw"].to_numpy(), q1_cal["answered_14d"].to_numpy(), eval_pool.loc[later_mask, "z_raw"].to_numpy()
    )

    # Strictly causal delay-aware rolling calibration for EVERY post month ym in 2022-12..2024-02
    print("[Online] Running strictly 14-day-embargoed monthly online calibration (M2-M5)...", flush=True)
    for ym in post_yms:
        m_start = pd.Timestamp(f"{ym}-01", tz="UTC")
        embargo_end = m_start - pd.Timedelta(days=14)
        te_mask = eval_pool["ym"] == ym
        z_te = eval_pool.loc[te_mask, "z_raw"].to_numpy()

        # M2 & M3: Global 60-day matured window [embargo_end - 60d, embargo_end]
        w60 = eval_pool[(eval_pool["ts"] > embargo_end - pd.Timedelta(days=60)) & (eval_pool["ts"] <= embargo_end)]
        pi_hat = float(np.clip(w60["p_raw"].mean(), 1e-4, 1.0 - 1e-4))
        pi_true = float(np.clip(w60["answered_14d"].mean(), 1e-4, 1.0 - 1e-4))
        eval_pool.loc[te_mask, "p_m2_online_prior_60d"] = expit(z_te + (logit(pi_true) - logit(pi_hat)))
        eval_pool.loc[te_mask, "p_m3_online_platt_60d"] = fit_platt(
            w60["z_raw"].to_numpy(), w60["answered_14d"].to_numpy(), z_te
        )

        # M4: Per-Site 90-day matured window Platt
        w90 = eval_pool[(eval_pool["ts"] > embargo_end - pd.Timedelta(days=90)) & (eval_pool["ts"] <= embargo_end)]
        # M5: Per-Site EWMA (half-life = 30 days) over all matured 2022+ history <= embargo_end
        w_hist = eval_pool[eval_pool["ts"] <= embargo_end]
        for site in ["cs", "chemistry", "stats", "physics"]:
            s_te_mask = te_mask & (eval_pool["site"] == site)
            if not s_te_mask.any():
                continue
            z_s_te = eval_pool.loc[s_te_mask, "z_raw"].to_numpy()

            w90_s = w90[w90["site"] == site]
            eval_pool.loc[s_te_mask, "p_m4_online_site_platt_90d"] = fit_platt(
                w90_s["z_raw"].to_numpy(), w90_s["answered_14d"].to_numpy(), z_s_te, min_n=40
            )

            wh_s = w_hist[w_hist["site"] == site]
            age_days = (embargo_end - wh_s["ts"]).dt.total_seconds().to_numpy() / 86400.0
            weights = np.power(0.5, age_days / 30.0)
            w_sum = weights.sum()
            pi_h_ewma = float(np.clip(np.sum(weights * wh_s["p_raw"].to_numpy()) / w_sum, 1e-4, 1.0 - 1e-4))
            pi_t_ewma = float(np.clip(np.sum(weights * wh_s["answered_14d"].to_numpy()) / w_sum, 1e-4, 1.0 - 1e-4))
            eval_pool.loc[s_te_mask, "p_m5_online_ewma_site_30d"] = expit(z_s_te + (logit(pi_t_ewma) - logit(pi_h_ewma)))

    # M6: Expensive Quarterly Full HistGBDT Retraining (trailing 24 months matured data)
    print("[Retrain] Running expensive quarterly full HistGBDT retraining benchmark (M6)...", flush=True)
    quarters = [
        ("2022-12", ["2022-12", "2023-01", "2023-02"]),
        ("2023-03", ["2023-03", "2023-04", "2023-05"]),
        ("2023-06", ["2023-06", "2023-07", "2023-08"]),
        ("2023-09", ["2023-09", "2023-10", "2023-11"]),
        ("2023-12", ["2023-12", "2024-01", "2024-02"]),
    ]
    for q_start_ym, q_yms in quarters:
        q_start = pd.Timestamp(f"{q_start_ym}-01", tz="UTC")
        embargo_end = q_start - pd.Timedelta(days=14)
        win_start = embargo_end - pd.Timedelta(days=730)
        q_tr = df[(df["ts"] > win_start) & (df["ts"] <= embargo_end)]
        q_pipe = make_gbdt_pipe(feat_cols, cat_cols)
        q_pipe.fit(q_tr[feat_cols + cat_cols], q_tr["answered_14d"].to_numpy(dtype=np.int32))
        q_te_mask = eval_pool["ym"].isin(q_yms)
        eval_pool.loc[q_te_mask, "p_m6_quarterly_retrain"] = np.clip(
            q_pipe.predict_proba(eval_pool.loc[q_te_mask, feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5
        )

    # =========================================================================
    # Aggregate Benchmarks (Full 15m Post: 2022-12..2024-02 AND Later 12m: 2023-03..2024-02)
    # =========================================================================
    post_df = eval_pool[eval_pool["ym"] >= "2022-12"].copy()
    later_df = eval_pool[eval_pool["ym"] >= "2023-03"].copy()
    pre_df = eval_pool[eval_pool["ym"] < "2022-12"].copy()

    methods_full = [
        ("M0_static_pre_ai", "p_m0_static"),
        ("M2_online_prior_60d", "p_m2_online_prior_60d"),
        ("M3_online_platt_60d", "p_m3_online_platt_60d"),
        ("M4_online_site_platt_90d", "p_m4_online_site_platt_90d"),
        ("M5_online_ewma_site_30d", "p_m5_online_ewma_site_30d"),
        ("M6_quarterly_full_retrain", "p_m6_quarterly_retrain"),
    ]
    methods_later = [
        ("M0_static_pre_ai", "p_m0_static"),
        ("M1_static_q1_platt", "p_m1_static_q1_platt"),
        ("M2_online_prior_60d", "p_m2_online_prior_60d"),
        ("M3_online_platt_60d", "p_m3_online_platt_60d"),
        ("M4_online_site_platt_90d", "p_m4_online_site_platt_90d"),
        ("M5_online_ewma_site_30d", "p_m5_online_ewma_site_30d"),
        ("M6_quarterly_full_retrain", "p_m6_quarterly_retrain"),
    ]

    full_15m_table = {
        name: eval_summary(post_df["answered_14d"].to_numpy(), post_df[col].to_numpy())
        for name, col in methods_full
    }
    later_12m_table = {
        name: eval_summary(later_df["answered_14d"].to_numpy(), later_df[col].to_numpy())
        for name, col in methods_later
    }

    # Monthly ECE trajectory across 2022-12..2024-02 for plotting!
    monthly_traj = []
    for ym in post_yms:
        g = post_df[post_df["ym"] == ym]
        y_g = g["answered_14d"].to_numpy()
        row = {"ym": ym, "n": int(len(g)), "pos_rate": round(float(y_g.mean()), 5)}
        for name, col in methods_full:
            row[f"ece_{name}"] = round(compute_ece(y_g, g[col].to_numpy()), 5)
            row[f"bias_{name}"] = round(float(g[col].mean() - y_g.mean()), 5)
        monthly_traj.append(row)

    # Paired bootstrap statistical significance tests (on full 15m and later 12m)
    y_post = post_df["answered_14d"].to_numpy()
    y_later = later_df["answered_14d"].to_numpy()
    sig_tests = {
        "full15m_M4_vs_M0_ece": paired_boot_diff(y_post, post_df["p_m4_online_site_platt_90d"].to_numpy(), post_df["p_m0_static"].to_numpy(), compute_ece),
        "full15m_M5_vs_M0_ece": paired_boot_diff(y_post, post_df["p_m5_online_ewma_site_30d"].to_numpy(), post_df["p_m0_static"].to_numpy(), compute_ece),
        "full15m_M3_vs_M0_ece": paired_boot_diff(y_post, post_df["p_m3_online_platt_60d"].to_numpy(), post_df["p_m0_static"].to_numpy(), compute_ece),
        "full15m_M4_vs_M6_retrain_ece": paired_boot_diff(y_post, post_df["p_m4_online_site_platt_90d"].to_numpy(), post_df["p_m6_quarterly_retrain"].to_numpy(), compute_ece),
        "full15m_M4_vs_M6_retrain_brier": paired_boot_diff(y_post, post_df["p_m4_online_site_platt_90d"].to_numpy(), post_df["p_m6_quarterly_retrain"].to_numpy(), brier_score_loss),
        "full15m_M5_vs_M6_retrain_ece": paired_boot_diff(y_post, post_df["p_m5_online_ewma_site_30d"].to_numpy(), post_df["p_m6_quarterly_retrain"].to_numpy(), compute_ece),
        "full15m_M5_vs_M6_retrain_brier": paired_boot_diff(y_post, post_df["p_m5_online_ewma_site_30d"].to_numpy(), post_df["p_m6_quarterly_retrain"].to_numpy(), brier_score_loss),
        "later12m_M3_vs_M1_staticQ1_ece": paired_boot_diff(y_later, later_df["p_m3_online_platt_60d"].to_numpy(), later_df["p_m1_static_q1_platt"].to_numpy(), compute_ece),
        "later12m_M4_vs_M1_staticQ1_ece": paired_boot_diff(y_later, later_df["p_m4_online_site_platt_90d"].to_numpy(), later_df["p_m1_static_q1_platt"].to_numpy(), compute_ece),
        "later12m_M5_vs_M1_staticQ1_ece": paired_boot_diff(y_later, later_df["p_m5_online_ewma_site_30d"].to_numpy(), later_df["p_m1_static_q1_platt"].to_numpy(), compute_ece),
    }

    # =========================================================================
    # Subgroup Calibration Fairness Audit (Discipline, Tenure, Complexity, Regime)
    # =========================================================================
    # Define pre-period log_words quartile cutoffs (strictly frozen on Val-Pre 2022)
    q25_lw, q75_lw = float(pre_df["log_words"].quantile(0.25)), float(pre_df["log_words"].quantile(0.75))

    def audit_subgroups(sub_df: pd.DataFrame, group_masks: Dict[str, np.ndarray]) -> Dict[str, object]:
        res = {}
        for gname, mask in group_masks.items():
            g = sub_df[mask]
            y_g = g["answered_14d"].to_numpy()
            res[gname] = {
                "n": int(len(g)),
                "pos_rate": round(float(y_g.mean()), 5),
                "M0_static": eval_summary(y_g, g["p_m0_static"].to_numpy()),
                "M4_online_site_platt": eval_summary(y_g, g["p_m4_online_site_platt_90d"].to_numpy()),
                "M5_online_ewma_site": eval_summary(y_g, g["p_m5_online_ewma_site_30d"].to_numpy()),
                "M6_quarterly_retrain": eval_summary(y_g, g["p_m6_quarterly_retrain"].to_numpy()),
            }
        return res

    subgroups = {
        "by_site": audit_subgroups(post_df, {s: (post_df["site"] == s).to_numpy() for s in ["cs", "chemistry", "stats", "physics"]}),
        "by_causal_tenure": audit_subgroups(post_df, {
            "first_time_asker_0prior": (post_df["prior_posts_causal"] == 0).to_numpy(),
            "low_tenure_1_4prior": ((post_df["prior_posts_causal"] >= 1) & (post_df["prior_posts_causal"] <= 4)).to_numpy(),
            "veteran_5plus_prior": (post_df["prior_posts_causal"] >= 5).to_numpy(),
        }),
        "by_complexity_quartile": audit_subgroups(post_df, {
            "Q1_short_simple": (post_df["log_words"] <= q25_lw).to_numpy(),
            "Q2_Q3_medium": ((post_df["log_words"] > q25_lw) & (post_df["log_words"] < q75_lw)).to_numpy(),
            "Q4_long_elaborate": (post_df["log_words"] >= q75_lw).to_numpy(),
        }),
        "by_regime": audit_subgroups(post_df, {
            "early_wave_22_12_to_23_04": (post_df["ym"] <= "2023-04").to_numpy(),
            "strike_23_05_to_23_08": post_df["ym"].isin(["2023-05", "2023-06", "2023-07", "2023-08"]).to_numpy(),
            "post_strike_23_09_to_24_02": (post_df["ym"] >= "2023-09").to_numpy(),
        }),
    }

    # Also record Val-Pre baseline ECE by subgroup for Pre->Post comparison
    val_pre_subgroups = {
        "overall": eval_summary(pre_df["answered_14d"].to_numpy(), pre_df["p_m0_static"].to_numpy()),
        "by_site": {s: eval_summary(pre_df.loc[pre_df["site"] == s, "answered_14d"].to_numpy(), pre_df.loc[pre_df["site"] == s, "p_m0_static"].to_numpy()) for s in ["cs", "chemistry", "stats", "physics"]},
        "by_causal_tenure": {
            "first_time_asker_0prior": eval_summary(pre_df.loc[pre_df["prior_posts_causal"] == 0, "answered_14d"].to_numpy(), pre_df.loc[pre_df["prior_posts_causal"] == 0, "p_m0_static"].to_numpy()),
            "veteran_5plus_prior": eval_summary(pre_df.loc[pre_df["prior_posts_causal"] >= 5, "answered_14d"].to_numpy(), pre_df.loc[pre_df["prior_posts_causal"] >= 5, "p_m0_static"].to_numpy()),
        },
        "by_complexity_quartile": {
            "Q1_short_simple": eval_summary(pre_df.loc[pre_df["log_words"] <= q25_lw, "answered_14d"].to_numpy(), pre_df.loc[pre_df["log_words"] <= q25_lw, "p_m0_static"].to_numpy()),
            "Q4_long_elaborate": eval_summary(pre_df.loc[pre_df["log_words"] >= q75_lw, "answered_14d"].to_numpy(), pre_df.loc[pre_df["log_words"] >= q75_lw, "p_m0_static"].to_numpy()),
        },
    }

    out = {
        "experiment": "exp12_online_adaptive_calibration_benchmark",
        "embargo_days": 14,
        "val_pre_baseline": val_pre_subgroups,
        "post_full_15m_2022_12_to_2024_02": full_15m_table,
        "post_later_12m_2023_03_to_2024_02": later_12m_table,
        "paired_bootstrap_tests": sig_tests,
        "monthly_trajectory": monthly_traj,
        "subgroup_fairness_audit": subgroups,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp12_online_adaptive_calibration_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
