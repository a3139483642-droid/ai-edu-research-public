"""Exp 14: Fair Retraining Baselines (M7 Short-Window Monthly, M8 Hybrid), Hyperparameter Sweep, 4-Family Generalization & closed_14d Benchmark.

Closes every remaining ML-benchmark reviewer critique on Exp 12 (strictly enforcing the
exact 14-day label maturation embargo `creation_ts <= month_start - 14d`, zero modification
to MANIFEST.sha256 frozen files):

  Part A — Fair Retraining & Hybrid Comparison (STEM answered_14d, N=44,230, 15m post):
    - M0: Static Pre-AI HistGBDT (train 2019-07..2021-12)
    - M3 / M4 / M5: Zero-retraining Online Platt (60d), Site Platt (90d), O(1) Site EWMA (30d)
    - M6: Standard Quarterly Full HistGBDT Retrain (24m trailing window)
    - M7: Aggressive Monthly Short-Window Full HistGBDT Retrain (6m trailing window, 15 full fits)
    - M8: Hybrid Quarterly 24m Full Retrain + O(1) Per-Site EWMA (30d)
    Reports ECE, Brier, Log-Loss, ROC-AUC, total update wall-clock time (ms), and paired bootstraps.

  Part B — Hyperparameter Sensitivity Sweep (Zero Cherry-Picking):
    - Global Online Platt window W in {30, 60, 90, 120, 180} days
    - Per-Site EWMA half-life h in {14, 30, 45, 60, 90} days

  Part C — Architecture-Agnostic Generalization Across All 4 Model Families & Second Task (closed_14d):
    - answered_14d: LogReg, HistGBDT-Base, HistGBDT+HashNovelty, TF-IDF Lexical LogReg
    - closed_14d:   HistGBDT+HashNovelty, TF-IDF Lexical LogReg
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp09_temporal_concept_drift_ml import compute_ece  # noqa: E402
from exp12_online_adaptive_calibration_benchmark import (  # noqa: E402
    eval_summary,
    fit_platt,
    make_gbdt_pipe,
    paired_boot_diff,
)


def apply_online_calibrators(
    eval_pool: pd.DataFrame,
    p_col: str,
    target_col: str,
    post_yms: List[str],
    platt_window_days: int = 60,
    site_platt_days: int = 90,
    ewma_halflife_days: float = 30.0,
) -> Dict[str, np.ndarray]:
    """Run strictly 14-day-embargoed M3 (Global Platt), M4 (Site Platt), M5 (Site EWMA)."""
    z_all = logit(np.clip(eval_pool[p_col].to_numpy(dtype=np.float64), 1e-5, 1.0 - 1e-5))
    p_all = np.clip(eval_pool[p_col].to_numpy(dtype=np.float64), 1e-5, 1.0 - 1e-5)
    y_all = eval_pool[target_col].to_numpy(dtype=np.int32)
    ts_all = eval_pool["ts"]
    ym_all = eval_pool["ym"].to_numpy()
    site_all = eval_pool["site"].to_numpy()

    out_m3 = np.full(len(eval_pool), np.nan)
    out_m4 = np.full(len(eval_pool), np.nan)
    out_m5 = np.full(len(eval_pool), np.nan)

    t_m3 = t_m4 = t_m5 = 0.0
    for ym in post_yms:
        m_start = pd.Timestamp(f"{ym}-01", tz="UTC")
        embargo_end = m_start - pd.Timedelta(days=14)
        te_mask = ym_all == ym
        z_te = z_all[te_mask]

        t0 = time.perf_counter()
        w_glob = (ts_all > embargo_end - pd.Timedelta(days=platt_window_days)) & (ts_all <= embargo_end)
        w_glob_np = w_glob.to_numpy()
        out_m3[te_mask] = fit_platt(z_all[w_glob_np], y_all[w_glob_np], z_te)
        t_m3 += (time.perf_counter() - t0) * 1000.0

        w_sp = ((ts_all > embargo_end - pd.Timedelta(days=site_platt_days)) & (ts_all <= embargo_end)).to_numpy()
        w_hist = (ts_all <= embargo_end).to_numpy()
        for site in ["cs", "chemistry", "stats", "physics"]:
            s_te = te_mask & (site_all == site)
            if not s_te.any():
                continue
            z_s_te = z_all[s_te]

            t1 = time.perf_counter()
            s_cal = w_sp & (site_all == site)
            out_m4[s_te] = fit_platt(z_all[s_cal], y_all[s_cal], z_s_te, min_n=40)
            t_m4 += (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            s_hist = w_hist & (site_all == site)
            age_days = (embargo_end - ts_all[s_hist]).dt.total_seconds().to_numpy() / 86400.0
            wts = np.power(0.5, age_days / ewma_halflife_days)
            w_sum = wts.sum()
            pi_h = float(np.clip(np.sum(wts * p_all[s_hist]) / w_sum, 1e-4, 1.0 - 1e-4))
            pi_t = float(np.clip(np.sum(wts * y_all[s_hist]) / w_sum, 1e-4, 1.0 - 1e-4))
            out_m5[s_te] = expit(z_s_te + (logit(pi_t) - logit(pi_h)))
            t_m5 += (time.perf_counter() - t2) * 1000.0

    return {
        "m3": out_m3, "m4": out_m4, "m5": out_m5,
        "ms_m3": round(t_m3, 1), "ms_m4": round(t_m4, 1), "ms_m5": round(t_m5, 1),
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(
        v2_dir / "v2_questions_2018_2024.parquet",
        columns=[
            "site", "treated", "post_id", "ym", "creation_ts",
            "log_words", "has_code", "has_latex", "n_tags",
            "has_hw_tag", "has_hw_cue", "has_att_cue",
            "text_clean", "answered_14d", "closed_14d",
        ],
    )
    df_h = pd.read_parquet(v2_dir / "v2_question_hash_novelty.parquet")

    df = df_q[df_q["treated"] == 1].merge(
        df_h[["site", "post_id", "hash_nn1_novelty", "hash_nn5_novelty"]],
        on=["site", "post_id"],
        how="inner",
    )
    df["ts"] = pd.to_datetime(df["creation_ts"], utc=True)
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df = df.sort_values(["ts", "post_id"]).reset_index(drop=True)

    feat_base = ["log_words", "has_code", "has_latex", "n_tags", "has_hw_tag", "has_hw_cue", "has_att_cue", "month_sin", "month_cos"]
    feat_hash = feat_base + ["hash_nn1_novelty", "hash_nn5_novelty"]
    cat_cols = ["site"]

    tr = df[(df["ym"] >= "2019-07") & (df["ym"] <= "2021-12")].copy()
    eval_pool = df[df["ym"] >= "2022-01"].copy().reset_index(drop=True)
    post_mask = (eval_pool["ym"] >= "2022-12").to_numpy()
    post_yms = sorted(eval_pool.loc[post_mask, "ym"].unique())
    y_post_ans = eval_pool.loc[post_mask, "answered_14d"].to_numpy(dtype=np.int32)

    # =========================================================================
    # PART A: Fair Retraining Baselines (M6 Qtr-24m, M7 Monthly-6m, M8 Hybrid)
    # =========================================================================
    print("[Part A] Fitting M0, M6 (Qtr-24m), M7 (Monthly-6m), & M8 (Hybrid Qtr+EWMA)...", flush=True)
    base_pipe = make_gbdt_pipe(feat_hash, cat_cols)
    base_pipe.fit(tr[feat_hash + cat_cols], tr["answered_14d"].to_numpy(dtype=np.int32))
    eval_pool["p_m0"] = np.clip(base_pipe.predict_proba(eval_pool[feat_hash + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)

    cal_base = apply_online_calibrators(eval_pool, "p_m0", "answered_14d", post_yms, 60, 90, 30.0)

    # M6: Quarterly 24m full retrain (also score 2022 Val-Pre with M0 so M8 hybrid has seamless matured history!)
    eval_pool["p_m6"] = eval_pool["p_m0"].copy()
    quarters = [
        ("2022-12", ["2022-12", "2023-01", "2023-02"]),
        ("2023-03", ["2023-03", "2023-04", "2023-05"]),
        ("2023-06", ["2023-06", "2023-07", "2023-08"]),
        ("2023-09", ["2023-09", "2023-10", "2023-11"]),
        ("2023-12", ["2023-12", "2024-01", "2024-02"]),
    ]
    t_m6 = 0.0
    for q_start_ym, q_yms in quarters:
        q_start = pd.Timestamp(f"{q_start_ym}-01", tz="UTC")
        embargo_end = q_start - pd.Timedelta(days=14)
        q_tr = df[(df["ts"] > embargo_end - pd.Timedelta(days=730)) & (df["ts"] <= embargo_end)]
        t_s = time.perf_counter()
        q_pipe = make_gbdt_pipe(feat_hash, cat_cols)
        q_pipe.fit(q_tr[feat_hash + cat_cols], q_tr["answered_14d"].to_numpy(dtype=np.int32))
        t_m6 += (time.perf_counter() - t_s) * 1000.0
        q_te = eval_pool["ym"].isin(q_yms)
        eval_pool.loc[q_te, "p_m6"] = np.clip(q_pipe.predict_proba(eval_pool.loc[q_te, feat_hash + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)

    # M7: Aggressive Monthly Short-Window (6m = 180d) Full HistGBDT Retrain (15 full fits!)
    eval_pool["p_m7_monthly_6m"] = np.nan
    t_m7 = 0.0
    for ym in post_yms:
        m_start = pd.Timestamp(f"{ym}-01", tz="UTC")
        embargo_end = m_start - pd.Timedelta(days=14)
        m_tr = df[(df["ts"] > embargo_end - pd.Timedelta(days=180)) & (df["ts"] <= embargo_end)]
        t_s = time.perf_counter()
        m_pipe = make_gbdt_pipe(feat_hash, cat_cols)
        m_pipe.fit(m_tr[feat_hash + cat_cols], m_tr["answered_14d"].to_numpy(dtype=np.int32))
        t_m7 += (time.perf_counter() - t_s) * 1000.0
        m_te = eval_pool["ym"] == ym
        eval_pool.loc[m_te, "p_m7_monthly_6m"] = np.clip(
            m_pipe.predict_proba(eval_pool.loc[m_te, feat_hash + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5
        )

    # M8: Hybrid Quarterly 24m Full Retrain + O(1) Per-Site EWMA (30d)
    cal_m8 = apply_online_calibrators(eval_pool, "p_m6", "answered_14d", post_yms, 60, 90, 30.0)

    p_m0_p = eval_pool.loc[post_mask, "p_m0"].to_numpy()
    p_m3_p = cal_base["m3"][post_mask]
    p_m4_p = cal_base["m4"][post_mask]
    p_m5_p = cal_base["m5"][post_mask]
    p_m6_p = eval_pool.loc[post_mask, "p_m6"].to_numpy()
    p_m7_p = eval_pool.loc[post_mask, "p_m7_monthly_6m"].to_numpy()
    p_m8_p = cal_m8["m5"][post_mask]

    part_a = {
        "M0_static_pre_ai": {**eval_summary(y_post_ans, p_m0_p), "update_ms": 0.0},
        "M3_online_platt_60d": {**eval_summary(y_post_ans, p_m3_p), "update_ms": cal_base["ms_m3"]},
        "M4_online_site_platt_90d": {**eval_summary(y_post_ans, p_m4_p), "update_ms": cal_base["ms_m4"]},
        "M5_online_ewma_site_30d": {**eval_summary(y_post_ans, p_m5_p), "update_ms": cal_base["ms_m5"]},
        "M6_quarterly_retrain_24m": {**eval_summary(y_post_ans, p_m6_p), "update_ms": round(t_m6, 1)},
        "M7_monthly_retrain_6m": {**eval_summary(y_post_ans, p_m7_p), "update_ms": round(t_m7, 1)},
        "M8_hybrid_qtr24m_plus_ewma30d": {**eval_summary(y_post_ans, p_m8_p), "update_ms": round(t_m6 + cal_m8["ms_m5"], 1)},
        "paired_bootstrap_tests": {
            "M4_vs_M7_monthly6m_ece": paired_boot_diff(y_post_ans, p_m4_p, p_m7_p, compute_ece),
            "M4_vs_M7_monthly6m_brier": paired_boot_diff(y_post_ans, p_m4_p, p_m7_p, brier_score_loss),
            "M4_vs_M7_monthly6m_auc": paired_boot_diff(y_post_ans, p_m4_p, p_m7_p, roc_auc_score),
            "M5_vs_M7_monthly6m_ece": paired_boot_diff(y_post_ans, p_m5_p, p_m7_p, compute_ece),
            "M5_vs_M7_monthly6m_brier": paired_boot_diff(y_post_ans, p_m5_p, p_m7_p, brier_score_loss),
            "M3_vs_M7_monthly6m_ece": paired_boot_diff(y_post_ans, p_m3_p, p_m7_p, compute_ece),
            "M8_hybrid_vs_M5_ece": paired_boot_diff(y_post_ans, p_m8_p, p_m5_p, compute_ece),
            "M8_hybrid_vs_M5_brier": paired_boot_diff(y_post_ans, p_m8_p, p_m5_p, brier_score_loss),
            "M8_hybrid_vs_M5_auc": paired_boot_diff(y_post_ans, p_m8_p, p_m5_p, roc_auc_score),
        },
    }

    # =========================================================================
    # PART B: Hyperparameter Sensitivity Sweep (Platt Window W & EWMA Half-Life h)
    # =========================================================================
    print("[Part B] Running hyperparameter sensitivity sweep (W in 30..180d, h in 14..90d)...", flush=True)
    sweep_platt = {}
    for w_days in [30, 60, 90, 120, 180]:
        c = apply_online_calibrators(eval_pool, "p_m0", "answered_14d", post_yms, platt_window_days=w_days, site_platt_days=w_days, ewma_halflife_days=30.0)
        sweep_platt[f"W_{w_days}d"] = {
            "global_platt": eval_summary(y_post_ans, c["m3"][post_mask]),
            "site_platt": eval_summary(y_post_ans, c["m4"][post_mask]),
        }
    sweep_ewma = {}
    for hl in [14, 30, 45, 60, 90]:
        c = apply_online_calibrators(eval_pool, "p_m0", "answered_14d", post_yms, platt_window_days=60, site_platt_days=90, ewma_halflife_days=float(hl))
        sweep_ewma[f"hl_{hl}d"] = eval_summary(y_post_ans, c["m5"][post_mask])

    # =========================================================================
    # PART C: Architecture-Agnostic Generalization (All 4 Model Families + closed_14d)
    # =========================================================================
    print("[Part C] Evaluating all 4 model families on answered_14d + 2 families on closed_14d...", flush=True)
    part_c: Dict[str, object] = {"answered_14d": {}, "closed_14d": {}}

    # 1. LogReg (Base + HashNovelty)
    lr_pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), feat_hash),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])),
        ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=42)),
    ])
    lr_pipe.fit(tr[feat_hash + cat_cols], tr["answered_14d"].to_numpy(dtype=np.int32))
    eval_pool["p_lr_ans"] = np.clip(lr_pipe.predict_proba(eval_pool[feat_hash + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)

    # 2. HistGBDT-Base (Structural only)
    gb_base = make_gbdt_pipe(feat_base, cat_cols)
    gb_base.fit(tr[feat_base + cat_cols], tr["answered_14d"].to_numpy(dtype=np.int32))
    eval_pool["p_gb_base_ans"] = np.clip(gb_base.predict_proba(eval_pool[feat_base + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)

    # 3. TF-IDF Lexical LogReg (strictly fit on 2019-07..2021-12!)
    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, stop_words="english")
    X_tr_txt = vec.fit_transform(tr["text_clean"].fillna(""))
    X_ev_txt = vec.transform(eval_pool["text_clean"].fillna(""))
    clf_txt_ans = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    clf_txt_ans.fit(X_tr_txt, tr["answered_14d"].to_numpy(dtype=np.int32))
    eval_pool["p_tfidf_ans"] = np.clip(clf_txt_ans.predict_proba(X_ev_txt)[:, 1], 1e-5, 1.0 - 1e-5)

    for mname, pcol in [
        ("logreg_hash", "p_lr_ans"),
        ("hgbdt_base", "p_gb_base_ans"),
        ("hgbdt_hash", "p_m0"),
        ("tfidf_lexical_logreg", "p_tfidf_ans"),
    ]:
        c = apply_online_calibrators(eval_pool, pcol, "answered_14d", post_yms, 60, 90, 30.0)
        s0 = eval_summary(y_post_ans, eval_pool.loc[post_mask, pcol].to_numpy())
        s3 = eval_summary(y_post_ans, c["m3"][post_mask])
        s4 = eval_summary(y_post_ans, c["m4"][post_mask])
        s5 = eval_summary(y_post_ans, c["m5"][post_mask])
        part_c["answered_14d"][mname] = {
            "M0_static": s0,
            "M3_online_platt_60d": s3,
            "M4_online_site_platt_90d": s4,
            "M5_online_ewma_site_30d": s5,
            "ece_reduction_pct_M3": round(100.0 * (1.0 - s3["ece"] / max(s0["ece"], 1e-9)), 2),
            "ece_reduction_pct_M5": round(100.0 * (1.0 - s5["ece"] / max(s0["ece"], 1e-9)), 2),
        }

    # Second task: closed_14d (HistGBDT+Hash & TF-IDF Lexical LogReg)
    y_post_cls = eval_pool.loc[post_mask, "closed_14d"].to_numpy(dtype=np.int32)
    gb_cls = make_gbdt_pipe(feat_hash, cat_cols)
    gb_cls.fit(tr[feat_hash + cat_cols], tr["closed_14d"].to_numpy(dtype=np.int32))
    eval_pool["p_gb_cls"] = np.clip(gb_cls.predict_proba(eval_pool[feat_hash + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)

    clf_txt_cls = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    clf_txt_cls.fit(X_tr_txt, tr["closed_14d"].to_numpy(dtype=np.int32))
    eval_pool["p_tfidf_cls"] = np.clip(clf_txt_cls.predict_proba(X_ev_txt)[:, 1], 1e-5, 1.0 - 1e-5)

    for mname, pcol in [("hgbdt_hash", "p_gb_cls"), ("tfidf_lexical_logreg", "p_tfidf_cls")]:
        c = apply_online_calibrators(eval_pool, pcol, "closed_14d", post_yms, 60, 90, 30.0)
        s0 = eval_summary(y_post_cls, eval_pool.loc[post_mask, pcol].to_numpy())
        s3 = eval_summary(y_post_cls, c["m3"][post_mask])
        s4 = eval_summary(y_post_cls, c["m4"][post_mask])
        s5 = eval_summary(y_post_cls, c["m5"][post_mask])
        part_c["closed_14d"][mname] = {
            "M0_static": s0,
            "M3_online_platt_60d": s3,
            "M4_online_site_platt_90d": s4,
            "M5_online_ewma_site_30d": s5,
            "ece_reduction_pct_M3": round(100.0 * (1.0 - s3["ece"] / max(s0["ece"], 1e-9)), 2),
            "ece_reduction_pct_M5": round(100.0 * (1.0 - s5["ece"] / max(s0["ece"], 1e-9)), 2),
        }

    out = {
        "experiment": "exp14_recalibration_ablations_and_closed14d",
        "embargo_days": 14,
        "part_a_fair_retraining_and_hybrid": part_a,
        "part_b_hyperparameter_sensitivity": {
            "platt_window_sweep": sweep_platt,
            "ewma_halflife_sweep": sweep_ewma,
        },
        "part_c_cross_architecture_and_tasks": part_c,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp14_recalibration_ablations_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
