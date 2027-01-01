"""Exp 09: Temporal Concept-Drift ML Benchmark & Semantic-Novelty Feature Ablation.

Strict zero-leakage chronological evaluation across 14 Stack Exchange communities:
  - Train:      2019-07 .. 2021-12 (pre-ChatGPT)
  - Val-Pre:    2022-01 .. 2022-11 (pre-ChatGPT 1-year temporal drift baseline)
  - Test-Post:  2022-12 .. 2024-02 (post-ChatGPT AI-era shift)

Two binary prediction tasks (14-day fixed horizon, zero right-censoring):
  1. Task 1: 14-Day Question Answerability (answered_14d)
  2. Task 2: 14-Day Question Closure Risk (closed_14d)

Tests three falsifiable ML hypotheses:
  (A) Feature Ablation: Does adding Zero-Leakage Rolling Archive-NN Semantic Novelty
      (nn1_novelty, nn5_novelty) improve out-of-time ROC-AUC / PR-AUC over structural
      features alone (and specifically for duplicate/closure prediction)?
  (B) Causal Concept Drift DiD: Does out-of-time predictive accuracy / calibration (ECE, Brier)
      degrade MORE from Val-Pre (2022) to Test-Post (2023-24) in STEM than in Controls?
  (C) Modality Comparison: Do lexical TF-IDF models drift more severely than structural GBDT
      models under generative AI?
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def eval_metrics_with_boot(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 300, seed: int = 42) -> Dict[str, float]:
    auc = float(roc_auc_score(y_true, y_prob))
    ap = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            aucs[b] = auc
        else:
            aucs[b] = roc_auc_score(yt, y_prob[idx])
    return {
        "n": int(n),
        "pos_rate": round(float(y_true.mean()), 5),
        "roc_auc": round(auc, 5),
        "roc_auc_se": round(float(aucs.std(ddof=1)), 5),
        "pr_auc": round(ap, 5),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
    }


def run_domain_task(df_dom: pd.DataFrame, target_col: str, domain_name: str) -> Dict[str, object]:
    train = df_dom[(df_dom["ym"] >= "2019-07") & (df_dom["ym"] <= "2021-12")].copy()
    val_pre = df_dom[(df_dom["ym"] >= "2022-01") & (df_dom["ym"] <= "2022-11")].copy()
    test_post = df_dom[(df_dom["ym"] >= "2022-12") & (df_dom["ym"] <= "2024-02")].copy()

    num_base = ["log_words", "has_code", "has_latex", "n_tags", "has_hw_tag", "has_hw_cue", "has_att_cue", "month_sin", "month_cos"]
    num_full = num_base + ["nn1_novelty", "nn5_novelty"]
    cat_cols = ["site"]

    y_tr = train[target_col].to_numpy(dtype=np.int32)
    y_vp = val_pre[target_col].to_numpy(dtype=np.int32)
    y_tp = test_post[target_col].to_numpy(dtype=np.int32)

    results: Dict[str, object] = {
        "split_sizes": {"train": len(train), "val_pre": len(val_pre), "test_post": len(test_post)},
        "models": {},
    }

    # 1. Logistic Regression (Base Structural + Site)
    prep_lr = ColumnTransformer([
        ("num", StandardScaler(), num_full),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    lr_pipe = Pipeline([
        ("prep", prep_lr),
        ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=42)),
    ])
    lr_pipe.fit(train[num_full + cat_cols], y_tr)
    p_vp_lr = lr_pipe.predict_proba(val_pre[num_full + cat_cols])[:, 1]
    p_tp_lr = lr_pipe.predict_proba(test_post[num_full + cat_cols])[:, 1]
    results["models"]["logreg_full"] = {
        "val_pre": eval_metrics_with_boot(y_vp, p_vp_lr),
        "test_post": eval_metrics_with_boot(y_tp, p_tp_lr),
    }

    # 2. HistGBDT (Base Structural ONLY — ablation baseline)
    prep_gb_base = ColumnTransformer([
        ("num", "passthrough", num_base),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    gb_base = Pipeline([
        ("prep", prep_gb_base),
        ("clf", HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, min_samples_leaf=50, random_state=42)),
    ])
    gb_base.fit(train[num_base + cat_cols], y_tr)
    p_vp_gbb = gb_base.predict_proba(val_pre[num_base + cat_cols])[:, 1]
    p_tp_gbb = gb_base.predict_proba(test_post[num_base + cat_cols])[:, 1]
    results["models"]["hgbdt_base_struct"] = {
        "val_pre": eval_metrics_with_boot(y_vp, p_vp_gbb),
        "test_post": eval_metrics_with_boot(y_tp, p_tp_gbb),
    }

    # 3. HistGBDT (+ Archive-NN Semantic Novelty ablation)
    prep_gb_full = ColumnTransformer([
        ("num", "passthrough", num_full),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    gb_full = Pipeline([
        ("prep", prep_gb_full),
        ("clf", HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, min_samples_leaf=50, random_state=42)),
    ])
    gb_full.fit(train[num_full + cat_cols], y_tr)
    p_vp_gbf = gb_full.predict_proba(val_pre[num_full + cat_cols])[:, 1]
    p_tp_gbf = gb_full.predict_proba(test_post[num_full + cat_cols])[:, 1]

    # Paired bootstrap test for Novelty ablation delta AUC (gbf - gbb) on val_pre and test_post
    ablation_delta = {}
    for split_name, yt, pb, pf in [("val_pre", y_vp, p_vp_gbb, p_vp_gbf), ("test_post", y_tp, p_tp_gbb, p_tp_gbf)]:
        rng = np.random.default_rng(42)
        n = len(yt)
        d_obs = float(roc_auc_score(yt, pf) - roc_auc_score(yt, pb))
        diffs = np.empty(300, dtype=np.float64)
        for b in range(300):
            idx = rng.integers(0, n, size=n)
            y_b = yt[idx]
            if y_b.min() == y_b.max():
                diffs[b] = d_obs
            else:
                diffs[b] = roc_auc_score(y_b, pf[idx]) - roc_auc_score(y_b, pb[idx])
        se = float(diffs.std(ddof=1))
        z = d_obs / se if se > 1e-10 else 0.0
        from scipy.stats import norm
        p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
        ablation_delta[split_name] = {
            "delta_roc_auc": round(d_obs, 5),
            "se": round(se, 5),
            "p_value": round(p_val, 4),
        }

    # Permutation importance on val_pre vs test_post (subsampled to max 15k for speed)
    rng_pi = np.random.default_rng(42)
    pi_out = {}
    for split_name, sdf, y_s in [("val_pre", val_pre, y_vp), ("test_post", test_post, y_tp)]:
        if len(sdf) > 15000:
            pick = rng_pi.choice(len(sdf), size=15000, replace=False)
            Xs = sdf.iloc[pick][num_full + cat_cols]
            ys = y_s[pick]
        else:
            Xs = sdf[num_full + cat_cols]
            ys = y_s
        pi = permutation_importance(gb_full, Xs, ys, scoring="roc_auc", n_repeats=5, random_state=42)
        pi_out[split_name] = {
            col: round(float(imp), 5)
            for col, imp in sorted(zip(num_full + cat_cols, pi.importances_mean), key=lambda x: -x[1])
        }

    results["models"]["hgbdt_plus_novelty"] = {
        "val_pre": eval_metrics_with_boot(y_vp, p_vp_gbf),
        "test_post": eval_metrics_with_boot(y_tp, p_tp_gbf),
        "novelty_ablation_vs_base": ablation_delta,
        "permutation_importance": pi_out,
    }

    # 4. Pure Lexical TF-IDF + Logistic Regression (fit strictly on 2019-07..2021-12!)
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=25000, min_df=5, max_df=0.85, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=42)),
    ])
    tfidf_pipe.fit(train["text_clean"].fillna(""), y_tr)
    p_vp_tx = tfidf_pipe.predict_proba(val_pre["text_clean"].fillna(""))[:, 1]
    p_tp_tx = tfidf_pipe.predict_proba(test_post["text_clean"].fillna(""))[:, 1]
    results["models"]["tfidf_lexical_logreg"] = {
        "val_pre": eval_metrics_with_boot(y_vp, p_vp_tx),
        "test_post": eval_metrics_with_boot(y_tp, p_tp_tx),
    }

    # Compute drift deltas (Test-Post minus Val-Pre) for every model
    for mname, mres in results["models"].items():
        vp = mres["val_pre"]
        tp = mres["test_post"]
        d_auc = tp["roc_auc"] - vp["roc_auc"]
        se_d = float(np.sqrt(tp["roc_auc_se"] ** 2 + vp["roc_auc_se"] ** 2))
        mres["drift_post_minus_pre"] = {
            "delta_roc_auc": round(d_auc, 5),
            "se_delta_auc": round(se_d, 5),
            "delta_brier": round(tp["brier"] - vp["brier"], 5),
            "delta_ece": round(tp["ece"] - vp["ece"], 5),
        }
        print(
            f"  [{domain_name:7s} | {target_col:12s} | {mname:20s}] "
            f"Pre AUC={vp['roc_auc']:.4f} -> Post AUC={tp['roc_auc']:.4f} "
            f"(d={d_auc:+.4f}, dBrier={tp['brier'] - vp['brier']:+.4f}, dECE={tp['ece'] - vp['ece']:+.4f})",
            flush=True,
        )

    return results


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(v2_dir / "v2_questions_2018_2024.parquet")
    df_nov = pd.read_parquet(v2_dir / "v2_question_semantic_novelty.parquet")

    df = df_q[df_q["treated"].isin([0, 1])].merge(df_nov, on=["site", "post_id"], how="inner")
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    stem_df = df[df["treated"] == 1].copy()
    ctrl_df = df[df["treated"] == 0].copy()

    out = {"experiment": "exp09_temporal_concept_drift_ml", "tasks": {}}
    from scipy.stats import norm

    for task_col in ["answered_14d", "closed_14d"]:
        print(f"\n=== TASK: {task_col} ===", flush=True)
        res_stem = run_domain_task(stem_df, task_col, "STEM")
        res_ctrl = run_domain_task(ctrl_df, task_col, "Control")

        # Causal Concept-Drift DiD: (STEM_Post - STEM_Pre) - (Ctrl_Post - Ctrl_Pre)
        did_summary = {}
        for mname in res_stem["models"]:
            ds = res_stem["models"][mname]["drift_post_minus_pre"]
            dc = res_ctrl["models"][mname]["drift_post_minus_pre"]
            did_auc = ds["delta_roc_auc"] - dc["delta_roc_auc"]
            se_did = float(np.sqrt(ds["se_delta_auc"] ** 2 + dc["se_delta_auc"] ** 2))
            p_did = float(2.0 * (1.0 - norm.cdf(abs(did_auc / se_did)))) if se_did > 1e-10 else 1.0
            did_summary[mname] = {
                "did_delta_roc_auc": round(did_auc, 5),
                "se_did_auc": round(se_did, 5),
                "p_did_auc": round(p_did, 4),
                "did_delta_brier": round(ds["delta_brier"] - dc["delta_brier"], 5),
                "did_delta_ece": round(ds["delta_ece"] - dc["delta_ece"], 5),
            }
            print(
                f"  >>> DiD Concept Drift [{task_col} | {mname:20s}]: "
                f"dAUC_DiD={did_auc:+.4f} (SE={se_did:.4f}, p={p_did:.4f}) | "
                f"dECE_DiD={ds['delta_ece'] - dc['delta_ece']:+.4f}",
                flush=True,
            )

        out["tasks"][task_col] = {
            "stem": res_stem,
            "control": res_ctrl,
            "concept_drift_did": did_summary,
        }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = ROOT / "experiments" / "exp09_temporal_concept_drift_ml_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} ({out['elapsed_sec']}s)")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
