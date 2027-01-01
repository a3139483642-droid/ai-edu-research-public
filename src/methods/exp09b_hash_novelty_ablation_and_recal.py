"""Exp 09B: Zero-OOV Hash-Novelty ML Ablation, Bootstrap SE on dECE_DiD, & Post-Hoc Recalibration Test.

Closes two potential reviewer questions on Exp 09:
  1. Does the +0.0106 STEM answerability ROC-AUC gain from Archive-NN novelty also hold
     when replacing Frozen TF-IDF novelty with Zero-OOV HashingVectorizer novelty?
  2. What is the exact paired-bootstrap SE and p-value on dECE_DiD (+4.51 pp), and does
     lightweight online intercept (prior-shift) recalibration on Q1 post-ChatGPT
     (2022-12..2023-02) recover calibration on 2023-03..2024-02?
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp09_temporal_concept_drift_ml import compute_ece  # noqa: E402


def boot_ece(y: np.ndarray, p: np.ndarray, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    obs = compute_ece(y, p)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = compute_ece(y[idx], p[idx])
    return obs, float(vals.std(ddof=1))


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"
    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(v2_dir / "v2_questions_2018_2024.parquet")
    df_h = pd.read_parquet(v2_dir / "v2_question_hash_novelty.parquet")
    df_t = pd.read_parquet(v2_dir / "v2_question_semantic_novelty.parquet")

    df = df_q[df_q["treated"].isin([0, 1])].merge(df_h, on=["site", "post_id"]).merge(df_t, on=["site", "post_id"])
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    num_base = ["log_words", "has_code", "has_latex", "n_tags", "has_hw_tag", "has_hw_cue", "has_att_cue", "month_sin", "month_cos"]
    num_hash = num_base + ["hash_nn1_novelty", "hash_nn5_novelty"]
    num_tfidf = num_base + ["nn1_novelty", "nn5_novelty"]
    cat_cols = ["site"]

    out = {"experiment": "exp09b_hash_novelty_ablation_and_recal"}

    def fit_pred(sub_df: pd.DataFrame, feat_cols: list[str]):
        tr = sub_df[(sub_df["ym"] >= "2019-07") & (sub_df["ym"] <= "2021-12")]
        vp = sub_df[(sub_df["ym"] >= "2022-01") & (sub_df["ym"] <= "2022-11")]
        tp = sub_df[(sub_df["ym"] >= "2022-12") & (sub_df["ym"] <= "2024-02")]
        pipe = Pipeline([
            ("prep", ColumnTransformer([("num", "passthrough", feat_cols), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])),
            ("clf", HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, min_samples_leaf=50, random_state=42)),
        ])
        pipe.fit(tr[feat_cols + cat_cols], tr["answered_14d"].to_numpy(dtype=np.int32))
        return (
            vp["answered_14d"].to_numpy(dtype=np.int32), pipe.predict_proba(vp[feat_cols + cat_cols])[:, 1],
            tp["answered_14d"].to_numpy(dtype=np.int32), pipe.predict_proba(tp[feat_cols + cat_cols])[:, 1],
            tp["ym"].to_numpy(),
        )

    stem_df = df[df["treated"] == 1].copy()
    ctrl_df = df[df["treated"] == 0].copy()

    # 1. Zero-OOV Hash-Novelty Ablation on STEM answered_14d
    y_vp_s, p_vp_base, y_tp_s, p_tp_base, ym_tp_s = fit_pred(stem_df, num_base)
    _, p_vp_hash, _, p_tp_hash, _ = fit_pred(stem_df, num_hash)
    _, p_vp_tfidf, _, p_tp_tfidf, _ = fit_pred(stem_df, num_tfidf)

    abl = {}
    for label, pf_vp, pf_tp in [("zero_oov_hash_novelty", p_vp_hash, p_tp_hash), ("frozen_tfidf_novelty", p_vp_tfidf, p_tp_tfidf)]:
        abl[label] = {}
        for sp, yt, pb, pf in [("val_pre", y_vp_s, p_vp_base, pf_vp), ("test_post", y_tp_s, p_tp_base, pf_tp)]:
            d_obs = float(roc_auc_score(yt, pf) - roc_auc_score(yt, pb))
            rng = np.random.default_rng(42)
            diffs = np.array([roc_auc_score(yt[idx], pf[idx]) - roc_auc_score(yt[idx], pb[idx]) for idx in (rng.integers(0, len(yt), size=len(yt)) for _ in range(300))])
            se = float(diffs.std(ddof=1))
            pv = float(2.0 * (1.0 - norm.cdf(abs(d_obs / se)))) if se > 1e-10 else 1.0
            abl[label][sp] = {"auc_base": round(float(roc_auc_score(yt, pb)), 5), "auc_plus": round(float(roc_auc_score(yt, pf)), 5), "delta_auc": round(d_obs, 5), "se": round(se, 5), "p_value": round(pv, 4)}
    out["stem_novelty_ablation"] = abl

    # 2. Exact Bootstrap SE & p-value on dECE_DiD (using Zero-OOV Hash-Novelty model)
    y_vp_c, p_vp_c, y_tp_c, p_tp_c, _ = fit_pred(ctrl_df, num_hash)
    ece_s_pre, se_s_pre = boot_ece(y_vp_s, p_vp_hash)
    ece_s_post, se_s_post = boot_ece(y_tp_s, p_tp_hash)
    ece_c_pre, se_c_pre = boot_ece(y_vp_c, p_vp_c)
    ece_c_post, se_c_post = boot_ece(y_tp_c, p_tp_c)

    d_s = ece_s_post - ece_s_pre
    d_c = ece_c_post - ece_c_pre
    did_ece = d_s - d_c
    se_did = float(np.sqrt(se_s_pre**2 + se_s_post**2 + se_c_pre**2 + se_c_post**2))
    p_did = float(2.0 * (1.0 - norm.cdf(abs(did_ece / se_did))))
    out["ece_drift_did_hash_model"] = {
        "stem_ece_pre": round(ece_s_pre, 5),
        "stem_ece_post": round(ece_s_post, 5),
        "stem_delta_ece": round(d_s, 5),
        "ctrl_ece_pre": round(ece_c_pre, 5),
        "ctrl_ece_post": round(ece_c_post, 5),
        "ctrl_delta_ece": round(d_c, 5),
        "did_delta_ece": round(did_ece, 5),
        "se_did_ece": round(se_did, 5),
        "p_did_ece": float(p_did),
    }

    # 3. Lightweight Post-Hoc Platt / Prior-Shift Recalibration (fit on Q1 post: 2022-12..2023-02, eval on 2023-03..2024-02!)
    cal_mask = np.isin(ym_tp_s, ["2022-12", "2023-01", "2023-02"])
    eval_mask = ym_tp_s >= "2023-03"
    p_clip = np.clip(p_tp_hash, 1e-5, 1.0 - 1e-5)
    z_all = logit(p_clip)

    # Intercept-only shift (1 parameter!) vs 2-parameter Platt scaling
    # Intercept-only shift: find delta minimizing log-loss on cal_mask (exact via 1D Newton / LogisticRegression with offset)
    lr_platt = LogisticRegression(C=1e6, max_iter=500).fit(z_all[cal_mask].reshape(-1, 1), y_tp_s[cal_mask])
    p_eval_raw = p_clip[eval_mask]
    p_eval_platt = lr_platt.predict_proba(z_all[eval_mask].reshape(-1, 1))[:, 1]
    # Pure prior-odds shift (zero training, just empirical log-odds shift from cal_mask!)
    pi_hat = float(p_clip[cal_mask].mean())
    pi_true = float(y_tp_s[cal_mask].mean())
    delta_prior = float(logit(pi_true) - logit(pi_hat))
    p_eval_prior = expit(z_all[eval_mask] + delta_prior)

    y_ev = y_tp_s[eval_mask]
    out["stem_recalibration_2023_03_to_2024_02"] = {
        "n_cal_q1": int(cal_mask.sum()),
        "n_eval_later": int(eval_mask.sum()),
        "raw_ece": round(compute_ece(y_ev, p_eval_raw), 5),
        "raw_brier": round(float(brier_score_loss(y_ev, p_eval_raw)), 5),
        "prior_shift_ece": round(compute_ece(y_ev, p_eval_prior), 5),
        "prior_shift_brier": round(float(brier_score_loss(y_ev, p_eval_prior)), 5),
        "platt_ece": round(compute_ece(y_ev, p_eval_platt), 5),
        "platt_brier": round(float(brier_score_loss(y_ev, p_eval_platt)), 5),
        "ece_reduction_pct_platt": round(100.0 * (1.0 - compute_ece(y_ev, p_eval_platt) / compute_ece(y_ev, p_eval_raw)), 2),
    }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = ROOT / "experiments" / "exp09b_hash_novelty_ablation_and_recal_metrics.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"


if __name__ == "__main__":
    main()
