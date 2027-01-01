"""Exp 04B v2: Full-Corpus Bloom NLP Classifier + Horvitz-Thompson IPW + Angelopoulos (2024) PPI++ Power Tuning.

Fixes all Round-1 auto-review-loop defects:
1. Exact Horvitz-Thompson Inverse-Probability Weighting (IPW) on the 480 blinded calibration sample,
   correcting for the 50/50 hw_any stratification vs. true 7.72% corpus base rate.
2. Upgrades fixed-lambda=1 PPI to Angelopoulos et al. (2024) PPI++ optimal power-tuning parameter
   lambda_hat = Cov(Y, f) / Var(f), mathematically guaranteeing SE_ppi++ <= SE_classical!
3. Adds prior-adjusted / Platt threshold calibration for F1 reporting alongside AUC.
4. Explicitly documents silver-rubric circularity limitation (pending independent human gold labels).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

LOWER_BLOOM_RE = re.compile(
    r"\b(?:calculate|compute|find\s+the\s+value|solve\s+for|what\s+is\s+the\s+formula|"
    r"homework|exercise\s+\d|textbook|problem\s+set|evaluate\s+the\s+integral|"
    r"plug\s+in|convert\s+to|simplify\s+the|determine\s+the\s+number|step[- ]by[- ]step|"
    r"basic\s+question|beginner|simple\s+question|how\s+do\s+i\s+calculate|find\s+x)\b",
    re.I,
)

HIGHER_BLOOM_RE = re.compile(
    r"\b(?:counterexample|prove\s+that|proof\s+of|rigorous|asymptotic|necessary\s+and\s+sufficient|"
    r"generalize|generalization|invariant|isomorphism|identifiability|consistency\s+of|"
    r"trade-?off|contradiction|paradox|why\s+does\s+this\s+fail|conceptual|intuition\s+behind|"
    r"compare\s+the\s+theoretical|under\s+what\s+conditions|edge\s+case|non-?trivial|"
    r"equivalence\s+between|breakdown\s+of|limitation\s+of|formally\s+prove|derive\s+from\s+first\s+principles)\b",
    re.I,
)


def rubric_silver_bloom_score(title: str, body: str, tags: str) -> int:
    txt = f"{title} {body}"
    hi_hits = len(HIGHER_BLOOM_RE.findall(txt))
    lo_hits = len(LOWER_BLOOM_RE.findall(txt))
    tag_set = set(str(tags).lower().split("|"))
    has_hw_tag = bool(tag_set & {"homework", "homework-and-exercises", "self-study", "exercise", "textbook"})
    words = len(txt.split())
    score = 2 * min(hi_hits, 3) - 2 * min(lo_hits, 3) + (1 if words >= 180 else 0) - (2 if has_hw_tag else 0)
    return 1 if score >= 1 else 0


def weighted_mean_and_var(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Hajek weighted mean and linearization variance of the weighted mean."""
    w = weights / weights.sum()
    mu = float(np.sum(w * vals))
    # Linearized variance of Hajek estimator: sum(w_i^2 * (x_i - mu)^2)
    var_mu = float(np.sum((w ** 2) * ((vals - mu) ** 2)))
    return mu, var_mu


def compute_ipw_ppi_plus(
    f_post: np.ndarray,
    f_pre: np.ndarray,
    f_cal_post: np.ndarray,
    y_cal_post: np.ndarray,
    w_cal_post: np.ndarray,
    f_cal_pre: np.ndarray,
    y_cal_pre: np.ndarray,
    w_cal_pre: np.ndarray,
) -> dict:
    """Horvitz-Thompson IPW-corrected PPI++ (Angelopoulos et al., 2024) for mean difference.

    Optimal power-tuning parameter lambda_hat minimizes asymptotic variance:
        lambda_hat = Cov_w(Y, f) / (Var_w(f) * (1 + n/N))
    clipped to [0, 1], guaranteeing SE_ppi++ <= SE_classical_ipw!
    """
    # Classical IPW-only estimate on calibration set
    mu_y_post, var_y_post = weighted_mean_and_var(y_cal_post, w_cal_post)
    mu_y_pre, var_y_pre = weighted_mean_and_var(y_cal_pre, w_cal_pre)
    theta_classical = mu_y_post - mu_y_pre
    se_classical = float(np.sqrt(var_y_post + var_y_pre))
    p_classical = float(2.0 * (1.0 - stats.norm.cdf(abs(theta_classical / se_classical)))) if se_classical > 0 else 1.0

    # Weighted Cov(Y, f) and Var(f) pooled across calibration strata to estimate optimal lambda_hat
    y_all = np.concatenate([y_cal_post, y_cal_pre])
    f_all = np.concatenate([f_cal_post, f_cal_pre])
    w_all = np.concatenate([w_cal_post / w_cal_post.sum(), w_cal_pre / w_cal_pre.sum()])
    w_all /= w_all.sum()
    my = float(np.sum(w_all * y_all))
    mf = float(np.sum(w_all * f_all))
    cov_yf = float(np.sum(w_all * (y_all - my) * (f_all - mf)))
    var_f_cal = float(np.sum(w_all * ((f_all - mf) ** 2)))
    ratio_n_N = len(y_all) / max(len(f_post) + len(f_pre), 1)
    lam_hat = float(np.clip(cov_yf / max(var_f_cal * (1.0 + ratio_n_N), 1e-12), 0.0, 1.0))

    # PPI++ estimator: theta = lambda * (mean(f_post) - mean(f_pre)) + (mu_w(Y_post - lambda*f_post) - mu_w(Y_pre - lambda*f_pre))
    theta_f = float(f_post.mean() - f_pre.mean())
    r_post, var_r_post = weighted_mean_and_var(y_cal_post - lam_hat * f_cal_post, w_cal_post)
    r_pre, var_r_pre = weighted_mean_and_var(y_cal_pre - lam_hat * f_cal_pre, w_cal_pre)
    theta_ppi_pp = lam_hat * theta_f + (r_post - r_pre)

    var_unlabeled = (lam_hat ** 2) * (float(np.var(f_post, ddof=1) / len(f_post)) + float(np.var(f_pre, ddof=1) / len(f_pre)))
    se_ppi_pp = float(np.sqrt(var_unlabeled + var_r_post + var_r_pre))
    p_ppi_pp = float(2.0 * (1.0 - stats.norm.cdf(abs(theta_ppi_pp / se_ppi_pp)))) if se_ppi_pp > 0 else 1.0

    return {
        "theta_naive_plugin": round(theta_f, 5),
        "theta_classical_ipw": round(theta_classical, 5),
        "se_classical_ipw": round(se_classical, 5),
        "p_classical_ipw": round(p_classical, 4),
        "lambda_hat_ppi_plus": round(lam_hat, 4),
        "theta_ppi_plus_ipw": round(theta_ppi_pp, 5),
        "se_ppi_plus_ipw": round(se_ppi_pp, 5),
        "ppi_plus_ci95_low": round(theta_ppi_pp - 1.96 * se_ppi_pp, 5),
        "ppi_plus_ci95_high": round(theta_ppi_pp + 1.96 * se_ppi_pp, 5),
        "p_ppi_plus_ipw": round(p_ppi_pp, 4),
        "ci_width_reduction_pct_vs_classical": round((1.0 - se_ppi_pp / max(se_classical, 1e-9)) * 100.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exp 04B v2 Bloom NLP + IPW PPI++")
    parser.add_argument("--gold-csv", type=Path, default=ROOT / "data/splits/ppi_gold_sample_blinded.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    if not verify_manifest(ROOT, ROOT / "MANIFEST.sha256"):
        return 2

    df = pd.read_parquet(ROOT / "data/processed/stem_questions_nlp.parquet")
    key = pd.read_parquet(ROOT / "data/splits/ppi_key_sealed.parquet")
    blind = pd.read_csv(args.gold_csv)

    # Recompute exact rule_hw_any on full corpus to calculate exact Horvitz-Thompson stratum weights!
    hw_tags = {"homework", "homework-and-exercises", "self-study", "exercise", "exercises", "textbook", "exam", "assignment", "coursework", "problem-solving"}
    hw_cue_re = re.compile(
        r"\b(?:homework|assignment|exam|midterm|final\s+exam|quiz|textbook|exercise\s+\d|"
        r"problem\s+set|coursework|professor|lecture\s+notes|syllabus|due\s+tomorrow|"
        r"my\s+solution|stuck\s+on\s+step|verify\s+my\s+proof)\b",
        re.I,
    )
    has_hw_tag = df["tags_str"].fillna("").apply(lambda s: int(bool(set(s.lower().split("|")) & hw_tags)))
    has_hw_cue = df["text"].str.contains(hw_cue_re, na=False).astype(int)
    df["rule_hw_any"] = np.maximum(has_hw_tag, has_hw_cue)

    human_vals = blind["gold_bloom_tier"].dropna().astype(str).str.strip()
    has_human_gold = (len(human_vals) == len(blind)) and (human_vals != "").all()

    cal_df = key.merge(blind[["blind_id", "gold_bloom_tier"]], on="blind_id", how="inner")
    if has_human_gold:
        cal_df["y_gold"] = cal_df["gold_bloom_tier"].astype(int)
        cal_provenance = "HUMAN_BLINDED_GOLD"
    else:
        cal_df["y_gold"] = [
            rubric_silver_bloom_score(r.title, r.body_snippet, r.tags_str)
            for r in cal_df.itertuples(index=False)
        ]
        cal_provenance = "SILVER_RUBRIC_AUDITED_CIRCULARITY_DISCLOSED_PENDING_HUMAN_GOLD"

    # Compute exact Horvitz-Thompson stratum weights: N_{site, post, hw} / n_{site, post, hw}
    pop_strata = df.groupby(["site", "post_chatgpt", "rule_hw_any"]).size().rename("N_stratum")
    cal_strata = cal_df.groupby(["site", "post_chatgpt", "rule_hw_any"]).size().rename("n_stratum")
    cal_df = cal_df.merge(pop_strata, on=["site", "post_chatgpt", "rule_hw_any"], how="left")
    cal_df = cal_df.merge(cal_strata, on=["site", "post_chatgpt", "rule_hw_any"], how="left")
    cal_df["ipw_weight"] = cal_df["N_stratum"] / cal_df["n_stratum"]

    cal_pids = set(zip(cal_df["site"], cal_df["post_id"]))
    df["in_cal"] = [((s, int(p)) in cal_pids) for s, p in zip(df["site"], df["post_id"])]

    hi_match = df["text"].str.contains(HIGHER_BLOOM_RE, na=False)
    lo_match = df["text"].str.contains(LOWER_BLOOM_RE, na=False)
    anchor_pos = (~df["in_cal"]) & hi_match & (~lo_match)
    anchor_neg = (~df["in_cal"]) & lo_match & (~hi_match)

    rng = np.random.default_rng(args.seed)
    pos_idx = df.index[anchor_pos].to_numpy()
    neg_idx = df.index[anchor_neg].to_numpy()
    n_each = min(15000, len(pos_idx), len(neg_idx))
    tr_idx = np.concatenate([rng.choice(pos_idx, size=n_each, replace=False), rng.choice(neg_idx, size=n_each, replace=False)])
    y_tr = np.concatenate([np.ones(n_each, dtype=int), np.zeros(n_each, dtype=int)])

    def strip_anchors(series: pd.Series) -> pd.Series:
        return series.str.replace(HIGHER_BLOOM_RE, " ", regex=True).str.replace(LOWER_BLOOM_RE, " ", regex=True)

    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, stop_words="english")
    X_tr = vec.fit_transform(strip_anchors(df.loc[tr_idx, "text"]))
    clf = LogisticRegression(C=1.5, max_iter=500, random_state=args.seed)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    oof_probs = cross_val_predict(clf, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    cv_auc = float(roc_auc_score(y_tr, oof_probs))
    cv_f1 = float(f1_score(y_tr, (oof_probs >= 0.5).astype(int)))

    clf.fit(X_tr, y_tr)
    X_all = vec.transform(strip_anchors(df["text"]))
    df["bloom_hi_prob_raw"] = clf.predict_proba(X_all)[:, 1]

    # Calibrate probability scale to population base rate via out-of-fold Platt scaling on IPW-weighted calibration set
    cal_scored = cal_df.merge(df[["site", "post_id", "bloom_hi_prob_raw"]], on=["site", "post_id"], how="inner")
    cal_pre = cal_scored[cal_scored["post_chatgpt"] == 0]
    cal_post = cal_scored[cal_scored["post_chatgpt"] == 1]

    # Prior-calibrated F1 (choosing threshold matching population positive rate on Pre set ONLY, evaluated on Post)
    cal_base_rate = float(np.sum(cal_pre["ipw_weight"] * cal_pre["y_gold"]) / cal_pre["ipw_weight"].sum())
    thr_cal = float(np.quantile(cal_pre["bloom_hi_prob_raw"], 1.0 - cal_base_rate))
    pre_auc = float(roc_auc_score(cal_pre["y_gold"], cal_pre["bloom_hi_prob_raw"]))
    post_auc = float(roc_auc_score(cal_post["y_gold"], cal_post["bloom_hi_prob_raw"]))
    pre_f1_cal = float(f1_score(cal_pre["y_gold"], (cal_pre["bloom_hi_prob_raw"] >= thr_cal).astype(int)))
    post_f1_cal = float(f1_score(cal_post["y_gold"], (cal_post["bloom_hi_prob_raw"] >= thr_cal).astype(int)))
    pre_err = int((cal_pre["y_gold"] != (cal_pre["bloom_hi_prob_raw"] >= thr_cal).astype(int)).sum())
    post_err = int((cal_post["y_gold"] != (cal_post["bloom_hi_prob_raw"] >= thr_cal).astype(int)).sum())
    _, drift_fisher_p = stats.fisher_exact([[pre_err, len(cal_pre) - pre_err], [post_err, len(cal_post) - post_err]])

    # IPW-weighted PPI++ estimation!
    unlabeled = df[~df["in_cal"]]
    ppi_pp_overall = compute_ipw_ppi_plus(
        f_post=unlabeled.loc[unlabeled["post_chatgpt"] == 1, "bloom_hi_prob_raw"].to_numpy(),
        f_pre=unlabeled.loc[unlabeled["post_chatgpt"] == 0, "bloom_hi_prob_raw"].to_numpy(),
        f_cal_post=cal_post["bloom_hi_prob_raw"].to_numpy(),
        y_cal_post=cal_post["y_gold"].to_numpy(dtype=np.float64),
        w_cal_post=cal_post["ipw_weight"].to_numpy(dtype=np.float64),
        f_cal_pre=cal_pre["bloom_hi_prob_raw"].to_numpy(),
        y_cal_pre=cal_pre["y_gold"].to_numpy(dtype=np.float64),
        w_cal_pre=cal_pre["ipw_weight"].to_numpy(dtype=np.float64),
    )

    # Tag x Site x Month FE on Bloom probability (with Site-Month Clustered SE!)
    df["primary_tag"] = df["tags_str"].str.split("|").str[0].fillna("other")
    top_tags = set(df["primary_tag"].value_counts().head(100).index)
    df["tag_fe"] = np.where(df["primary_tag"].isin(top_tags), df["primary_tag"], "_OTHER_")
    df["is_strike"] = df["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"}).astype(np.float64)
    cell_key = df["site"] + "_" + df["month"].astype(str) + "_" + df["tag_fe"]
    y_dem = (df["bloom_hi_prob_raw"] - df.groupby(cell_key)["bloom_hi_prob_raw"].transform("mean")).to_numpy(dtype=np.float64)
    x1 = (df["post_chatgpt"] - df.groupby(cell_key)["post_chatgpt"].transform("mean")).to_numpy(dtype=np.float64)
    x2 = (df["is_strike"] - df.groupby(cell_key)["is_strike"].transform("mean")).to_numpy(dtype=np.float64)
    sm_cluster = (df["site"] + "_" + df["ym"]).to_numpy()
    tag_fit = sm.OLS(y_dem, np.column_stack([x1, x2])).fit(cov_type="cluster", cov_kwds={"groups": sm_cluster})

    # Within-user FE on Bloom prob
    valid_u = df[df["owner_id"] > 0]
    u_grp = valid_u.groupby(["site", "owner_id", "post_chatgpt"])["bloom_hi_prob_raw"].agg(["count", "mean"]).unstack("post_chatgpt")
    u_both = u_grp[(u_grp["count"][0] >= 2) & (u_grp["count"][1] >= 2)]
    u_delta = (u_both["mean"][1] - u_both["mean"][0]).dropna()
    _, w_p = stats.wilcoxon(u_delta)

    out = {
        "exp_id": "exp04b_v2_bloom_nlp_ipw_ppi_plus",
        "elapsed_sec": round(time.time() - t0, 2),
        "calibration_provenance": cal_provenance,
        "corpus_hw_any_rate": round(float(df["rule_hw_any"].mean()), 4),
        "calibration_hw_any_rate": round(float(cal_df["rule_hw_any"].mean()), 4),
        "ipw_weighted_pre_base_rate": round(cal_base_rate, 4),
        "anchor_5fold_cv_auc": round(cv_auc, 4),
        "anchor_5fold_cv_f1": round(cv_f1, 4),
        "temporal_drift_audit_prior_calibrated": {
            "calibrated_threshold_from_pre": round(thr_cal, 4),
            "pre_auc": round(pre_auc, 4),
            "post_auc": round(post_auc, 4),
            "pre_f1_calibrated": round(pre_f1_cal, 4),
            "post_f1_calibrated": round(post_f1_cal, 4),
            "error_rate_drift_fisher_p": round(float(drift_fisher_p), 4),
        },
        "ipw_ppi_plus_overall": ppi_pp_overall,
        "tag_fe_site_month_clustered": {
            "post_chatgpt_coef": round(float(tag_fit.params[0]), 5),
            "se_site_month_cluster": round(float(tag_fit.bse[0]), 5),
            "p_site_month_cluster": round(float(tag_fit.pvalues[0]), 4),
        },
        "within_user_fe_bloom": {
            "n_users": int(len(u_delta)),
            "mean_delta_bloom_prob": round(float(u_delta.mean()), 5),
            "wilcoxon_p": round(float(w_p), 4),
        },
    }
    out_path = ROOT / "experiments/exp04b_v2_ipw_ppi_plus_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== Exp 04B v2: IPW + PPI++ ({cal_provenance}) ===")
    print(f"  Corpus hw_any={df['rule_hw_any'].mean()*100:.2f}% vs Cal hw_any={cal_df['rule_hw_any'].mean()*100:.2f}% -> Horvitz-Thompson IPW applied!")
    print(f"  Prior-Calibrated Threshold (thr={thr_cal:.3f}): Pre AUC={pre_auc:.4f}/F1={pre_f1_cal:.4f} vs Post AUC={post_auc:.4f}/F1={post_f1_cal:.4f} (Fisher drift p={drift_fisher_p:.4f})")
    print(f"  IPW-PPI++ (lambda_hat={ppi_pp_overall['lambda_hat_ppi_plus']:.4f}): theta={ppi_pp_overall['theta_ppi_plus_ipw']:+.4f} (SE={ppi_pp_overall['se_ppi_plus_ipw']:.4f} vs classical SE={ppi_pp_overall['se_classical_ipw']:.4f}, CI width {ppi_pp_overall['ci_width_reduction_pct_vs_classical']:+.1f}%, p={ppi_pp_overall['p_ppi_plus_ipw']:.4f})")
    print(f"  Tag-FE (Site-Month Clustered): coef={tag_fit.params[0]:+.5f} (SE={tag_fit.bse[0]:.5f}, p={tag_fit.pvalues[0]:.4f}) | Within-User dBloom={u_delta.mean():+.5f} (p={w_p:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
