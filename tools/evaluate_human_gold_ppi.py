"""Evaluate Human Gold Annotations (1 or 2 annotators) with Cohen's Kappa + Horvitz-Thompson IPW-PPI++.

Usage:
  Single annotator:
    python tools/evaluate_human_gold_ppi.py --ann1 gold_annotations_annotator_A.csv
  Dual annotator (computes inter-annotator Cohen's kappa & evaluates consensus items):
    python tools/evaluate_human_gold_ppi.py --ann1 annA.csv --ann2 annB.csv

Fixes applied in Phase 3 audit:
  1. Exact Horvitz-Thompson stratum weights on (site, post_chatgpt, rule_hw_any), matching the
     50/50 hw_any stratified design of ppi_gold_sample_blinded.csv vs. true 8.39% corpus rate.
  2. Reuses/caches the exact seed-42 anchor-stripped TF-IDF weak classifier probabilities from
     exp04b_bloom_nlp_ppi.py (zero leakage from calibration items) instead of assuming a missing
     `prob_higher_bloom` column in stem_questions_nlp.parquet.
  3. Imports `compute_ipw_ppi_plus` directly from src/methods/exp04b_bloom_nlp_ppi.py for exact
     estimator parity with Pillar 3.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp04b_bloom_nlp_ppi import (  # noqa: E402
    HIGHER_BLOOM_RE,
    LOWER_BLOOM_RE,
    compute_ipw_ppi_plus,
)

HW_TAGS = {
    "homework", "homework-and-exercises", "self-study", "exercise",
    "exercises", "textbook", "exam", "assignment", "coursework", "problem-solving",
}
HW_CUE_RE = re.compile(
    r"\b(?:homework|assignment|exam|midterm|final\s+exam|quiz|textbook|exercise\s+\d|"
    r"problem\s+set|coursework|professor|lecture\s+notes|syllabus|due\s+tomorrow|"
    r"my\s+solution|stuck\s+on\s+step|verify\s+my\s+proof)\b",
    re.I,
)


def compute_rule_hw_any(df: pd.DataFrame) -> np.ndarray:
    has_hw_tag = df["tags_str"].fillna("").apply(lambda s: int(bool(set(s.lower().split("|")) & HW_TAGS)))
    has_hw_cue = df["text"].str.contains(HW_CUE_RE, na=False).astype(int)
    return np.maximum(has_hw_tag.to_numpy(), has_hw_cue.to_numpy())


def get_or_fit_weak_probs(df: pd.DataFrame, cal_pids: set[tuple[str, int]], seed: int = 42) -> np.ndarray:
    cache_path = ROOT / "data" / "processed_v2" / f"stem_bloom_weak_probs_seed{seed}.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(df) and (cached["post_id"].to_numpy() == df["post_id"].to_numpy()).all():
            return cached["bloom_hi_prob_raw"].to_numpy(dtype=np.float64)

    in_cal = np.array([((s, int(p)) in cal_pids) for s, p in zip(df["site"], df["post_id"])], dtype=bool)
    hi_match = df["text"].str.contains(HIGHER_BLOOM_RE, na=False).to_numpy()
    lo_match = df["text"].str.contains(LOWER_BLOOM_RE, na=False).to_numpy()
    anchor_pos = (~in_cal) & hi_match & (~lo_match)
    anchor_neg = (~in_cal) & lo_match & (~hi_match)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(anchor_pos)
    neg_idx = np.flatnonzero(anchor_neg)
    n_each = min(15000, len(pos_idx), len(neg_idx))
    tr_idx = np.concatenate([rng.choice(pos_idx, size=n_each, replace=False), rng.choice(neg_idx, size=n_each, replace=False)])
    y_tr = np.concatenate([np.ones(n_each, dtype=int), np.zeros(n_each, dtype=int)])

    def strip_anchors(series: pd.Series) -> pd.Series:
        return series.str.replace(HIGHER_BLOOM_RE, " ", regex=True).str.replace(LOWER_BLOOM_RE, " ", regex=True)

    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=5, sublinear_tf=True, stop_words="english")
    X_tr = vec.fit_transform(strip_anchors(df.iloc[tr_idx]["text"]))
    clf = LogisticRegression(C=1.5, max_iter=500, random_state=seed)
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(vec.transform(strip_anchors(df["text"])))[:, 1].astype(np.float64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"site": df["site"], "post_id": df["post_id"], "bloom_hi_prob_raw": probs}).to_parquet(cache_path, index=False)
    return probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate blinded human gold Bloom annotations with IPW-PPI++")
    parser.add_argument("--ann1", required=True, type=Path, help="Primary annotator CSV (or adjudicated consensus CSV)")
    parser.add_argument("--ann2", default=None, type=Path, help="Optional second annotator CSV for Cohen's kappa IAA")
    parser.add_argument("--adjudicated", default=None, type=Path, help="Adjudicated consensus CSV resolving any ann1/ann2 disagreements (required if disagreements > 0)")
    parser.add_argument("--allow-consensus-subset", action="store_true", help="Diagnostic only: drop disagreement items (warns about informative missingness)")
    parser.add_argument("--target", default="gold_bloom_tier", choices=["gold_bloom_tier"], help="Evaluated against the frozen Bloom TF-IDF weak classifier")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "exp04b_human_gold_ppi_metrics.json")
    args = parser.parse_args()

    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    df1 = pd.read_csv(args.ann1).dropna(subset=[args.target]).copy()
    df1[args.target] = df1[args.target].astype(int)

    kappa_info: dict[str, object] = {}
    if args.ann2 is not None:
        df2 = pd.read_csv(args.ann2).dropna(subset=[args.target]).copy()
        df2[args.target] = df2[args.target].astype(int)
        merged = df1.merge(df2, on="blind_id", suffixes=("_1", "_2"))
        y1 = merged[f"{args.target}_1"].to_numpy()
        y2 = merged[f"{args.target}_2"].to_numpy()
        kappa = float(cohen_kappa_score(y1, y2))
        agree = float(np.mean(y1 == y2))
        n_dis = int(np.sum(y1 != y2))
        kappa_info = {"n_overlap": int(len(merged)), "n_disagreements": n_dis, "agreement": round(agree, 4), "cohen_kappa": round(kappa, 4)}
        print(f"[IAA] n={len(merged)}, disagreements={n_dis}, raw agreement={agree:.3f}, Cohen's kappa={kappa:.4f}")
        if args.adjudicated is not None:
            adj = pd.read_csv(args.adjudicated).dropna(subset=[args.target]).copy()
            adj[args.target] = adj[args.target].astype(int)
            gold = adj[["blind_id", args.target]].rename(columns={args.target: "y_gold"})
        elif n_dis == 0:
            gold = merged[["blind_id", f"{args.target}_1"]].rename(columns={f"{args.target}_1": "y_gold"})
        elif args.allow_consensus_subset:
            print("[WARN] Dropping disagreement items under --allow-consensus-subset; IPW weights may suffer selection bias if disagreements are non-random.", file=sys.stderr)
            gold = merged[y1 == y2][["blind_id", f"{args.target}_1"]].rename(columns={f"{args.target}_1": "y_gold"})
        else:
            raise ValueError(
                f"Found {n_dis} annotator disagreements. Dropping ambiguous items biases Horvitz-Thompson IPW weights. "
                "Please adjudicate disagreements into a full 480-row CSV and pass --adjudicated <csv> (or pass --allow-consensus-subset for diagnostics only)."
            )
    else:
        gold = df1[["blind_id", args.target]].rename(columns={args.target: "y_gold"})

    key = pd.read_parquet(ROOT / "data" / "splits" / "ppi_key_sealed.parquet")
    nlp = pd.read_parquet(ROOT / "data" / "processed" / "stem_questions_nlp.parquet")
    nlp["rule_hw_any"] = compute_rule_hw_any(nlp)

    all_cal_pids = set(zip(key["site"], key["post_id"].astype(int)))
    nlp["bloom_hi_prob_raw"] = get_or_fit_weak_probs(nlp, all_cal_pids, seed=args.seed)

    # Drop any legacy rule_hw_any from key before merging so BOTH N_stratum and n_stratum use
    # the exact same compute_rule_hw_any(nlp) definition (zero stratum mismatch).
    key_clean = key.drop(columns=["rule_hw_any"], errors="ignore")
    g = gold.merge(key_clean, on="blind_id", how="inner")
    g = g.merge(nlp[["site", "post_id", "bloom_hi_prob_raw", "rule_hw_any"]], on=["site", "post_id"], how="inner")
    if "post_chatgpt" not in g.columns:
        g["post_chatgpt"] = (g["ym"] >= "2022-12").astype(int)

    # Exact Horvitz-Thompson stratum weights: N_{site, post_chatgpt, rule_hw_any} / n_{site, post_chatgpt, rule_hw_any}
    pop_strata = nlp.groupby(["site", "post_chatgpt", "rule_hw_any"]).size().rename("N_stratum")
    cal_strata = g.groupby(["site", "post_chatgpt", "rule_hw_any"]).size().rename("n_stratum")
    g = g.merge(pop_strata, on=["site", "post_chatgpt", "rule_hw_any"], how="left")
    g = g.merge(cal_strata, on=["site", "post_chatgpt", "rule_hw_any"], how="left")
    g["ipw_weight"] = g["N_stratum"] / g["n_stratum"]

    cal_pids_used = set(zip(g["site"], g["post_id"].astype(int)))
    in_cal_mask = np.array([((s, int(p)) in cal_pids_used) for s, p in zip(nlp["site"], nlp["post_id"])], dtype=bool)
    unlab = nlp[~in_cal_mask]

    cal_pre = g[g["post_chatgpt"] == 0]
    cal_post = g[g["post_chatgpt"] == 1]

    ppi_res = compute_ipw_ppi_plus(
        f_post=unlab.loc[unlab["post_chatgpt"] == 1, "bloom_hi_prob_raw"].to_numpy(),
        f_pre=unlab.loc[unlab["post_chatgpt"] == 0, "bloom_hi_prob_raw"].to_numpy(),
        f_cal_post=cal_post["bloom_hi_prob_raw"].to_numpy(),
        y_cal_post=cal_post["y_gold"].to_numpy(dtype=np.float64),
        w_cal_post=cal_post["ipw_weight"].to_numpy(dtype=np.float64),
        f_cal_pre=cal_pre["bloom_hi_prob_raw"].to_numpy(),
        y_cal_pre=cal_pre["y_gold"].to_numpy(dtype=np.float64),
        w_cal_pre=cal_pre["ipw_weight"].to_numpy(dtype=np.float64),
    )

    pre_auc = float(roc_auc_score(cal_pre["y_gold"], cal_pre["bloom_hi_prob_raw"])) if cal_pre["y_gold"].nunique() > 1 else None
    post_auc = float(roc_auc_score(cal_post["y_gold"], cal_post["bloom_hi_prob_raw"])) if cal_post["y_gold"].nunique() > 1 else None

    out = {
        "target": args.target,
        "provenance": "HUMAN_BLINDED_GOLD_IPW_STRATIFIED",
        "ipw_strata": ["site", "post_chatgpt", "rule_hw_any"],
        "n_gold_total": int(len(g)),
        "n_gold_pre": int(len(cal_pre)),
        "n_gold_post": int(len(cal_post)),
        "iaa": kappa_info,
        "weak_clf_pre_auc": round(pre_auc, 4) if pre_auc is not None else None,
        "weak_clf_post_auc": round(post_auc, 4) if post_auc is not None else None,
        "ipw_ppi_plus": ppi_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
