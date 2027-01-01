"""Exp 07B: Zero-OOV Semantic Novelty Audit (HashingVectorizer vs Frozen TF-IDF) & True Top-100 Tag-FE.

Audits the potential OOV proper-noun staleness artifact in Exp 07's frozen pre-2022 TF-IDF
novelty metric (where new 2023 pop-culture entities in movies/scifi/rpg controls could be
dropped by a <2022-12 vocabulary, mechanically lowering control cosine distance).

Uses a strictly zero-leakage, zero-OOV HashingVectorizer (2^16 features, unigrams+bigrams,
L2-normalized, IDF-free so zero future statistics ever leak!) on the exact same rolling
18-month fixed-M_s reference banks, and runs:
  1. Per-site Pre vs Post novelty comparison (Frozen TF-IDF vs Zero-OOV Hashing)
  2. Full causal battery (TWFE + Wild Bootstrap + Exact 210-combo Alg-4 SDID + Event Study)
  3. True Top-100 Tag x Site x Month FE (after pipe-tag backfill!) on:
     (a) STEM within-tag complexity & novelty (controlling for log_words, has_code, has_latex)
     (b) 14-site Pooled DiD within Top-100 Tag x Site x Month FE!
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
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp06_corrected_sdid_and_heterogeneity import conley_taber_single_site_did  # noqa: E402
from exp07_novelty_and_governance import run_causal_battery  # noqa: E402


def compute_zero_oov_hashing_novelty(df_q: pd.DataFrame, lookback_months: int = 18, max_ref: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    main_q = df_q[df_q["treated"].isin([0, 1])].copy()
    all_yms = sorted(main_q["ym"].unique())
    ym_to_idx = {ym: i for i, ym in enumerate(all_yms)}
    main_q["ym_idx"] = main_q["ym"].map(ym_to_idx)
    eval_yms = all_yms[lookback_months:]

    hv = HashingVectorizer(
        n_features=2 ** 16,
        ngram_range=(1, 2),
        norm="l2",
        alternate_sign=False,
        token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
    )

    monthly_rows: List[dict] = []
    q_chunks: List[pd.DataFrame] = []

    print("Computing Zero-OOV Rolling 18m HashingVectorizer Novelty across 14 sites...", flush=True)
    for site, sdf in main_q.groupby("site"):
        t0 = time.time()
        sdf = sdf.reset_index(drop=True)
        treated = int(sdf["treated"].iloc[0])
        group = str(sdf["group"].iloc[0])

        X_all = hv.transform(sdf["text_clean"].fillna("").tolist()).tocsr()
        idx_by_m = {int(m): np.asarray(idx, dtype=np.int64) for m, idx in sdf.groupby("ym_idx").groups.items()}
        win_sizes = [sum(len(idx_by_m.get(j, ())) for j in range(ym_to_idx[ym] - lookback_months, ym_to_idx[ym])) for ym in eval_yms]
        M_s = min(max_ref, min(win_sizes))

        h_nn1 = np.full(len(sdf), np.nan, dtype=np.float64)
        h_nn5 = np.full(len(sdf), np.nan, dtype=np.float64)

        for ym in eval_yms:
            mi = ym_to_idx[ym]
            q_idx = idx_by_m.get(mi)
            if q_idx is None or len(q_idx) == 0:
                continue
            ref_pool = np.concatenate([idx_by_m[j] for j in range(mi - lookback_months, mi) if j in idx_by_m])
            ref_idx = rng.choice(ref_pool, size=M_s, replace=False) if len(ref_pool) > M_s else ref_pool

            X_q = X_all[q_idx]
            X_r_T = X_all[ref_idx].T.tocsc()
            n_q = X_q.shape[0]
            q1 = np.empty(n_q, dtype=np.float64)
            q5 = np.empty(n_q, dtype=np.float64)
            for s0 in range(0, n_q, 512):
                s1 = min(s0 + 512, n_q)
                sims = (X_q[s0:s1] @ X_r_T).toarray()
                top5 = np.partition(sims, -5, axis=1)[:, -5:]
                q1[s0:s1] = 1.0 - top5.max(axis=1)
                q5[s0:s1] = 1.0 - top5.mean(axis=1)
            h_nn1[q_idx] = q1
            h_nn5[q_idx] = q5
            monthly_rows.append({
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
                "hash_nn1_novelty": float(np.mean(q1)),
                "hash_nn5_novelty": float(np.mean(q5)),
            })

        sdf["hash_nn1_novelty"] = h_nn1
        sdf["hash_nn5_novelty"] = h_nn5
        q_chunks.append(sdf.loc[sdf["hash_nn1_novelty"].notna(), [
            "site", "group", "treated", "post_id", "ym", "owner_user_id",
            "log_words", "has_code", "has_latex", "n_tags", "top_tag", "has_hw_tag",
            "hash_nn1_novelty", "hash_nn5_novelty",
        ]].copy())
        pre_m = float(np.nanmean(h_nn5[sdf["ym"] < "2022-12"]))
        post_m = float(np.nanmean(h_nn5[sdf["ym"] >= "2022-12"]))
        print(f"  [{site:12s}] pre={pre_m:.4f} -> post={post_m:.4f} (d={post_m - pre_m:+.4f}), {time.time() - t0:.1f}s", flush=True)

    return pd.DataFrame(monthly_rows), pd.concat(q_chunks, ignore_index=True)


def run_true_tag_fe_tests(df_hq: pd.DataFrame, df_tfidf_q: pd.DataFrame) -> Dict[str, object]:
    df = df_hq.merge(df_tfidf_q[["site", "post_id", "nn1_novelty", "nn5_novelty"]], on=["site", "post_id"], how="inner")
    df["post"] = (df["ym"] >= "2022-12").astype(np.float64)
    df["strike"] = df["ym"].isin(["2023-05", "2023-06", "2023-07", "2023-08"]).astype(np.float64)
    df["did"] = df["treated"] * df["post"]
    df["tr_strike"] = df["treated"] * df["strike"]
    df["month"] = df["ym"].str.slice(5, 7).astype(int)

    # Keep Top-100 tags per site (ALL 14 sites!)
    chunks = []
    for s, gdf in df.groupby("site"):
        top_tags = gdf["top_tag"].value_counts().head(100).index
        chunks.append(gdf[gdf["top_tag"].isin(top_tags)])
    sub = pd.concat(chunks, ignore_index=True)
    sub["cell"] = sub["site"] + "|" + sub["top_tag"] + "|" + sub["month"].astype(str)
    valid_cells = sub.groupby("cell")["post"].nunique()
    sub = sub[sub["cell"].isin(valid_cells[valid_cells == 2].index)].copy()
    sub["site_ym"] = sub["site"] + "|" + sub["ym"]

    out = {"n_obs_14sites_top100tag": int(len(sub)), "n_cells_14sites": int(sub["cell"].nunique())}

    # 1. STEM-only Top-100 Tag x Site x Month FE
    stem = sub[sub["treated"] == 1].copy()
    out["n_obs_stem_top100tag"] = int(len(stem))
    out["n_cells_stem"] = int(stem["cell"].nunique())

    stem_res = {}
    for col in ["hash_nn5_novelty", "nn5_novelty", "log_words"]:
        for mname, xcols in [
            ("base", ["post", "strike"]),
            ("ctrl_length_struct", ["post", "strike", "log_words", "has_code", "has_latex"] if col != "log_words" else ["post", "strike", "has_code", "has_latex"]),
        ]:
            cols = [col] + xcols
            dm = stem[cols] - stem.groupby("cell")[cols].transform("mean")
            fit = sm.OLS(dm[col].to_numpy(), dm[xcols].to_numpy()).fit(
                cov_type="cluster", cov_kwds={"groups": stem["site_ym"].to_numpy()}
            )
            stem_res[f"{col}_{mname}"] = {
                "post_coef": round(float(fit.params[0]), 5),
                "se_site_ym_cluster": round(float(fit.bse[0]), 5),
                "p_site_ym_cluster": float(fit.pvalues[0]),
            }
    out["stem_within_tag_fe"] = stem_res

    # 2. 14-Site Pooled DiD within Site x Top-100 Tag x Month FE (controlling for ym common shocks via site-month demeaning + post!)
    # Exact FWL: demean within (site, top_tag, month) cells, then include post + strike + did + tr_strike!
    did_res = {}
    for col in ["hash_nn5_novelty", "nn5_novelty", "log_words"]:
        for mname, xcols in [
            ("did_base", ["did", "tr_strike", "post", "strike"]),
            ("did_ctrl_length_struct", ["did", "tr_strike", "post", "strike", "log_words", "has_code", "has_latex"] if col != "log_words" else ["did", "tr_strike", "post", "strike", "has_code", "has_latex"]),
        ]:
            cols = [col] + xcols
            dm = sub[cols] - sub.groupby("cell")[cols].transform("mean")
            fit = sm.OLS(dm[col].to_numpy(), dm[xcols].to_numpy()).fit(
                cov_type="cluster", cov_kwds={"groups": sub["site_ym"].to_numpy()}
            )
            did_res[f"{col}_{mname}"] = {
                "did_coef": round(float(fit.params[0]), 5),
                "se_site_ym_cluster": round(float(fit.bse[0]), 5),
                "p_site_ym_cluster": float(fit.pvalues[0]),
            }
    out["pooled_14site_tag_fe_did"] = did_res

    # 3. Within-User Zero-OOV Hash NN5 Novelty
    valid_u = df[df["owner_user_id"] > 0]
    g = valid_u.groupby(["site", "treated", "owner_user_id", "post"]).agg(
        n=("post_id", "size"),
        h5=("hash_nn5_novelty", "mean"),
        lw=("log_words", "mean"),
    ).reset_index()
    piv = g.pivot(index=["site", "treated", "owner_user_id"], columns="post", values=["n", "h5", "lw"]).dropna()
    piv = piv[(piv[("n", 0.0)] >= 2) & (piv[("n", 1.0)] >= 2)]
    d_h5 = (piv[("h5", 1.0)] - piv[("h5", 0.0)]).to_numpy()
    d_lw = (piv[("lw", 1.0)] - piv[("lw", 0.0)]).to_numpy()
    tr = piv.index.get_level_values("treated").to_numpy() == 1
    _, p_s = stats.wilcoxon(d_h5[tr])
    _, p_c = stats.wilcoxon(d_h5[~tr])
    _, p_mwu = stats.mannwhitneyu(d_h5[tr], d_h5[~tr], alternative="two-sided")
    fit_adj = sm.OLS(d_h5, sm.add_constant(np.column_stack([tr.astype(float), d_lw]))).fit(cov_type="HC3")
    out["within_user_hash_nn5"] = {
        "n_stem": int(tr.sum()),
        "n_ctrl": int((~tr).sum()),
        "stem_delta": round(float(d_h5[tr].mean()), 5),
        "stem_wilcoxon_p": float(p_s),
        "ctrl_delta": round(float(d_h5[~tr].mean()), 5),
        "ctrl_wilcoxon_p": float(p_c),
        "diff_in_deltas": round(float(d_h5[tr].mean() - d_h5[~tr].mean()), 5),
        "mwu_p": float(p_mwu),
        "diff_ctrl_delta_lw": round(float(fit_adj.params[1]), 5),
        "p_ctrl_delta_lw": float(fit_adj.pvalues[1]),
    }
    return out


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST failed!"
    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(v2_dir / "v2_questions_2018_2024.parquet")
    df_tfidf_q = pd.read_parquet(v2_dir / "v2_question_semantic_novelty.parquet")

    df_hm, df_hq = compute_zero_oov_hashing_novelty(df_q, lookback_months=18, max_ref=1500, seed=42)
    df_hm.to_parquet(v2_dir / "v2_monthly_hash_novelty.parquet", index=False)
    df_hq[["site", "post_id", "hash_nn1_novelty", "hash_nn5_novelty"]].to_parquet(
        v2_dir / "v2_question_hash_novelty.parquet", index=False
    )

    print("\n=== ZERO-OOV HASHING NOVELTY CAUSAL BATTERY ===")
    causal = {}
    for col, lbl in [
        ("hash_nn1_novelty", "Zero-OOV Hashing Archive-NN1 Novelty"),
        ("hash_nn5_novelty", "Zero-OOV Hashing Archive-NN5 Novelty"),
    ]:
        causal[col] = run_causal_battery(df_hm, col, lbl, n_boot=500)

    # Per-site pre/post audit comparing Frozen TF-IDF vs Zero-OOV Hashing
    df_tm = pd.read_parquet(v2_dir / "v2_monthly_semantic_novelty.parquet")
    comp = df_hm.merge(df_tm[["site", "ym", "mean_nn5_novelty"]], on=["site", "ym"])
    site_audit = {}
    for s, sdf in comp.groupby("site"):
        pre = sdf[sdf["post_chatgpt"] == 0]
        post = sdf[sdf["post_chatgpt"] == 1]
        site_audit[s] = {
            "treated": int(sdf["treated"].iloc[0]),
            "tfidf_delta": round(float(post["mean_nn5_novelty"].mean() - pre["mean_nn5_novelty"].mean()), 5),
            "hash_delta": round(float(post["hash_nn5_novelty"].mean() - pre["hash_nn5_novelty"].mean()), 5),
        }

    tag_fe = run_true_tag_fe_tests(df_hq, df_tfidf_q)
    print("\n=== TRUE TOP-100 TAG-FE AUDIT ===")
    print("Cells (14 sites / STEM):", tag_fe["n_cells_14sites"], "/", tag_fe["n_cells_stem"])
    print("STEM Tag-FE:", json.dumps(tag_fe["stem_within_tag_fe"], indent=2))
    print("14-Site Tag-FE DiD:", json.dumps(tag_fe["pooled_14site_tag_fe_did"], indent=2))
    print("Within-User Hash NN5:", tag_fe["within_user_hash_nn5"])

    out = {
        "experiment": "exp07b_novelty_oov_audit_and_tagfe",
        "elapsed_sec": round(time.time() - t0, 2),
        "zero_oov_hashing_causal": causal,
        "site_level_tfidf_vs_hash_audit": site_audit,
        "true_top100_tag_fe_and_within_user": tag_fe,
    }
    out_p = ROOT / "experiments" / "exp07b_novelty_oov_audit_metrics.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({out['elapsed_sec']}s)")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST failed!"


if __name__ == "__main__":
    main()
