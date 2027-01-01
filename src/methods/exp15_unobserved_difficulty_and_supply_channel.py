"""Exp 15: Decomposing the Missing 95% — Quality Filtering, Supply-Capacity Load, Latent Semantic SVD, & Within-Tag Answerability DiD.

Directly investigates WHY >95% of the -6.48 pp within-user STEM 14-day answerability drop
(Exp 11 Part D) was unexplained by surface syntax (log_words, LaTeX, code, tags, homework cues,
zero-OOV Hash-Novelty), without touching MANIFEST.sha256 frozen files:

  Part A — Clean High-Quality Question Restrictions (Falsifying the AI-Slop / Spam Hypothesis):
    Re-estimates exact User-FE + YM-FE + TreatedxMonth DiD on `answered_14d` across:
      1. All continuing-user posts (N=63,144)
      2. Strictly Non-Closed posts (closed_14d == 0)
      3. Strictly Non-Closed & Zero-Downvote posts (closed_14d == 0 & q_down_14d == 0)
      4. Strictly Community-Validated Upvoted Clean posts (q_up_14d >= 1 & closed_14d == 0 & q_down_14d == 0)

  Part B — Four-Block Sequential Causal Mediation (Exact FWL User+YM FE + User-Cluster Bootstrap):
    Tests 4 competing mechanism blocks sequentially:
      Block 1: Surface Syntax (log_words, has_code, has_latex, n_tags, has_hw_any, has_att_cue)
      Block 2: Community Reception / Moderation (closed_14d, q_down_14d, q_up_14d, edited_14d, q_comm_14d)
      Block 3: Site-Month Supply-Capacity Ratio (log_ans_per_q, log_exp_per_q, log_active_answerers)
      Block 4: Fine-Grained Semantic Content (30-dim TruncatedSVD on zero-OOV HashingVectorizer)

  Part C — Full 14-Site Top-100 Tag x Site x Month FE DiD on `answered_14d` (All Posts vs Clean Posts):
    Controls for narrow topic tags across all 390,627 main-panel posts with Site-Month Clustered SEs.

  Part D — Conditional Solver Effort & Friction on Within-User Posts (User+YM FE):
    Tests whether continuing STEM users experienced higher closing, downvoting, comment friction,
    first-answer latency (conditional on answered_14d==1), or lower 14d acceptance.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402


def fit_user_ym_fe(
    df_in: pd.DataFrame,
    outcome: str,
    extra_cols: List[str] | None = None,
    dof_adjust: bool = True,
) -> Dict[str, object]:
    """Exact User-FE + YM-FE + TreatedxMonth OLS via Frisch-Waugh-Lovell absorption."""
    extra_cols = extra_cols or []
    df = df_in.dropna(subset=[outcome] + extra_cols).copy()
    # Keep users with >= 2 posts overall (and >= 1 pre & >= 1 post in this subset)
    cnts = df.groupby(["uid_key", "post"]).size().unstack(fill_value=0)
    keep_u = cnts[(cnts.get(0, 0) >= 1) & (cnts.get(1, 0) >= 1)].index
    df = df[df["uid_key"].isin(keep_u)].copy()

    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    yms = sorted(df["ym"].unique())
    ym_cols = []
    for ym in yms[1:]:
        c = f"ym_{ym}"
        df[c] = (df["ym"] == ym).astype(np.float64)
        ym_cols.append(c)

    seas_cols = []
    for m in range(2, 13):
        c = f"tr_m{m:02d}"
        df[c] = ((df["treated"] == 1) & (df["month"] == m)).astype(np.float64)
        seas_cols.append(c)

    cols = [outcome, "tr_post"] + extra_cols + ym_cols + seas_cols
    gmeans = df.groupby("uid_key")[cols].transform("mean")
    dem = df[cols] - gmeans

    y = dem[outcome].to_numpy(dtype=np.float64)
    X = dem[["tr_post"] + extra_cols + ym_cols + seas_cols].to_numpy(dtype=np.float64)
    uid_codes = pd.Categorical(df["uid_key"]).codes
    sm_codes = pd.Categorical(df["site"] + "_" + df["ym"]).codes

    fit_u = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": uid_codes})
    fit_sm = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sm_codes})

    # Exact absorbed-FE DoF correction factor for CR1 SE: sqrt((N - K_dem) / (N - K_dem - n_users))
    n_obs = len(df)
    n_u = int(df["uid_key"].nunique())
    k_dem = X.shape[1]
    dof_mult = float(np.sqrt((n_obs - k_dem) / max(1, n_obs - k_dem - n_u))) if dof_adjust else 1.0

    beta = float(fit_u.params[0])
    se_u = float(fit_u.bse[0]) * dof_mult
    se_sm = float(fit_sm.bse[0]) * dof_mult
    from scipy.stats import norm
    p_u = float(2.0 * (1.0 - norm.cdf(abs(beta / se_u)))) if se_u > 1e-12 else 1.0
    p_sm = float(2.0 * (1.0 - norm.cdf(abs(beta / se_sm)))) if se_sm > 1e-12 else 1.0

    return {
        "n_posts": int(n_obs),
        "n_users": int(n_u),
        "n_stem_users": int(df.loc[df["treated"] == 1, "uid_key"].nunique()),
        "n_ctrl_users": int(df.loc[df["treated"] == 0, "uid_key"].nunique()),
        "beta": round(beta, 5),
        "se_user_cluster_dof": round(se_u, 5),
        "p_user_cluster_dof": float(f"{p_u:.3e}"),
        "se_sitemonth_cluster_dof": round(se_sm, 5),
        "p_sitemonth_cluster_dof": float(f"{p_sm:.3e}"),
    }


def run_sequential_mediation(df_cont: pd.DataFrame, blocks: List[tuple[str, List[str]]], n_boot: int = 300, seed: int = 42) -> Dict[str, object]:
    """Exact sequential User+YM FE mediation across cumulative feature blocks with user-cluster bootstrap."""
    df = df_cont.copy()
    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    yms = sorted(df["ym"].unique())
    ym_cols = []
    for ym in yms[1:]:
        c = f"ym_{ym}"
        df[c] = (df["ym"] == ym).astype(np.float64)
        ym_cols.append(c)
    seas_cols = []
    for m in range(2, 13):
        c = f"tr_m{m:02d}"
        df[c] = ((df["treated"] == 1) & (df["month"] == m)).astype(np.float64)
        seas_cols.append(c)

    all_meds = []
    for _, bcols in blocks:
        all_meds.extend(bcols)

    all_cols = ["answered_14d", "tr_post"] + all_meds + ym_cols + seas_cols
    gmeans = df.groupby("uid_key")[all_cols].transform("mean")
    dem = df[all_cols] - gmeans

    y = dem["answered_14d"].to_numpy(dtype=np.float64)
    uid_codes = pd.Categorical(df["uid_key"]).codes
    order = np.argsort(uid_codes)
    splits = np.flatnonzero(np.diff(uid_codes[order])) + 1
    user_chunks = np.split(order, splits)
    n_u = len(user_chunks)

    # Precompute cumulative block designs
    stage_names = ["M0_total_no_mediators"]
    stage_mats = [dem[["tr_post"] + ym_cols + seas_cols].to_numpy(dtype=np.float64)]
    cum_cols: List[str] = []
    for bname, bcols in blocks:
        cum_cols = cum_cols + bcols
        stage_names.append(bname)
        stage_mats.append(dem[["tr_post"] + cum_cols + ym_cols + seas_cols].to_numpy(dtype=np.float64))

    # Point estimates + user-cluster DoF-corrected SEs
    point_betas = []
    stage_details = {}
    n_obs = len(df)
    from scipy.stats import norm
    for sname, Xm in zip(stage_names, stage_mats):
        fit = sm.OLS(y, Xm).fit(cov_type="cluster", cov_kwds={"groups": uid_codes})
        dof_mult = float(np.sqrt((n_obs - Xm.shape[1]) / max(1, n_obs - Xm.shape[1] - n_u)))
        b = float(fit.params[0])
        se = float(fit.bse[0]) * dof_mult
        pv = float(2.0 * (1.0 - norm.cdf(abs(b / se)))) if se > 1e-12 else 1.0
        point_betas.append(b)
        stage_details[sname] = {
            "n_mediators": int(Xm.shape[1] - stage_mats[0].shape[1]),
            "beta_tr_post": round(b, 5),
            "se_user_cluster_dof": round(se, 5),
            "p_user_cluster_dof": float(f"{pv:.3e}"),
        }

    # Fast exact user-cluster bootstrap for total, final direct, and per-block incremental mediation!
    # Precompute sufficient statistics (XtX, Xty) per user for each stage
    n_stages = len(stage_mats)
    XtX_stages = []
    Xty_stages = []
    for Xm in stage_mats:
        p = Xm.shape[1]
        xtx = np.empty((n_u, p, p), dtype=np.float64)
        xty = np.empty((n_u, p), dtype=np.float64)
        for i, idx in enumerate(user_chunks):
            xi = Xm[idx]
            yi = y[idx]
            xtx[i] = xi.T @ xi
            xty[i] = xi.T @ yi
        XtX_stages.append(xtx)
        Xty_stages.append(xty)

    rng = np.random.default_rng(seed)
    boot_betas = np.empty((n_boot, n_stages), dtype=np.float64)
    for b in range(n_boot):
        w = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u)).astype(np.float64)
        for s in range(n_stages):
            boot_betas[b, s] = float(np.linalg.lstsq(np.tensordot(w, XtX_stages[s], axes=1), w @ Xty_stages[s], rcond=None)[0][0])

    b_tot = point_betas[0]
    increments = {}
    for s in range(1, n_stages):
        sname = stage_names[s]
        inc_pt = point_betas[s - 1] - point_betas[s]
        inc_boot = boot_betas[:, s - 1] - boot_betas[:, s]
        cum_pt = b_tot - point_betas[s]
        cum_boot = boot_betas[:, 0] - boot_betas[:, s]
        p_inc = float(2.0 * min(np.mean(inc_boot <= 0.0), np.mean(inc_boot >= 0.0)))
        increments[sname] = {
            "incremental_mediated_beta": round(inc_pt, 5),
            "incremental_share_of_total_pct": round(100.0 * inc_pt / b_tot, 2),
            "incremental_ci95_boot": [round(float(np.quantile(inc_boot, 0.025)), 5), round(float(np.quantile(inc_boot, 0.975)), 5)],
            "incremental_p_boot": round(p_inc, 4),
            "cumulative_mediated_beta": round(cum_pt, 5),
            "cumulative_share_of_total_pct": round(100.0 * cum_pt / b_tot, 2),
            "cumulative_share_ci95_pct": [
                round(100.0 * float(np.quantile(cum_boot / boot_betas[:, 0], 0.025)), 2),
                round(100.0 * float(np.quantile(cum_boot / boot_betas[:, 0], 0.975)), 2),
            ],
        }

    return {
        "n_posts": int(n_obs),
        "n_users": int(n_u),
        "stages": stage_details,
        "sequential_decomposition": increments,
    }


def run_14site_tag_fe_ans(df: pd.DataFrame, label: str) -> Dict[str, object]:
    """14-site Top-100 Tag x Site x Calendar-Month FE + YM FE DiD on answered_14d."""
    sub = df.copy()
    # Top-100 tags per site (matching exp07b)
    top_tags_by_site = {}
    for s, g in sub.groupby("site"):
        top_tags_by_site[s] = set(g["top_tag"].fillna("other").value_counts().head(100).index)
    sub["tag_fe"] = [t if t in top_tags_by_site[s] else "_OTHER_" for s, t in zip(sub["site"], sub["top_tag"].fillna("other"))]
    sub["cell"] = sub["site"] + "_" + sub["month"].astype(str) + "_" + sub["tag_fe"]

    # Drop singleton cells
    cc = sub["cell"].value_counts()
    sub = sub[sub["cell"].isin(cc[cc >= 2].index)].copy()
    sub["tr_post"] = (sub["treated"] * sub["post"]).astype(np.float64)
    sub["tr_strike"] = (sub["treated"] * sub["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"})).astype(np.float64)

    # Drop all 12 calendar months of the reference year (2018-01..2018-12) so ym_cols
    # are strictly full-rank after demeaning within (site, calendar_month, tag_fe)!
    yms = sorted(sub["ym"].unique())
    ref_yms = {f"2018-{m:02d}" for m in range(1, 13)}
    ym_cols = []
    for ym in yms:
        if ym in ref_yms:
            continue
        c = f"ym_{ym}"
        sub[c] = (sub["ym"] == ym).astype(np.float64)
        ym_cols.append(c)

    cols = ["answered_14d", "tr_post", "tr_strike"] + ym_cols
    gmeans = sub.groupby("cell")[cols].transform("mean")
    dem = sub[cols] - gmeans

    y = dem["answered_14d"].to_numpy(dtype=np.float64)
    X = dem[["tr_post", "tr_strike"] + ym_cols].to_numpy(dtype=np.float64)
    assert np.linalg.matrix_rank(X) == X.shape[1], f"Part C rank deficiency: {np.linalg.matrix_rank(X)} < {X.shape[1]}"
    sm_codes = pd.Categorical(sub["site"] + "_" + sub["ym"]).codes
    site_codes = pd.Categorical(sub["site"]).codes

    fit_sm = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sm_codes})
    fit_site = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": site_codes})
    return {
        "label": label,
        "n_posts": int(len(sub)),
        "n_cells": int(sub["cell"].nunique()),
        "n_sitemonth_clusters": int(len(np.unique(sm_codes))),
        "beta_tr_post": round(float(fit_sm.params[0]), 5),
        "se_sitemonth_cluster": round(float(fit_sm.bse[0]), 5),
        "p_sitemonth_cluster": float(f"{fit_sm.pvalues[0]:.3e}"),
        "se_site_cluster": round(float(fit_site.bse[0]), 5),
        "p_site_cluster": round(float(fit_site.pvalues[0]), 4),
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(
        v2_dir / "v2_questions_2018_2024.parquet",
        columns=[
            "site", "treated", "post_id", "ym", "owner_user_id",
            "log_words", "has_code", "has_latex", "n_tags", "top_tag",
            "has_hw_tag", "has_hw_cue", "has_att_cue", "text_clean",
            "answered_14d", "accepted_14d", "first_ans_hr",
            "closed_14d", "closed_dup_14d", "closed_offtopic_14d",
            "edited_14d", "q_up_14d", "q_down_14d", "q_comm_14d",
        ],
    )
    panel_m = pd.read_parquet(
        v2_dir / "v2_monthly_ecosystem_panel.parquet",
        columns=["site", "ym", "n_questions", "n_active_answerers", "n_active_core_experts", "answers_per_question"],
    )
    panel_m["log_ans_per_q_ratio"] = np.log((panel_m["n_active_answerers"] + 1.0) / (panel_m["n_questions"] + 1.0))
    panel_m["log_exp_per_q_ratio"] = np.log((panel_m["n_active_core_experts"] + 1.0) / (panel_m["n_questions"] + 1.0))
    panel_m["log_active_answerers"] = np.log1p(panel_m["n_active_answerers"].astype(float))

    df = df_q[df_q["treated"].isin([0, 1])].merge(
        panel_m[["site", "ym", "log_ans_per_q_ratio", "log_exp_per_q_ratio", "log_active_answerers"]],
        on=["site", "ym"],
        how="left",
    )
    df["post"] = (df["ym"] >= "2022-12").astype(int)
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["has_hw_any"] = np.maximum(df["has_hw_tag"], df["has_hw_cue"]).astype(np.float64)
    df["uid_key"] = df["site"] + "_" + df["owner_user_id"].astype(str)
    df["log_first_ans_hr"] = np.log1p(df["first_ans_hr"].clip(lower=0.0))
    df["has_downvote"] = (df["q_down_14d"] > 0).astype(np.float64)

    # Continuing user panel (>=2 pre & >=2 post, matching exp11 Part D exact cohort!)
    valid_u = df[df["owner_user_id"] > 0]
    cnts = valid_u.groupby(["uid_key", "post"]).size().unstack(fill_value=0)
    cont_uids = cnts[(cnts.get(0, 0) >= 2) & (cnts.get(1, 0) >= 2)].index
    df_cont = valid_u[valid_u["uid_key"].isin(cont_uids)].copy().reset_index(drop=True)

    # =========================================================================
    # PART A: Clean High-Quality Subsets (Ruling Out AI-Slop / Spam Rejection)
    # =========================================================================
    print("[Part A] Running clean-question restrictions on User+YM FE answered_14d...", flush=True)
    part_a = {
        "all_continuing_posts": fit_user_ym_fe(df_cont, "answered_14d"),
        "non_closed_only": fit_user_ym_fe(df_cont[df_cont["closed_14d"] == 0], "answered_14d"),
        "non_closed_zero_downvote": fit_user_ym_fe(df_cont[(df_cont["closed_14d"] == 0) & (df_cont["q_down_14d"] == 0)], "answered_14d"),
        "upvoted_clean_high_quality": fit_user_ym_fe(
            df_cont[(df_cont["closed_14d"] == 0) & (df_cont["q_down_14d"] == 0) & (df_cont["q_up_14d"] >= 1)],
            "answered_14d",
        ),
    }

    # =========================================================================
    # PART B: 4-Block Sequential Mediation (Syntax + Reception + Supply + 30-dim Zero-OOV Semantic SVD)
    # =========================================================================
    print("[Part B] Computing 30-dim Zero-OOV Hashing+TruncatedSVD semantic features & 4-block mediation...", flush=True)
    hvec = HashingVectorizer(n_features=2**16, ngram_range=(1, 2), norm="l2", alternate_sign=True, stop_words="english")
    X_hash_cont = hvec.transform(df_cont["text_clean"].fillna(""))
    # Fit SVD strictly on pre-ChatGPT posts of continuing users (zero temporal leakage!)
    pre_mask_c = (df_cont["post"] == 0).to_numpy()
    svd = TruncatedSVD(n_components=30, random_state=42)
    svd.fit(X_hash_cont[pre_mask_c])
    Z_svd = svd.transform(X_hash_cont)
    svd_cols = [f"svd_{i:02d}" for i in range(30)]
    for i, sc in enumerate(svd_cols):
        df_cont[sc] = Z_svd[:, i]

    blocks = [
        ("B1_surface_syntax", ["log_words", "has_code", "has_latex", "n_tags", "has_hw_any", "has_att_cue"]),
        ("B2_moderation_reception", ["closed_14d", "q_down_14d", "q_up_14d", "edited_14d", "q_comm_14d"]),
        ("B3_supply_capacity_load", ["log_ans_per_q_ratio", "log_exp_per_q_ratio", "log_active_answerers"]),
        ("B4_latent_semantic_svd30", svd_cols),
    ]
    part_b = run_sequential_mediation(df_cont, blocks, n_boot=300, seed=42)

    # Also test Supply-Capacity alone (order-independence check!)
    part_b_supply_alone = run_sequential_mediation(
        df_cont,
        [("B3_supply_only", ["log_ans_per_q_ratio", "log_exp_per_q_ratio", "log_active_answerers"])],
        n_boot=300,
        seed=42,
    )
    part_b_svd_alone = run_sequential_mediation(
        df_cont,
        [("B4_svd30_only", svd_cols)],
        n_boot=300,
        seed=42,
    )

    # =========================================================================
    # PART C: Full 14-Site Top-100 Tag x Site x Month FE DiD on answered_14d
    # =========================================================================
    print("[Part C] Running 14-site Top-100 Tag x Site x Month FE DiD on answered_14d...", flush=True)
    part_c = {
        "all_main_panel_posts": run_14site_tag_fe_ans(df, "all_390k_posts"),
        "clean_nonclosed_nodownvote_posts": run_14site_tag_fe_ans(
            df[(df["closed_14d"] == 0) & (df["q_down_14d"] == 0)],
            "clean_nonclosed_nodownvote",
        ),
    }

    # =========================================================================
    # PART D: Within-User Quality, Reception, & Conditional Solver-Effort Outcomes
    # =========================================================================
    print("[Part D] Running User+YM FE on reception & conditional solver-effort outcomes...", flush=True)
    part_d = {
        "closed_14d": fit_user_ym_fe(df_cont, "closed_14d"),
        "closed_offtopic_14d": fit_user_ym_fe(df_cont, "closed_offtopic_14d"),
        "closed_dup_14d": fit_user_ym_fe(df_cont, "closed_dup_14d"),
        "has_downvote_14d": fit_user_ym_fe(df_cont, "has_downvote"),
        "q_up_14d": fit_user_ym_fe(df_cont, "q_up_14d"),
        "q_comm_14d": fit_user_ym_fe(df_cont, "q_comm_14d"),
        "accepted_14d_all": fit_user_ym_fe(df_cont, "accepted_14d"),
        "accepted_14d_cond_answered": fit_user_ym_fe(df_cont[df_cont["answered_14d"] == 1], "accepted_14d"),
        "log_first_ans_hr_cond_answered": fit_user_ym_fe(df_cont[df_cont["answered_14d"] == 1], "log_first_ans_hr"),
    }

    out = {
        "experiment": "exp15_unobserved_difficulty_and_supply_channel",
        "part_a_clean_question_restrictions": part_a,
        "part_b_four_block_sequential_mediation": part_b,
        "part_b_order_check_supply_alone": part_b_supply_alone,
        "part_b_order_check_svd30_alone": part_b_svd_alone,
        "part_c_14site_tag_fe_answered14d": part_c,
        "part_d_within_user_reception_and_effort": part_d,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp15_unobserved_difficulty_and_supply_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
