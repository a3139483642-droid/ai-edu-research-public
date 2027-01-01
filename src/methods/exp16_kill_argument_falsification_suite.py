"""Exp 16: Kill-Argument Falsification, Small-Cluster Inference, Placebo, & Sensitivity Suite.

Addresses every empirical and statistical-inference critique surfaced by the Run 1
two-thread adversarial Kill-Argument audit (P_1, P_2, P_4, P_6, P_7) without touching
any MANIFEST.sha256 frozen files:

  Part 1 (P_1): Exact C(14,4)=1,001 Fisher RI & Webb-6 WCB (B=4,999) on 14-site
                Quantile DiD (Q10..Q90 + mean) for log_words and struct_index.
  Part 2 (P_2):
    - 2A: Symmetric Pre-AI Placebo (2020-06..2021-08 vs 2021-09..2022-11) for the
          Kitagawa cohort turnover decomposition (non-continuing & pure new-minus-churned),
          plus site-level exact C(14,4)=1,001 Fisher RI and formal Real-minus-Placebo DDD RI.
    - 2B: Full-rank 14-site Top-100 Tag x Site x Month FE + YM FE DiD on log_words &
          struct_index with G=14 site-clustered SEs, Webb-6 WCB (B=4,999), exact
          C(14,4)=1,001 Fisher RI, and strictly pre-AI placebos (2020-12, 2021-12).
  Part 3 (P_4): Exact User+YM FE Pre-AI placebos (symmetric 15m & 2020-12 split) on
                within-user answered_14d, formal Pre-vs-Post Triple-Difference (DDD)
                with user-clustered SEs, plus G=14 site-clustered & Webb-6 WCB inference
                on User+YM FE answered_14d.
  Part 4 (P_6): Explicit `stats`-excluded (cs+physics+chemistry vs 10 controls, exact
                C(13,3)=286 Fisher RI) AND homework-only (has_hw_any==1) vs non-homework
                sensitivity checks across Quantile DiD, Kitagawa turnover, User+YM FE
                answerability, and ML calibration.
  Part 5 (P_7):
    - 5A: Per-site dECE and dBaseRate across all 14 sites under the frozen Pre-AI
          Zero-OOV Hash-Novelty HistGBDT, with exact C(14,4)=1,001 Fisher RI and
          explicit reconciliation of question-weighted vs equal-site dECE_DiD.
    - 5B: Strictly clustered & time-series inference for M0..M8 recalibration protocols
          over the 15 post-ChatGPT months (Newey-West HAC Diebold-Mariano lag=2,
          moving-block bootstrap L=3 B=4,999, 60 site-month paired tests, and
          month-by-month win counts).
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402
from exp09_temporal_concept_drift_ml import compute_ece  # noqa: E402
from exp12_online_adaptive_calibration_benchmark import fit_platt, make_gbdt_pipe  # noqa: E402

WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64)


def exact_ri_and_wcb_general(
    df_in: pd.DataFrame,
    outcome: str,
    n_treated: int = 4,
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Generalizes Exp 13 exact C(G, n_treated) Fisher RI + Webb-6 WCB to arbitrary G and n_treated."""
    df = df_in.dropna(subset=[outcome]).copy().reset_index(drop=True)
    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    df["is_strike"] = df["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"}).astype(np.float64)
    df["tr_strike"] = (df["treated"] * df["is_strike"]).astype(np.float64)

    has_strike = bool(df["is_strike"].sum() > 0)
    reg_cols = ["tr_post", "tr_strike"] if has_strike else ["tr_post"]
    X_full, _ = _build_fullrank_fe_matrix(df, reg_cols, include_site_month=True)
    y = df[outcome].to_numpy(dtype=np.float64)
    sites = sorted(df["site"].unique())
    site_codes = pd.Categorical(df["site"], categories=sites).codes
    G = len(sites)

    fit = sm.OLS(y, X_full).fit(cov_type="cluster", cov_kwds={"groups": site_codes})
    beta_obs = float(fit.params[0])
    se_cl_obs = float(fit.bse[0])
    t_obs = beta_obs / se_cl_obs if se_cl_obs > 1e-12 else 0.0
    p_cl_obs = float(fit.pvalues[0])
    # Conservative t_{G-1} p-value
    p_t_g1 = float(2.0 * (1.0 - stats.t.cdf(abs(t_obs), df=G - 1)))

    # Pure FE orthonormal basis
    n_reg = len(reg_cols)
    X_fe = X_full[:, n_reg:]
    Q_fe, _ = np.linalg.qr(X_fe, mode="reduced")
    y_res = y - Q_fe @ (Q_fe.T @ y)

    post_vec = df["post"].to_numpy(dtype=np.float64)
    strike_vec = df["is_strike"].to_numpy(dtype=np.float64)
    P_res = np.empty((G, len(df)), dtype=np.float64)
    K_res = np.empty((G, len(df)), dtype=np.float64)
    for g in range(G):
        sg = (site_codes == g).astype(np.float64)
        pg = sg * post_vec
        P_res[g] = pg - Q_fe @ (Q_fe.T @ pg)
        if has_strike:
            kg = sg * strike_vec
            K_res[g] = kg - Q_fe @ (Q_fe.T @ kg)

    all_combos = list(itertools.combinations(range(G), n_treated))
    ri_betas = np.empty(len(all_combos), dtype=np.float64)
    for idx, comb in enumerate(all_combos):
        p_t = P_res[list(comb)].sum(axis=0)
        if has_strike:
            k_t = K_res[list(comb)].sum(axis=0)
            a11, a12, a22 = float(p_t @ p_t), float(p_t @ k_t), float(k_t @ k_t)
            b1, b2 = float(p_t @ y_res), float(k_t @ y_res)
            det = a11 * a22 - a12 * a12
            ri_betas[idx] = (a22 * b1 - a12 * b2) / det if abs(det) > 1e-12 else 0.0
        else:
            denom = float(p_t @ p_t)
            ri_betas[idx] = float(p_t @ y_res) / denom if denom > 1e-12 else 0.0

    tr_idx = tuple(i for i, s in enumerate(sites) if int(df.loc[df["site"] == s, "treated"].iloc[0]) == 1)
    assert len(tr_idx) == n_treated
    actual_pos = all_combos.index(tr_idx)
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-8, f"RI parity mismatch: {ri_betas[actual_pos]} vs {beta_obs}"

    n_more_extreme = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_two = float(n_more_extreme / len(all_combos))
    p_ri_pos = float(np.sum(ri_betas >= beta_obs - 1e-12) / len(all_combos))

    # Webb-6 Null-Imposed Wild Cluster Bootstrap-t (WCR)
    X_null = X_full[:, 1:]
    coef_null, *_ = np.linalg.lstsq(X_null, y, rcond=None)
    e_null = y - X_null @ coef_null
    Q_null, _ = np.linalg.qr(X_null, mode="reduced")
    x1 = X_full[:, 0]
    x1_perp = x1 - Q_null @ (Q_null.T @ x1)
    x1_norm2 = float(x1_perp @ x1_perp)

    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    N_obs, K_cols = X_full.shape
    cr1_scale = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - K_cols))

    e_obs = y - X_full @ fit.params
    score_obs_g = np.array([float(x1_perp[idx] @ e_obs[idx]) for idx in cl_idx])
    se_check = float(np.sqrt(cr1_scale * np.sum(score_obs_g ** 2)) / x1_norm2)
    assert abs(se_check - se_cl_obs) < 1e-6, f"WCR CR1 parity mismatch: {se_check} vs {se_cl_obs}"

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    Q_full, _ = np.linalg.qr(X_full, mode="reduced")
    E_mat = np.zeros((N_obs, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        E_mat[idx, g] = e_null[idx]
    E_proj = E_mat - Q_full @ (Q_full.T @ E_mat)
    M_score = np.zeros((G, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        M_score[g, :] = x1_perp[idx] @ E_proj[idx, :]
    v_num = np.array([float(x1_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)

    betas_star = (W @ v_num) / x1_norm2
    scores_star = W @ M_score.T
    ses_star = np.sqrt(cr1_scale * np.sum(scores_star ** 2, axis=1)) / x1_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_stars) >= abs(t_obs))) / (n_wcb + 1))

    return {
        "G": int(G),
        "n_combos": int(len(all_combos)),
        "twfe_beta": round(beta_obs, 5),
        "se_cluster": round(se_cl_obs, 5),
        "p_cluster_norm": round(p_cl_obs, 4),
        "p_cluster_t_g1": round(p_t_g1, 4),
        "p_ri_two_sided": round(p_ri_two, 4),
        "p_ri_one_sided_pos": round(p_ri_pos, 4),
        "ri_rank": f"{n_more_extreme}/{len(all_combos)}",
        "p_wcb_webb6": round(p_wcb, 4),
    }


def site_level_exact_ri(
    site_vals: Dict[str, float],
    treated_sites: set[str],
) -> Dict[str, object]:
    """Exact Fisher RI over all C(G, N1) assignments for a 1-value-per-site statistic."""
    sites = sorted(site_vals.keys())
    vals = np.array([site_vals[s] for s in sites], dtype=np.float64)
    tr_idx = tuple(i for i, s in enumerate(sites) if s in treated_sites)
    G = len(sites)
    N1 = len(tr_idx)
    N0 = G - N1

    obs_tr = vals[list(tr_idx)]
    co_idx = [i for i in range(G) if i not in tr_idx]
    obs_co = vals[co_idx]
    diff_obs = float(obs_tr.mean() - obs_co.mean())
    _, p_welch = stats.ttest_ind(obs_tr, obs_co, equal_var=False)
    _, p_mwu = stats.mannwhitneyu(obs_tr, obs_co, alternative="two-sided")

    combos = list(itertools.combinations(range(G), N1))
    tot_sum = float(vals.sum())
    diffs = np.empty(len(combos), dtype=np.float64)
    for idx, c in enumerate(combos):
        s1 = float(vals[list(c)].sum())
        diffs[idx] = (s1 / N1) - ((tot_sum - s1) / N0)

    n_ext = int(np.sum(np.abs(diffs) >= abs(diff_obs) - 1e-12))
    n_pos = int(np.sum(diffs >= diff_obs - 1e-12))
    n_neg = int(np.sum(diffs <= diff_obs + 1e-12))
    return {
        "G": G,
        "n_treated": N1,
        "n_combos": len(combos),
        "treated_mean": round(float(obs_tr.mean()), 5),
        "control_mean": round(float(obs_co.mean()), 5),
        "diff_mean": round(diff_obs, 5),
        "p_ri_two_sided": round(float(n_ext / len(combos)), 4),
        "p_ri_one_sided_pos": round(float(n_pos / len(combos)), 4),
        "p_ri_one_sided_neg": round(float(n_neg / len(combos)), 4),
        "ri_rank": f"{n_ext}/{len(combos)}",
        "p_welch": round(float(p_welch), 4),
        "p_mwu": round(float(p_mwu), 4),
        "per_site": {s: round(float(site_vals[s]), 5) for s in sites},
    }


def compute_kitagawa_window(
    df_all: pd.DataFrame,
    pre_start: str,
    pre_end: str,
    post_start: str,
    post_end: str,
    outcome: str = "log_words",
) -> Dict[str, object]:
    """Computes pooled & per-site Kitagawa decomposition on a specified Pre vs Post window."""
    sub = df_all[
        ((df_all["ym"] >= pre_start) & (df_all["ym"] <= pre_end))
        | ((df_all["ym"] >= post_start) & (df_all["ym"] <= post_end))
    ].copy()
    sub["w_post"] = (sub["ym"] >= post_start).astype(int)
    valid_u = sub[sub["owner_user_id"] > 0]
    u_per = valid_u.groupby("uid_key")["w_post"].agg(["min", "max"])
    cont_uids = set(u_per[(u_per["min"] == 0) & (u_per["max"] == 1)].index)

    sub["is_cont"] = (sub["owner_user_id"] > 0) & sub["uid_key"].isin(cont_uids)
    sub["is_pure_turnover"] = (sub["owner_user_id"] > 0) & (~sub["uid_key"].isin(cont_uids))

    def summarize_slice(s_df: pd.DataFrame) -> Dict[str, float]:
        pre = s_df[s_df["w_post"] == 0]
        post = s_df[s_df["w_post"] == 1]
        c0, c1 = pre[pre["is_cont"]], post[post["is_cont"]]
        o0, o1 = pre[~pre["is_cont"]], post[~post["is_cont"]]
        pt0, pt1 = pre[pre["is_pure_turnover"]], post[post["is_pure_turnover"]]
        w0_c, w1_c = len(c0) / len(pre), len(c1) / len(post)
        w0_o, w1_o = 1.0 - w0_c, 1.0 - w1_c
        mc0, mc1 = float(c0[outcome].mean()), float(c1[outcome].mean())
        mo0, mo1 = float(o0[outcome].mean()), float(o1[outcome].mean())
        mpt0, mpt1 = float(pt0[outcome].mean()), float(pt1[outcome].mean())
        tot_d = float(post[outcome].mean() - pre[outcome].mean())
        turn_comp = 0.5 * (w0_o + w1_o) * (mo1 - mo0)
        cont_comp = 0.5 * (w0_c + w1_c) * (mc1 - mc0)
        return {
            "n_pre": int(len(pre)),
            "n_post": int(len(post)),
            "total_delta": round(tot_d, 5),
            "continuing_delta": round(mc1 - mc0, 5),
            "non_continuing_delta": round(mo1 - mo0, 5),
            "pure_new_minus_churned": round(mpt1 - mpt0, 5),
            "comp_turnover": round(turn_comp, 5),
            "comp_continuing": round(cont_comp, 5),
        }

    pooled = {
        "stem": summarize_slice(sub[sub["treated"] == 1]),
        "control": summarize_slice(sub[sub["treated"] == 0]),
    }
    pooled["did_non_continuing"] = round(
        pooled["stem"]["non_continuing_delta"] - pooled["control"]["non_continuing_delta"], 5
    )
    pooled["did_pure_new_minus_churned"] = round(
        pooled["stem"]["pure_new_minus_churned"] - pooled["control"]["pure_new_minus_churned"], 5
    )
    pooled["did_comp_turnover"] = round(
        pooled["stem"]["comp_turnover"] - pooled["control"]["comp_turnover"], 5
    )

    tr_sites = set(sub.loc[sub["treated"] == 1, "site"].unique())
    per_site_nc, per_site_pure, per_site_turn = {}, {}, {}
    for s, g in sub.groupby("site"):
        res_s = summarize_slice(g)
        per_site_nc[s] = res_s["non_continuing_delta"]
        per_site_pure[s] = res_s["pure_new_minus_churned"]
        per_site_turn[s] = res_s["comp_turnover"]

    return {
        "window": f"{pre_start}..{pre_end} vs {post_start}..{post_end}",
        "outcome": outcome,
        "pooled": pooled,
        "site_ri_non_continuing_delta": site_level_exact_ri(per_site_nc, tr_sites),
        "site_ri_pure_new_minus_churned": site_level_exact_ri(per_site_pure, tr_sites),
        "site_ri_comp_turnover": site_level_exact_ri(per_site_turn, tr_sites),
    }


def run_14site_tag_fe_exact_ri_wcb(
    df_in: pd.DataFrame,
    outcome: str,
    cutoff_ym: str = "2022-12",
    end_ym: str = "2024-02",
    include_strike: bool = True,
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Full-rank 14-site Top-100 Tag x Site x Month FE + YM FE with G=14 Site Cluster, Webb-6 WCB, & Exact 1,001 RI."""
    sub = df_in[df_in["ym"] <= end_ym].dropna(subset=[outcome]).copy()
    sub["post_w"] = (sub["ym"] >= cutoff_ym).astype(np.float64)
    sub["strike_w"] = (
        sub["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"}).astype(np.float64)
        if include_strike and end_ym >= "2023-05"
        else 0.0
    )
    has_strike = bool(sub["strike_w"].sum() > 0)

    top_tags_by_site = {}
    for s, g in sub.groupby("site"):
        top_tags_by_site[s] = set(g["top_tag"].fillna("other").value_counts().head(100).index)
    sub["tag_fe"] = [t if t in top_tags_by_site[s] else "_OTHER_" for s, t in zip(sub["site"], sub["top_tag"].fillna("other"))]
    sub["cell"] = sub["site"] + "_" + sub["month"].astype(str) + "_" + sub["tag_fe"]
    cc = sub["cell"].value_counts()
    sub = sub[sub["cell"].isin(cc[cc >= 2].index)].copy().reset_index(drop=True)

    yms = sorted(sub["ym"].unique())
    first_year = yms[0][:4]
    ref_yms = {f"{first_year}-{m:02d}" for m in range(1, 13)}
    ym_cols = [ym for ym in yms if ym not in ref_yms]

    sites = sorted(sub["site"].unique())
    G = len(sites)
    site_codes = pd.Categorical(sub["site"], categories=sites).codes
    tr_idx = tuple(i for i, s in enumerate(sites) if int(sub.loc[sub["site"] == s, "treated"].iloc[0]) == 1)
    N1 = len(tr_idx)
    cell_codes = pd.Categorical(sub["cell"]).codes
    n_cells = int(cell_codes.max()) + 1
    cell_cnts = np.bincount(cell_codes).astype(np.float64)

    def demean_vec(v: np.ndarray) -> np.ndarray:
        return v - (np.bincount(cell_codes, weights=v, minlength=n_cells) / cell_cnts)[cell_codes]

    y = demean_vec(sub[outcome].to_numpy(dtype=np.float64))
    K_ym = len(ym_cols)
    Y_mat = np.empty((len(sub), K_ym), dtype=np.float64)
    ym_arr = sub["ym"].to_numpy()
    for j, ym in enumerate(ym_cols):
        Y_mat[:, j] = demean_vec((ym_arr == ym).astype(np.float64))

    # Precompute orthonormal basis for Y_mat via Gram-matrix eigendecomposition / Cholesky (K_ym x K_ym is tiny!)
    # Even faster & numerically rock-solid: numpy QR on Y_mat (N x 62 takes ~0.2s)
    Q_ym, R_ym = np.linalg.qr(Y_mat, mode="reduced")
    assert np.min(np.abs(np.diag(R_ym))) > 1e-8, "Rank deficiency in Tag-FE YM dummies!"

    y_res = y - Q_ym @ (Q_ym.T @ y)

    post_vec = sub["post_w"].to_numpy(dtype=np.float64)
    strike_vec = sub["strike_w"].to_numpy(dtype=np.float64)

    # For each site g, demean (s_g * post) within cell, then residualize against Q_ym!
    # Because cells are nested within site g, demeaning (s_g * post) within cell ONLY modifies site g rows!
    P_res = np.empty((G, len(sub)), dtype=np.float64)
    K_res = np.empty((G, len(sub)), dtype=np.float64) if has_strike else None
    for g in range(G):
        sg = (site_codes == g).astype(np.float64)
        pg_d = demean_vec(sg * post_vec)
        P_res[g] = pg_d - Q_ym @ (Q_ym.T @ pg_d)
        if has_strike:
            kg_d = demean_vec(sg * strike_vec)
            K_res[g] = kg_d - Q_ym @ (Q_ym.T @ kg_d)

    # Actual observed TWFE Tag-FE estimate via statsmodels for exact parity check
    tr_post_d = demean_vec(sub["treated"].to_numpy(dtype=np.float64) * post_vec)
    if has_strike:
        tr_strike_d = demean_vec(sub["treated"].to_numpy(dtype=np.float64) * strike_vec)
        X_obs = np.column_stack([tr_post_d, tr_strike_d, Y_mat])
    else:
        X_obs = np.column_stack([tr_post_d, Y_mat])
    sm_codes = pd.Categorical(sub["site"] + "_" + sub["ym"]).codes
    fit_site = sm.OLS(y, X_obs).fit(cov_type="cluster", cov_kwds={"groups": site_codes})
    fit_sm = sm.OLS(y, X_obs).fit(cov_type="cluster", cov_kwds={"groups": sm_codes})
    beta_obs = float(fit_site.params[0])
    se_site_obs = float(fit_site.bse[0])
    t_site_obs = beta_obs / se_site_obs if se_site_obs > 1e-12 else 0.0
    p_site_norm = float(fit_site.pvalues[0])
    p_site_t_g1 = float(2.0 * (1.0 - stats.t.cdf(abs(t_site_obs), df=G - 1)))

    # 1. Exact C(G, N1) Fisher Randomization Inference (super fast using G x G precomputed Gram matrices!)
    G_pp = P_res @ P_res.T  # (G, G)
    v_py = P_res @ y_res    # (G,)
    if has_strike:
        G_pk = P_res @ K_res.T
        G_kk = K_res @ K_res.T
        v_ky = K_res @ y_res

    combos = list(itertools.combinations(range(G), N1))
    ri_betas = np.empty(len(combos), dtype=np.float64)
    for idx, comb in enumerate(combos):
        c_arr = list(comb)
        a11 = float(G_pp[np.ix_(c_arr, c_arr)].sum())
        b1 = float(v_py[c_arr].sum())
        if has_strike:
            a12 = float(G_pk[np.ix_(c_arr, c_arr)].sum())
            a22 = float(G_kk[np.ix_(c_arr, c_arr)].sum())
            b2 = float(v_ky[c_arr].sum())
            det = a11 * a22 - a12 * a12
            ri_betas[idx] = (a22 * b1 - a12 * b2) / det if abs(det) > 1e-12 else 0.0
        else:
            ri_betas[idx] = b1 / a11 if a11 > 1e-12 else 0.0

    actual_pos = combos.index(tr_idx)
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-7, f"Tag-FE RI parity mismatch: {ri_betas[actual_pos]} vs {beta_obs}"
    n_ext = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_two = float(n_ext / len(combos))
    p_ri_pos = float(np.sum(ri_betas >= beta_obs - 1e-12) / len(combos))

    # 2. Exact Webb-6 Null-Imposed WCR Bootstrap-t (G=14 clusters)
    # Build Q_null = orthonormal basis for X_obs[:, 1:] (tiny: K_ym or K_ym+1 columns!)
    X_null = X_obs[:, 1:]
    Q_null, _ = np.linalg.qr(X_null, mode="reduced")
    e_null = y - Q_null @ (Q_null.T @ y)
    x1 = X_obs[:, 0]
    x1_perp = x1 - Q_null @ (Q_null.T @ x1)
    x1_norm2 = float(x1_perp @ x1_perp)

    # Full orthonormal basis Q_full = [Q_null, x1_perp / sqrt(x1_norm2)]!
    q_x1 = x1_perp / np.sqrt(x1_norm2)
    Q_full = np.column_stack([Q_null, q_x1])

    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    N_obs, K_cols = X_obs.shape
    cr1_scale = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - K_cols))

    # Verify CR1 SE parity against statsmodels fit_site
    e_obs = y - X_obs @ fit_site.params
    score_obs_g = np.array([float(x1_perp[idx] @ e_obs[idx]) for idx in cl_idx])
    se_chk = float(np.sqrt(cr1_scale * np.sum(score_obs_g ** 2)) / x1_norm2)
    assert abs(se_chk - se_site_obs) < 1e-5, f"Tag-FE WCR SE parity mismatch: {se_chk} vs {se_site_obs}"

    # Avoid materializing (N x G) dense E_proj: compute M_score (G x G) directly using Q_full!
    # For cluster h: E_proj_h = e_null_h * 1_{in h} - Q_full @ (Q_full[idx_h].T @ e_null[idx_h])
    # So M_score[g, h] = x1_perp[idx_g] @ E_proj_h[idx_g]
    #                  = (delta_{gh} * x1_perp[idx_g] @ e_null[idx_g]) - (x1_perp[idx_g] @ Q_full[idx_g]) @ (Q_full[idx_h].T @ e_null[idx_h])!
    A_g = np.array([x1_perp[idx] @ Q_full[idx] for idx in cl_idx], dtype=np.float64)   # (G, K_full)
    B_h = np.array([Q_full[idx].T @ e_null[idx] for idx in cl_idx], dtype=np.float64)  # (G, K_full)
    v_num = np.array([float(x1_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)
    M_score = np.diag(v_num) - (A_g @ B_h.T)

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    betas_star = (W @ v_num) / x1_norm2
    scores_star = W @ M_score.T
    ses_star = np.sqrt(cr1_scale * np.sum(scores_star ** 2, axis=1)) / x1_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_stars) >= abs(t_site_obs))) / (n_wcb + 1))

    return {
        "outcome": outcome,
        "cutoff_ym": cutoff_ym,
        "end_ym": end_ym,
        "n_posts": int(N_obs),
        "n_cells": int(n_cells),
        "G": int(G),
        "beta_tr_post": round(beta_obs, 5),
        "se_sitemonth": round(float(fit_sm.bse[0]), 5),
        "p_sitemonth": float(f"{fit_sm.pvalues[0]:.3e}"),
        "se_site_cluster": round(se_site_obs, 5),
        "t_site_cluster": round(t_site_obs, 3),
        "p_site_norm": round(p_site_norm, 4),
        "p_site_t_g1": round(p_site_t_g1, 4),
        "p_ri_two_sided": round(p_ri_two, 4),
        "p_ri_one_sided_pos": round(p_ri_pos, 4),
        "ri_rank": f"{n_ext}/{len(combos)}",
        "p_wcb_webb6": round(p_wcb, 4),
    }


def fit_user_ym_fe_with_site_wcb(
    df_in: pd.DataFrame,
    outcome: str,
    pre_start: str,
    pre_end: str,
    post_start: str,
    post_end: str,
    min_posts: int = 2,
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Exact User+YM FE + TreatedxMonth DiD on a window with User, Site-Month, Site-Cluster, & Webb-6 WCB."""
    df = df_in[
        (df_in["owner_user_id"] > 0)
        & (
            ((df_in["ym"] >= pre_start) & (df_in["ym"] <= pre_end))
            | ((df_in["ym"] >= post_start) & (df_in["ym"] <= post_end))
        )
    ].dropna(subset=[outcome]).copy()
    df["w_post"] = (df["ym"] >= post_start).astype(int)
    cnts = df.groupby(["uid_key", "w_post"]).size().unstack(fill_value=0)
    keep_u = cnts[(cnts.get(0, 0) >= min_posts) & (cnts.get(1, 0) >= min_posts)].index
    df = df[df["uid_key"].isin(keep_u)].copy().reset_index(drop=True)

    df["tr_post"] = (df["treated"] * df["w_post"]).astype(np.float64)
    yms = sorted(df["ym"].unique())
    ym_cols = []
    for ym in yms[1:]:
        c = f"ym_{ym}"
        df[c] = (df["ym"] == ym).astype(np.float64)
        ym_cols.append(c)
    # Calendar-month seasonality interaction (only include months present in both groups with variation)
    present_months = sorted(df["month"].unique())
    seas_cols = []
    for m in present_months[1:]:
        c = f"tr_m{m:02d}"
        df[c] = ((df["treated"] == 1) & (df["month"] == m)).astype(np.float64)
        seas_cols.append(c)

    cols = [outcome, "tr_post"] + ym_cols + seas_cols
    gmeans = df.groupby("uid_key")[cols].transform("mean")
    dem = df[cols] - gmeans

    y = dem[outcome].to_numpy(dtype=np.float64)
    X = dem[["tr_post"] + ym_cols + seas_cols].to_numpy(dtype=np.float64)
    uid_codes = pd.Categorical(df["uid_key"]).codes
    sm_codes = pd.Categorical(df["site"] + "_" + df["ym"]).codes
    sites = sorted(df["site"].unique())
    G = len(sites)
    site_codes = pd.Categorical(df["site"], categories=sites).codes

    fit_u = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": uid_codes})
    fit_sm = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sm_codes})
    fit_site = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": site_codes})

    n_obs = len(df)
    n_u = int(df["uid_key"].nunique())
    k_dem = X.shape[1]
    dof_mult = float(np.sqrt((n_obs - k_dem) / max(1, n_obs - k_dem - n_u)))

    beta = float(fit_u.params[0])
    se_u = float(fit_u.bse[0]) * dof_mult
    se_sm = float(fit_sm.bse[0]) * dof_mult
    se_site = float(fit_site.bse[0]) * dof_mult
    p_u = float(2.0 * (1.0 - stats.norm.cdf(abs(beta / se_u)))) if se_u > 1e-12 else 1.0
    p_sm = float(2.0 * (1.0 - stats.norm.cdf(abs(beta / se_sm)))) if se_sm > 1e-12 else 1.0
    t_site = beta / se_site if se_site > 1e-12 else 0.0
    p_site_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_site), df=G - 1)))

    # Webb-6 WCB clustered by G sites (note: exact dof_mult cancels in studentized t-stat!)
    X_null = X[:, 1:]
    Q_null, _ = np.linalg.qr(X_null, mode="reduced")
    e_null = y - Q_null @ (Q_null.T @ y)
    x1 = X[:, 0]
    x1_perp = x1 - Q_null @ (Q_null.T @ x1)
    x1_norm2 = float(x1_perp @ x1_perp)
    Q_full = np.column_stack([Q_null, x1_perp / np.sqrt(x1_norm2)])

    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    cr1_scale = (G / (G - 1.0)) * ((n_obs - 1.0) / (n_obs - k_dem)) * (dof_mult ** 2)
    t_site_obs_raw = beta / se_site if se_site > 1e-12 else 0.0

    A_g = np.array([x1_perp[idx] @ Q_full[idx] for idx in cl_idx], dtype=np.float64)
    B_h = np.array([Q_full[idx].T @ e_null[idx] for idx in cl_idx], dtype=np.float64)
    v_num = np.array([float(x1_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)
    M_score = np.diag(v_num) - (A_g @ B_h.T)

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    betas_star = (W @ v_num) / x1_norm2
    scores_star = W @ M_score.T
    ses_star = np.sqrt(cr1_scale * np.sum(scores_star ** 2, axis=1)) / x1_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    p_wcb_site = float((1 + np.sum(np.abs(t_stars) >= abs(t_site_obs_raw))) / (n_wcb + 1))

    return {
        "window": f"{pre_start}..{pre_end} vs {post_start}..{post_end}",
        "outcome": outcome,
        "n_posts": int(n_obs),
        "n_users": int(n_u),
        "n_stem_users": int(df.loc[df["treated"] == 1, "uid_key"].nunique()),
        "n_ctrl_users": int(df.loc[df["treated"] == 0, "uid_key"].nunique()),
        "G": int(G),
        "beta": round(beta, 5),
        "se_user_dof": round(se_u, 5),
        "p_user_dof": float(f"{p_u:.3e}"),
        "se_sitemonth_dof": round(se_sm, 5),
        "p_sitemonth_dof": float(f"{p_sm:.3e}"),
        "se_site_dof": round(se_site, 5),
        "p_site_t_g1": round(p_site_t, 4),
        "p_wcb_site_webb6": round(p_wcb_site, 4),
    }


def newey_west_dm_test(d_series: np.ndarray, maxlags: int = 2) -> Dict[str, float]:
    """Paired Diebold-Mariano test on monthly loss differential d_t = L(A)_t - L(B)_t with Newey-West HAC."""
    T = len(d_series)
    fit = sm.OLS(d_series, np.ones((T, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    mean_d = float(fit.params[0])
    se_hac = float(fit.bse[0])
    t_stat = mean_d / se_hac if se_hac > 1e-12 else 0.0
    # Conservative t_{T-1} p-value
    p_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=T - 1)))
    p_norm = float(fit.pvalues[0])
    # Circular moving-block bootstrap (block length L=3, B=4999)
    rng = np.random.default_rng(42)
    L = 3
    n_blocks = int(np.ceil(T / L))
    B = 4999
    d_c = d_series - mean_d
    boot_t = np.empty(B, dtype=np.float64)
    for b in range(B):
        starts = rng.integers(0, T, size=n_blocks)
        idx = np.concatenate([(s + np.arange(L)) % T for s in starts])[:T]
        sample = d_c[idx]
        s_se = float(sample.std(ddof=1) / np.sqrt(T))
        boot_t[b] = float(sample.mean() / s_se) if s_se > 1e-12 else 0.0
    t_simple = mean_d / (float(d_series.std(ddof=1)) / np.sqrt(T)) if d_series.std(ddof=1) > 1e-12 else 0.0
    p_mbb = float((1 + np.sum(np.abs(boot_t) >= abs(t_simple))) / (B + 1))
    _, p_wilcox = stats.wilcoxon(d_series) if np.any(d_series != 0) else (0.0, 1.0)
    return {
        "n_months": int(T),
        "mean_diff": round(mean_d, 5),
        "se_hac_l2": round(se_hac, 5),
        "t_hac_l2": round(t_stat, 3),
        "p_hac_t_df14": round(p_t, 5),
        "p_hac_norm": float(f"{p_norm:.3e}"),
        "p_mbb_l3": round(p_mbb, 4),
        "p_wilcoxon_monthly": round(float(p_wilcox), 5),
        "months_a_better_than_b": f"{int(np.sum(d_series < 0))}/{T}",
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(
        v2_dir / "v2_questions_2018_2024.parquet",
        columns=[
            "site", "group", "treated", "post_id", "ym", "creation_ts", "owner_user_id",
            "n_words", "log_words", "has_code", "has_latex", "n_tags", "top_tag",
            "has_hw_tag", "has_hw_cue", "has_att_cue", "answered_14d", "closed_14d", "q_down_14d",
        ],
    )
    df = df_q[df_q["treated"].isin([0, 1])].copy()
    df["post"] = (df["ym"] >= "2022-12").astype(int)
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["has_hw_any"] = np.maximum(df["has_hw_tag"], df["has_hw_cue"]).astype(np.float64)
    df["struct_index"] = df["log_words"] + 0.5 * df["has_code"] + 0.5 * df["has_latex"]
    df["uid_key"] = df["site"] + "_" + df["owner_user_id"].astype(str)

    out: Dict[str, object] = {"experiment": "exp16_kill_argument_falsification_suite"}

    # =========================================================================
    # PART 1 (P_1): Exact C(14,4)=1,001 Fisher RI & Webb-6 WCB on Quantile DiD
    # =========================================================================
    print("[Part 1] Running exact C(14,4)=1,001 RI & Webb-6 WCB on 14-site Quantile DiD...", flush=True)
    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    q_rows = []
    for (site, ym), g in df.groupby(["site", "ym"]):
        row = {
            "site": site,
            "ym": ym,
            "treated": int(g["treated"].iloc[0]),
            "post": int(g["post"].iloc[0]),
            "month": int(g["month"].iloc[0]),
            "mean_lw": float(g["log_words"].mean()),
            "mean_si": float(g["struct_index"].mean()),
        }
        lw_q = np.quantile(g["log_words"].to_numpy(), qs)
        si_q = np.quantile(g["struct_index"].to_numpy(), qs)
        for q, v_lw, v_si in zip(qs, lw_q, si_q):
            ql = f"q{int(round(q * 100))}"
            row[f"lw_{ql}"] = float(v_lw)
            row[f"si_{ql}"] = float(v_si)
        q_rows.append(row)
    q_panel = pd.DataFrame(q_rows).sort_values(["site", "ym"]).reset_index(drop=True)

    part1: Dict[str, Dict[str, object]] = {"log_words": {}, "struct_index": {}}
    for prefix, key in [("lw", "log_words"), ("si", "struct_index")]:
        for ql in ["q10", "q25", "q50", "q75", "q90", "mean"]:
            col = f"mean_{prefix}" if ql == "mean" else f"{prefix}_{ql}"
            res = exact_ri_and_wcb_general(q_panel, col, n_treated=4, n_wcb=4999, seed=42)
            part1[key][ql] = res
            print(
                f"  [Q-RI] {col:10s} | beta={res['twfe_beta']:+.5f} | p_cl={res['p_cluster_norm']:.4f} | "
                f"p_RI={res['p_ri_two_sided']:.4f} (1s={res['p_ri_one_sided_pos']:.4f}) | p_WCB={res['p_wcb_webb6']:.4f}",
                flush=True,
            )
    out["part1_quantile_did_exact_ri_wcb"] = part1

    # =========================================================================
    # PART 2 (P_2): Kitagawa Pre-AI Placebo + Site RI & 14-Site Tag-FE RI/WCB
    # =========================================================================
    print("[Part 2A] Running Kitagawa Cohort Pre-AI Placebo & Site-Level Exact RI...", flush=True)
    kit_real_full = compute_kitagawa_window(df, "2018-01", "2022-11", "2022-12", "2024-02", "log_words")
    kit_real_sym = compute_kitagawa_window(df, "2021-09", "2022-11", "2022-12", "2024-02", "log_words")
    kit_plac_sym = compute_kitagawa_window(df, "2020-06", "2021-08", "2021-09", "2022-11", "log_words")
    kit_real_sym_si = compute_kitagawa_window(df, "2021-09", "2022-11", "2022-12", "2024-02", "struct_index")
    kit_plac_sym_si = compute_kitagawa_window(df, "2020-06", "2021-08", "2021-09", "2022-11", "struct_index")

    # Formal site-level Real-minus-Placebo DDD on Kitagawa non-continuing & pure new-minus-churned
    tr_sites = set(df.loc[df["treated"] == 1, "site"].unique())
    ddd_nc_lw = {
        s: kit_real_sym["site_ri_non_continuing_delta"]["per_site"][s]
        - kit_plac_sym["site_ri_non_continuing_delta"]["per_site"][s]
        for s in sorted(df["site"].unique())
    }
    ddd_pure_lw = {
        s: kit_real_sym["site_ri_pure_new_minus_churned"]["per_site"][s]
        - kit_plac_sym["site_ri_pure_new_minus_churned"]["per_site"][s]
        for s in sorted(df["site"].unique())
    }
    out["part2a_kitagawa_placebo_and_site_ri"] = {
        "real_full_log_words": kit_real_full,
        "real_sym15m_log_words": kit_real_sym,
        "placebo_sym15m_log_words": kit_plac_sym,
        "ddd_sym15m_real_minus_placebo_nc_lw": site_level_exact_ri(ddd_nc_lw, tr_sites),
        "ddd_sym15m_real_minus_placebo_pure_lw": site_level_exact_ri(ddd_pure_lw, tr_sites),
        "real_sym15m_struct_index": kit_real_sym_si,
        "placebo_sym15m_struct_index": kit_plac_sym_si,
    }
    print(
        f"  [Kitagawa-Sym15m LW] Real site-RI diff={kit_real_sym['site_ri_non_continuing_delta']['diff_mean']:+.5f} "
        f"(p_RI={kit_real_sym['site_ri_non_continuing_delta']['p_ri_two_sided']:.4f}) vs "
        f"Placebo={kit_plac_sym['site_ri_non_continuing_delta']['diff_mean']:+.5f} "
        f"(p_RI={kit_plac_sym['site_ri_non_continuing_delta']['p_ri_two_sided']:.4f}) | "
        f"DDD p_RI={out['part2a_kitagawa_placebo_and_site_ri']['ddd_sym15m_real_minus_placebo_nc_lw']['p_ri_two_sided']:.4f}",
        flush=True,
    )

    print("[Part 2B] Running 14-Site Top-100 Tag-FE Exact RI, Webb-6 WCB, & Pre-AI Placebos...", flush=True)
    part2b = {
        "real_log_words": run_14site_tag_fe_exact_ri_wcb(df, "log_words", "2022-12", "2024-02", True),
        "real_struct_index": run_14site_tag_fe_exact_ri_wcb(df, "struct_index", "2022-12", "2024-02", True),
        "placebo_2020_12_log_words": run_14site_tag_fe_exact_ri_wcb(df, "log_words", "2020-12", "2022-11", False),
        "placebo_2021_12_log_words": run_14site_tag_fe_exact_ri_wcb(df, "log_words", "2021-12", "2022-11", False),
        "placebo_2020_12_struct_index": run_14site_tag_fe_exact_ri_wcb(df, "struct_index", "2020-12", "2022-11", False),
        "placebo_2021_12_struct_index": run_14site_tag_fe_exact_ri_wcb(df, "struct_index", "2021-12", "2022-11", False),
    }
    for k, v in part2b.items():
        print(
            f"  [TagFE] {k:30s} | beta={v['beta_tr_post']:+.5f} | p_sm={v['p_sitemonth']:.2e} | "
            f"p_site_t13={v['p_site_t_g1']:.4f} | p_RI={v['p_ri_two_sided']:.4f} | p_WCB={v['p_wcb_webb6']:.4f}",
            flush=True,
        )
    out["part2b_14site_tag_fe_ri_wcb_and_placebos"] = part2b

    # =========================================================================
    # PART 3 (P_4): User+YM FE Pre-AI Placebos, Formal DDD, & Site WCB on answered_14d
    # =========================================================================
    print("[Part 3] Running User+YM FE Pre-AI placebos, formal DDD, & site WCB on answered_14d...", flush=True)
    df_clean = df[(df["closed_14d"] == 0) & (df["q_down_14d"] == 0)].copy()
    u_real_full = fit_user_ym_fe_with_site_wcb(df, "answered_14d", "2018-01", "2022-11", "2022-12", "2024-02", min_posts=2)
    u_real_full_clean = fit_user_ym_fe_with_site_wcb(df_clean, "answered_14d", "2018-01", "2022-11", "2022-12", "2024-02", min_posts=1)
    u_real_sym = fit_user_ym_fe_with_site_wcb(df, "answered_14d", "2021-09", "2022-11", "2022-12", "2024-02", min_posts=2)
    u_plac_sym = fit_user_ym_fe_with_site_wcb(df, "answered_14d", "2020-06", "2021-08", "2021-09", "2022-11", min_posts=2)
    u_plac_2020 = fit_user_ym_fe_with_site_wcb(df, "answered_14d", "2018-01", "2020-11", "2020-12", "2022-11", min_posts=2)
    u_real_sym_clean = fit_user_ym_fe_with_site_wcb(df_clean, "answered_14d", "2021-09", "2022-11", "2022-12", "2024-02", min_posts=1)
    u_plac_sym_clean = fit_user_ym_fe_with_site_wcb(df_clean, "answered_14d", "2020-06", "2021-08", "2021-09", "2022-11", min_posts=1)

    # Formal stacked within-user DDD (Real Sym 15m vs Pre-AI Sym 15m) with user-clustered SE!
    def build_user_delta_df(pre_s: str, pre_e: str, post_s: str, post_e: str, period_flag: int, src_df: pd.DataFrame) -> pd.DataFrame:
        sub = src_df[
            (src_df["owner_user_id"] > 0)
            & (((src_df["ym"] >= pre_s) & (src_df["ym"] <= pre_e)) | ((src_df["ym"] >= post_s) & (src_df["ym"] <= post_e)))
        ].copy()
        sub["p"] = (sub["ym"] >= post_s).astype(int)
        agg = sub.groupby(["uid_key", "site", "treated", "p"]).agg(
            n=("post_id", "size"),
            ans14=("answered_14d", "mean"),
            hw=("has_hw_any", "mean"),
            lw=("log_words", "mean"),
        ).reset_index()
        g0 = agg[(agg["p"] == 0) & (agg["n"] >= 2)].set_index("uid_key")
        g1 = agg[(agg["p"] == 1) & (agg["n"] >= 2)].set_index("uid_key")
        both = g0.join(g1, lsuffix="_0", rsuffix="_1", how="inner").reset_index()
        return pd.DataFrame({
            "uid_key": both["uid_key"],
            "site": both["site_0"],
            "treated": both["treated_0"].astype(np.float64),
            "ai_era": float(period_flag),
            "d_ans14": (both["ans14_1"] - both["ans14_0"]).to_numpy(dtype=np.float64),
            "d_hw": (both["hw_1"] - both["hw_0"]).to_numpy(dtype=np.float64),
            "d_lw": (both["lw_1"] - both["lw_0"]).to_numpy(dtype=np.float64),
        })

    stack_df = pd.concat([
        build_user_delta_df("2020-06", "2021-08", "2021-09", "2022-11", 0, df),
        build_user_delta_df("2021-09", "2022-11", "2022-12", "2024-02", 1, df),
    ], ignore_index=True)
    stack_df["tr_x_ai"] = stack_df["treated"] * stack_df["ai_era"]
    X_ddd = sm.add_constant(stack_df[["treated", "ai_era", "tr_x_ai"]].to_numpy(dtype=np.float64))
    u_codes_ddd = pd.Categorical(stack_df["uid_key"]).codes
    s_codes_ddd = pd.Categorical(stack_df["site"]).codes
    formal_ddd = {}
    for col in ["d_ans14", "d_hw", "d_lw"]:
        y_ddd = stack_df[col].to_numpy(dtype=np.float64)
        fu = sm.OLS(y_ddd, X_ddd).fit(cov_type="cluster", cov_kwds={"groups": u_codes_ddd})
        fs = sm.OLS(y_ddd, X_ddd).fit(cov_type="cluster", cov_kwds={"groups": s_codes_ddd})
        t_s = float(fu.params[3] / fs.bse[3]) if fs.bse[3] > 1e-12 else 0.0
        formal_ddd[col] = {
            "placebo_did": round(float(fu.params[1]), 5),
            "real_did": round(float(fu.params[1] + fu.params[3]), 5),
            "ddd_excess_ai_over_aging": round(float(fu.params[3]), 5),
            "se_user_cluster": round(float(fu.bse[3]), 5),
            "p_user_cluster": round(float(fu.pvalues[3]), 4),
            "se_site_cluster": round(float(fs.bse[3]), 5),
            "p_site_t13": round(float(2.0 * (1.0 - stats.t.cdf(abs(t_s), df=13))), 4),
        }

    # Also difference between User+YM FE Real Sym15m and Placebo Sym15m (normal approx using conservative independent/clustered SE)
    diff_ymfe = u_real_sym["beta"] - u_plac_sym["beta"]
    se_diff_ymfe = float(np.sqrt(u_real_sym["se_user_dof"] ** 2 + u_plac_sym["se_user_dof"] ** 2))
    p_diff_ymfe = float(2.0 * (1.0 - stats.norm.cdf(abs(diff_ymfe / se_diff_ymfe))))

    out["part3_answerability_placebo_and_ddd"] = {
        "user_ym_fe_real_full": u_real_full,
        "user_ym_fe_real_full_clean": u_real_full_clean,
        "user_ym_fe_real_sym15m": u_real_sym,
        "user_ym_fe_placebo_sym15m": u_plac_sym,
        "user_ym_fe_placebo_2020_12": u_plac_2020,
        "user_ym_fe_real_sym15m_clean": u_real_sym_clean,
        "user_ym_fe_placebo_sym15m_clean": u_plac_sym_clean,
        "user_ym_fe_sym15m_excess_diff": {
            "real_beta": u_real_sym["beta"],
            "placebo_beta": u_plac_sym["beta"],
            "excess_beta": round(diff_ymfe, 5),
            "se_approx": round(se_diff_ymfe, 5),
            "p_approx": round(p_diff_ymfe, 4),
        },
        "formal_stacked_within_user_ddd_sym15m": formal_ddd,
    }
    print(
        f"  [Ans14d User+YM FE] RealFull={u_real_full['beta']:+.5f} (p_u={u_real_full['p_user_dof']:.2e}, p_site_t13={u_real_full['p_site_t_g1']:.4f}, p_WCB={u_real_full['p_wcb_site_webb6']:.4f}) | "
        f"Sym15m Real={u_real_sym['beta']:+.5f} vs Placebo={u_plac_sym['beta']:+.5f} (excess={diff_ymfe:+.5f}, p={p_diff_ymfe:.4f}) | "
        f"Stacked DDD ans14={formal_ddd['d_ans14']['ddd_excess_ai_over_aging']:+.5f} (p_u={formal_ddd['d_ans14']['p_user_cluster']:.4f})",
        flush=True,
    )

    # =========================================================================
    # PART 4 (P_6): `stats`-Excluded & Homework-Only vs Non-Homework Sensitivity
    # =========================================================================
    print("[Part 4] Running stats-excluded & homework-stratified sensitivity checks...", flush=True)
    df_nostats = df[df["site"] != "stats"].copy()
    q_panel_nostats = q_panel[q_panel["site"] != "stats"].copy().reset_index(drop=True)

    p1_raw = pd.read_parquet(ROOT / "data" / "processed" / "monthly_site_panel.parquet")
    p1_raw = p1_raw[p1_raw["group"].isin(["treated_stem", "control_indoor_noncode"])].copy()
    p1_raw["treated"] = (p1_raw["group"] == "treated_stem").astype(int)
    p1_raw["post"] = p1_raw["post_chatgpt"].astype(int)
    p1_nostats = p1_raw[p1_raw["site"] != "stats"].copy().reset_index(drop=True)

    # Homework-only vs non-homework within STEM (comparing STEM hw vs controls, and STEM non-hw vs controls)
    df_hw_stem_vs_ctrl = df[(df["treated"] == 0) | (df["has_hw_any"] == 1)].copy()
    df_nohw_stem_vs_ctrl = df[(df["treated"] == 0) | (df["has_hw_any"] == 0)].copy()

    def build_q_panel_sub(sub_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (site, ym), g in sub_df.groupby(["site", "ym"]):
            if len(g) < 3:
                continue
            rows.append({
                "site": site,
                "ym": ym,
                "treated": int(g["treated"].iloc[0]),
                "post": int(g["post"].iloc[0]),
                "month": int(g["month"].iloc[0]),
                "mean_lw": float(g["log_words"].mean()),
                "lw_q25": float(np.quantile(g["log_words"].to_numpy(), 0.25)),
                "mean_si": float(g["struct_index"].mean()),
            })
        return pd.DataFrame(rows).sort_values(["site", "ym"]).reset_index(drop=True)

    part4 = {
        "stats_excluded_G13_exact_C13_3_286": {
            "mean_complexity_raw": exact_ri_and_wcb_general(p1_nostats, "mean_complexity_raw", n_treated=3, n_wcb=4999, seed=42),
            "lw_q25": exact_ri_and_wcb_general(q_panel_nostats, "lw_q25", n_treated=3, n_wcb=4999, seed=42),
            "lw_q50": exact_ri_and_wcb_general(q_panel_nostats, "lw_q50", n_treated=3, n_wcb=4999, seed=42),
            "mean_lw": exact_ri_and_wcb_general(q_panel_nostats, "mean_lw", n_treated=3, n_wcb=4999, seed=42),
            "kitagawa_real_sym15m_lw": compute_kitagawa_window(df_nostats, "2021-09", "2022-11", "2022-12", "2024-02", "log_words"),
            "user_ym_fe_ans14_full": fit_user_ym_fe_with_site_wcb(df_nostats, "answered_14d", "2018-01", "2022-11", "2022-12", "2024-02", min_posts=2),
            "user_ym_fe_hw_full": fit_user_ym_fe_with_site_wcb(df_nostats, "has_hw_any", "2018-01", "2022-11", "2022-12", "2024-02", min_posts=2),
        },
        "homework_stratified_stem_vs_controls": {
            "hw_only_n_stem_posts": int(((df["treated"] == 1) & (df["has_hw_any"] == 1)).sum()),
            "non_hw_n_stem_posts": int(((df["treated"] == 1) & (df["has_hw_any"] == 0)).sum()),
            "hw_only_lw_q25": exact_ri_and_wcb_general(build_q_panel_sub(df_hw_stem_vs_ctrl), "lw_q25", n_treated=4, n_wcb=4999, seed=42),
            "hw_only_mean_lw": exact_ri_and_wcb_general(build_q_panel_sub(df_hw_stem_vs_ctrl), "mean_lw", n_treated=4, n_wcb=4999, seed=42),
            "non_hw_lw_q25": exact_ri_and_wcb_general(build_q_panel_sub(df_nohw_stem_vs_ctrl), "lw_q25", n_treated=4, n_wcb=4999, seed=42),
            "non_hw_mean_lw": exact_ri_and_wcb_general(build_q_panel_sub(df_nohw_stem_vs_ctrl), "mean_lw", n_treated=4, n_wcb=4999, seed=42),
            "hw_only_kitagawa_real_sym15m": compute_kitagawa_window(df_hw_stem_vs_ctrl, "2021-09", "2022-11", "2022-12", "2024-02", "log_words")["pooled"],
            "non_hw_kitagawa_real_sym15m": compute_kitagawa_window(df_nohw_stem_vs_ctrl, "2021-09", "2022-11", "2022-12", "2024-02", "log_words")["pooled"],
            "hw_only_user_ym_fe_ans14": fit_user_ym_fe_with_site_wcb(df_hw_stem_vs_ctrl, "answered_14d", "2018-01", "2022-11", "2022-12", "2024-02", min_posts=1),
            "non_hw_user_ym_fe_ans14": fit_user_ym_fe_with_site_wcb(df_nohw_stem_vs_ctrl, "answered_14d", "2018-01", "2022-11", "2022-12", "2024-02", min_posts=2),
        },
    }
    out["part4_scope_sensitivity_stats_and_homework"] = part4
    print(
        f"  [No-Stats G=13] Comp={part4['stats_excluded_G13_exact_C13_3_286']['mean_complexity_raw']['twfe_beta']:+.5f} "
        f"(p_RI={part4['stats_excluded_G13_exact_C13_3_286']['mean_complexity_raw']['p_ri_two_sided']:.4f}, "
        f"p_WCB={part4['stats_excluded_G13_exact_C13_3_286']['mean_complexity_raw']['p_wcb_webb6']:.4f}) | "
        f"Q25={part4['stats_excluded_G13_exact_C13_3_286']['lw_q25']['twfe_beta']:+.5f} "
        f"(p_RI={part4['stats_excluded_G13_exact_C13_3_286']['lw_q25']['p_ri_two_sided']:.4f})",
        flush=True,
    )

    # =========================================================================
    # PART 5 (P_7): Site-Level Exact RI for 14-Site dECE & Monthly HAC/MBB for M0..M8
    # =========================================================================
    print("[Part 5A] Running 14-site per-site dECE exact C(14,4)=1,001 RI audit...", flush=True)
    df_h = pd.read_parquet(v2_dir / "v2_question_hash_novelty.parquet")
    df_ml = df.merge(df_h[["site", "post_id", "hash_nn1_novelty", "hash_nn5_novelty"]], on=["site", "post_id"], how="inner")
    df_ml["month_sin"] = np.sin(2.0 * np.pi * df_ml["month"] / 12.0)
    df_ml["month_cos"] = np.cos(2.0 * np.pi * df_ml["month"] / 12.0)
    df_ml["ts"] = pd.to_datetime(df_ml["creation_ts"], utc=True)

    feat_cols = [
        "log_words", "has_code", "has_latex", "n_tags",
        "has_hw_tag", "has_hw_cue", "has_att_cue",
        "month_sin", "month_cos", "hash_nn1_novelty", "hash_nn5_novelty",
    ]
    cat_cols = ["site"]

    # Fit frozen Pre-AI models separately for STEM and Controls (matching exp09b exactly)
    per_site_dece = {}
    per_site_dbias = {}
    per_site_dbr = {}
    per_site_detail = {}
    for grp_val in [1, 0]:
        sub_g = df_ml[df_ml["treated"] == grp_val].copy()
        tr = sub_g[(sub_g["ym"] >= "2019-07") & (sub_g["ym"] <= "2021-12")]
        vp = sub_g[(sub_g["ym"] >= "2022-01") & (sub_g["ym"] <= "2022-11")].copy()
        tp = sub_g[(sub_g["ym"] >= "2022-12") & (sub_g["ym"] <= "2024-02")].copy()
        pipe = make_gbdt_pipe(feat_cols, cat_cols)
        pipe.fit(tr[feat_cols + cat_cols], tr["answered_14d"].to_numpy(dtype=np.int32))
        vp["p_hat"] = np.clip(pipe.predict_proba(vp[feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)
        tp["p_hat"] = np.clip(pipe.predict_proba(tp[feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)
        for s in sorted(sub_g["site"].unique()):
            vs = vp[vp["site"] == s]
            ts_df = tp[tp["site"] == s]
            y_v, p_v = vs["answered_14d"].to_numpy(), vs["p_hat"].to_numpy()
            y_t, p_t = ts_df["answered_14d"].to_numpy(), ts_df["p_hat"].to_numpy()
            ece_v, ece_t = compute_ece(y_v, p_v), compute_ece(y_t, p_t)
            bias_v, bias_t = float(p_v.mean() - y_v.mean()), float(p_t.mean() - y_t.mean())
            br_v, br_t = float(y_v.mean()), float(y_t.mean())
            per_site_dece[s] = ece_t - ece_v
            per_site_dbias[s] = bias_t - bias_v
            per_site_dbr[s] = br_t - br_v
            per_site_detail[s] = {
                "treated": int(grp_val),
                "n_pre": int(len(vs)),
                "n_post": int(len(ts_df)),
                "ece_pre": round(ece_v, 5),
                "ece_post": round(ece_t, 5),
                "delta_ece": round(ece_t - ece_v, 5),
                "delta_signed_bias": round(bias_t - bias_v, 5),
                "delta_base_rate": round(br_t - br_v, 5),
            }
        if grp_val == 1:
            stem_pipe = pipe
            stem_df_ml = sub_g.sort_values(["ts", "post_id"]).reset_index(drop=True)

    part5a = {
        "site_ri_delta_ece": site_level_exact_ri(per_site_dece, tr_sites),
        "site_ri_delta_signed_bias": site_level_exact_ri(per_site_dbias, tr_sites),
        "site_ri_delta_base_rate": site_level_exact_ri(per_site_dbr, tr_sites),
        "per_site_detail": per_site_detail,
    }
    print(
        f"  [Site-Level dECE RI] equal-site diff={part5a['site_ri_delta_ece']['diff_mean']:+.5f} "
        f"(p_RI={part5a['site_ri_delta_ece']['p_ri_two_sided']:.4f}, 1s={part5a['site_ri_delta_ece']['p_ri_one_sided_pos']:.4f}) | "
        f"dBias diff={part5a['site_ri_delta_signed_bias']['diff_mean']:+.5f} (p_RI={part5a['site_ri_delta_signed_bias']['p_ri_two_sided']:.4f})",
        flush=True,
    )

    print("[Part 5B] Running monthly Newey-West HAC / MBB & site-month tests for M0..M8 + scope subsets...", flush=True)
    eval_pool = stem_df_ml[stem_df_ml["ym"] >= "2022-01"].copy().reset_index(drop=True)
    eval_pool["p_m0"] = np.clip(stem_pipe.predict_proba(eval_pool[feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)
    eval_pool["z_raw"] = logit(eval_pool["p_m0"].to_numpy())

    post_yms = sorted(eval_pool.loc[eval_pool["ym"] >= "2022-12", "ym"].unique())
    for col in ["p_m2", "p_m3", "p_m4", "p_m5", "p_m6", "p_m7", "p_m8"]:
        eval_pool[col] = np.nan

    # Strictly 14-day-embargoed monthly predictions for M2, M3, M4, M5, M6, M7, M8
    qtr_model = None
    last_qtr_idx = -1
    for m_idx, ym in enumerate(post_yms):
        m_start = pd.Timestamp(f"{ym}-01", tz="UTC")
        embargo_end = m_start - pd.Timedelta(days=14)
        te_mask = eval_pool["ym"] == ym
        z_te = eval_pool.loc[te_mask, "z_raw"].to_numpy()

        # M2: Global Prior-Odds Shift (60d)
        cal60 = eval_pool[(eval_pool["ts"] <= embargo_end) & (eval_pool["ts"] > embargo_end - pd.Timedelta(days=60))]
        pi_hat = float(np.clip(cal60["p_m0"].mean(), 1e-4, 1.0 - 1e-4))
        pi_true = float(np.clip(cal60["answered_14d"].mean(), 1e-4, 1.0 - 1e-4))
        eval_pool.loc[te_mask, "p_m2"] = expit(z_te + (logit(pi_true) - logit(pi_hat)))

        # M3: Global Platt (60d)
        eval_pool.loc[te_mask, "p_m3"] = fit_platt(cal60["z_raw"].to_numpy(), cal60["answered_14d"].to_numpy(), z_te)

        # M4: Per-Site Platt (90d) & M5: Per-Site EWMA (30d half-life)
        cal90 = eval_pool[(eval_pool["ts"] <= embargo_end) & (eval_pool["ts"] > embargo_end - pd.Timedelta(days=90))]
        cal_all = eval_pool[eval_pool["ts"] <= embargo_end]
        for s in sorted(eval_pool["site"].unique()):
            te_s = te_mask & (eval_pool["site"] == s)
            z_s = eval_pool.loc[te_s, "z_raw"].to_numpy()
            c90_s = cal90[cal90["site"] == s]
            eval_pool.loc[te_s, "p_m4"] = fit_platt(c90_s["z_raw"].to_numpy(), c90_s["answered_14d"].to_numpy(), z_s)

            ca_s = cal_all[cal_all["site"] == s]
            age_d = (embargo_end - ca_s["ts"]).dt.total_seconds().to_numpy() / 86400.0
            wts = np.exp(-np.log(2.0) * age_d / 30.0)
            p_w = float(np.clip(np.average(ca_s["p_m0"].to_numpy(), weights=wts), 1e-4, 1.0 - 1e-4))
            y_w = float(np.clip(np.average(ca_s["answered_14d"].to_numpy(), weights=wts), 1e-4, 1.0 - 1e-4))
            eval_pool.loc[te_s, "p_m5"] = expit(z_s + (logit(y_w) - logit(p_w)))

        # M6: Quarterly 24m full retrain (updates at m_idx % 3 == 0)
        q_idx = m_idx // 3
        if q_idx != last_qtr_idx:
            tr_start = embargo_end - pd.Timedelta(days=730)
            tr_sub = stem_df_ml[(stem_df_ml["ts"] <= embargo_end) & (stem_df_ml["ts"] > tr_start)]
            qtr_model = make_gbdt_pipe(feat_cols, cat_cols)
            qtr_model.fit(tr_sub[feat_cols + cat_cols], tr_sub["answered_14d"].to_numpy(dtype=np.int32))
            last_qtr_idx = q_idx
        p_m6_te = np.clip(qtr_model.predict_proba(eval_pool.loc[te_mask, feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)
        eval_pool.loc[te_mask, "p_m6"] = p_m6_te

        # M7: Monthly 6m full retrain
        tr6_sub = stem_df_ml[(stem_df_ml["ts"] <= embargo_end) & (stem_df_ml["ts"] > embargo_end - pd.Timedelta(days=180))]
        m7_model = make_gbdt_pipe(feat_cols, cat_cols)
        m7_model.fit(tr6_sub[feat_cols + cat_cols], tr6_sub["answered_14d"].to_numpy(dtype=np.int32))
        eval_pool.loc[te_mask, "p_m7"] = np.clip(
            m7_model.predict_proba(eval_pool.loc[te_mask, feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5
        )

        # M8: Hybrid Qtr-24m + Per-Site EWMA 30d
        cal_m6 = eval_pool[(eval_pool["ts"] <= embargo_end) & (eval_pool["ts"] > embargo_end - pd.Timedelta(days=180))].copy()
        cal_m6["p_qtr"] = np.clip(qtr_model.predict_proba(cal_m6[feat_cols + cat_cols])[:, 1], 1e-5, 1.0 - 1e-5)
        for s in sorted(eval_pool["site"].unique()):
            te_s = te_mask & (eval_pool["site"] == s)
            z_s6 = logit(eval_pool.loc[te_s, "p_m6"].to_numpy())
            c_s6 = cal_m6[cal_m6["site"] == s]
            age_d = (embargo_end - c_s6["ts"]).dt.total_seconds().to_numpy() / 86400.0
            wts = np.exp(-np.log(2.0) * age_d / 30.0)
            p_w = float(np.clip(np.average(c_s6["p_qtr"].to_numpy(), weights=wts), 1e-4, 1.0 - 1e-4))
            y_w = float(np.clip(np.average(c_s6["answered_14d"].to_numpy(), weights=wts), 1e-4, 1.0 - 1e-4))
            eval_pool.loc[te_s, "p_m8"] = expit(z_s6 + (logit(y_w) - logit(p_w)))

    tp_all = eval_pool[eval_pool["ym"] >= "2022-12"].copy().reset_index(drop=True)
    # Monthly ECE & Brier series (15 months) for each protocol
    proto_keys = ["p_m0", "p_m2", "p_m3", "p_m4", "p_m5", "p_m6", "p_m7", "p_m8"]
    monthly_ece = {k: [] for k in proto_keys}
    monthly_brier = {k: [] for k in proto_keys}
    for ym in post_yms:
        g = tp_all[tp_all["ym"] == ym]
        y_g = g["answered_14d"].to_numpy()
        for k in proto_keys:
            p_g = g[k].to_numpy()
            monthly_ece[k].append(compute_ece(y_g, p_g))
            monthly_brier[k].append(float(brier_score_loss(y_g, p_g)))

    # Site-month (60 cells) ECE & Brier paired tests clustered by month (15 clusters)
    sm_rows = []
    for (s, ym), g in tp_all.groupby(["site", "ym"]):
        y_g = g["answered_14d"].to_numpy()
        row = {"site": s, "ym": ym}
        for k in proto_keys:
            p_g = g[k].to_numpy()
            row[f"ece_{k}"] = compute_ece(y_g, p_g)
            row[f"brier_{k}"] = float(brier_score_loss(y_g, p_g))
        sm_rows.append(row)
    sm_df = pd.DataFrame(sm_rows)

    pairs = [
        ("p_m3", "p_m0"), ("p_m4", "p_m0"), ("p_m5", "p_m0"), ("p_m8", "p_m0"),
        ("p_m3", "p_m6"), ("p_m4", "p_m6"), ("p_m5", "p_m6"),
        ("p_m4", "p_m7"), ("p_m5", "p_m7"), ("p_m8", "p_m7"),
        ("p_m3", "p_m2"), ("p_m8", "p_m3"),
    ]
    monthly_dm_tests = {}
    for a, b in pairs:
        d_ece = np.array(monthly_ece[a]) - np.array(monthly_ece[b])
        d_br = np.array(monthly_brier[a]) - np.array(monthly_brier[b])
        # Site-month paired difference clustered by month (15 clusters, t_{14})
        d_sm_ece = (sm_df[f"ece_{a}"] - sm_df[f"ece_{b}"]).to_numpy()
        fit_sm_c = sm.OLS(d_sm_ece, np.ones((len(d_sm_ece), 1))).fit(
            cov_type="cluster", cov_kwds={"groups": pd.Categorical(sm_df["ym"]).codes}
        )
        t_smc = float(fit_sm_c.params[0] / fit_sm_c.bse[0]) if fit_sm_c.bse[0] > 1e-12 else 0.0
        p_smc_t14 = float(2.0 * (1.0 - stats.t.cdf(abs(t_smc), df=14)))
        monthly_dm_tests[f"{a}_vs_{b}"] = {
            "monthly_ece_dm": newey_west_dm_test(d_ece, maxlags=2),
            "monthly_brier_dm": newey_west_dm_test(d_br, maxlags=2),
            "sitemonth_60_ece_month_clustered": {
                "mean_diff": round(float(fit_sm_c.params[0]), 5),
                "se_month_cluster": round(float(fit_sm_c.bse[0]), 5),
                "p_t_df14": round(p_smc_t14, 5),
            },
        }

    # Scope sensitivity of ML calibration (stats-excluded, hw-only, non-hw)
    ml_scope_sens = {}
    for sname, mask in [
        ("stats_excluded_3sites", tp_all["site"] != "stats"),
        ("homework_only", tp_all["has_hw_any"] == 1),
        ("non_homework", tp_all["has_hw_any"] == 0),
    ]:
        sub_s = tp_all[mask]
        y_s = sub_s["answered_14d"].to_numpy()
        ml_scope_sens[sname] = {
            "n_post": int(len(sub_s)),
            "m0_ece": round(compute_ece(y_s, sub_s["p_m0"].to_numpy()), 5),
            "m2_ece": round(compute_ece(y_s, sub_s["p_m2"].to_numpy()), 5),
            "m3_ece": round(compute_ece(y_s, sub_s["p_m3"].to_numpy()), 5),
            "m4_ece": round(compute_ece(y_s, sub_s["p_m4"].to_numpy()), 5),
            "m5_ece": round(compute_ece(y_s, sub_s["p_m5"].to_numpy()), 5),
            "m6_ece": round(compute_ece(y_s, sub_s["p_m6"].to_numpy()), 5),
            "m7_ece": round(compute_ece(y_s, sub_s["p_m7"].to_numpy()), 5),
            "m8_ece": round(compute_ece(y_s, sub_s["p_m8"].to_numpy()), 5),
        }

    out["part5_section8_clustered_inference"] = {
        "part5a_14site_dece_exact_ri": part5a,
        "part5b_monthly_hac_and_sitemonth_tests": monthly_dm_tests,
        "part5c_ml_scope_sensitivity": ml_scope_sens,
    }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = ROOT / "experiments" / "exp16_kill_argument_falsification_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
