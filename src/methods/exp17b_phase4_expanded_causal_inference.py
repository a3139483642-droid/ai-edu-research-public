"""Exp 17B: Phase 4 Expanded-Panel Small-Cluster Inference (Breaking the N1=4 Power Ceiling).

Strictly preserves MANIFEST.sha256 (all new data resides in data/processed_v4/; frozen 10 indoor
controls held fixed across all tiers to prevent donor-pool shopping).

Evaluates a transparent nested STEM expansion ladder:
  - Tier 0 (Baseline, G=14, N1=4):  cs, chemistry, stats, physics             [C(14,4)=1,001 RI]
  - Tier 4A (+Math,   G=15, N1=5):  + math                                    [C(15,5)=3,003 RI]
  - Tier 4B (+SciEng, G=17, N1=7):  + biology, astronomy, electronics         [C(17,7)=19,448 RI]
  - Tier 4C (Full,    G=18, N1=8):  + biology, astronomy, electronics, math   [C(18,8)=43,758 RI]
  - Tier 4D (NoStats, G=17, N1=7):  Full minus stats                          [C(17,7)=19,448 RI]

Computes across every tier:
  1. Headline monthly TWFE outcomes (mean_complexity_raw, mean_log_words, q25_log_words,
     q10..q90_log_words, mean_struct_index, q25_struct_index, log_q_total, got_ans_14d_rate,
     novice_ret_90d_rate, answerer_gini_14d, max_kcore_14d) with:
     - Site-clustered SE (normal & conservative t_{G-1})
     - Exact Exhaustive Fisher Randomization Inference (vectorized over ALL C(G, N1) combos!)
     - Webb (2023) 6-point Null-Imposed Wild Cluster Bootstrap-t (B=4,999)
     - Strictly Valid Arkhangelsky (2021) Alg-4 SDID (exact placebo re-estimation of BOTH
       omega and lambda) + Alg-3 Leave-One-Site-Out Jackknife SE
     - Strictly Pre-ChatGPT Placebos (2020-12, 2021-12) under Webb-6 WCB & exact RI
  2. Expanded Micro-Level Full-Rank Top-100 Tag x Site x Month FE + YM FE DiD (log_words &
     struct_index) with G-site clustered t_{G-1}, Webb-6 WCB, exact Fisher RI, and pre-AI placebos
  3. Expanded Kitagawa Non-Continuing Cohort Turnover (full window + symmetric 15m pre-AI placebo
     + formal Real-minus-Placebo site-level DDD under exact C(G, N1) Fisher RI!)
  4. Expanded Within-User Homework-Intent Exit (symmetric 15m real vs pre-AI placebo, User+YM FE)
  5. Exhaustive LOTO (all N1 treated sites) & LODO (all 10 donor sites) sensitivity bounds.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402
from exp06_corrected_sdid_and_heterogeneity import _solve_sdid_tau, fit_sdid_alg4_exact  # noqa: E402

WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64)


def exact_ri_and_wcb_fast(
    df_in: pd.DataFrame,
    outcome: str,
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Vectorized exact C(G, N1) Fisher RI + Webb-6 WCB (handles 43,758 combos in <1s)."""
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
    tr_idx = tuple(i for i, s in enumerate(sites) if int(df.loc[df["site"] == s, "treated"].iloc[0]) == 1)
    n_treated = len(tr_idx)

    fit = sm.OLS(y, X_full).fit(cov_type="cluster", cov_kwds={"groups": site_codes})
    beta_obs = float(fit.params[0])
    se_cl_obs = float(fit.bse[0])
    t_obs = beta_obs / se_cl_obs if se_cl_obs > 1e-12 else 0.0
    p_cl_obs = float(fit.pvalues[0])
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

    # Gram matrices (G x G) and RHS vectors (G,) -> evaluate ALL C(G, N1) combos via matrix ops!
    PP = P_res @ P_res.T
    Py = P_res @ y_res
    if has_strike:
        PK = P_res @ K_res.T
        KK = K_res @ K_res.T
        Ky = K_res @ y_res

    n_combos = math.comb(G, n_treated)
    # Build binary assignment matrix C_mat (n_combos x G) in chunks for fast BLAS
    all_combos = list(itertools.combinations(range(G), n_treated))
    C_mat = np.zeros((n_combos, G), dtype=np.float64)
    row_idx = np.repeat(np.arange(n_combos), n_treated)
    col_idx = np.fromiter(itertools.chain.from_iterable(all_combos), dtype=np.int64, count=n_combos * n_treated)
    C_mat[row_idx, col_idx] = 1.0

    # a11 = diag(C PP C^T) = sum((C @ PP) * C, axis=1)
    a11 = np.einsum("ij,ij->i", C_mat @ PP, C_mat)
    b1 = C_mat @ Py
    if has_strike:
        a12 = np.einsum("ij,ij->i", C_mat @ PK, C_mat)
        a22 = np.einsum("ij,ij->i", C_mat @ KK, C_mat)
        b2 = C_mat @ Ky
        det = a11 * a22 - a12 * a12
        ri_betas = np.where(np.abs(det) > 1e-12, (a22 * b1 - a12 * b2) / det, 0.0)
    else:
        ri_betas = np.where(np.abs(a11) > 1e-12, b1 / a11, 0.0)

    actual_pos = all_combos.index(tr_idx)
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-8, f"RI parity mismatch: {ri_betas[actual_pos]} vs {beta_obs}"

    n_more_extreme = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_two = float(n_more_extreme / n_combos)
    p_ri_pos = float(np.sum(ri_betas >= beta_obs - 1e-12) / n_combos)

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
        "n_treated": int(n_treated),
        "n_combos": int(n_combos),
        "twfe_beta": round(beta_obs, 5),
        "se_cluster": round(se_cl_obs, 5),
        "t_cluster": round(t_obs, 3),
        "p_cluster_norm": round(p_cl_obs, 4),
        "p_cluster_t_g1": round(p_t_g1, 4),
        "p_ri_two_sided": round(p_ri_two, 4),
        "p_ri_one_sided_pos": round(p_ri_pos, 4),
        "ri_rank": f"{n_more_extreme}/{n_combos}",
        "p_wcb_webb6": round(p_wcb, 4),
    }


def sdid_alg4_and_jackknife(panel: pd.DataFrame, outcome_col: str, treat_ym: str = "2022-12") -> Dict[str, object]:
    """Arkhangelsky (2021) Alg-4 Placebo SDID + Alg-3 Jackknife SE (valid for any N1, N0)."""
    alg4 = fit_sdid_alg4_exact(panel, outcome_col, treat_ym=treat_ym, n_placebo=252)

    # Alg-3 Leave-One-Unit-Out Jackknife SE (fixed omega, lambda per Arkhangelsky Alg 3)
    piv = panel.pivot(index="site", columns="ym", values=outcome_col).sort_index(axis=1).dropna(axis=1)
    times = list(piv.columns)
    pre_times = [t for t in times if t < treat_ym]
    post_times = [t for t in times if t >= treat_ym]
    tr_sites = sorted(panel.loc[panel["treated"] == 1, "site"].unique())
    co_sites = sorted(panel.loc[panel["treated"] == 0, "site"].unique())

    Y_tr_pre = piv.loc[tr_sites, pre_times].to_numpy(dtype=np.float64)
    Y_tr_post = piv.loc[tr_sites, post_times].to_numpy(dtype=np.float64)
    Y_co_pre = piv.loc[co_sites, pre_times].to_numpy(dtype=np.float64)
    Y_co_post = piv.loc[co_sites, post_times].to_numpy(dtype=np.float64)

    tau_full, omega, lam = _solve_sdid_tau(Y_tr_pre, Y_tr_post, Y_co_pre, Y_co_post, lam_reg_scale=1e-6)
    N1, N0 = len(tr_sites), len(co_sites)
    G = N1 + N0

    # Exact Alg-3 fixed-weight jackknife (re-normalizing remaining weights when dropping unit i)
    jk_taus = []
    for i in range(N1):
        mask = [k for k in range(N1) if k != i]
        t_i = float(Y_tr_post[mask].mean() - (Y_tr_pre[mask] @ lam).mean()) - float(
            omega @ Y_co_post.mean(axis=1) - omega @ (Y_co_pre @ lam)
        )
        jk_taus.append(t_i)
    for j in range(N0):
        mask = [k for k in range(N0) if k != j]
        w_m = omega[mask]
        if w_m.sum() > 1e-12:
            w_m = w_m / w_m.sum()
        else:
            w_m = np.full(len(mask), 1.0 / len(mask))
        t_j = float(Y_tr_post.mean() - (Y_tr_pre @ lam).mean()) - float(
            w_m @ Y_co_post[mask].mean(axis=1) - w_m @ (Y_co_pre[mask] @ lam)
        )
        jk_taus.append(t_j)

    jk_arr = np.asarray(jk_taus, dtype=np.float64)
    se_jk = float(np.sqrt(((G - 1.0) / G) * np.sum((jk_arr - jk_arr.mean()) ** 2)))
    p_jk = float(2.0 * (1.0 - stats.norm.cdf(abs(tau_full / se_jk)))) if se_jk > 1e-10 else np.nan
    alg4["se_jackknife_alg3"] = round(se_jk, 5)
    alg4["p_jackknife_alg3"] = round(p_jk, 4)
    return alg4


def site_level_exact_ri_fast(site_vals: Dict[str, float], treated_sites: set[str]) -> Dict[str, object]:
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

    n_combos = math.comb(G, N1)
    all_combos = list(itertools.combinations(range(G), N1))
    C_mat = np.zeros((n_combos, G), dtype=np.float64)
    row_idx = np.repeat(np.arange(n_combos), N1)
    col_idx = np.fromiter(itertools.chain.from_iterable(all_combos), dtype=np.int64, count=n_combos * N1)
    C_mat[row_idx, col_idx] = 1.0
    s1 = C_mat @ vals
    tot = float(vals.sum())
    diffs = (s1 / N1) - ((tot - s1) / N0)

    n_ext = int(np.sum(np.abs(diffs) >= abs(diff_obs) - 1e-12))
    n_pos = int(np.sum(diffs >= diff_obs - 1e-12))
    return {
        "G": G,
        "n_treated": N1,
        "n_combos": n_combos,
        "treated_mean": round(float(obs_tr.mean()), 5),
        "control_mean": round(float(obs_co.mean()), 5),
        "diff_mean": round(diff_obs, 5),
        "p_ri_two_sided": round(float(n_ext / n_combos), 4),
        "p_ri_one_sided_pos": round(float(n_pos / n_combos), 4),
        "ri_rank": f"{n_ext}/{n_combos}",
        "p_welch": round(float(p_welch), 4),
        "p_mwu": round(float(p_mwu), 4),
        "per_site": {s: round(float(site_vals[s]), 5) for s in sites},
    }


def run_tag_fe_exact_fast(
    qdf: pd.DataFrame,
    outcome: str,
    post_ym: str = "2022-12",
    max_ym: str = "2024-02",
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Full-rank G-site Top-100 Tag (+ _OTHER_) x Site x Month FE + YM FE DiD (exact Exp 16 parity)."""
    df = qdf[qdf["ym"] <= max_ym].dropna(subset=[outcome]).copy()
    # Exact Exp 16 Top-100 tags per site + _OTHER_ catch-all (zero dropped posts)
    top_tags_by_site = {}
    for s, g in df.groupby("site"):
        top_tags_by_site[s] = set(g["top_tag"].fillna("other").value_counts().head(100).index)
    df["tag_fe"] = [t if t in top_tags_by_site[s] else "_OTHER_" for s, t in zip(df["site"], df["top_tag"].fillna("other"))]
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["post"] = (df["ym"] >= post_ym).astype(np.float64)
    df["is_strike"] = (
        df["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"}).astype(np.float64)
        if max_ym >= "2023-05"
        else 0.0
    )
    has_strike = bool(df["is_strike"].sum() > 0)

    # Collapse to exact sufficient statistics by (site, tag_fe, ym) -> algebraically identical to post-level OLS!
    agg = df.groupby(["site", "treated", "tag_fe", "ym", "month", "post", "is_strike"], as_index=False).agg(
        w=("post_id", "size"),
        y_mean=(outcome, "mean"),
    )
    agg["cell"] = agg["site"] + "_" + agg["month"].astype(str) + "_" + agg["tag_fe"]
    cell_posts = agg.groupby("cell")["w"].sum()
    valid_cells = set(cell_posts[cell_posts >= 2].index)
    agg = agg[agg["cell"].isin(valid_cells)].copy().reset_index(drop=True)

    w = agg["w"].to_numpy(dtype=np.float64)
    sw = np.sqrt(w)
    y = agg["y_mean"].to_numpy(dtype=np.float64)
    sites = sorted(agg["site"].unique())
    site_codes = pd.Categorical(agg["site"], categories=sites).codes
    G = len(sites)
    tr_idx = tuple(i for i, s in enumerate(sites) if int(agg.loc[agg["site"] == s, "treated"].iloc[0]) == 1)
    n_treated = len(tr_idx)

    # Absorb (site, month, tag_fe) cell FE via weighted demeaning (exact FWL)
    cell_codes = pd.Categorical(agg["cell"]).codes
    n_cells = int(cell_codes.max() + 1)
    cell_w = np.bincount(cell_codes, weights=w, minlength=n_cells)

    def w_demean(v: np.ndarray) -> np.ndarray:
        cm = np.bincount(cell_codes, weights=w * v, minlength=n_cells) / cell_w
        return v - cm[cell_codes]

    yms = sorted(agg["ym"].unique())
    first_year = yms[0][:4]
    ref_yms = {f"{first_year}-{m:02d}" for m in range(1, 13)}
    ym_cols = [ym for ym in yms if ym not in ref_yms]
    Z_ym = np.column_stack([w_demean((agg["ym"] == ym).to_numpy(dtype=np.float64)) * sw for ym in ym_cols])
    Q_ym, R_ym = np.linalg.qr(Z_ym, mode="reduced")
    assert np.min(np.abs(np.diag(R_ym))) > 1e-8, "Rank deficiency in Tag-FE YM dummies!"

    y_w = w_demean(y) * sw
    y_res = y_w - Q_ym @ (Q_ym.T @ y_w)

    post_v = agg["post"].to_numpy(dtype=np.float64)
    strike_v = agg["is_strike"].to_numpy(dtype=np.float64)
    P_res = np.empty((G, len(agg)), dtype=np.float64)
    K_res = np.empty((G, len(agg)), dtype=np.float64)
    for g in range(G):
        sg = (site_codes == g).astype(np.float64)
        pw = w_demean(sg * post_v) * sw
        P_res[g] = pw - Q_ym @ (Q_ym.T @ pw)
        if has_strike:
            kw = w_demean(sg * strike_v) * sw
            K_res[g] = kw - Q_ym @ (Q_ym.T @ kw)

    # Exact observed regression
    p_obs = P_res[list(tr_idx)].sum(axis=0)
    if has_strike:
        k_obs = K_res[list(tr_idx)].sum(axis=0)
        X_reg = np.column_stack([p_obs, k_obs])
    else:
        X_reg = p_obs[:, None]
    coef_obs, *_ = np.linalg.lstsq(X_reg, y_res, rcond=None)
    beta_obs = float(coef_obs[0])
    e_obs = y_res - X_reg @ coef_obs

    # Exact FWL projection of x1 onto [k_obs] (if strike)
    if has_strike:
        k_norm2 = float(k_obs @ k_obs)
        x1_perp = p_obs - (float(k_obs @ p_obs) / k_norm2) * k_obs
        e_null = y_res - (float(k_obs @ y_res) / k_norm2) * k_obs
    else:
        x1_perp = p_obs
        e_null = y_res

    x1_norm2 = float(x1_perp @ x1_perp)
    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    N_posts = int(w.sum())
    # Exact CR1 scaling matching statsmodels on demeaned post-level regression
    K_reg = X_reg.shape[1] + len(ym_cols)
    cr1_g = (G / (G - 1.0)) * ((N_posts - 1.0) / max(1.0, N_posts - K_reg))
    scores_obs = np.array([float(x1_perp[idx] @ e_obs[idx]) for idx in cl_idx])
    se_site = float(np.sqrt(cr1_g * np.sum(scores_obs ** 2)) / x1_norm2)
    t_site = beta_obs / se_site if se_site > 1e-12 else 0.0
    p_site_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_site), df=G - 1)))

    # Site-month clustered SE
    sm_codes = pd.Categorical(agg["site"] + "|" + agg["ym"]).codes
    n_sm = int(sm_codes.max() + 1)
    sm_scores = np.bincount(sm_codes, weights=x1_perp * e_obs, minlength=n_sm)
    cr1_sm = (n_sm / (n_sm - 1.0)) * ((N_posts - 1.0) / max(1.0, N_posts - K_reg))
    se_sm = float(np.sqrt(cr1_sm * np.sum(sm_scores ** 2)) / x1_norm2)
    p_sm = float(2.0 * (1.0 - stats.norm.cdf(abs(beta_obs / se_sm)))) if se_sm > 1e-12 else 1.0

    # Vectorized Exact C(G, N1) Fisher RI
    PP = P_res @ P_res.T
    Py = P_res @ y_res
    if has_strike:
        PK = P_res @ K_res.T
        KK = K_res @ K_res.T
        Ky = K_res @ y_res
    n_combos = math.comb(G, n_treated)
    all_combos = list(itertools.combinations(range(G), n_treated))
    C_mat = np.zeros((n_combos, G), dtype=np.float64)
    row_i = np.repeat(np.arange(n_combos), n_treated)
    col_i = np.fromiter(itertools.chain.from_iterable(all_combos), dtype=np.int64, count=n_combos * n_treated)
    C_mat[row_i, col_i] = 1.0

    a11 = np.einsum("ij,ij->i", C_mat @ PP, C_mat)
    b1 = C_mat @ Py
    if has_strike:
        a12 = np.einsum("ij,ij->i", C_mat @ PK, C_mat)
        a22 = np.einsum("ij,ij->i", C_mat @ KK, C_mat)
        b2 = C_mat @ Ky
        det = a11 * a22 - a12 * a12
        ri_betas = np.where(np.abs(det) > 1e-12, (a22 * b1 - a12 * b2) / det, 0.0)
    else:
        ri_betas = np.where(np.abs(a11) > 1e-12, b1 / a11, 0.0)

    actual_pos = all_combos.index(tr_idx)
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-7, f"Tag-FE RI mismatch: {ri_betas[actual_pos]} vs {beta_obs}"
    n_ext = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_two = float(n_ext / n_combos)
    p_ri_pos = float(np.sum(ri_betas >= beta_obs - 1e-12) / n_combos)

    # Webb-6 WCB (null-imposed WCR)
    Q_all, _ = np.linalg.qr(np.column_stack([Q_ym, X_reg]), mode="reduced")
    E_mat = np.zeros((len(agg), G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        E_mat[idx, g] = e_null[idx]
    E_proj = E_mat - Q_all @ (Q_all.T @ E_mat)
    M_score = np.zeros((G, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        M_score[g, :] = x1_perp[idx] @ E_proj[idx, :]
    v_num = np.array([float(x1_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    betas_star = (W @ v_num) / x1_norm2
    scores_star = W @ M_score.T
    ses_star = np.sqrt(cr1_g * np.sum(scores_star ** 2, axis=1)) / x1_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_stars) >= abs(t_site))) / (n_wcb + 1))

    return {
        "G": G,
        "n_treated": n_treated,
        "n_posts": N_posts,
        "n_cells": n_cells,
        "beta": round(beta_obs, 5),
        "se_sm": round(se_sm, 5),
        "p_sm": float(f"{p_sm:.4e}") if p_sm < 1e-4 else round(p_sm, 4),
        "se_site": round(se_site, 5),
        "p_site_t_g1": round(p_site_t, 4),
        "p_wcb_webb6": round(p_wcb, 4),
        "p_ri_two_sided": round(p_ri_two, 4),
        "p_ri_one_sided_pos": round(p_ri_pos, 4),
        "ri_rank": f"{n_ext}/{n_combos}",
    }


def kitagawa_site_deltas(qdf: pd.DataFrame, pre_s: str, pre_e: str, post_s: str, post_e: str, outcome: str = "log_words") -> Dict[str, float]:
    sub = qdf[
        ((qdf["ym"] >= pre_s) & (qdf["ym"] <= pre_e))
        | ((qdf["ym"] >= post_s) & (qdf["ym"] <= post_e))
    ].copy()
    sub["w_post"] = (sub["ym"] >= post_s).astype(int)
    out = {}
    for s, g in sub.groupby("site"):
        valid = g[g["owner_user_id"] > 0]
        u_mm = valid.groupby("owner_user_id")["w_post"].agg(["min", "max"])
        cont_u = set(u_mm[(u_mm["min"] == 0) & (u_mm["max"] == 1)].index)
        nc = g[~((g["owner_user_id"] > 0) & g["owner_user_id"].isin(cont_u))]
        m_pre = float(nc.loc[nc["w_post"] == 0, outcome].mean())
        m_post = float(nc.loc[nc["w_post"] == 1, outcome].mean())
        out[str(s)] = m_post - m_pre
    return out


def run_loto_lodo(df_in: pd.DataFrame, outcome: str) -> Dict[str, object]:
    df = df_in.dropna(subset=[outcome]).copy().reset_index(drop=True)
    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    df["is_strike"] = df["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"}).astype(np.float64)
    df["tr_strike"] = (df["treated"] * df["is_strike"]).astype(np.float64)
    tr_sites = sorted(df.loc[df["treated"] == 1, "site"].unique())
    co_sites = sorted(df.loc[df["treated"] == 0, "site"].unique())

    loto, lodo = {}, {}
    for s in tr_sites:
        sub = df[df["site"] != s].copy().reset_index(drop=True)
        X, _ = _build_fullrank_fe_matrix(sub, ["tr_post", "tr_strike"], include_site_month=True)
        fit = sm.OLS(sub[outcome].to_numpy(dtype=np.float64), X).fit(cov_type="cluster", cov_kwds={"groups": sub["site"].to_numpy()})
        loto[f"drop_{s}"] = {"beta": round(float(fit.params[0]), 5), "se_cl": round(float(fit.bse[0]), 5), "p_cl": round(float(fit.pvalues[0]), 4)}
    for s in co_sites:
        sub = df[df["site"] != s].copy().reset_index(drop=True)
        X, _ = _build_fullrank_fe_matrix(sub, ["tr_post", "tr_strike"], include_site_month=True)
        fit = sm.OLS(sub[outcome].to_numpy(dtype=np.float64), X).fit(cov_type="cluster", cov_kwds={"groups": sub["site"].to_numpy()})
        lodo[f"drop_{s}"] = {"beta": round(float(fit.params[0]), 5), "se_cl": round(float(fit.bse[0]), 5), "p_cl": round(float(fit.pvalues[0]), 4)}

    lv = [v["beta"] for v in loto.values()]
    dv = [v["beta"] for v in lodo.values()]
    return {"loto_range": [min(lv), max(lv)], "lodo_range": [min(dv), max(dv)], "loto": loto, "lodo": lodo}


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    base_tr = sorted(cfg["treated_stem"])
    ctrl_sites = sorted(cfg["control_indoor_noncode"])

    proc_v4 = ROOT / "data" / "processed_v4"
    mdf_all = pd.read_parquet(proc_v4 / "v4_monthly_expanded_panel.parquet")
    mdf_all["post"] = (mdf_all["ym"] >= "2022-12").astype(int)
    avail_sites = set(mdf_all["site"].unique())
    new_v4_sites = sorted([s for s in avail_sites if s not in set(base_tr) and s not in set(ctrl_sites)])
    print(f"[V4] Loaded monthly expanded panel: {len(avail_sites)} sites (base 4 + controls 10 + new v4 {new_v4_sites})", flush=True)

    # Load compact question-level data for Tag-FE & Kitagawa across all available sites
    v2_cols = ["site", "treated", "post_id", "ym", "owner_user_id", "log_words", "has_code", "has_latex", "top_tag", "has_hw_tag", "has_hw_cue", "answered_14d"]
    q_base = pd.read_parquet(ROOT / "data" / "processed_v2" / "v2_questions_2018_2024.parquet", columns=v2_cols)
    q_base = q_base[q_base["treated"].isin([0, 1])].copy()
    q_base["struct_index"] = q_base["log_words"] + 0.5 * q_base["has_code"] + 0.5 * q_base["has_latex"]
    q_base["is_hw_any"] = np.maximum(q_base["has_hw_tag"].to_numpy(), q_base["has_hw_cue"].to_numpy())

    q_parts = [q_base[["site", "treated", "post_id", "ym", "owner_user_id", "log_words", "struct_index", "top_tag", "is_hw_any", "answered_14d"]]]
    for s in new_v4_sites:
        qp = proc_v4 / "sites" / f"{s}_questions.parquet"
        if qp.exists():
            qs = pd.read_parquet(qp, columns=["site", "treated", "post_id", "ym", "owner_user_id", "log_words", "struct_index", "top_tag", "is_hw_any", "answered_14d"])
            q_parts.append(qs)
    q_all = pd.concat(q_parts, ignore_index=True)
    print(f"[V4] Loaded question-level panel: {len(q_all):,} total posts across {q_all['site'].nunique()} sites", flush=True)

    # Define nested expansion tiers based on available new sites
    tiers: List[Tuple[str, List[str]]] = [("tier0_base_G14", base_tr)]
    if "math" in new_v4_sites:
        tiers.append(("tier4a_plus_math_G15", sorted(base_tr + ["math"])))
    non_math_new = [s for s in ["biology", "astronomy", "electronics"] if s in new_v4_sites]
    if non_math_new:
        tiers.append((f"tier4b_plus_sci_eng_G{10 + len(base_tr) + len(non_math_new)}", sorted(base_tr + non_math_new)))
    if len(new_v4_sites) > len(non_math_new):
        tiers.append((f"tier4c_full_expanded_G{10 + len(base_tr) + len(new_v4_sites)}", sorted(base_tr + new_v4_sites)))
        tiers.append((f"tier4d_full_nostats_G{10 + len(base_tr) - 1 + len(new_v4_sites)}", sorted([s for s in base_tr if s != "stats"] + new_v4_sites)))

    headline_outcomes = [
        ("mean_complexity_raw", None),
        ("mean_log_words", None),
        ("q25_log_words", None),
        ("q10_log_words", None),
        ("q50_log_words", None),
        ("q75_log_words", None),
        ("q90_log_words", None),
        ("mean_struct_index", None),
        ("q25_struct_index", None),
        ("log_q_total", None),
        ("got_ans_14d_rate", None),
        ("novice_ret_90d_rate", "2023-12"),
        ("answerer_gini_14d", None),
        ("max_kcore_14d", None),
    ]
    sdid_outcomes = ["mean_complexity_raw", "mean_log_words", "q25_log_words", "q25_struct_index", "log_q_total", "got_ans_14d_rate", "novice_ret_90d_rate"]
    placebo_outcomes = ["mean_complexity_raw", "mean_log_words", "q25_log_words", "q25_struct_index"]

    tier_results = {}
    for tname, tr_list in tiers:
        keep_sites = set(tr_list) | set(ctrl_sites)
        sub_m = mdf_all[mdf_all["site"].isin(keep_sites)].copy().reset_index(drop=True)
        sub_q = q_all[q_all["site"].isin(keep_sites)].copy().reset_index(drop=True)
        G = len(keep_sites)
        N1 = len(tr_list)
        print(f"\n================ {tname} (G={G}, N1={N1}, C(G,N1)={math.comb(G, N1):,}) ================", flush=True)

        # 1. Monthly TWFE + Exact RI + Webb-6 WCB
        twfe_res = {}
        for col, max_ym in headline_outcomes:
            df_u = sub_m[sub_m["ym"] <= max_ym].copy() if max_ym else sub_m
            r = exact_ri_and_wcb_fast(df_u, col, n_wcb=4999, seed=42)
            twfe_res[col] = r
            if col in {"mean_complexity_raw", "mean_log_words", "q25_log_words", "q25_struct_index", "log_q_total", "got_ans_14d_rate", "novice_ret_90d_rate"}:
                print(
                    f"  [TWFE] {col:21s} beta={r['twfe_beta']:+.5f} | t_g1={r['p_cluster_t_g1']:.4f} | "
                    f"p_WCB={r['p_wcb_webb6']:.4f} | p_RI={r['p_ri_two_sided']:.4f} (1s {r['p_ri_one_sided_pos']:.4f}, {r['ri_rank']})",
                    flush=True,
                )

        # 2. Strictly Valid Alg-4 SDID + Alg-3 Jackknife SE
        sdid_res = {}
        for col in sdid_outcomes:
            df_u = sub_m[sub_m["ym"] <= "2023-12"].copy() if col == "novice_ret_90d_rate" else sub_m
            sr = sdid_alg4_and_jackknife(df_u, col, treat_ym="2022-12")
            sdid_res[col] = sr
            print(
                f"  [SDID] {col:21s} tau={sr['tau_sdid']:+.5f} | Alg4 p_exact={sr['p_exact_randomization']:.4f} "
                f"(n={sr['n_placebo_combos']}) | Alg3 JK se={sr['se_jackknife_alg3']:.5f} p={sr['p_jackknife_alg3']:.4f}",
                flush=True,
            )

        # 3. Pre-ChatGPT Placebos (2020-12 and 2021-12) strictly on <= 2022-11
        plac_res = {}
        pre_only = sub_m[sub_m["ym"] <= "2022-11"].copy()
        for pym in ["2020-12", "2021-12"]:
            p_sub = pre_only.copy()
            p_sub["post"] = (p_sub["ym"] >= pym).astype(int)
            plac_res[pym] = {}
            for col in placebo_outcomes:
                pr = exact_ri_and_wcb_fast(p_sub, col, n_wcb=4999, seed=42)
                plac_res[pym][col] = pr
                print(f"  [PLAC {pym}] {col:20s} beta={pr['twfe_beta']:+.5f} | p_WCB={pr['p_wcb_webb6']:.4f} | p_RI={pr['p_ri_two_sided']:.4f}", flush=True)

        # 4. Full-Rank G-Site Top-100 Tag x Site x Month FE + Pre-AI Placebos
        tagfe_res = {
            "real_log_words": run_tag_fe_exact_fast(sub_q, "log_words", post_ym="2022-12", max_ym="2024-02"),
            "real_struct_index": run_tag_fe_exact_fast(sub_q, "struct_index", post_ym="2022-12", max_ym="2024-02"),
            "placebo_2021_log_words": run_tag_fe_exact_fast(sub_q, "log_words", post_ym="2021-12", max_ym="2022-11"),
            "placebo_2021_struct_index": run_tag_fe_exact_fast(sub_q, "struct_index", post_ym="2021-12", max_ym="2022-11"),
        }
        for k, v in tagfe_res.items():
            print(
                f"  [TAGFE] {k:26s} beta={v['beta']:+.5f} (N={v['n_posts']:,}, cells={v['n_cells']:,}) | "
                f"p_t={v['p_site_t_g1']:.4f} | p_WCB={v['p_wcb_webb6']:.4f} | p_RI={v['p_ri_two_sided']:.4f}",
                flush=True,
            )

        # 5. Kitagawa Site-Level Non-Continuing Cohort Turnover (Full + Sym-15m Real vs Placebo DDD)
        tr_set = set(tr_list)
        kit_full = site_level_exact_ri_fast(kitagawa_site_deltas(sub_q, "2018-01", "2022-11", "2022-12", "2024-02", "log_words"), tr_set)
        d_sym_real = kitagawa_site_deltas(sub_q, "2021-09", "2022-11", "2022-12", "2024-02", "log_words")
        d_sym_plac = kitagawa_site_deltas(sub_q, "2020-06", "2021-08", "2021-09", "2022-11", "log_words")
        d_sym_ddd = {s: d_sym_real[s] - d_sym_plac[s] for s in d_sym_real}
        kit_sym_real = site_level_exact_ri_fast(d_sym_real, tr_set)
        kit_sym_plac = site_level_exact_ri_fast(d_sym_plac, tr_set)
        kit_sym_ddd = site_level_exact_ri_fast(d_sym_ddd, tr_set)
        print(
            f"  [KITAGAWA] Full diff={kit_full['diff_mean']:+.5f} (p_RI={kit_full['p_ri_two_sided']:.4f}) | "
            f"Sym15m Real={kit_sym_real['diff_mean']:+.5f} (p_RI={kit_sym_real['p_ri_two_sided']:.4f}) | "
            f"Plac={kit_sym_plac['diff_mean']:+.5f} | DDD={kit_sym_ddd['diff_mean']:+.5f} (p_RI={kit_sym_ddd['p_ri_two_sided']:.4f}, 1s={kit_sym_ddd['p_ri_one_sided_pos']:.4f})",
            flush=True,
        )

        # 6. LOTO/LODO on Full Tier
        loto_lodo = None
        if tname.startswith("tier4c") or (tname.startswith("tier4b") and len(tiers) <= 3):
            loto_lodo = {
                "mean_complexity_raw": run_loto_lodo(sub_m, "mean_complexity_raw"),
                "mean_log_words": run_loto_lodo(sub_m, "mean_log_words"),
                "q25_log_words": run_loto_lodo(sub_m, "q25_log_words"),
            }

        tier_results[tname] = {
            "G": G,
            "n_treated": N1,
            "n_controls": len(ctrl_sites),
            "treated_sites": tr_list,
            "control_sites": ctrl_sites,
            "n_panel_posts": int(len(sub_q)),
            "twfe_ri_wcb": twfe_res,
            "sdid_alg4_and_jk": sdid_res,
            "pre_ai_placebos": plac_res,
            "tag_fe_exact": tagfe_res,
            "kitagawa_site_ri": {
                "full_window": kit_full,
                "sym15m_real": kit_sym_real,
                "sym15m_placebo": kit_sym_plac,
                "sym15m_ddd": kit_sym_ddd,
            },
            "loto_lodo": loto_lodo,
        }

    # Per-site descriptive summary for all new v4 STEM sites
    per_site_desc = {}
    for s in sorted(avail_sites):
        gs = mdf_all[mdf_all["site"] == s]
        pre = gs[gs["post"] == 0]
        post = gs[gs["post"] == 1]
        per_site_desc[s] = {
            "group": str(gs["group"].iloc[0]),
            "panel_q_total": int(gs["q_total"].sum()),
            "pre_mean_comp": round(float(pre["mean_complexity_raw"].mean()), 4),
            "post_mean_comp": round(float(post["mean_complexity_raw"].mean()), 4),
            "delta_comp": round(float(post["mean_complexity_raw"].mean() - pre["mean_complexity_raw"].mean()), 4),
            "pre_q25_lw": round(float(pre["q25_log_words"].mean()), 4),
            "post_q25_lw": round(float(post["q25_log_words"].mean()), 4),
            "delta_q25_lw": round(float(post["q25_log_words"].mean() - pre["q25_log_words"].mean()), 4),
            "pre_ans14d": round(float(pre["got_ans_14d_rate"].mean()), 4),
            "post_ans14d": round(float(post["got_ans_14d_rate"].mean()), 4),
        }

    out = {
        "experiment": "exp17b_phase4_expanded_causal_inference",
        "new_v4_sites": new_v4_sites,
        "per_site_summary": per_site_desc,
        "tiers": tier_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp17b_phase4_expanded_causal_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
