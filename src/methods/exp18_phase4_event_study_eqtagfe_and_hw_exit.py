"""Exp 18: Phase 4 Closure Suite — Equal-Site-Weighted Tag-FE, G=18 Event-Study Pre-Trends, & G=18 Within-User HW Exit.

Closes the final three technical loose ends surfaced by Kill-Argument Run 4/5 on the isolated
Phase 4 G=18 panel (`data/processed_v4/`, N=1,297,032 posts; MANIFEST.sha256 23/23 untouched):

  Part A — Equal-Site-Weighted Top-100 Tag x Site x Month FE + YM FE DiD:
    Assigns every site total weight 1.0 (each post weighted by 1/N_s, eliminating math's 65.3%
    post-volume dominance in post-weighted Tag-FE!) across all 5 nested tiers (G=14/15/17/18/17-NoStats)
    for `log_words` and `struct_index`, with G-site clustered t_{G-1}, Webb-6 WCB (B=4,999),
    exact C(G, N1) Fisher RI, and strictly pre-AI placebos (2020-12, 2021-12).

  Part B — G=18 Pre-Period Deseasonalized Monthly Event-Study (k in [-18, +14], ref k=0 at 2022-11):
    Full-rank C(site) + C(ym) + ev_k on pre-ChatGPT deseasonalized site trajectories with joint
    pre-trend Wald tests (k in [-12, -1], both HC3 and site-clustered) across `mean_log_words`,
    `q25_log_words`, `mean_complexity_raw`, `log_q_total`, and `got_ans_14d_rate` (G=18 and No-Stats G=17).

  Part C — Expanded G=18 & No-Stats G=17 Within-User Homework-Intent Exit (User+YM FE + Sym-15m Placebo + DDD):
    Exact FWL User-FE + YM-FE + TreatedxMonth seasonality across all 18 sites (and No-Stats G=17,
    and Non-Math G=17) on `is_hw_any` for full window, symmetric 15m post-ChatGPT (2021-09..2022-11 vs
    2022-12..2024-02), symmetric 15m pre-AI placebo (2020-06..2021-08 vs 2021-09..2022-11), and
    formal stacked user-level DDD, with user-clustered, site-clustered t_{G-1}, and Webb-6 WCB inference.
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
from verify_manifest import verify_manifest  # noqa: E402

WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64)


def run_equal_site_tag_fe(
    qdf: pd.DataFrame,
    outcome: str,
    post_ym: str = "2022-12",
    max_ym: str = "2024-02",
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Full-rank Top-100 Tag (+ _OTHER_) x Site x Month FE + YM FE with EQUAL SITE WEIGHTS (sum_i w_i = 1 per site)."""
    df = qdf[qdf["ym"] <= max_ym].dropna(subset=[outcome]).copy()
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

    agg = df.groupby(["site", "treated", "tag_fe", "ym", "month", "post", "is_strike"], as_index=False).agg(
        n_posts=("post_id", "size"),
        y_mean=(outcome, "mean"),
    )
    agg["cell"] = agg["site"] + "_" + agg["month"].astype(str) + "_" + agg["tag_fe"]
    cell_posts = agg.groupby("cell")["n_posts"].sum()
    valid_cells = set(cell_posts[cell_posts >= 2].index)
    agg = agg[agg["cell"].isin(valid_cells)].copy().reset_index(drop=True)

    # EQUAL-SITE WEIGHTING: normalize post counts within each site so every site contributes identical total weight = 1000.0
    site_totals = agg.groupby("site")["n_posts"].transform("sum").to_numpy(dtype=np.float64)
    w = 1000.0 * (agg["n_posts"].to_numpy(dtype=np.float64) / site_totals)
    sw = np.sqrt(w)
    y = agg["y_mean"].to_numpy(dtype=np.float64)

    sites = sorted(agg["site"].unique())
    site_codes = pd.Categorical(agg["site"], categories=sites).codes
    G = len(sites)
    tr_idx = tuple(i for i, s in enumerate(sites) if int(agg.loc[agg["site"] == s, "treated"].iloc[0]) == 1)
    n_treated = len(tr_idx)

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
    assert np.min(np.abs(np.diag(R_ym))) > 1e-8, "Rank deficiency in equal-site Tag-FE YM dummies!"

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

    p_obs = P_res[list(tr_idx)].sum(axis=0)
    if has_strike:
        k_obs = K_res[list(tr_idx)].sum(axis=0)
        X_reg = np.column_stack([p_obs, k_obs])
    else:
        X_reg = p_obs[:, None]
    coef_obs, *_ = np.linalg.lstsq(X_reg, y_res, rcond=None)
    beta_obs = float(coef_obs[0])
    e_obs = y_res - X_reg @ coef_obs

    if has_strike:
        k_norm2 = float(k_obs @ k_obs)
        x1_perp = p_obs - (float(k_obs @ p_obs) / k_norm2) * k_obs
        e_null = y_res - (float(k_obs @ y_res) / k_norm2) * k_obs
    else:
        x1_perp = p_obs
        e_null = y_res

    x1_norm2 = float(x1_perp @ x1_perp)
    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    N_posts = int(agg["n_posts"].sum())
    cr1_g = G / (G - 1.0)
    scores_obs = np.array([float(x1_perp[idx] @ e_obs[idx]) for idx in cl_idx])
    se_site = float(np.sqrt(cr1_g * np.sum(scores_obs ** 2)) / x1_norm2)
    t_site = beta_obs / se_site if se_site > 1e-12 else 0.0
    p_site_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_site), df=G - 1)))

    # Exact C(G, N1) Fisher RI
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
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-7, f"Eq-TagFE RI mismatch: {ri_betas[actual_pos]} vs {beta_obs}"
    n_ext = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_two = float(n_ext / n_combos)
    p_ri_pos = float(np.sum(ri_betas >= beta_obs - 1e-12) / n_combos)

    # Webb-6 WCB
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
        "se_site": round(se_site, 5),
        "p_site_t_g1": round(p_site_t, 4),
        "p_wcb_webb6": round(p_wcb, 4),
        "p_ri_two_sided": round(p_ri_two, 4),
        "p_ri_one_sided_pos": round(p_ri_pos, 4),
        "ri_rank": f"{n_ext}/{n_combos}",
    }


def run_event_study_pretrends(panel: pd.DataFrame, outcome: str) -> Dict[str, object]:
    """Pre-period deseasonalized monthly Event-Study (exact parity with eval/causal_benchmark_eval.py)."""
    df = panel.dropna(subset=[outcome]).copy().sort_values(["site", "ym"]).reset_index(drop=True)
    yms = sorted(df["ym"].unique())
    ref_idx = yms.index("2022-11")
    ym_to_k = {ym: i - ref_idx for i, ym in enumerate(yms)}
    df["k"] = df["ym"].map(ym_to_k)

    # Strictly pre-ChatGPT site-by-calendar-month deseasonalization
    pre_means = df[df["ym"] <= "2022-11"].groupby(["site", "month"])[outcome].mean()
    site_means = df[df["ym"] <= "2022-11"].groupby("site")[outcome].mean()
    df["y_deseas"] = df[outcome] - df.set_index(["site", "month"]).index.map(pre_means).to_numpy() + df["site"].map(site_means).to_numpy()

    min_k, max_k = -18, 14
    df["k_bin"] = df["k"].clip(lower=min_k, upper=max_k)
    ks = [k for k in range(min_k, max_k + 1) if k != 0]

    cols = []
    names = []
    for k in ks:
        cols.append(((df["treated"] == 1) & (df["k_bin"] == k)).to_numpy(dtype=np.float64))
        names.append(f"ev_{k}")
    cols.append(np.ones(len(df), dtype=np.float64))
    names.append("const")
    sites = sorted(df["site"].unique())
    for s in sites[1:]:
        cols.append((df["site"] == s).to_numpy(dtype=np.float64))
        names.append(f"site_{s}")
    for ym in yms[1:]:
        cols.append((df["ym"] == ym).to_numpy(dtype=np.float64))
        names.append(f"ym_{ym}")

    X = np.column_stack(cols)
    assert int(np.linalg.matrix_rank(X)) == X.shape[1], f"ES rank deficiency on {outcome}"
    y = df["y_deseas"].to_numpy(dtype=np.float64)
    fit_hc3 = sm.OLS(y, X).fit(cov_type="HC3")
    fit_cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["site"].to_numpy()})

    # Joint pre-trends test for k in [-12, -1]
    pre_ks = [k for k in range(-12, 0)]
    R = np.zeros((len(pre_ks), X.shape[1]), dtype=np.float64)
    for r_i, k in enumerate(pre_ks):
        R[r_i, names.index(f"ev_{k}")] = 1.0
    w_hc3 = fit_hc3.wald_test(R, scalar=True)
    # Also test linear pre-trend slope over k in [-12, -1] via F-stat / site-clustered pre-mean
    pre_coefs = [float(fit_cl.params[names.index(f"ev_{k}")]) for k in pre_ks]
    post_coefs = [float(fit_cl.params[names.index(f"ev_{k}")]) for k in range(1, 15)]
    # Site-clustered joint test on 4 quarterly pre-bins (k in [-12..-10], [-9..-7], [-6..-4], [-3..-1]) so df <= G-1!
    R_q = np.zeros((4, X.shape[1]), dtype=np.float64)
    for qi, q_ks in enumerate([(-12, -11, -10), (-9, -8, -7), (-6, -5, -4), (-3, -2, -1)]):
        for k in q_ks:
            R_q[qi, names.index(f"ev_{k}")] = 1.0 / 3.0
    w_cl_q4 = fit_cl.wald_test(R_q, scalar=True)

    return {
        "G": len(sites),
        "pre_trends_wald_chi2_hc3": round(float(w_hc3.statistic), 3),
        "pre_trends_wald_p_hc3": round(float(w_hc3.pvalue), 4),
        "pre_trends_q4_cluster_chi2": round(float(w_cl_q4.statistic), 3),
        "pre_trends_q4_cluster_p": round(float(w_cl_q4.pvalue), 4),
        "mean_pre_k12_to_k1": round(float(np.mean(pre_coefs)), 5),
        "mean_post_k1_to_k14": round(float(np.mean(post_coefs)), 5),
        "pre_coefs_k12_to_k1": {str(k): round(c, 5) for k, c in zip(pre_ks, pre_coefs)},
        "post_coefs_k1_to_k14": {str(k): round(c, 5) for k, c in zip(range(1, 15), post_coefs)},
    }


def user_ym_fe_with_wcb(df_in: pd.DataFrame, outcome: str, post_ym: str, n_wcb: int = 4999, seed: int = 42) -> Dict[str, object]:
    """Exact User-FE + YM-FE + TreatedxMonth OLS with user-clustered SE, site-clustered t_{G-1}, and Webb-6 WCB."""
    df = df_in[df_in["owner_user_id"] > 0].dropna(subset=[outcome]).copy()
    df["post"] = (df["ym"] >= post_ym).astype(np.float64)
    df["uid_key"] = df["site"].astype(str) + "_" + df["owner_user_id"].astype(str)
    # Keep users active in BOTH pre and post of this window (>=2 pre & >=2 post, or >=1 & >=1? Match Exp 16 Part 3: >=1 pre & >=1 post!)
    u_mm = df.groupby("uid_key")["post"].agg(["min", "max"])
    cont_u = set(u_mm[(u_mm["min"] == 0) & (u_mm["max"] == 1)].index)
    df = df[df["uid_key"].isin(cont_u)].copy().reset_index(drop=True)

    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    yms = sorted(df["ym"].unique())
    ym_cols = [ym for ym in yms[1:]]
    seas_months = list(range(2, 13))

    # Build raw matrices & demean within user (exact FWL User-FE absorption)
    uid_codes = pd.Categorical(df["uid_key"]).codes
    n_u = int(uid_codes.max() + 1)
    u_cnt = np.bincount(uid_codes, minlength=n_u).astype(np.float64)

    def u_dem(v: np.ndarray) -> np.ndarray:
        return v - (np.bincount(uid_codes, weights=v, minlength=n_u) / u_cnt)[uid_codes]

    y = u_dem(df[outcome].to_numpy(dtype=np.float64))
    x1 = u_dem(df["tr_post"].to_numpy(dtype=np.float64))
    ym_arr = df["ym"].to_numpy()
    m_arr = df["month"].to_numpy()
    tr_arr = df["treated"].to_numpy()

    Z_cols = [u_dem((ym_arr == ym).astype(np.float64)) for ym in ym_cols]
    Z_cols += [u_dem(((tr_arr == 1) & (m_arr == m)).astype(np.float64)) for m in seas_months]
    Z = np.column_stack(Z_cols)
    # QR on Z (handles any collinear month cleanly if window < 24m)
    Q_z, R_z = np.linalg.qr(Z, mode="reduced")
    keep_q = np.abs(np.diag(R_z)) > 1e-8
    Q_z = Q_z[:, keep_q]

    y_res = y - Q_z @ (Q_z.T @ y)
    x1_perp = x1 - Q_z @ (Q_z.T @ x1)
    x1_norm2 = float(x1_perp @ x1_perp)
    beta = float((x1_perp @ y_res) / x1_norm2)
    e_obs = y_res - beta * x1_perp
    e_null = y_res

    N_obs = len(df)
    K_tot = 1 + Q_z.shape[1] + n_u
    dof_mult = float(np.sqrt((N_obs - 1.0) / max(1.0, N_obs - K_tot)))

    # User-clustered CR1 SE (with absorbed User-FE DoF adjustment)
    u_scores = np.bincount(uid_codes, weights=x1_perp * e_obs, minlength=n_u)
    se_u = float(np.sqrt((n_u / (n_u - 1.0)) * np.sum(u_scores ** 2)) / x1_norm2) * dof_mult
    p_u = float(2.0 * (1.0 - stats.norm.cdf(abs(beta / se_u)))) if se_u > 1e-12 else 1.0

    # Site-clustered CR1 SE & Webb-6 WCB
    sites = sorted(df["site"].unique())
    site_codes = pd.Categorical(df["site"], categories=sites).codes
    G = len(sites)
    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    cr1_g = G / (G - 1.0)
    s_scores = np.array([float(x1_perp[idx] @ e_obs[idx]) for idx in cl_idx])
    se_site = float(np.sqrt(cr1_g * np.sum(s_scores ** 2)) / x1_norm2)
    t_site = beta / se_site if se_site > 1e-12 else 0.0
    p_site_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_site), df=G - 1)))

    # Exact Webb-6 WCB under H0: beta=0 (since user clusters are nested inside sites, w_g * e_null_g is already User-demeaned!)
    Q_full = np.column_stack([Q_z, x1_perp / np.sqrt(x1_norm2)])
    # Compute G x G score matrix M_score without materializing N x G dense matrix (memory-friendly for 1.3M posts!)
    v_num = np.array([float(x1_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)
    # Q_full^T E_g for each g -> shape (K_q, G)
    QtE = np.zeros((Q_full.shape[1], G), dtype=np.float64)
    QtX = np.zeros((Q_full.shape[1], G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        QtE[:, g] = Q_full[idx].T @ e_null[idx]
        QtX[:, g] = Q_full[idx].T @ x1_perp[idx]
    # M_score[g, h] = delta_{gh} * v_num[g] - QtX[:, g]^T @ QtE[:, h]
    M_score = np.diag(v_num) - (QtX.T @ QtE)

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    betas_star = (W @ v_num) / x1_norm2
    scores_star = W @ M_score.T
    ses_star = np.sqrt(cr1_g * np.sum(scores_star ** 2, axis=1)) / x1_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_stars) >= abs(t_site))) / (n_wcb + 1))

    return {
        "G": G,
        "n_posts": int(N_obs),
        "n_users": int(n_u),
        "n_stem_users": int(df.loc[df["treated"] == 1, "uid_key"].nunique()),
        "n_ctrl_users": int(df.loc[df["treated"] == 0, "uid_key"].nunique()),
        "beta": round(beta, 5),
        "se_user_dof": round(se_u, 5),
        "p_user_dof": float(f"{p_u:.3e}") if p_u < 1e-4 else round(p_u, 4),
        "se_site": round(se_site, 5),
        "p_site_t_g1": round(p_site_t, 4),
        "p_wcb_webb6": round(p_wcb, 4),
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    base_tr = sorted(cfg["treated_stem"])
    ctrl_sites = sorted(cfg["control_indoor_noncode"])
    proc_v4 = ROOT / "data" / "processed_v4"

    mdf_all = pd.read_parquet(proc_v4 / "v4_monthly_expanded_panel.parquet")
    mdf_all["post"] = (mdf_all["ym"] >= "2022-12").astype(int)
    new_v4 = ["astronomy", "biology", "electronics", "math"]

    v2_cols = ["site", "treated", "post_id", "ym", "owner_user_id", "log_words", "has_code", "has_latex", "top_tag", "has_hw_tag", "has_hw_cue"]
    q_base = pd.read_parquet(ROOT / "data" / "processed_v2" / "v2_questions_2018_2024.parquet", columns=v2_cols)
    q_base = q_base[q_base["treated"].isin([0, 1])].copy()
    q_base["struct_index"] = q_base["log_words"] + 0.5 * q_base["has_code"] + 0.5 * q_base["has_latex"]
    q_base["is_hw_any"] = np.maximum(q_base["has_hw_tag"].to_numpy(), q_base["has_hw_cue"].to_numpy())

    q_parts = [q_base[["site", "treated", "post_id", "ym", "owner_user_id", "log_words", "struct_index", "top_tag", "is_hw_any"]]]
    for s in new_v4:
        qs = pd.read_parquet(
            proc_v4 / "sites" / f"{s}_questions.parquet",
            columns=["site", "treated", "post_id", "ym", "owner_user_id", "log_words", "struct_index", "top_tag", "is_hw_any"],
        )
        q_parts.append(qs)
    q_all = pd.concat(q_parts, ignore_index=True)
    print(f"[EXP18] Loaded {len(q_all):,} posts across {q_all['site'].nunique()} sites", flush=True)

    tiers = [
        ("tier0_base_G14", base_tr),
        ("tier4a_plus_math_G15", sorted(base_tr + ["math"])),
        ("tier4b_plus_sci_eng_G17", sorted(base_tr + ["astronomy", "biology", "electronics"])),
        ("tier4c_full_expanded_G18", sorted(base_tr + new_v4)),
        ("tier4d_full_nostats_G17", sorted([s for s in base_tr if s != "stats"] + new_v4)),
    ]

    # --- PART A: Equal-Site-Weighted Top-100 Tag-FE across all 5 tiers ---
    print("\n=== PART A: EQUAL-SITE-WEIGHTED TOP-100 TAG-FE ===", flush=True)
    part_a = {}
    for tname, tr_list in tiers:
        sub_q = q_all[q_all["site"].isin(set(tr_list) | set(ctrl_sites))].copy()
        res_t = {
            "real_log_words": run_equal_site_tag_fe(sub_q, "log_words", "2022-12", "2024-02"),
            "real_struct_index": run_equal_site_tag_fe(sub_q, "struct_index", "2022-12", "2024-02"),
            "placebo_2020_log_words": run_equal_site_tag_fe(sub_q, "log_words", "2020-12", "2022-11"),
            "placebo_2021_log_words": run_equal_site_tag_fe(sub_q, "log_words", "2021-12", "2022-11"),
            "placebo_2021_struct_index": run_equal_site_tag_fe(sub_q, "struct_index", "2021-12", "2022-11"),
        }
        part_a[tname] = res_t
        rlw = res_t["real_log_words"]
        rsi = res_t["real_struct_index"]
        p20 = res_t["placebo_2020_log_words"]
        p21 = res_t["placebo_2021_log_words"]
        print(
            f"  {tname:25s} | lw={rlw['beta']:+.4f} (t={rlw['p_site_t_g1']:.4f}, WCB={rlw['p_wcb_webb6']:.4f}, RI={rlw['p_ri_two_sided']:.4f}) | "
            f"si={rsi['beta']:+.4f} (WCB={rsi['p_wcb_webb6']:.4f}, RI={rsi['p_ri_two_sided']:.4f}) | "
            f"P20={p20['beta']:+.4f}(WCB={p20['p_wcb_webb6']:.3f},RI={p20['p_ri_two_sided']:.3f}) | "
            f"P21={p21['beta']:+.4f}(WCB={p21['p_wcb_webb6']:.3f},RI={p21['p_ri_two_sided']:.3f})",
            flush=True,
        )

    # --- PART B: G=18 & No-Stats G=17 Deseasonalized Monthly Event-Study Pre-Trends ---
    print("\n=== PART B: G=18 & NO-STATS G=17 EVENT-STUDY PRE-TRENDS ===", flush=True)
    part_b = {}
    for tname, tr_list in [
        ("tier4c_full_expanded_G18", sorted(base_tr + new_v4)),
        ("tier4d_full_nostats_G17", sorted([s for s in base_tr if s != "stats"] + new_v4)),
        ("tier4b_plus_sci_eng_G17", sorted(base_tr + ["astronomy", "biology", "electronics"])),
    ]:
        sub_m = mdf_all[mdf_all["site"].isin(set(tr_list) | set(ctrl_sites))].copy()
        part_b[tname] = {}
        for col in ["mean_log_words", "q25_log_words", "mean_complexity_raw", "log_q_total", "got_ans_14d_rate"]:
            es = run_event_study_pretrends(sub_m, col)
            part_b[tname][col] = es
            print(
                f"  {tname:25s} {col:20s} | pre_HC3_p={es['pre_trends_wald_p_hc3']:.4f} | "
                f"pre_Q4_cl_p={es['pre_trends_q4_cluster_p']:.4f} | pre_bar={es['mean_pre_k12_to_k1']:+.4f} -> post_bar={es['mean_post_k1_to_k14']:+.4f}",
                flush=True,
            )

    # --- PART C: Expanded G=18 & No-Stats G=17 Within-User Homework-Intent Exit ---
    print("\n=== PART C: EXPANDED WITHIN-USER HOMEWORK-INTENT EXIT (User+YM FE) ===", flush=True)
    part_c = {}
    for tname, tr_list in [
        ("tier0_base_G14", base_tr),
        ("tier4b_plus_sci_eng_G17", sorted(base_tr + ["astronomy", "biology", "electronics"])),
        ("tier4c_full_expanded_G18", sorted(base_tr + new_v4)),
        ("tier4d_full_nostats_G17", sorted([s for s in base_tr if s != "stats"] + new_v4)),
    ]:
        sub_q = q_all[q_all["site"].isin(set(tr_list) | set(ctrl_sites))].copy()
        full_r = user_ym_fe_with_wcb(sub_q, "is_hw_any", "2022-12")
        sym_real = user_ym_fe_with_wcb(sub_q[(sub_q["ym"] >= "2021-09") & (sub_q["ym"] <= "2024-02")], "is_hw_any", "2022-12")
        sym_plac = user_ym_fe_with_wcb(sub_q[(sub_q["ym"] >= "2020-06") & (sub_q["ym"] <= "2022-11")], "is_hw_any", "2021-09")
        # Independent-window difference z-test (and exact diff)
        diff_sym = sym_real["beta"] - sym_plac["beta"]
        se_diff_u = float(np.sqrt(sym_real["se_user_dof"] ** 2 + sym_plac["se_user_dof"] ** 2))
        p_diff_u = float(2.0 * (1.0 - stats.norm.cdf(abs(diff_sym / se_diff_u)))) if se_diff_u > 1e-12 else 1.0
        part_c[tname] = {
            "full_2018_2024": full_r,
            "sym15m_real": sym_real,
            "sym15m_placebo": sym_plac,
            "sym15m_excess_real_minus_placebo": {
                "diff": round(diff_sym, 5),
                "se_u_approx": round(se_diff_u, 5),
                "p_u_approx": round(p_diff_u, 4),
            },
        }
        print(
            f"  {tname:25s} | full={full_r['beta']*100:+.2f}pp (p_u={full_r['p_user_dof']}, WCB={full_r['p_wcb_webb6']:.4f}) | "
            f"sym15m Real={sym_real['beta']*100:+.2f}pp (p_u={sym_real['p_user_dof']}, WCB={sym_real['p_wcb_webb6']:.4f}, n_u={sym_real['n_users']:,}) | "
            f"Plac={sym_plac['beta']*100:+.2f}pp (WCB={sym_plac['p_wcb_webb6']:.4f}) | excess={diff_sym*100:+.2f}pp (p={p_diff_u:.4f})",
            flush=True,
        )

    out = {
        "experiment": "exp18_phase4_event_study_eqtagfe_and_hw_exit",
        "part_a_equal_site_tag_fe": part_a,
        "part_b_event_study_pretrends": part_b,
        "part_c_within_user_hw_exit_expanded": part_c,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp18_phase4_closure_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
