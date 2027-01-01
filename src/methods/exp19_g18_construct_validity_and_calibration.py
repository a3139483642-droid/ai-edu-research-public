"""Exp 19: Phase 4C Construct-Validity Decomposition (P5) & G=18 Operational Calibration Audit (P6).

Strictly read-only on frozen MANIFEST.sha256 files and isolated data/processed_v2/ & data/processed_v4/.
Covers all G=18 sites (8 STEM vs 10 locked indoor controls, 2018-01..2024-02, N=1,297,032 questions):

  PART A (Construct Validity of Floor-Filtered Word-Length Elaboration — addresses P5):
    A1. Component-wise equal-site monthly TWFE + Webb-6 WCB + exact C(18,8)=43,758 Fisher RI
        (+ 2020-12 / 2021-12 pre-AI placebos) on:
        - has_code, has_latex, has_attempt (explicit self-attempt cues), n_tags
    A2. Pure Prose Subset Verification (restricting to posts with ZERO code blocks & ZERO LaTeX,
        has_code==0 & has_latex==0, plus has_code==0):
        - mean_log_words & q25_log_words equal-site TWFE + Webb-6 WCB + exact 43,758 Fisher RI
        - Across G=18 Full, G=17 No-Stats, and G=17 Non-Math + pre-AI placebos
    A3. Conditional Equal-Site-Weighted Top-100 Tag-FE on log_words (G=18, 1.30M posts):
        - M_base: Site*Tag FE + YM FE + did + tr_strike
        - M_ctrl_struct: + has_code + has_latex + n_tags
        - M_ctrl_full: + has_code + has_latex + n_tags + has_attempt + has_hw_tag + has_hw_cue
        - Site-clustered t_17, Webb-6 WCB (B=4,999), exact C(18,8)=43,758 Fisher RI, and
          pre-AI placebos (2020-12, 2021-12).

  PART B (Expanded G=18 Operational Calibration Drift & Online Recalibration — addresses P6):
    B1. Site-Level Causal Calibration Drift Audit across all G=18 sites:
        - Independent per-site Pre-AI HistGBDT (trained 2018-01..2021-11, zero cross-site leakage),
          evaluated on Pre-AI holdout (2021-12..2022-11) vs Post-AI (2022-12..2024-02).
        - Exact C(18,8)=43,758 Fisher RI & Webb-6 WCB on site-level Delta_ECE, Delta_SignedBias,
          Delta_Brier, Delta_AUC, Delta_AnsRate (for G=18, G=17 No-Stats, G=17 Non-Math).
    B2. Expanded 8-STEM (1.06M STEM posts) Strictly-Embargoed Online Recalibration Benchmark:
        - Strict 1-full-month label-maturation embargo (predicting month m uses ONLY labels from
          months <= m-2, guaranteeing >=28-day maturation > 14-day label horizon).
        - Benchmarks M0 (Static Pre-AI), M4 (Online Per-Site Platt, 3m window), M5 (Online
          Per-Site EWMA, 1m half-life), M6 (Quarterly 24m Full Retrain), M7 (Monthly 6m Retrain).
        - Reports Equal-Site Macro Average (8 STEM sites), Post-Weighted Micro Average,
          Per-Site breakdown, Novice-Asker subgroup ECE, and Monthly Newey-West HAC (L=3) tests.
"""
from __future__ import annotations

import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp09_temporal_concept_drift_ml import compute_ece  # noqa: E402

STRIKE_YMS = {"2023-05", "2023-06", "2023-07", "2023-08"}
BASE_STEM = ["cs", "chemistry", "stats", "physics"]
NEW_STEM = ["biology", "astronomy", "electronics", "math"]
ALL_STEM = BASE_STEM + NEW_STEM
CONTROLS = [
    "cooking", "boardgames", "woodworking", "music", "rpg",
    "movies", "scifi", "chess", "fitness", "pets",
]
ALL_18 = ALL_STEM + CONTROLS
WEBB6 = np.array(
    [-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)],
    dtype=np.float64,
)


def load_all_18_questions() -> pd.DataFrame:
    """Load unified 18-site question-level DataFrame (2018-01..2024-02, N=1,297,032)."""
    v2_cols = [
        "site", "group", "treated", "post_id", "ym", "owner_user_id",
        "n_words", "log_words", "has_code", "has_latex", "n_tags", "top_tag",
        "has_hw_tag", "has_hw_cue", "has_att_cue", "answered_14d",
    ]
    v2 = pd.read_parquet(ROOT / "data" / "processed_v2" / "v2_questions_2018_2024.parquet", columns=v2_cols)
    v2 = v2[v2["site"].isin(BASE_STEM + CONTROLS)].copy()
    v2 = v2.rename(columns={"has_att_cue": "has_attempt"})

    v4_cols = [
        "site", "group", "treated", "post_id", "ym", "owner_user_id",
        "n_words", "log_words", "has_code", "has_latex", "n_tags", "top_tag",
        "has_hw_tag", "has_hw_cue", "has_attempt", "answered_14d",
    ]
    v4_dfs = []
    for s in NEW_STEM:
        p = ROOT / "data" / "processed_v4" / "sites" / f"{s}_questions.parquet"
        v4_dfs.append(pd.read_parquet(p, columns=v4_cols))

    df = pd.concat([v2] + v4_dfs, ignore_index=True)
    for c in ["treated", "has_code", "has_latex", "has_hw_tag", "has_hw_cue", "has_attempt", "answered_14d"]:
        df[c] = df[c].astype(np.int8)
    df["n_tags"] = df["n_tags"].astype(np.int16)
    df["log_words"] = df["log_words"].astype(np.float32)
    df["post_id"] = df["post_id"].astype(np.int64)
    df["owner_user_id"] = df["owner_user_id"].fillna(-1).astype(np.int64)
    df["top_tag"] = df["top_tag"].fillna("_MISSING_").astype(str)
    return df


def exact_panel_twfe_wcb_ri(
    panel: pd.DataFrame,
    y_col: str,
    sites: List[str],
    treated_sites: List[str],
    post_start: str = "2022-12",
    ym_end: str = "2024-02",
    exclude_strike: bool = True,
    n_boot: int = 4999,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact balanced/unbalanced equal-site TWFE + CR1 t-test + Webb-6 WCB + exact C(G,N1) Fisher RI.

    Uses within-transformation / double-demeaning on balanced (site x ym) matrix for ultra-fast
    exact vectorized Fisher RI across up to C(18,8)=43,758 combinations.
    """
    sub = panel[(panel["site"].isin(sites)) & (panel["ym"] <= ym_end)].copy()
    if exclude_strike:
        sub = sub[~sub["ym"].isin(STRIKE_YMS)].copy()
    sub = sub.dropna(subset=[y_col])

    # Pivot to (G x T) matrix; keep months present across all sites in this subset
    piv = sub.pivot(index="site", columns="ym", values=y_col).loc[sites]
    piv = piv.dropna(axis=1, how="any")
    Y = piv.to_numpy(dtype=np.float64)  # shape (G, T)
    yms = list(piv.columns)
    G, T = Y.shape
    treat_vec = np.array([1.0 if s in treated_sites else 0.0 for s in sites], dtype=np.float64)
    N1 = int(treat_vec.sum())
    post_vec = np.array([1.0 if ym >= post_start else 0.0 for ym in yms], dtype=np.float64)

    # Double-demean Y: Y_dd[i,t] = Y[i,t] - Y_i. - Y_.t + Y_..
    Y_dd = Y - Y.mean(axis=1, keepdims=True) - Y.mean(axis=0, keepdims=True) + Y.mean()
    # Scalar per-site post-minus-pre difference d_i = mean_post(Y_i) - mean_pre(Y_i)
    # In balanced TWFE with single binary indicator D_it = treat_i * post_t:
    # beta_hat = mean_{i in T}(d_i) - mean_{i in C}(d_i) exactly!
    post_mask = post_vec == 1.0
    pre_mask = ~post_mask
    d_site = Y[:, post_mask].mean(axis=1) - Y[:, pre_mask].mean(axis=1)
    beta_hat = float(d_site[treat_vec == 1.0].mean() - d_site[treat_vec == 0.0].mean())

    # Exact CR1 (G/(G-1)) cluster-robust SE on TWFE residuals
    # Residual e_it = Y_dd[i,t] - beta_hat * X_dd[i,t]
    X_raw = np.outer(treat_vec, post_vec)
    X_dd = X_raw - X_raw.mean(axis=1, keepdims=True) - X_raw.mean(axis=0, keepdims=True) + X_raw.mean()
    denom = float(np.sum(X_dd ** 2))
    beta_check = float(np.sum(X_dd * Y_dd) / denom)
    assert abs(beta_hat - beta_check) < 1e-10, f"Mismatch {beta_hat} vs {beta_check}"

    resid = Y_dd - beta_hat * X_dd
    # Cluster score u_g = sum_t X_dd[g,t] * resid[g,t]
    u_g = np.sum(X_dd * resid, axis=1)
    # Small-sample CR1 correction: G/(G-1) * (N-1)/(N-K) -> standard Stata/reghdfe uses G/(G-1)
    # Match exp17b/statsmodels cov_type='cluster' (df_correction=True): (G/(G-1)) * ((N-1)/(N-K))
    N_obs = G * T
    K_eff = G + T  # (G-1) site + (T-1) ym + 1 intercept + 1 beta
    cr1_scale = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - K_eff))
    se_cr1 = math.sqrt(cr1_scale * float(np.sum(u_g ** 2)) / (denom ** 2))
    t_obs = beta_hat / se_cr1 if se_cr1 > 1e-15 else 0.0
    p_t = float(2.0 * (1.0 - t_dist.cdf(abs(t_obs), df=G - 1)))

    # Restricted WCR Webb-6 Wild Cluster Bootstrap (H0: beta=0 -> restricted resid = Y_dd)
    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_boot, G))
    # Under H0: Y_boot = W_g * Y_dd_gt (since FE absorb fitted values)
    # Score s_b = sum_g W_{b,g} * sum_t X_dd[g,t] * Y_dd[g,t]
    xy_g = np.sum(X_dd * Y_dd, axis=1)  # shape (G,)
    beta_b = (W @ xy_g) / denom  # shape (n_boot,)
    # Bootstrap residuals: e_b[g,t] = W[b,g]*Y_dd[g,t] - beta_b[b]*X_dd[g,t]
    # u_b[b,g] = sum_t X_dd[g,t] * e_b[b,g,t] = W[b,g]*xy_g[g] - beta_b[b]*xx_g[g]
    xx_g = np.sum(X_dd ** 2, axis=1)  # shape (G,)
    u_b = W * xy_g[None, :] - beta_b[:, None] * xx_g[None, :]
    se_b = np.sqrt(cr1_scale * np.sum(u_b ** 2, axis=1) / (denom ** 2))
    t_b = np.where(se_b > 1e-15, beta_b / se_b, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_b) >= abs(t_obs))) / (n_boot + 1))

    # Exact vectorized Fisher RI over ALL C(G, N1) treated assignments
    # Using beta_perm = sum_{i in S} d_i / N1 - (sum_all d_i - sum_{i in S} d_i) / (G - N1)
    #                 = (G / (N1 * (G - N1))) * sum_{i in S} d_i - sum_all(d_i) / (G - N1)
    total_d = float(d_site.sum())
    N0 = G - N1
    scale = G / (N1 * N0)
    offset = total_d / N0
    combos = np.fromiter(
        (sum(d_site[i] for i in c) for c in combinations(range(G), N1)),
        dtype=np.float64,
        count=math.comb(G, N1),
    )
    ri_betas = scale * combos - offset
    p_ri_2s = float(np.mean(np.abs(ri_betas) >= abs(beta_hat) - 1e-12))

    return {
        "beta": round(beta_hat, 5),
        "se_cr1": round(se_cr1, 5),
        "t_stat": round(t_obs, 4),
        "p_t": round(p_t, 5),
        "p_wcb": round(p_wcb, 5),
        "p_ri_2s": round(p_ri_2s, 5),
        "n_ri": int(len(ri_betas)),
        "G": int(G),
        "N1": int(N1),
        "T": int(T),
    }


def equal_site_tag_fe_with_covariates(
    df: pd.DataFrame,
    sites: List[str],
    treated_sites: List[str],
    y_col: str = "log_words",
    covar_cols: List[str] | None = None,
    post_start: str = "2022-12",
    ym_end: str = "2024-02",
    n_boot: int = 4999,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact Equal-Site-Weighted Top-100 Site*Tag FE + YM FE with optional post-level covariates.

    Weighting: every site has total weight = 1.0 (each post in site s gets weight 1 / N_s),
    eliminating math's 65.3% volume dominance while keeping exact within-Site*Tag FWL projection.
    """
    covar_cols = covar_cols or []
    sub = df[(df["site"].isin(sites)) & (df["ym"] <= ym_end)].copy()
    # Map tags outside each site's Top-100 to _OTHER_ (exact exp16/exp18 protocol)
    top100_pairs = set()
    for s, g in sub.groupby("site"):
        vc = g["top_tag"].value_counts()
        for t in vc.head(100).index:
            top100_pairs.add((s, t))
    site_arr = sub["site"].to_numpy()
    tag_arr = sub["top_tag"].to_numpy()
    st_key = [f"{s}|{t}" if (s, t) in top100_pairs else f"{s}|_OTHER_" for s, t in zip(site_arr, tag_arr)]
    sub["st_key"] = pd.Categorical(st_key)

    # Equal-site post weights
    site_counts = sub["site"].value_counts().to_dict()
    w = (1.0 / sub["site"].map(site_counts).to_numpy(dtype=np.float64))
    G = len(sites)
    N1 = len(treated_sites)

    is_tr = sub["site"].isin(treated_sites).to_numpy(dtype=np.float64)
    is_post = (sub["ym"] >= post_start).to_numpy(dtype=np.float64)
    is_strike = sub["ym"].isin(STRIKE_YMS).to_numpy(dtype=np.float64)
    did = is_tr * is_post * (1.0 - is_strike)
    tr_strike = is_tr * is_strike

    # Build regressor matrix: [did, tr_strike, covars..., YM dummies (drop first 12 months? No, drop 1 YM)]
    # Dropping 1 YM dummy is exact full rank when Site*Tag FE absorbs intercepts
    yms = sorted(sub["ym"].unique().tolist())
    ym_codes = pd.Categorical(sub["ym"], categories=yms).codes
    n_ym = len(yms)
    n = len(sub)

    # Build design matrix X_main = [did, (tr_strike if any strike months present), *covars, ym_dummies(1..T-1)]
    has_strike = bool(tr_strike.sum() > 0)
    reg_cols = [did] + ([tr_strike] if has_strike else []) + [sub[c].to_numpy(dtype=np.float64) for c in covar_cols]
    cov_start = 2 if has_strike else 1
    n_core = len(reg_cols)
    X_full = np.zeros((n, n_core + (n_ym - 1)), dtype=np.float64)
    for j, col in enumerate(reg_cols):
        X_full[:, j] = col
    mask_ym = ym_codes > 0
    X_full[mask_ym, n_core + ym_codes[mask_ym] - 1] = 1.0
    y = sub[y_col].to_numpy(dtype=np.float64)

    # Weighted FWL demeaning by Site*Tag group (exact!)
    st_codes = sub["st_key"].cat.codes.to_numpy()
    n_st = int(st_codes.max()) + 1
    w_sum_st = np.bincount(st_codes, weights=w, minlength=n_st)
    inv_w_st = np.where(w_sum_st > 0, 1.0 / w_sum_st, 0.0)

    wy_st = np.bincount(st_codes, weights=w * y, minlength=n_st) * inv_w_st
    y_dm = y - wy_st[st_codes]

    X_dm = np.empty_like(X_full)
    for j in range(X_full.shape[1]):
        wx_st = np.bincount(st_codes, weights=w * X_full[:, j], minlength=n_st) * inv_w_st
        X_dm[:, j] = X_full[:, j] - wx_st[st_codes]

    # Weighted least squares via sqrt(w)
    sw = np.sqrt(w)
    Xw = X_dm * sw[:, None]
    yw = y_dm * sw
    XtX = Xw.T @ Xw
    Xty = Xw.T @ yw
    theta = np.linalg.solve(XtX, Xty)
    beta_did = float(theta[0])
    resid_w = yw - Xw @ theta

    # Site-clustered CR1 variance on full WLS system
    site_to_idx = {s: i for i, s in enumerate(sites)}
    s_codes = sub["site"].map(site_to_idx).to_numpy()
    p_dim = Xw.shape[1]
    scores = np.zeros((G, p_dim), dtype=np.float64)
    for g_idx in range(G):
        m = s_codes == g_idx
        scores[g_idx] = Xw[m].T @ resid_w[m]
    XtX_inv = np.linalg.inv(XtX)
    meat = scores.T @ scores
    V_cr1 = (G / (G - 1.0)) * (XtX_inv @ meat @ XtX_inv)
    se_cr1 = math.sqrt(float(V_cr1[0, 0]))
    t_obs = beta_did / se_cr1 if se_cr1 > 1e-15 else 0.0
    p_t = float(2.0 * (1.0 - t_dist.cdf(abs(t_obs), df=G - 1)))

    # Fast exact WCR Webb-6 WCB using FWL residualized did (x_tilde) and restricted residual (r0_tilde)
    # Project out Z = Xw[:, 1:] from both x = Xw[:, 0] and yw
    Z = Xw[:, 1:]
    x = Xw[:, 0]
    ZtZ_inv = np.linalg.inv(Z.T @ Z)
    x_tilde = x - Z @ (ZtZ_inv @ (Z.T @ x))
    r0_tilde = yw - Z @ (ZtZ_inv @ (Z.T @ yw))
    denom = float(x_tilde @ x_tilde)
    beta_fwl = float((x_tilde @ r0_tilde) / denom)
    assert abs(beta_fwl - beta_did) < 1e-8, f"FWL mismatch {beta_fwl} vs {beta_did}"

    # Per-site sufficient stats for WCB
    xr_g = np.zeros(G, dtype=np.float64)
    xx_g = np.zeros(G, dtype=np.float64)
    for g_idx in range(G):
        m = s_codes == g_idx
        xr_g[g_idx] = float(x_tilde[m] @ r0_tilde[m])
        xx_g[g_idx] = float(x_tilde[m] @ x_tilde[m])

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_boot, G))
    beta_b = (W @ xr_g) / denom
    u_b = W * xr_g[None, :] - beta_b[:, None] * xx_g[None, :]
    se_b = np.sqrt((G / (G - 1.0)) * np.sum(u_b ** 2, axis=1) / (denom ** 2))
    t_b = np.where(se_b > 1e-15, beta_b / se_b, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_b) >= abs(t_obs))) / (n_boot + 1))

    # Exact Fisher RI via per-site residualized post-minus-pre covariate-adjusted site shifts
    # Exact procedure matching exp18: residualize y on (Site*Tag FE + covars + YM FE) under H0?
    # Wait: even cleaner & exact! Residualize y on Site*Tag FE + covars (within-site!), aggregate
    # equal-site monthly adjusted means, and run exact C(G, N1) Fisher RI on the site post-pre diffs!
    # Check: when covars are partialled out via theta_cov, y_adj = y - sum_k theta_cov[k]*covar_k
    # Wait: let's compute exact per-site Tag-FE-demeaned non-strike post vs pre diff of (y - covars @ theta_cov)!
    if covar_cols:
        theta_cov = theta[cov_start:cov_start + len(covar_cols)]
        cov_mat = np.column_stack([sub[c].to_numpy(dtype=np.float64) for c in covar_cols])
        y_adj = y - cov_mat @ theta_cov
    else:
        y_adj = y
    # Demean y_adj within each Site*Tag cell using post weights (matches exact Tag-FE)
    wy_adj_st = np.bincount(st_codes, weights=w * y_adj, minlength=n_st) * inv_w_st
    y_adj_dm = y_adj - wy_adj_st[st_codes]
    non_strike = is_strike == 0.0
    d_site = np.zeros(G, dtype=np.float64)
    for g_idx in range(G):
        m_post = (s_codes == g_idx) & (is_post == 1.0) & non_strike
        m_pre = (s_codes == g_idx) & (is_post == 0.0) & non_strike
        d_site[g_idx] = float(y_adj_dm[m_post].mean() - y_adj_dm[m_pre].mean())

    beta_site_diff = float(d_site[[site_to_idx[s] for s in treated_sites]].mean() -
                           d_site[[site_to_idx[s] for s in sites if s not in treated_sites]].mean())
    N0 = G - N1
    scale = G / (N1 * N0)
    offset = float(d_site.sum()) / N0
    combos = np.fromiter(
        (sum(d_site[i] for i in c) for c in combinations(range(G), N1)),
        dtype=np.float64,
        count=math.comb(G, N1),
    )
    ri_betas = scale * combos - offset
    p_ri_2s = float(np.mean(np.abs(ri_betas) >= abs(beta_site_diff) - 1e-12))

    covar_coefs = {c: round(float(theta[cov_start + i]), 5) for i, c in enumerate(covar_cols)}
    return {
        "beta": round(beta_did, 5),
        "se_cr1": round(se_cr1, 5),
        "t_stat": round(t_obs, 4),
        "p_t": round(p_t, 5),
        "p_wcb": round(p_wcb, 5),
        "beta_site_diff_ri": round(beta_site_diff, 5),
        "p_ri_2s": round(p_ri_2s, 5),
        "n_obs": int(n),
        "n_st_cells": int(n_st),
        "covar_coefs": covar_coefs,
    }


def site_diff_exact_ri_wcb(
    site_vals: Dict[str, float],
    sites: List[str],
    treated_sites: List[str],
    n_boot: int = 4999,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact two-sided Fisher RI + Webb-6 WCB for cross-site treated vs control difference."""
    vals = np.array([site_vals[s] for s in sites], dtype=np.float64)
    tr = np.array([1.0 if s in treated_sites else 0.0 for s in sites], dtype=np.float64)
    G = len(sites)
    N1 = int(tr.sum())
    N0 = G - N1
    mean_tr = float(vals[tr == 1.0].mean())
    mean_ct = float(vals[tr == 0.0].mean())
    diff = mean_tr - mean_ct

    # Exact Fisher RI
    scale = G / (N1 * N0)
    offset = float(vals.sum()) / N0
    combos = np.fromiter(
        (sum(vals[i] for i in c) for c in combinations(range(G), N1)),
        dtype=np.float64,
        count=math.comb(G, N1),
    )
    ri_diffs = scale * combos - offset
    p_ri_2s = float(np.mean(np.abs(ri_diffs) >= abs(diff) - 1e-12))
    p_ri_1s = float(np.mean(ri_diffs >= diff - 1e-12))

    # OLS + HC2/CR1 t-stat and Webb-6 WCB on Y_s = alpha + beta * T_s + e_s
    x_dm = tr - tr.mean()
    y_dm = vals - vals.mean()
    denom = float(x_dm @ x_dm)
    resid = y_dm - diff * x_dm
    u_g = x_dm * resid
    se_cr1 = math.sqrt((G / (G - 1.0)) * float(np.sum(u_g ** 2)) / (denom ** 2))
    t_obs = diff / se_cr1 if se_cr1 > 1e-15 else 0.0
    p_t = float(2.0 * (1.0 - t_dist.cdf(abs(t_obs), df=G - 2)))

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_boot, G))
    xy_g = x_dm * y_dm
    xx_g = x_dm ** 2
    b_boot = (W @ xy_g) / denom
    u_boot = W * xy_g[None, :] - b_boot[:, None] * xx_g[None, :]
    se_boot = np.sqrt((G / (G - 1.0)) * np.sum(u_boot ** 2, axis=1) / (denom ** 2))
    t_boot = np.where(se_boot > 1e-15, b_boot / se_boot, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_boot) >= abs(t_obs))) / (n_boot + 1))

    return {
        "mean_treated": round(mean_tr, 5),
        "mean_control": round(mean_ct, 5),
        "diff": round(diff, 5),
        "se_cr1": round(se_cr1, 5),
        "p_t": round(p_t, 5),
        "p_wcb": round(p_wcb, 5),
        "p_ri_2s": round(p_ri_2s, 5),
        "p_ri_1s_pos": round(p_ri_1s, 5),
        "n_ri": int(len(ri_diffs)),
    }


def hac_mean_diff_test(diffs: np.ndarray, maxlags: int = 3) -> Dict[str, float]:
    """Newey-West HAC one-sample test on monthly metric differences."""
    X = np.ones((len(diffs), 1), dtype=np.float64)
    res = sm.OLS(diffs, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "mean_diff": round(float(res.params[0]), 5),
        "se_hac": round(float(res.bse[0]), 5),
        "t_hac": round(float(res.tvalues[0]), 4),
        "p_hac": round(float(res.pvalues[0]), 5),
    }


def fit_platt(z_cal: np.ndarray, y_cal: np.ndarray, z_test: np.ndarray, min_n: int = 60) -> np.ndarray:
    if len(y_cal) < min_n or len(np.unique(y_cal)) < 2:
        pi_hat = float(np.clip(expit(z_cal).mean(), 1e-4, 1.0 - 1e-4))
        pi_true = float(np.clip(y_cal.mean(), 1e-4, 1.0 - 1e-4))
        return expit(z_test + (logit(pi_true) - logit(pi_hat)))
    lr = LogisticRegression(C=10.0, max_iter=300)
    lr.fit(z_cal.reshape(-1, 1), y_cal)
    return lr.predict_proba(z_test.reshape(-1, 1))[:, 1]


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"
    print("[Exp 19] MANIFEST.sha256 verified OK. Loading 18-site question dataset...")

    df = load_all_18_questions()
    print(f"[Exp 19] Loaded {len(df):,} questions across {df['site'].nunique()} sites.")

    # Compute strictly causal per-user prior post count within site (sorted by ym, post_id)
    df = df.sort_values(["site", "ym", "post_id"]).reset_index(drop=True)
    # Assign unique group key for non-anonymous users
    anon_mask = df["owner_user_id"] <= 0
    uid_key = df["site"].astype(str) + "_" + df["owner_user_id"].astype(str)
    prior_cnt = uid_key.groupby(uid_key).cumcount().to_numpy(dtype=np.int32)
    df["prior_posts_causal"] = np.where(anon_mask.to_numpy(), -1, prior_cnt)
    df["is_novice_causal"] = (df["prior_posts_causal"] == 0).astype(np.int8)

    # Month-of-year cyclic features for ML benchmark
    month_num = df["ym"].str.slice(5, 7).astype(np.int32)
    df["m_sin"] = np.sin(2.0 * math.pi * month_num / 12.0).astype(np.float32)
    df["m_cos"] = np.cos(2.0 * math.pi * month_num / 12.0).astype(np.float32)

    out: Dict[str, object] = {
        "exp_id": "exp19_g18_construct_validity_and_calibration",
        "n_total_posts": int(len(df)),
        "n_sites": int(df["site"].nunique()),
        "stem_sites": ALL_STEM,
        "control_sites": CONTROLS,
    }

    # =========================================================================
    # PART A: CONSTRUCT-VALIDITY DECOMPOSITION (P5)
    # =========================================================================
    print("[Exp 19] Running Part A1: Component-wise monthly TWFE/WCB/RI across G=18...")
    monthly_all = (
        df.groupby(["site", "ym"], as_index=False)
        .agg(
            n_q=("post_id", "size"),
            mean_lw=("log_words", "mean"),
            q25_lw=("log_words", lambda x: float(np.quantile(x, 0.25))),
            has_code=("has_code", "mean"),
            has_latex=("has_latex", "mean"),
            has_attempt=("has_attempt", "mean"),
            n_tags=("n_tags", "mean"),
        )
    )

    tiers = {
        "G18_full": (ALL_18, ALL_STEM),
        "G17_nostats": ([s for s in ALL_18 if s != "stats"], [s for s in ALL_STEM if s != "stats"]),
        "G17_nonmath": ([s for s in ALL_18 if s != "math"], [s for s in ALL_STEM if s != "math"]),
        "G14_base": (BASE_STEM + CONTROLS, BASE_STEM),
    }

    part_a1 = {}
    for outcome in ["has_code", "has_latex", "has_attempt", "n_tags"]:
        part_a1[outcome] = {}
        for tname, (s_list, tr_list) in tiers.items():
            res = exact_panel_twfe_wcb_ri(monthly_all, outcome, s_list, tr_list, "2022-12", "2024-02", True)
            if tname == "G18_full":
                res["plac_2020_12"] = exact_panel_twfe_wcb_ri(monthly_all, outcome, s_list, tr_list, "2020-12", "2022-11", False)
                res["plac_2021_12"] = exact_panel_twfe_wcb_ri(monthly_all, outcome, s_list, tr_list, "2021-12", "2022-11", False)
            part_a1[outcome][tname] = res
    out["part_a1_component_dids"] = part_a1

    print("[Exp 19] Running Part A2: Pure Prose Subsets (has_code==0 & has_latex==0; has_code==0)...")
    part_a2 = {}
    for sub_name, mask in [
        ("prose_only_no_code_no_latex", (df["has_code"] == 0) & (df["has_latex"] == 0)),
        ("no_code_only", (df["has_code"] == 0)),
    ]:
        sub_df = df[mask]
        min_cell = int(sub_df.groupby(["site", "ym"]).size().min())
        n_sub = int(len(sub_df))
        share_by_group = {
            "stem_share": round(float(mask[df["treated"] == 1].mean()), 4),
            "ctrl_share": round(float(mask[df["treated"] == 0].mean()), 4),
            "math_share": round(float(mask[df["site"] == "math"].mean()), 4),
            "min_site_month_n": min_cell,
            "n_posts": n_sub,
        }
        m_sub = (
            sub_df.groupby(["site", "ym"], as_index=False)
            .agg(
                mean_lw=("log_words", "mean"),
                q25_lw=("log_words", lambda x: float(np.quantile(x, 0.25))),
                q50_lw=("log_words", lambda x: float(np.quantile(x, 0.50))),
                q90_lw=("log_words", lambda x: float(np.quantile(x, 0.90))),
            )
        )
        res_sub = {"sample_audit": share_by_group}
        for ycol in ["mean_lw", "q25_lw", "q50_lw", "q90_lw"]:
            res_sub[ycol] = {}
            for tname, (s_list, tr_list) in tiers.items():
                r = exact_panel_twfe_wcb_ri(m_sub, ycol, s_list, tr_list, "2022-12", "2024-02", True)
                if tname == "G18_full":
                    r["plac_2020_12"] = exact_panel_twfe_wcb_ri(m_sub, ycol, s_list, tr_list, "2020-12", "2022-11", False)
                    r["plac_2021_12"] = exact_panel_twfe_wcb_ri(m_sub, ycol, s_list, tr_list, "2021-12", "2022-11", False)
                res_sub[ycol][tname] = r
        part_a2[sub_name] = res_sub
    out["part_a2_pure_prose_subsets"] = part_a2

    print("[Exp 19] Running Part A3: Conditional Equal-Site Top-100 Tag-FE on log_words (G=18)...")
    part_a3 = {}
    specs = {
        "M_base_no_covars": [],
        "M_ctrl_struct": ["has_code", "has_latex", "n_tags"],
        "M_ctrl_full": ["has_code", "has_latex", "n_tags", "has_attempt", "has_hw_tag", "has_hw_cue"],
    }
    for sp_name, covs in specs.items():
        r_g18 = equal_site_tag_fe_with_covariates(df, ALL_18, ALL_STEM, "log_words", covs, "2022-12", "2024-02")
        r_p20 = equal_site_tag_fe_with_covariates(df, ALL_18, ALL_STEM, "log_words", covs, "2020-12", "2022-11")
        r_p21 = equal_site_tag_fe_with_covariates(df, ALL_18, ALL_STEM, "log_words", covs, "2021-12", "2022-11")
        r_ns = equal_site_tag_fe_with_covariates(
            df, [s for s in ALL_18 if s != "stats"], [s for s in ALL_STEM if s != "stats"],
            "log_words", covs, "2022-12", "2024-02"
        )
        part_a3[sp_name] = {
            "G18_full": r_g18,
            "G18_plac_2020_12": r_p20,
            "G18_plac_2021_12": r_p21,
            "G17_nostats": r_ns,
        }
    base_b = part_a3["M_base_no_covars"]["G18_full"]["beta"]
    struct_b = part_a3["M_ctrl_struct"]["G18_full"]["beta"]
    full_b = part_a3["M_ctrl_full"]["G18_full"]["beta"]
    part_a3["retention_summary"] = {
        "pct_retained_after_struct": round(100.0 * struct_b / base_b, 2),
        "pct_retained_after_full_controls": round(100.0 * full_b / base_b, 2),
    }
    out["part_a3_conditional_eq_tagfe"] = part_a3

    # =========================================================================
    # PART B1: SITE-LEVEL CAUSAL CALIBRATION DRIFT AUDIT ACROSS G=18 (P6)
    # =========================================================================
    print("[Exp 19] Running Part B1: Per-Site Pre-AI Calibration Drift Audit across all G=18 sites...")
    feat_cols = [
        "log_words", "has_code", "has_latex", "n_tags",
        "has_hw_tag", "has_hw_cue", "has_attempt", "prior_posts_causal",
        "m_sin", "m_cos",
    ]
    per_site_drift = {}
    for s in ALL_18:
        sdf = df[df["site"] == s]
        tr_df = sdf[sdf["ym"] <= "2021-11"]
        pre_df = sdf[(sdf["ym"] >= "2021-12") & (sdf["ym"] <= "2022-11")]
        post_df = sdf[(sdf["ym"] >= "2022-12") & (sdf["ym"] <= "2024-02")]

        clf = HistGradientBoostingClassifier(
            max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=40, random_state=42
        )
        clf.fit(tr_df[feat_cols].to_numpy(dtype=np.float32), tr_df["answered_14d"].to_numpy(dtype=np.int8))

        p_pre = np.clip(clf.predict_proba(pre_df[feat_cols].to_numpy(dtype=np.float32))[:, 1], 1e-6, 1.0 - 1e-6)
        y_pre = pre_df["answered_14d"].to_numpy(dtype=np.int8)
        p_post = np.clip(clf.predict_proba(post_df[feat_cols].to_numpy(dtype=np.float32))[:, 1], 1e-6, 1.0 - 1e-6)
        y_post = post_df["answered_14d"].to_numpy(dtype=np.int8)

        ece_pre = float(compute_ece(y_pre, p_pre))
        ece_post = float(compute_ece(y_post, p_post))
        bias_pre = float(p_pre.mean() - y_pre.mean())
        bias_post = float(p_post.mean() - y_post.mean())
        brier_pre = float(brier_score_loss(y_pre, p_pre))
        brier_post = float(brier_score_loss(y_post, p_post))
        auc_pre = float(roc_auc_score(y_pre, p_pre))
        auc_post = float(roc_auc_score(y_post, p_post))
        ans_pre = float(y_pre.mean())
        ans_post = float(y_post.mean())

        per_site_drift[s] = {
            "treated": int(s in ALL_STEM),
            "n_train": int(len(tr_df)),
            "n_pre": int(len(pre_df)),
            "n_post": int(len(post_df)),
            "ece_pre": round(ece_pre, 5),
            "ece_post": round(ece_post, 5),
            "delta_ece": round(ece_post - ece_pre, 5),
            "bias_pre": round(bias_pre, 5),
            "bias_post": round(bias_post, 5),
            "delta_bias": round(bias_post - bias_pre, 5),
            "brier_pre": round(brier_pre, 5),
            "brier_post": round(brier_post, 5),
            "delta_brier": round(brier_post - brier_pre, 5),
            "auc_pre": round(auc_pre, 5),
            "auc_post": round(auc_post, 5),
            "delta_auc": round(auc_post - auc_pre, 5),
            "ans_pre": round(ans_pre, 5),
            "ans_post": round(ans_post, 5),
            "delta_ans": round(ans_post - ans_pre, 5),
        }

    drift_ri_tests = {}
    for metric in ["delta_ece", "delta_bias", "delta_brier", "delta_auc", "delta_ans"]:
        svals = {s: per_site_drift[s][metric] for s in ALL_18}
        drift_ri_tests[metric] = {}
        for tname, (s_list, tr_list) in tiers.items():
            drift_ri_tests[metric][tname] = site_diff_exact_ri_wcb(svals, s_list, tr_list)

    out["part_b1_site_calibration_drift_g18"] = {
        "per_site": per_site_drift,
        "exact_ri_tests": drift_ri_tests,
    }

    # =========================================================================
    # PART B2: EXPANDED 8-STEM ONLINE RECALIBRATION BENCHMARK (1.06M POSTS)
    # =========================================================================
    print("[Exp 19] Running Part B2: Expanded 8-STEM Strictly-Embargoed Online Recalibration Benchmark...")
    all_yms = sorted(df["ym"].unique().tolist())
    ym_to_idx = {m: i for i, m in enumerate(all_yms)}
    test_yms = [m for m in all_yms if m >= "2022-12"]  # 15 post-AI months: 2022-12..2024-02

    methods = ["M0_static", "M4_platt3m", "M5_ewma1m", "M6_qtr_retrain24m", "M7_mon_retrain6m"]
    per_site_recal = {}
    all_preds_records = []

    for s in ALL_STEM:
        sdf = df[df["site"] == s].copy()
        sdf["ym_idx"] = sdf["ym"].map(ym_to_idx).astype(np.int32)
        X_all = sdf[feat_cols].to_numpy(dtype=np.float32)
        y_all = sdf["answered_14d"].to_numpy(dtype=np.int8)
        ym_idx_all = sdf["ym_idx"].to_numpy()
        nov_all = sdf["is_novice_causal"].to_numpy(dtype=np.int8)

        # Static Pre-AI model M0: trained strictly on <= 2022-10 (1-full-month embargo before 2022-12)
        pre_cut = ym_to_idx["2022-10"]
        tr0_mask = ym_idx_all <= pre_cut
        clf0 = HistGradientBoostingClassifier(
            max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=40, random_state=42
        )
        clf0.fit(X_all[tr0_mask], y_all[tr0_mask])
        p0_all = np.clip(clf0.predict_proba(X_all)[:, 1], 1e-6, 1.0 - 1e-6)
        z0_all = logit(p0_all)

        # Predict month by month for 2022-12..2024-02 under strict 1-full-month embargo (<= m_idx - 2)
        test_mask = ym_idx_all >= ym_to_idx["2022-12"]
        n_test = int(test_mask.sum())
        test_indices = np.where(test_mask)[0]
        preds = {m: np.empty(n_test, dtype=np.float64) for m in methods}
        test_pos = {idx: pos for pos, idx in enumerate(test_indices)}

        clf_qtr = None
        for step_i, m_str in enumerate(test_yms):
            m_idx = ym_to_idx[m_str]
            emb_max = m_idx - 2  # STRICT >= 28-day embargo!
            cur_idx = np.where(ym_idx_all == m_idx)[0]
            pos_arr = np.array([test_pos[i] for i in cur_idx], dtype=np.int64)

            # M0: Static
            preds["M0_static"][pos_arr] = p0_all[cur_idx]

            # M4: Online Per-Site Platt on trailing 3 matured months [emb_max-2 .. emb_max]
            cal4_mask = (ym_idx_all >= emb_max - 2) & (ym_idx_all <= emb_max)
            preds["M4_platt3m"][pos_arr] = fit_platt(z0_all[cal4_mask], y_all[cal4_mask], z0_all[cur_idx])

            # M5: Online Per-Site EWMA Prior-Odds Shift (1-month half-life over trailing 12 matured months)
            cal5_mask = (ym_idx_all >= emb_max - 11) & (ym_idx_all <= emb_max)
            age_m = (emb_max - ym_idx_all[cal5_mask]).astype(np.float64)
            w_ewma = np.power(0.5, age_m / 1.0)
            pi_hat = float(np.clip(np.average(p0_all[cal5_mask], weights=w_ewma), 1e-4, 1.0 - 1e-4))
            pi_true = float(np.clip(np.average(y_all[cal5_mask], weights=w_ewma), 1e-4, 1.0 - 1e-4))
            preds["M5_ewma1m"][pos_arr] = expit(z0_all[cur_idx] + (logit(pi_true) - logit(pi_hat)))

            # M6: Quarterly Full Per-Site Retrain (every 3 months: step 0, 3, 6, 9, 12; trailing 24 matured months)
            if step_i % 3 == 0 or clf_qtr is None:
                tr6_mask = (ym_idx_all >= emb_max - 23) & (ym_idx_all <= emb_max)
                clf_qtr = HistGradientBoostingClassifier(
                    max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=40, random_state=42
                )
                clf_qtr.fit(X_all[tr6_mask], y_all[tr6_mask])
            preds["M6_qtr_retrain24m"][pos_arr] = np.clip(clf_qtr.predict_proba(X_all[cur_idx])[:, 1], 1e-6, 1.0 - 1e-6)

            # M7: Monthly Full Per-Site Retrain (trailing 6 matured months)
            tr7_mask = (ym_idx_all >= emb_max - 5) & (ym_idx_all <= emb_max)
            clf_mon = HistGradientBoostingClassifier(
                max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=40, random_state=42
            )
            clf_mon.fit(X_all[tr7_mask], y_all[tr7_mask])
            preds["M7_mon_retrain6m"][pos_arr] = np.clip(clf_mon.predict_proba(X_all[cur_idx])[:, 1], 1e-6, 1.0 - 1e-6)

        y_te = y_all[test_indices]
        nov_te = nov_all[test_indices] == 1
        ym_te = sdf["ym"].to_numpy()[test_indices]

        site_res = {"n_test": int(n_test), "n_novice": int(nov_te.sum())}
        for m in methods:
            pm = preds[m]
            site_res[m] = {
                "ece": round(float(compute_ece(y_te, pm)), 5),
                "brier": round(float(brier_score_loss(y_te, pm)), 5),
                "log_loss": round(float(log_loss(y_te, pm)), 5),
                "auc": round(float(roc_auc_score(y_te, pm)), 5),
                "signed_bias": round(float(pm.mean() - y_te.mean()), 5),
                "novice_ece": round(float(compute_ece(y_te[nov_te], pm[nov_te])), 5) if nov_te.sum() >= 30 else None,
            }
        per_site_recal[s] = site_res

        # Save compact monthly-site evaluation metrics for HAC tests & micro aggregation
        rec_df = pd.DataFrame({
            "site": s,
            "ym": ym_te,
            "y": y_te,
            "novice": nov_te.astype(np.int8),
            **{m: preds[m].astype(np.float32) for m in methods},
        })
        all_preds_records.append(rec_df)
        print(f"  [B2] {s:12s} n={n_test:6d} | ECE: M0={site_res['M0_static']['ece']:.4f} -> M4={site_res['M4_platt3m']['ece']:.4f}, M5={site_res['M5_ewma1m']['ece']:.4f}, M6={site_res['M6_qtr_retrain24m']['ece']:.4f}, M7={site_res['M7_mon_retrain6m']['ece']:.4f}")

    full_pred_df = pd.concat(all_preds_records, ignore_index=True)

    # Equal-site macro averages across 8 STEM sites & post-weighted micro averages
    macro_8stem = {}
    micro_8stem = {}
    y_micro = full_pred_df["y"].to_numpy(dtype=np.int8)
    nov_micro = full_pred_df["novice"].to_numpy() == 1
    for m in methods:
        macro_8stem[m] = {
            "ece": round(float(np.mean([per_site_recal[s][m]["ece"] for s in ALL_STEM])), 5),
            "brier": round(float(np.mean([per_site_recal[s][m]["brier"] for s in ALL_STEM])), 5),
            "auc": round(float(np.mean([per_site_recal[s][m]["auc"] for s in ALL_STEM])), 5),
            "signed_bias": round(float(np.mean([per_site_recal[s][m]["signed_bias"] for s in ALL_STEM])), 5),
            "novice_ece": round(float(np.mean([per_site_recal[s][m]["novice_ece"] for s in ALL_STEM])), 5),
        }
        pm = full_pred_df[m].to_numpy(dtype=np.float64)
        micro_8stem[m] = {
            "ece": round(float(compute_ece(y_micro, pm)), 5),
            "brier": round(float(brier_score_loss(y_micro, pm)), 5),
            "auc": round(float(roc_auc_score(y_micro, pm)), 5),
            "signed_bias": round(float(pm.mean() - y_micro.mean()), 5),
            "novice_ece": round(float(compute_ece(y_micro[nov_micro], pm[nov_micro])), 5),
        }

    # Monthly Equal-Site Macro HAC tests (15 months: 2022-12..2024-02)
    monthly_macro = {m: {"ece": [], "brier": [], "auc": []} for m in methods}
    for ym_val in test_yms:
        sub_m = full_pred_df[full_pred_df["ym"] == ym_val]
        for m in methods:
            s_eces, s_briers, s_aucs = [], [], []
            for s in ALL_STEM:
                ss = sub_m[sub_m["site"] == s]
                ys = ss["y"].to_numpy(dtype=np.int8)
                ps = ss[m].to_numpy(dtype=np.float64)
                s_eces.append(float(compute_ece(ys, ps)))
                s_briers.append(float(brier_score_loss(ys, ps)))
                if len(np.unique(ys)) > 1:
                    s_aucs.append(float(roc_auc_score(ys, ps)))
            monthly_macro[m]["ece"].append(float(np.mean(s_eces)))
            monthly_macro[m]["brier"].append(float(np.mean(s_briers)))
            monthly_macro[m]["auc"].append(float(np.mean(s_aucs)))

    hac_comparisons = {}
    for pair_name, ma, mb in [
        ("M4_vs_M0", "M4_platt3m", "M0_static"),
        ("M5_vs_M0", "M5_ewma1m", "M0_static"),
        ("M4_vs_M6", "M4_platt3m", "M6_qtr_retrain24m"),
        ("M4_vs_M7", "M4_platt3m", "M7_mon_retrain6m"),
        ("M5_vs_M7", "M5_ewma1m", "M7_mon_retrain6m"),
    ]:
        hac_comparisons[pair_name] = {
            metric: hac_mean_diff_test(
                np.array(monthly_macro[ma][metric]) - np.array(monthly_macro[mb][metric]),
                maxlags=3,
            )
            for metric in ["ece", "brier", "auc"]
        }

    out["part_b2_8stem_online_recalibration"] = {
        "n_test_posts_8stem": int(len(full_pred_df)),
        "macro_8stem": macro_8stem,
        "micro_8stem": micro_8stem,
        "macro_ece_reduction_pct": {
            "M4_vs_M0": round(100.0 * (1.0 - macro_8stem["M4_platt3m"]["ece"] / macro_8stem["M0_static"]["ece"]), 2),
            "M5_vs_M0": round(100.0 * (1.0 - macro_8stem["M5_ewma1m"]["ece"] / macro_8stem["M0_static"]["ece"]), 2),
        },
        "monthly_macro_hac_tests": hac_comparisons,
        "per_site": per_site_recal,
    }

    elapsed = round(time.time() - t0, 2)
    out["elapsed_sec"] = elapsed
    out_path = ROOT / "experiments" / "exp19_g18_construct_validity_and_calibration_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Exp 19] Saved {out_path} in {elapsed:.1f}s")

    # Compact console summary
    print("\n=== PART A1: Component DiDs (G=18 Full) ===")
    for k, v in part_a1.items():
        r = v["G18_full"]
        print(f"  {k:12s}: beta={r['beta']:+.5f}, p_wcb={r['p_wcb']:.4f}, p_ri={r['p_ri_2s']:.4f} | P20={r['plac_2020_12']['p_ri_2s']:.3f}, P21={r['plac_2021_12']['p_ri_2s']:.3f}")

    print("\n=== PART A2: Pure Prose (No Code & No LaTeX) ===")
    for ycol in ["mean_lw", "q25_lw", "q50_lw", "q90_lw"]:
        r = part_a2["prose_only_no_code_no_latex"][ycol]["G18_full"]
        r_ns = part_a2["prose_only_no_code_no_latex"][ycol]["G17_nostats"]
        print(f"  {ycol:8s} G18: beta={r['beta']:+.5f}, p_wcb={r['p_wcb']:.4f}, p_ri={r['p_ri_2s']:.4f} (P20={r['plac_2020_12']['p_ri_2s']:.3f}, P21={r['plac_2021_12']['p_ri_2s']:.3f}) | NoStats p_ri={r_ns['p_ri_2s']:.4f}")

    print("\n=== PART A3: Conditional Equal-Site Top-100 Tag-FE (G=18) ===")
    for sp in specs:
        r = part_a3[sp]["G18_full"]
        p20 = part_a3[sp]["G18_plac_2020_12"]["p_ri_2s"]
        p21 = part_a3[sp]["G18_plac_2021_12"]["p_ri_2s"]
        print(f"  {sp:18s}: beta={r['beta']:+.5f}, p_t={r['p_t']:.4f}, p_wcb={r['p_wcb']:.4f}, p_ri={r['p_ri_2s']:.4f} | P20={p20:.3f}, P21={p21:.3f}")
    print("  Retention:", part_a3["retention_summary"])

    print("\n=== PART B1: Site-Level Calibration Drift Exact RI (G=18) ===")
    for m in ["delta_ece", "delta_bias", "delta_brier", "delta_auc", "delta_ans"]:
        r = drift_ri_tests[m]["G18_full"]
        print(f"  {m:12s}: STEM={r['mean_treated']:+.4f} vs CTRL={r['mean_control']:+.4f}, diff={r['diff']:+.4f}, p_wcb={r['p_wcb']:.4f}, p_ri_2s={r['p_ri_2s']:.4f}")

    print("\n=== PART B2: 8-STEM Macro Online Recalibration ===")
    for m in methods:
        s = macro_8stem[m]
        print(f"  {m:18s}: ECE={s['ece']:.4f}, Brier={s['brier']:.4f}, AUC={s['auc']:.4f}, Bias={s['signed_bias']:+.4f}, NovECE={s['novice_ece']:.4f}")


if __name__ == "__main__":
    main()
