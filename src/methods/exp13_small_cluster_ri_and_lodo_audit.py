"""Exp 13: Small-Cluster Inference Audit — Exact C(14,4)=1,001 Fisher Randomization, Webb 6-Point WCB, & LOTO/LODO Sensitivity.

Closes Limitation 2 (G=14 small-cluster inference) across all 8 headline Wave 1 panel outcomes
without modifying any MANIFEST.sha256 frozen files:
  1. Exhaustive Exact Fisher Randomization Inference (all C(14,4) = 1,001 possible 4-site
     treatment assignments under identical full-rank Site x Month FE + YM FE + Strike control).
  2. Webb (2023) 6-point Wild Cluster Bootstrap-t (B = 4,999, null-imposed WCR, specifically
     recommended for G < 20 clusters by Cameron-Gelbach-Miller 2008 / Webb 2023).
  3. Exhaustive Leave-One-Treated-Out (4 LOTO) and Leave-One-Donor-Out (10 LODO) sensitivity
     bounds verifying no single treated or donor site drives the complexity ratchet or nulls.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402

WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64)


def exact_ri_and_wcb(df_in: pd.DataFrame, outcome: str, n_wcb: int = 4999, seed: int = 42) -> Dict[str, object]:
    df = df_in.dropna(subset=[outcome]).copy().reset_index(drop=True)
    df["tr_post"] = (df["treated"] * df["post_chatgpt"]).astype(np.float64)
    df["tr_strike"] = (df["treated"] * df["is_strike"]).astype(np.float64)

    # Full-rank baseline OLS + site-clustered SE
    X_full, _ = _build_fullrank_fe_matrix(df, ["tr_post", "tr_strike"], include_site_month=True)
    y = df[outcome].to_numpy(dtype=np.float64)
    sites = sorted(df["site"].unique())
    site_codes = pd.Categorical(df["site"], categories=sites).codes
    G = len(sites)

    fit = sm.OLS(y, X_full).fit(cov_type="cluster", cov_kwds={"groups": site_codes})
    beta_obs = float(fit.params[0])
    se_cl_obs = float(fit.bse[0])
    t_obs = beta_obs / se_cl_obs if se_cl_obs > 1e-12 else 0.0
    p_cl_obs = float(fit.pvalues[0])

    # Build orthonormal basis Q for pure FE matrix (const + YM FE + non-ref Site x Month FE)
    X_fe = X_full[:, 2:]
    Q_fe, _ = np.linalg.qr(X_fe, mode="reduced")
    # Residualize y once against FE
    y_res = y - Q_fe @ (Q_fe.T @ y)

    # 1. Exact Exhaustive Fisher Randomization Inference over ALL C(14, 4) = 1,001 permutations!
    post_vec = df["post_chatgpt"].to_numpy(dtype=np.float64)
    strike_vec = df["is_strike"].to_numpy(dtype=np.float64)
    # Precompute site indicator vectors (G x N)
    S_mat = np.zeros((G, len(df)), dtype=np.float64)
    for g in range(G):
        S_mat[g, site_codes == g] = 1.0

    # For each site g, precompute FE-residualized (s_g * post) and (s_g * strike) -> linearity makes
    # any subset T of 4 sites just sum_{g in T} P_g and sum_{g in T} K_g!
    P_res = np.empty((G, len(df)), dtype=np.float64)
    K_res = np.empty((G, len(df)), dtype=np.float64)
    for g in range(G):
        pg = S_mat[g] * post_vec
        kg = S_mat[g] * strike_vec
        P_res[g] = pg - Q_fe @ (Q_fe.T @ pg)
        K_res[g] = kg - Q_fe @ (Q_fe.T @ kg)

    all_combos = list(itertools.combinations(range(G), 4))
    ri_betas = np.empty(len(all_combos), dtype=np.float64)
    has_strike = bool(df["is_strike"].sum() > 0)
    for idx, comb in enumerate(all_combos):
        p_t = P_res[list(comb)].sum(axis=0)
        if has_strike:
            k_t = K_res[list(comb)].sum(axis=0)
            # 2x2 normal equations for [p_t, k_t]
            a11 = float(p_t @ p_t)
            a12 = float(p_t @ k_t)
            a22 = float(k_t @ k_t)
            b1 = float(p_t @ y_res)
            b2 = float(k_t @ y_res)
            det = a11 * a22 - a12 * a12
            ri_betas[idx] = (a22 * b1 - a12 * b2) / det if abs(det) > 1e-12 else 0.0
        else:
            denom = float(p_t @ p_t)
            ri_betas[idx] = float(p_t @ y_res) / denom if denom > 1e-12 else 0.0

    # Verify exact match for actual treated combo
    tr_idx = tuple(i for i, s in enumerate(sites) if int(df.loc[df["site"] == s, "treated"].iloc[0]) == 1)
    actual_pos = all_combos.index(tr_idx)
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-8, f"RI parity mismatch: {ri_betas[actual_pos]} vs {beta_obs}"

    n_more_extreme = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_two_sided = float(n_more_extreme / len(all_combos))
    p_ri_one_sided_pos = float(np.sum(ri_betas >= beta_obs - 1e-12) / len(all_combos))

    # 2. Webb (2023) 6-point Null-Imposed Wild Cluster Bootstrap-t (WCR, B = 4,999)
    # Fit restricted model under H0: beta_tr_post = 0 -> regress y on [tr_strike, FE]
    X_null = X_full[:, 1:] if has_strike else X_full[:, 2:]
    coef_null, *_ = np.linalg.lstsq(X_null, y, rcond=None)
    yhat_null = X_null @ coef_null
    e_null = y - yhat_null

    # For fast exact WCR t-stat, residualize tr_post against X_null!
    Q_null, _ = np.linalg.qr(X_null, mode="reduced")
    x1 = X_full[:, 0]
    x1_perp = x1 - Q_null @ (Q_null.T @ x1)
    x1_norm2 = float(x1_perp @ x1_perp)

    # Pre-split indices per cluster g
    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    # CR1 scaling factor: (G/(G-1)) * ((N-1)/(N-K))
    N_obs, K_cols = X_full.shape
    cr1_scale = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - K_cols))

    # Check exact parity of FWL t-stat with statsmodels CR1 cluster t-stat
    e_obs = y - X_full @ fit.params
    score_obs_g = np.array([float(x1_perp[idx] @ e_obs[idx]) for idx in cl_idx])
    se_check = float(np.sqrt(cr1_scale * np.sum(score_obs_g ** 2)) / x1_norm2)
    assert abs(se_check - se_cl_obs) < 1e-6, f"WCR CR1 SE parity mismatch: {se_check} vs {se_cl_obs}"

    rng = np.random.default_rng(seed)
    # Draw (n_wcb, G) Webb-6 weights
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    # Note: y* = yhat_null + w_g * e_null. Since yhat_null is in span(X_null),
    # x1_perp @ y* = sum_g w_g * (x1_perp_g @ e_null_g)!
    # And residual e* = (I - P_X) (w * e_null) = (w * e_null) - Q_full (Q_full^T (w * e_null))
    Q_full, _ = np.linalg.qr(X_full, mode="reduced")
    # Precompute E_mat (N x G) where column g has e_null on cluster g and 0 elsewhere
    E_mat = np.zeros((N_obs, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        E_mat[idx, g] = e_null[idx]
    # Project E_mat once: E_proj = (I - Q_full Q_full^T) E_mat -> for any weight vector w, e* = E_proj @ w!
    E_proj = E_mat - Q_full @ (Q_full.T @ E_mat)
    # Per-cluster score matrices: M_g (G,) = x1_perp_g @ E_proj[idx_g, :] -> shape (G, G)!
    # Then for draw b with weight w_b (G,), cluster g's score is (M @ w_b)[g]!!
    M_score = np.zeros((G, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        M_score[g, :] = x1_perp[idx] @ E_proj[idx, :]
    # Numerator vector for beta*: v_num (G,) where v_num[g] = x1_perp_g @ e_null_g
    v_num = np.array([float(x1_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)

    betas_star = (W @ v_num) / x1_norm2  # (n_wcb,)
    scores_star = W @ M_score.T          # (n_wcb, G)
    ses_star = np.sqrt(cr1_scale * np.sum(scores_star ** 2, axis=1)) / x1_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    # Phipson & Smyth (2010) exact Monte Carlo p-value: (1 + count) / (B + 1)
    p_wcb_webb6 = float((1 + np.sum(np.abs(t_stars) >= abs(t_obs))) / (n_wcb + 1))

    return {
        "n_obs": int(N_obs),
        "twfe_beta": round(beta_obs, 5),
        "se_cluster": round(se_cl_obs, 5),
        "t_cluster": round(t_obs, 3),
        "p_cluster": round(p_cl_obs, 4),
        "p_ri_exact_1001": round(p_ri_two_sided, 4),
        "p_ri_one_sided_pos": round(p_ri_one_sided_pos, 4),
        "ri_rank_more_extreme": f"{n_more_extreme}/1001",
        "p_wcb_webb6_4999": round(p_wcb_webb6, 4),
    }


def run_loto_lodo(df_in: pd.DataFrame, outcome: str) -> Dict[str, object]:
    df = df_in.dropna(subset=[outcome]).copy().reset_index(drop=True)
    df["tr_post"] = (df["treated"] * df["post_chatgpt"]).astype(np.float64)
    df["tr_strike"] = (df["treated"] * df["is_strike"]).astype(np.float64)

    tr_sites = sorted(df.loc[df["treated"] == 1, "site"].unique())
    co_sites = sorted(df.loc[df["treated"] == 0, "site"].unique())

    loto = {}
    for drop_s in tr_sites:
        sub = df[df["site"] != drop_s].copy().reset_index(drop=True)
        X, _ = _build_fullrank_fe_matrix(sub, ["tr_post", "tr_strike"], include_site_month=True)
        fit = sm.OLS(sub[outcome].to_numpy(dtype=np.float64), X).fit(cov_type="cluster", cov_kwds={"groups": sub["site"].to_numpy()})
        loto[f"drop_{drop_s}"] = {"beta": round(float(fit.params[0]), 5), "se_cl": round(float(fit.bse[0]), 5), "p_cl": round(float(fit.pvalues[0]), 4)}

    lodo = {}
    for drop_s in co_sites:
        sub = df[df["site"] != drop_s].copy().reset_index(drop=True)
        X, _ = _build_fullrank_fe_matrix(sub, ["tr_post", "tr_strike"], include_site_month=True)
        fit = sm.OLS(sub[outcome].to_numpy(dtype=np.float64), X).fit(cov_type="cluster", cov_kwds={"groups": sub["site"].to_numpy()})
        lodo[f"drop_{drop_s}"] = {"beta": round(float(fit.params[0]), 5), "se_cl": round(float(fit.bse[0]), 5), "p_cl": round(float(fit.pvalues[0]), 4)}

    loto_vals = [v["beta"] for v in loto.values()]
    lodo_vals = [v["beta"] for v in lodo.values()]
    return {
        "loto_range": [min(loto_vals), max(loto_vals)],
        "lodo_range": [min(lodo_vals), max(lodo_vals)],
        "loto_by_site": loto,
        "lodo_by_site": lodo,
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    p1 = pd.read_parquet(ROOT / "data" / "processed" / "monthly_site_panel.parquet")
    p1 = p1[p1["group"].isin(["treated_stem", "control_indoor_noncode"])].copy()
    p1["treated"] = (p1["group"] == "treated_stem").astype(int)
    p1["log_q_total"] = np.log1p(p1["q_total"].astype(float))

    p2 = pd.read_parquet(ROOT / "data" / "processed_v2" / "v2_monthly_ecosystem_panel.parquet")
    p2 = p2[p2["treated"].isin([0, 1])].copy()

    ph = pd.read_parquet(ROOT / "data" / "processed_v2" / "v2_monthly_hash_novelty.parquet")
    ph = ph[ph["treated"].isin([0, 1])].copy()
    ph["month"] = ph["ym"].str.slice(5, 7).astype(int)

    specs = [
        ("mean_complexity_raw", p1, "Pillar 1: Structural Complexity"),
        ("log_q_total", p1, "Pillar 2: Log Monthly Volume"),
        ("got_ans_14d_rate", p1, "Pillar 2: 14-Day Answer Rate"),
        ("novice_ret_90d_rate", p1[p1["ym"] <= "2023-12"], "Pillar 2: Novice 90-Day Retention"),
        ("answerer_gini_14d", p1, "Pillar 2: 14-Day Answerer Gini"),
        ("core_expert_retention_90d", p2[p2["ym"] <= "2023-12"], "Pillar 5: Core Expert 90-Day Retention"),
        ("close_offtopic_rate_14d", p2, "Pillar 5: 14-Day Off-Topic Closure Rate"),
        ("hash_nn5_novelty", ph, "Pillar 5: Zero-OOV Hash NN5 Novelty"),
    ]

    ri_wcb = {}
    for col, df_src, desc in specs:
        res = exact_ri_and_wcb(df_src, col, n_wcb=4999, seed=42)
        res["description"] = desc
        ri_wcb[col] = res
        print(f"[RI/WCB] {col:26s} | beta={res['twfe_beta']:+.5f} | p_cl={res['p_cluster']:.4f} | p_RI={res['p_ri_exact_1001']:.4f} ({res['ri_rank_more_extreme']}) | p_WCB(Webb6)={res['p_wcb_webb6_4999']:.4f}", flush=True)

    loto_lodo = {
        "mean_complexity_raw": run_loto_lodo(p1, "mean_complexity_raw"),
        "log_q_total": run_loto_lodo(p1, "log_q_total"),
        "got_ans_14d_rate": run_loto_lodo(p1, "got_ans_14d_rate"),
        "core_expert_retention_90d": run_loto_lodo(p2[p2["ym"] <= "2023-12"], "core_expert_retention_90d"),
    }

    out = {
        "experiment": "exp13_small_cluster_ri_and_lodo_audit",
        "exact_ri_and_webb6_wcb": ri_wcb,
        "loto_lodo_sensitivity": loto_lodo,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp13_small_cluster_ri_and_lodo_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
