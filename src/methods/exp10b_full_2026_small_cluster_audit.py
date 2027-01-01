"""Exp 10B: Full Small-Cluster Inference & Sensitivity Audit for Expanded 2018-2026 API Panel.

Works cleanly on any complete coverage level (G=11 interim or G=14+3 full 799/799) without
touching MANIFEST.sha256 frozen files. Upgrades Exp 10 to full paper-standard rigor:
  1. Exact exhaustive C(G, N_tr) Fisher Randomization Inference (p_RI, 2-sided & 1-sided)
     with exact parity assertion against full-rank TWFE.
  2. Null-imposed Webb (2023) 6-point Wild Cluster Bootstrap-t (B=4,999, Phipson-Smyth p_WCB)
     + conservative t_{G-1} site-clustered p-values (zero statsmodels covariance warnings).
  3. Roomba deletion-slope bounds across all 3 seam scalings (Raw, Mean-Ratio, End-Ratio)
     with Webb-6 WCB and exact Fisher RI.
  4. Exhaustive Leave-One-Treated-Out (LOTO), Leave-One-Donor-Out (LODO), and stats-excluded
     sensitivity bounds on Wave 2 & Wave 2b (2026).
  5. Strictly valid Arkhangelsky Alg-4 SDID (exact C(N_co, N_tr) combos) across W1/W2/W2a/W2b.
  6. Pre-period deseasonalized quarterly Event-Study (2019Q1..2026Q4) + Companion educator summary.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402
from exp06_corrected_sdid_and_heterogeneity import fit_sdid_alg4_exact  # noqa: E402

WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64)


def build_stitched_panel(cache_path: Path) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, object], Dict[str, object]]:
    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    treated_set = set(cfg["treated_stem"])
    control_set = set(cfg["control_indoor_noncode"])
    companion_set = set(cfg["companion_educator_academia"])
    all_sites = cfg["treated_stem"] + cfg["control_indoor_noncode"] + cfg["companion_educator_academia"]

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    target_yms = [f"{y:04d}-{m:02d}" for y in range(2023, 2027) for m in range(1, 13) if f"{y:04d}-{m:02d}" <= "2026-11"]
    n_target = len(target_yms)

    complete_sites = []
    partial_counts = {}
    for s in all_sites:
        cnt = sum(1 for ym in target_yms if f"{s}|{ym}" in cache)
        partial_counts[s] = cnt
        if cnt == n_target:
            complete_sites.append(s)

    tr_complete = [s for s in complete_sites if s in treated_set]
    co_complete = [s for s in complete_sites if s in control_set]
    comp_complete = [s for s in complete_sites if s in companion_set]

    monthly = pd.read_parquet(ROOT / "data" / "processed" / "monthly_site_panel.parquet")
    api_rows = []
    for s in complete_sites:
        grp = "treated_stem" if s in treated_set else ("control_indoor_noncode" if s in control_set else "companion_educator_academia")
        for ym in target_yms:
            api_rows.append({
                "site": s, "group": grp, "ym": ym,
                "year": int(ym[:4]), "month": int(ym[5:7]),
                "api_q_total": int(cache[f"{s}|{ym}"]),
            })
    api_df = pd.DataFrame(api_rows)

    # Seam overlap audit (2023-01..2024-02)
    overlap = monthly[monthly["site"].isin(complete_sites) & monthly["ym"].between("2023-01", "2024-02")].merge(
        api_df, on=["site", "group", "ym", "year", "month"], how="inner"
    ).sort_values(["site", "ym"]).reset_index(drop=True)
    overlap["ratio"] = overlap["api_q_total"] / overlap["q_total"].clip(lower=1)
    overlap["t_idx"] = overlap.groupby("site").cumcount()

    seam_audit, mean_ratios, end_ratios = {}, {}, {}
    for s in complete_sites:
        g = overlap[overlap["site"] == s].sort_values("ym")
        r_val = float(stats.pearsonr(g["q_total"], g["api_q_total"])[0]) if len(g) >= 3 and g["q_total"].std() > 0 else np.nan
        mr = float(g["ratio"].mean())
        er = float(g[g["ym"] >= "2023-12"]["ratio"].mean())
        slope = float(stats.linregress(g["t_idx"], g["ratio"]).slope)
        mean_ratios[s] = mr
        end_ratios[s] = er
        seam_audit[s] = {
            "group": str(g["group"].iloc[0]),
            "pearson_r": round(r_val, 4),
            "mean_api_dump_ratio": round(mr, 4),
            "end_overlap_ratio": round(er, 4),
            "roomba_age_slope_per_mo": round(slope, 5),
        }

    arch_part = monthly[monthly["site"].isin(complete_sites) & (monthly["ym"] <= "2024-02")][
        ["site", "group", "ym", "year", "month", "q_total"]
    ].copy()
    arch_part["q_total_raw"] = arch_part["q_total"].astype(float)
    arch_part["q_total_cal"] = arch_part["q_total"].astype(float)
    arch_part["q_total_end_cal"] = arch_part["q_total"].astype(float)

    api_part = api_df[api_df["ym"] >= "2024-03"].copy()
    api_part["q_total_raw"] = api_part["api_q_total"].astype(float)
    api_part["q_total_cal"] = api_part["api_q_total"] / api_part["site"].map(mean_ratios)
    api_part["q_total_end_cal"] = api_part["api_q_total"] / api_part["site"].map(end_ratios)

    ext_all = pd.concat([
        arch_part[["site", "group", "ym", "year", "month", "q_total_raw", "q_total_cal", "q_total_end_cal"]],
        api_part[["site", "group", "ym", "year", "month", "q_total_raw", "q_total_cal", "q_total_end_cal"]],
    ], ignore_index=True).sort_values(["site", "ym"]).reset_index(drop=True)

    ext_all["treated"] = np.where(ext_all["group"] == "treated_stem", 1, np.where(ext_all["group"] == "control_indoor_noncode", 0, -1))
    ext_all["log_q_raw"] = np.log1p(ext_all["q_total_raw"])
    ext_all["log_q_cal"] = np.log1p(ext_all["q_total_cal"])
    ext_all["log_q_end_cal"] = np.log1p(ext_all["q_total_end_cal"])
    ext_all["wave1"] = ((ext_all["ym"] >= "2022-12") & (ext_all["ym"] <= "2024-04")).astype(int)
    ext_all["wave2"] = (ext_all["ym"] >= "2024-05").astype(int)
    ext_all["wave2a"] = ((ext_all["ym"] >= "2024-05") & (ext_all["ym"] <= "2025-12")).astype(int)
    ext_all["wave2b"] = (ext_all["ym"] >= "2026-01").astype(int)
    ext_all["is_strike"] = ext_all["ym"].isin(["2023-05", "2023-06", "2023-07", "2023-08"]).astype(int)

    site_summary = {}
    for s in complete_sites:
        g = ext_all[ext_all["site"] == s]
        pre_m = float(g[g["ym"] <= "2022-11"]["q_total_cal"].mean())
        w1_m = float(g[g["wave1"] == 1]["q_total_cal"].mean())
        y25_m = float(g[(g["ym"] >= "2025-01") & (g["ym"] <= "2025-12")]["q_total_cal"].mean())
        y26_m = float(g[g["wave2b"] == 1]["q_total_cal"].mean())
        site_summary[s] = {
            "group": str(g["group"].iloc[0]),
            "pre_q_per_mo": round(pre_m, 1),
            "w1_q_per_mo": round(w1_m, 1),
            "y2025_q_per_mo": round(y25_m, 1),
            "y2026_q_per_mo_cal": round(y26_m, 1),
            "pct_change_2026_vs_pre": round(100.0 * (y26_m - pre_m) / pre_m, 1),
            "log_change_2026_vs_pre": round(float(np.log1p(y26_m) - np.log1p(pre_m)), 4),
        }

    coverage = {
        "G_main": len(tr_complete) + len(co_complete),
        "n_treated_stem": len(tr_complete),
        "n_control_indoor": len(co_complete),
        "treated_sites": tr_complete,
        "control_sites": co_complete,
        "companion_sites_complete": comp_complete,
        "total_cached_cells": int(sum(partial_counts.values())),
        "total_target_cells": int(len(all_sites) * n_target),
    }
    return ext_all, coverage, seam_audit, site_summary


def multiwave_ri_wcb(
    df_in: pd.DataFrame,
    y_col: str,
    period_cols: List[str],
    target_idx: int,
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, object]:
    """Exact C(G, N_tr) Fisher RI + Null-Imposed Webb-6 WCB + t_{G-1} CR1 cluster SE for multi-wave TWFE."""
    df = df_in.copy().reset_index(drop=True)
    reg_cols = [f"did_{c}" for c in period_cols]
    for c, rc in zip(period_cols, reg_cols):
        df[rc] = (df["treated"] * df[c]).astype(np.float64)

    X_full, _ = _build_fullrank_fe_matrix(df, reg_cols, include_site_month=True)
    y = df[y_col].to_numpy(dtype=np.float64)
    sites = sorted(df["site"].unique())
    site_codes = pd.Categorical(df["site"], categories=sites).codes
    G = len(sites)
    tr_idx = tuple(i for i, s in enumerate(sites) if int(df.loc[df["site"] == s, "treated"].iloc[0]) == 1)
    n_tr = len(tr_idx)
    k = len(reg_cols)
    N_obs, K_cols = X_full.shape

    # Exact OLS via QR (avoids any covariance numerical issues)
    Q_full, R_full = np.linalg.qr(X_full, mode="reduced")
    coef_all = np.linalg.solve(R_full, Q_full.T @ y)
    e_obs = y - X_full @ coef_all
    beta_obs = float(coef_all[target_idx])

    # FWL residualization of target regressor x_t against X_other (all cols except target_idx)
    other_cols = [j for j in range(K_cols) if j != target_idx]
    X_null = X_full[:, other_cols]
    Q_null, _ = np.linalg.qr(X_null, mode="reduced")
    x_t = X_full[:, target_idx]
    x_perp = x_t - Q_null @ (Q_null.T @ x_t)
    x_norm2 = float(x_perp @ x_perp)
    beta_fwl = float(x_perp @ y) / x_norm2
    assert abs(beta_fwl - beta_obs) < 1e-8, f"FWL parity mismatch: {beta_fwl} vs {beta_obs}"

    cl_idx = [np.flatnonzero(site_codes == g) for g in range(G)]
    cr1_scale = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - K_cols))
    score_obs_g = np.array([float(x_perp[idx] @ e_obs[idx]) for idx in cl_idx], dtype=np.float64)
    se_cl = float(np.sqrt(cr1_scale * np.sum(score_obs_g ** 2)) / x_norm2)
    t_obs = beta_obs / se_cl if se_cl > 1e-12 else 0.0
    p_z = float(2.0 * stats.norm.sf(abs(t_obs)))
    p_t_df = float(2.0 * stats.t.sf(abs(t_obs), df=G - 1))

    # 1. Exact Exhaustive C(G, N_tr) Fisher Randomization Inference
    X_fe = X_full[:, k:]
    Q_fe, _ = np.linalg.qr(X_fe, mode="reduced")
    y_res = y - Q_fe @ (Q_fe.T @ y)

    S_mat = np.zeros((G, N_obs), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        S_mat[g, idx] = 1.0

    # Precompute FE-residualized site x period vectors: shape (k, G, N_obs)
    P_res = np.empty((k, G, N_obs), dtype=np.float64)
    for m, pcol in enumerate(period_cols):
        pvec = df[pcol].to_numpy(dtype=np.float64)
        for g in range(G):
            v = S_mat[g] * pvec
            P_res[m, g] = v - Q_fe @ (Q_fe.T @ v)

    all_combos = list(itertools.combinations(range(G), n_tr))
    ri_betas = np.empty(len(all_combos), dtype=np.float64)
    for ci, comb in enumerate(all_combos):
        Z = P_res[:, list(comb), :].sum(axis=1).T  # (N_obs, k)
        c_ri = np.linalg.lstsq(Z, y_res, rcond=None)[0]
        ri_betas[ci] = float(c_ri[target_idx])

    actual_pos = all_combos.index(tr_idx)
    assert abs(ri_betas[actual_pos] - beta_obs) < 1e-8, f"RI parity mismatch: {ri_betas[actual_pos]} vs {beta_obs}"
    p_ri_2s = float(np.mean(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))
    p_ri_1s_neg = float(np.mean(ri_betas <= beta_obs + 1e-12))
    rank_2s = int(np.sum(np.abs(ri_betas) >= abs(beta_obs) - 1e-12))

    # 2. Null-Imposed Webb-6 Wild Cluster Bootstrap-t (B=4,999, Phipson-Smyth)
    e_null = y - Q_null @ (Q_null.T @ y)
    E_mat = np.zeros((N_obs, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        E_mat[idx, g] = e_null[idx]
    E_proj = E_mat - Q_full @ (Q_full.T @ E_mat)

    M_score = np.zeros((G, G), dtype=np.float64)
    for g, idx in enumerate(cl_idx):
        M_score[g, :] = x_perp[idx] @ E_proj[idx, :]
    v_num = np.array([float(x_perp[idx] @ e_null[idx]) for idx in cl_idx], dtype=np.float64)

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB6, size=(n_wcb, G), replace=True)
    betas_star = (W @ v_num) / x_norm2
    scores_star = W @ M_score.T
    ses_star = np.sqrt(cr1_scale * np.sum(scores_star ** 2, axis=1)) / x_norm2
    t_stars = np.where(ses_star > 1e-12, betas_star / ses_star, 0.0)
    p_wcb = float((1 + np.sum(np.abs(t_stars) >= abs(t_obs))) / (n_wcb + 1))

    return {
        "G": G,
        "n_tr": n_tr,
        "est": round(beta_obs, 4),
        "se_cl": round(se_cl, 4),
        "t_cl": round(t_obs, 3),
        "p_cl_z": round(p_z, 4),
        "p_t_df": round(p_t_df, 4),
        "p_wcb_webb6": round(p_wcb, 4),
        "p_ri_2s": round(p_ri_2s, 4),
        "p_ri_1s_neg": round(p_ri_1s_neg, 4),
        "ri_rank_2s": f"{rank_2s}/{len(all_combos)}",
    }


def quarterly_event_study(ext: pd.DataFrame) -> Dict[str, object]:
    """Pre-period deseasonalized quarterly Event-Study (2019Q1..2026Q4, ref 2022Q3 = k=-1 before Nov 2022)."""
    df = ext.copy()
    # Pre-period site x calendar-month mean strictly on <= 2022-11
    pre_means = df[df["ym"] <= "2022-11"].groupby(["site", "month"])["log_q_cal"].mean().rename("pre_sm_mean")
    df = df.merge(pre_means, on=["site", "month"], how="left")
    df["y_deseas"] = df["log_q_cal"] - df["pre_sm_mean"]
    df["qtr"] = df["year"].astype(str) + "Q" + (((df["month"] - 1) // 3) + 1).astype(str)
    qtrs = sorted(df["qtr"].unique())
    ref_q = "2022Q3"
    # Regress y_deseas on treated x I(qtr) + site FE + ym FE
    est_qtrs = [q for q in qtrs if q != ref_q and q >= "2019Q1"]
    reg_cols = []
    for q in est_qtrs:
        col = f"ev_{q}"
        df[col] = ((df["treated"] == 1) & (df["qtr"] == q)).astype(np.float64)
        reg_cols.append(col)

    X_full, _ = _build_fullrank_fe_matrix(df, reg_cols, include_site_month=False)
    y = df["y_deseas"].to_numpy(dtype=np.float64)
    sites = sorted(df["site"].unique())
    site_codes = pd.Categorical(df["site"], categories=sites).codes
    G = len(sites)
    N_obs, K_cols = X_full.shape
    Q_full, R_full = np.linalg.qr(X_full, mode="reduced")
    coef = np.linalg.solve(R_full, Q_full.T @ y)
    e = y - X_full @ coef
    # Cluster covariance (CR1)
    XtX_inv = np.linalg.inv(R_full.T @ R_full)
    meat = np.zeros((K_cols, K_cols), dtype=np.float64)
    for g in range(G):
        m = site_codes == g
        Xg = X_full[m]
        ug = Xg.T @ e[m]
        meat += np.outer(ug, ug)
    cr1 = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - K_cols))
    V = cr1 * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))

    series = []
    for i, q in enumerate(est_qtrs):
        b = float(coef[i])
        s = float(se[i])
        series.append({
            "qtr": q,
            "est": round(b, 4),
            "se_cl": round(s, 4),
            "ci95": [round(b - 1.96 * s, 4), round(b + 1.96 * s, 4)],
        })
    return {"ref_qtr": ref_q, "G": G, "quarterly_series": series}


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    cache_path = ROOT / "data" / "processed_v2" / "se_api_17sites_cache.json"
    ext_all, coverage, seam_audit, site_summary = build_stitched_panel(cache_path)
    ext = ext_all[ext_all["treated"].isin([0, 1])].copy().reset_index(drop=True)
    G = coverage["G_main"]
    print(f"[Exp10B] Running full small-cluster audit on G={G} ({coverage['n_treated_stem']} STEM vs {coverage['n_control_indoor']} Controls; {len(ext)} site-months)...", flush=True)

    # 1. Main W1 / W2 and Split W1 / W2a / W2b under Exact Fisher RI + Webb-6 WCB + t_{G-1}
    res_w1_w2 = {
        "w1": multiwave_ri_wcb(ext, "log_q_cal", ["wave1", "wave2"], target_idx=0, n_wcb=4999, seed=42),
        "w2": multiwave_ri_wcb(ext, "log_q_cal", ["wave1", "wave2"], target_idx=1, n_wcb=4999, seed=43),
    }
    # W2 - W1 acceleration via reparameterization: did_post = treated*(w1+w2), did_w2_excess = treated*w2
    ext["post_any"] = ((ext["wave1"] == 1) | (ext["wave2"] == 1)).astype(int)
    res_w1_w2["w2_minus_w1_accel"] = multiwave_ri_wcb(ext, "log_q_cal", ["post_any", "wave2"], target_idx=1, n_wcb=4999, seed=44)

    res_split = {
        "w1_2022_12_to_2024_04": multiwave_ri_wcb(ext, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=0, n_wcb=4999, seed=45),
        "w2a_2024_05_to_2025_12": multiwave_ri_wcb(ext, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=1, n_wcb=4999, seed=46),
        "w2b_2026_01_to_2026_11": multiwave_ri_wcb(ext, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=2, n_wcb=4999, seed=47),
    }

    # 2. Roomba bounds with exact RI + Webb-6 WCB on W2 and W2b
    roomba_small_cluster = {}
    for label, ycol in [
        ("uncalibrated_raw_api", "log_q_raw"),
        ("mean_overlap_ratio_cal", "log_q_cal"),
        ("end_overlap_ratio_bound", "log_q_end_cal"),
    ]:
        roomba_small_cluster[label] = {
            "w2": multiwave_ri_wcb(ext, ycol, ["wave1", "wave2"], target_idx=1, n_wcb=4999, seed=50),
            "w2b_2026": multiwave_ri_wcb(ext, ycol, ["wave1", "wave2a", "wave2b"], target_idx=2, n_wcb=4999, seed=51),
        }

    # 3. No-stats sensitivity (excluding stats)
    ext_ns = ext[ext["site"] != "stats"].copy().reset_index(drop=True)
    no_stats = {
        "w1": multiwave_ri_wcb(ext_ns, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=0, n_wcb=4999, seed=60),
        "w2a": multiwave_ri_wcb(ext_ns, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=1, n_wcb=4999, seed=61),
        "w2b_2026": multiwave_ri_wcb(ext_ns, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=2, n_wcb=4999, seed=62),
        "w2_full": multiwave_ri_wcb(ext_ns, "log_q_cal", ["wave1", "wave2"], target_idx=1, n_wcb=4999, seed=63),
    }

    # 4. Exhaustive LOTO and LODO on W2b (2026) and W2
    loto, lodo = {}, {}
    for s in coverage["treated_sites"]:
        sub = ext[ext["site"] != s].copy().reset_index(drop=True)
        loto[s] = {
            "w2b": multiwave_ri_wcb(sub, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=2, n_wcb=1999, seed=70),
            "w2": multiwave_ri_wcb(sub, "log_q_cal", ["wave1", "wave2"], target_idx=1, n_wcb=1999, seed=71),
        }
    for s in coverage["control_sites"]:
        sub = ext[ext["site"] != s].copy().reset_index(drop=True)
        lodo[s] = {
            "w2b": multiwave_ri_wcb(sub, "log_q_cal", ["wave1", "wave2a", "wave2b"], target_idx=2, n_wcb=1999, seed=80),
            "w2": multiwave_ri_wcb(sub, "log_q_cal", ["wave1", "wave2"], target_idx=1, n_wcb=1999, seed=81),
        }

    # 5. Exact Arkhangelsky Algorithm-4 SDID
    sdid_res = {}
    if coverage["n_control_indoor"] >= coverage["n_treated_stem"] + 2:
        for wname, mask, tym in [
            ("wave1_2022_12_to_2024_04", (ext["ym"] <= "2022-11") | (ext["wave1"] == 1), "2022-12"),
            ("wave2_full_2024_05_to_2026_11", (ext["ym"] <= "2022-11") | (ext["wave2"] == 1), "2024-05"),
            ("wave2a_2024_05_to_2025_12", (ext["ym"] <= "2022-11") | (ext["wave2a"] == 1), "2024-05"),
            ("wave2b_2026_01_to_2026_11", (ext["ym"] <= "2022-11") | (ext["wave2b"] == 1), "2026-01"),
        ]:
            s_out = fit_sdid_alg4_exact(ext[mask].copy(), "log_q_cal", treat_ym=tym, n_placebo=210)
            sdid_res[wname] = {
                "tau": round(float(s_out["tau_sdid"]), 4),
                "tau_lam_ridge01": round(float(s_out["tau_sdid_lam_ridge01"]), 4),
                "se_alg4": round(float(s_out["se_placebo_alg4"]), 4),
                "p_norm": round(float(s_out["p_normal_alg4"]), 4),
                "p_exact_rand": round(float(s_out["p_exact_randomization"]), 4),
                "n_placebo_combos": int(s_out["n_placebo_combos"]),
            }

    # 6. Quarterly Event Study (2019Q1..2026Q4)
    q_es = quarterly_event_study(ext)

    out = {
        "experiment": "exp10b_full_2026_small_cluster_audit",
        "coverage": coverage,
        "seam_overlap_audit": seam_audit,
        "per_site_volume_summary": site_summary,
        "multiwave_w1_w2_small_cluster": res_w1_w2,
        "multiwave_split_small_cluster": res_split,
        "roomba_small_cluster_bounds": roomba_small_cluster,
        "no_stats_sensitivity": no_stats,
        "loto_bounds": {
            "w2b_min": min(v["w2b"]["est"] for v in loto.values()),
            "w2b_max": max(v["w2b"]["est"] for v in loto.values()),
            "w2b_max_p_wcb": max(v["w2b"]["p_wcb_webb6"] for v in loto.values()),
            "w2b_max_p_ri": max(v["w2b"]["p_ri_2s"] for v in loto.values()),
            "by_dropped_site": loto,
        },
        "lodo_bounds": {
            "w2b_min": min(v["w2b"]["est"] for v in lodo.values()),
            "w2b_max": max(v["w2b"]["est"] for v in lodo.values()),
            "w2b_max_p_wcb": max(v["w2b"]["p_wcb_webb6"] for v in lodo.values()),
            "w2b_max_p_ri": max(v["w2b"]["p_ri_2s"] for v in lodo.values()),
            "by_dropped_site": lodo,
        },
        "alg4_sdid": sdid_res,
        "quarterly_event_study": q_es,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = ROOT / "experiments" / "exp10b_full_2026_small_cluster_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    print(f"  W1:  {res_split['w1_2022_12_to_2024_04']}")
    print(f"  W2a: {res_split['w2a_2024_05_to_2025_12']}")
    print(f"  W2b: {res_split['w2b_2026_01_to_2026_11']}")
    print(f"  Acc: {res_w1_w2['w2_minus_w1_accel']}")
    print(f"  No-Stats W2b: {no_stats['w2b_2026']}")
    print(f"  LOTO W2b range: [{out['loto_bounds']['w2b_min']}, {out['loto_bounds']['w2b_max']}], max p_WCB={out['loto_bounds']['w2b_max_p_wcb']}, max p_RI={out['loto_bounds']['w2b_max_p_ri']}")
    print(f"  LODO W2b range: [{out['lodo_bounds']['w2b_min']}, {out['lodo_bounds']['w2b_max']}], max p_WCB={out['lodo_bounds']['w2b_max_p_wcb']}, max p_RI={out['lodo_bounds']['w2b_max_p_ri']}")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
