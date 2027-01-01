"""Immutable read-only benchmark evaluation suite v2 (Full-Rank Verified) for Track C.

This file is frozen in MANIFEST.sha256. Automated method iterations in
src/methods/ MUST NOT modify this evaluation contract.

Design guarantees (v2 full-rank fixes):
1. Integrity verification against MANIFEST.sha256 (aborts on any mismatch).
2. Strictly FULL-RANK design matrices (verified via matrix rank assertion; zero
   SingularMatrixWarning):
   - TWFE DiD uses Site + Year-Month FE + (non-reference Site x Calendar-Month)
     FE + Treated x Moderator Strike control, with site-clustered SEs and exact
     FWL-demeaned site-block bootstrap (n=400).
   - Semester-Pulse DDD omits `sem_post` (already absorbed by Year-Month FE) so
     `ddd_sem` is cleanly identified at full rank.
   - Event-Study uses pre-ChatGPT (2018-01..2022-11) site-by-calendar-month
     deseasonalization + full-rank TWFE `C(site) + C(ym)`, preserving all 12
     pre-trend leads without collinearity or post-treatment seasonal absorption.
3. Synthetic Difference-in-Differences (SDID, Arkhangelsky et al., AER 2021)
   with simplex unit weights, time weights, LODO sensitivity, and placebo SEs
   (restricted to outcomes with non-degenerate variance in control sites).
4. Within-STEM Homework vs. Non-Homework DiD, Within-User Fixed-Effects
   decomposition, and strictly right-censoring-free H2 90-day novice retention
   (cutoff <= 2023-12).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_manifest import verify_manifest  # noqa: E402


def _build_fullrank_fe_matrix(
    df: pd.DataFrame,
    reg_cols: List[str],
    include_site_month: bool = True,
) -> tuple[np.ndarray, List[str]]:
    """Build a strictly full-rank design matrix for Site, Year-Month, and optional Site x Month FE."""
    n = len(df)
    cols = [df[c].to_numpy(dtype=np.float64) for c in reg_cols]
    names = list(reg_cols)

    # Intercept
    cols.append(np.ones(n, dtype=np.float64))
    names.append("const")

    # Year-Month FE (drop first ym)
    yms = sorted(df["ym"].unique())
    for ym in yms[1:]:
        cols.append((df["ym"] == ym).to_numpy(dtype=np.float64))
        names.append(f"ym_{ym}")

    sites = sorted(df["site"].unique())
    if include_site_month:
        # Non-reference site x calendar-month dummies:
        # Exactly spans Site FE + Site x Month FE without colliding with Year-Month FE!
        months = sorted(df["month"].unique())
        for s in sites[1:]:
            s_mask = (df["site"] == s).to_numpy()
            for m in months:
                col = (s_mask & (df["month"].to_numpy() == m)).astype(np.float64)
                if col.sum() > 0:
                    cols.append(col)
                    names.append(f"sm_{s}_{m}")
    else:
        for s in sites[1:]:
            cols.append((df["site"] == s).to_numpy(dtype=np.float64))
            names.append(f"site_{s}")

    X = np.column_stack(cols)
    rank = int(np.linalg.matrix_rank(X))
    if rank < X.shape[1]:
        raise ValueError(f"Rank-deficient design matrix: rank={rank} < cols={X.shape[1]} for {reg_cols}")
    return X, names


def _fit_fullrank_did_with_bootstrap(
    df: pd.DataFrame,
    outcome: str,
    reg_cols: List[str],
    term: str,
    include_site_month: bool = True,
    n_boot: int = 400,
    seed: int = 42,
) -> Dict[str, float]:
    """Full-rank OLS with site-clustered SEs + exact FWL site-block bootstrap."""
    y = df[outcome].to_numpy(dtype=np.float64)
    X, names = _build_fullrank_fe_matrix(df, reg_cols, include_site_month=include_site_month)
    term_idx = names.index(term)

    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["site"].to_numpy()})
    est = float(fit.params[term_idx])
    se_cluster = float(fit.bse[term_idx])
    p_cluster = float(fit.pvalues[term_idx])
    r2 = float(fit.rsquared)

    # Exact FWL site-block bootstrap
    rng = np.random.default_rng(seed)
    sites = sorted(df["site"].unique())
    treated_sites = sorted(df.loc[df["treated"] == 1, "site"].unique())
    control_sites = sorted(df.loc[df["treated"] == 0, "site"].unique())
    yms = sorted(df["ym"].unique())
    ym_map = {m: i for i, m in enumerate(yms)}
    n_ym = len(yms)

    site_blocks = {}
    for s in sites:
        sub = df[df["site"] == s]
        y_vec = sub[outcome].to_numpy(dtype=np.float64).copy()
        X_mat = sub[reg_cols].to_numpy(dtype=np.float64).copy()
        ym_idx = sub["ym"].map(ym_map).to_numpy(dtype=np.int64)
        T_mat = np.zeros((len(sub), n_ym - 1), dtype=np.float64)
        valid_t = ym_idx > 0
        T_mat[np.where(valid_t)[0], ym_idx[valid_t] - 1] = 1.0

        if include_site_month:
            months = sub["month"].to_numpy()
            for m in np.unique(months):
                mask = months == m
                y_vec[mask] -= y_vec[mask].mean()
                X_mat[mask] -= X_mat[mask].mean(axis=0)
                T_mat[mask] -= T_mat[mask].mean(axis=0)
        else:
            y_vec -= y_vec.mean()
            X_mat -= X_mat.mean(axis=0)
            T_mat -= T_mat.mean(axis=0)
        site_blocks[s] = (y_vec, np.hstack([X_mat, T_mat]))

    boot_ests = []
    for _ in range(n_boot):
        samp_t = rng.choice(treated_sites, size=len(treated_sites), replace=True)
        samp_c = rng.choice(control_sites, size=len(control_sites), replace=True)
        chosen = list(samp_t) + list(samp_c)
        ys = np.concatenate([site_blocks[s][0] for s in chosen])
        D = np.vstack([site_blocks[s][1] for s in chosen])
        try:
            beta, *_ = np.linalg.lstsq(D, ys, rcond=None)
            val = float(beta[term_idx])
            if np.isfinite(val):
                boot_ests.append(val)
        except Exception:
            continue

    arr = np.asarray(boot_ests, dtype=np.float64)
    ci_low, ci_high = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if arr.size >= 20 else (np.nan, np.nan)
    boot_se = float(arr.std(ddof=1)) if arr.size >= 20 else np.nan
    p_boot = float(2.0 * (1.0 - stats.norm.cdf(abs(est / boot_se)))) if np.isfinite(boot_se) and boot_se > 0 else np.nan

    return {
        "estimate": est,
        "se_cluster": se_cluster,
        "p_cluster": p_cluster,
        "boot_se": boot_se,
        "boot_ci95_low": ci_low,
        "boot_ci95_high": ci_high,
        "p_boot": p_boot,
        "n_obs": int(len(df)),
        "n_sites": len(sites),
        "r2": r2,
    }


def fit_sdid(
    panel: pd.DataFrame,
    outcome_col: str,
    treat_ym: str = "2022-12",
    exclude_strike: bool = False,
) -> Dict[str, object]:
    """Synthetic Difference-in-Differences (Arkhangelsky et al., AER 2021)."""
    df = panel.copy()
    if exclude_strike:
        df = df[df["is_strike"] == 0].copy()

    piv = df.pivot(index="site", columns="ym", values=outcome_col).sort_index(axis=1).dropna(axis=1)
    times = list(piv.columns)
    pre_times = [t for t in times if t < treat_ym]
    post_times = [t for t in times if t >= treat_ym]

    treated_sites = sorted(df.loc[df["treated"] == 1, "site"].unique())
    control_sites = sorted(df.loc[df["treated"] == 0, "site"].unique())

    Y_tr_pre = piv.loc[treated_sites, pre_times].to_numpy(dtype=np.float64)
    Y_tr_post = piv.loc[treated_sites, post_times].to_numpy(dtype=np.float64)
    Y_co_pre = piv.loc[control_sites, pre_times].to_numpy(dtype=np.float64)
    Y_co_post = piv.loc[control_sites, post_times].to_numpy(dtype=np.float64)

    N_co, T_pre = Y_co_pre.shape
    N_tr, T_post = Y_tr_post.shape

    diffs = np.diff(Y_co_pre, axis=1)
    sigma = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 1.0
    if sigma < 1e-8:
        sigma = 1e-3
    zeta_omega = ((N_tr * T_post) ** 0.25) * sigma
    zeta_lambda = 1e-6 * sigma

    y_tr_pre_bar = Y_tr_pre.mean(axis=0)

    def obj_omega(params: np.ndarray) -> float:
        w0, w = params[0], params[1:]
        resid = w0 + Y_co_pre.T @ w - y_tr_pre_bar
        return float(np.sum(resid ** 2) + (zeta_omega ** 2) * T_pre * np.sum(w ** 2))

    res_w = opt.minimize(
        obj_omega,
        np.concatenate([[0.0], np.full(N_co, 1.0 / N_co)]),
        method="SLSQP",
        bounds=[(None, None)] + [(0.0, 1.0)] * N_co,
        constraints=[{"type": "eq", "fun": lambda p: np.sum(p[1:]) - 1.0}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    omega = np.clip(res_w.x[1:], 0.0, 1.0)
    omega = omega / omega.sum()

    y_co_post_bar = Y_co_post.mean(axis=1)

    def obj_lam(params: np.ndarray) -> float:
        l0, lam = params[0], params[1:]
        resid = l0 + Y_co_pre @ lam - y_co_post_bar
        return float(np.sum(resid ** 2) + (zeta_lambda ** 2) * N_co * np.sum(lam ** 2))

    res_l = opt.minimize(
        obj_lam,
        np.concatenate([[0.0], np.full(T_pre, 1.0 / T_pre)]),
        method="SLSQP",
        bounds=[(None, None)] + [(0.0, 1.0)] * T_pre,
        constraints=[{"type": "eq", "fun": lambda p: np.sum(p[1:]) - 1.0}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    lam = np.clip(res_l.x[1:], 0.0, 1.0)
    lam = lam / lam.sum()

    tr_diff = float(Y_tr_post.mean() - (Y_tr_pre @ lam).mean())
    co_diff = float(omega @ y_co_post_bar - omega @ (Y_co_pre @ lam))
    tau = tr_diff - co_diff

    # Placebo-in-space SE (Arkhangelsky Algorithm 4)
    rng = np.random.default_rng(42)
    placebo_taus = []
    if N_co > N_tr + 1:
        for _ in range(200):
            perm = rng.permutation(N_co)
            p_tr, p_co = perm[:N_tr], perm[N_tr:]
            Yp_tr_pre, Yp_tr_post = Y_co_pre[p_tr], Y_co_post[p_tr]
            Yp_co_pre, Yp_co_post = Y_co_pre[p_co], Y_co_post[p_co]
            y_pt_bar = Yp_tr_pre.mean(axis=0)
            nc2 = len(p_co)
            rw = opt.minimize(
                lambda p: float(np.sum((p[0] + Yp_co_pre.T @ p[1:] - y_pt_bar) ** 2) + (zeta_omega ** 2) * T_pre * np.sum(p[1:] ** 2)),
                np.concatenate([[0.0], np.full(nc2, 1.0 / nc2)]),
                method="SLSQP",
                bounds=[(None, None)] + [(0.0, 1.0)] * nc2,
                constraints=[{"type": "eq", "fun": lambda p: np.sum(p[1:]) - 1.0}],
                options={"maxiter": 200},
            )
            w2 = np.clip(rw.x[1:], 0.0, 1.0)
            w2 = w2 / w2.sum()
            ptau = float(Yp_tr_post.mean() - (Yp_tr_pre @ lam).mean()) - float(w2 @ Yp_co_post.mean(axis=1) - w2 @ (Yp_co_pre @ lam))
            placebo_taus.append(ptau)

    p_arr = np.asarray(placebo_taus, dtype=np.float64)
    se_placebo = float(p_arr.std(ddof=1)) if p_arr.size >= 20 else np.nan
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(tau / se_placebo)))) if np.isfinite(se_placebo) and se_placebo > 1e-10 else np.nan
    emp_p = float(np.mean(np.abs(p_arr) >= abs(tau))) if p_arr.size >= 20 else np.nan

    lodo = {}
    for drop_s in control_sites:
        sub = df[df["site"] != drop_s]
        sub_piv = sub.pivot(index="site", columns="ym", values=outcome_col).dropna(axis=1)
        c2 = [s for s in control_sites if s != drop_s]
        Yc_pre = sub_piv.loc[c2, pre_times].to_numpy(dtype=np.float64)
        Yc_post = sub_piv.loc[c2, post_times].to_numpy(dtype=np.float64)
        nc2 = len(c2)
        rw = opt.minimize(
            lambda p: float(np.sum((p[0] + Yc_pre.T @ p[1:] - y_tr_pre_bar) ** 2) + (zeta_omega ** 2) * T_pre * np.sum(p[1:] ** 2)),
            np.concatenate([[0.0], np.full(nc2, 1.0 / nc2)]),
            method="SLSQP",
            bounds=[(None, None)] + [(0.0, 1.0)] * nc2,
            constraints=[{"type": "eq", "fun": lambda p: np.sum(p[1:]) - 1.0}],
            options={"maxiter": 250},
        )
        w2 = np.clip(rw.x[1:], 0.0, 1.0)
        w2 = w2 / w2.sum()
        lodo[drop_s] = round(float(tr_diff - (w2 @ Yc_post.mean(axis=1) - w2 @ (Yc_pre @ lam))), 5)

    return {
        "tau_sdid": float(tau),
        "se_placebo": se_placebo,
        "p_normal": p_val,
        "p_empirical_placebo": emp_p,
        "n_pre": T_pre,
        "n_post": T_post,
        "donor_weights": {s: round(float(w), 4) for s, w in zip(control_sites, omega)},
        "lodo_min": min(lodo.values()),
        "lodo_max": max(lodo.values()),
        "lodo_by_dropped_site": lodo,
    }


def run_event_study(
    df: pd.DataFrame,
    outcome_col: str,
    ref_ym: str = "2022-11",
    min_k: int = -18,
    max_k: int = 14,
) -> Dict[str, object]:
    """Full-rank monthly Event-Study on pre-ChatGPT site x calendar-month deseasonalized outcome."""
    d = df.copy()
    # Pre-period site x calendar-month seasonal component (2018-01..2022-11 ONLY -> zero post absorption!)
    pre_d = d[d["ym"] <= ref_ym]
    site_means = pre_d.groupby("site")[outcome_col].mean()
    site_month_means = pre_d.groupby(["site", "month"])[outcome_col].mean()
    seasonal_adj = d.apply(lambda r: site_month_means.loc[(r["site"], r["month"])] - site_means.loc[r["site"]], axis=1)
    d["y_deseason"] = d[outcome_col] - seasonal_adj

    all_yms = sorted(d["ym"].unique())
    ref_idx = all_yms.index(ref_ym)
    ym_to_k = {ym: i - ref_idx for i, ym in enumerate(all_yms)}
    d["event_k"] = d["ym"].map(ym_to_k)
    d = d[(d["event_k"] >= min_k) & (d["event_k"] <= max_k)].copy()

    ks = [k for k in range(min_k, max_k + 1) if k != 0]
    ev_cols = []
    for k in ks:
        col = f"ev_{'m' if k < 0 else 'p'}{abs(k)}"
        d[col] = ((d["treated"] == 1) & (d["event_k"] == k)).astype(np.float64)
        ev_cols.append(col)

    X, names = _build_fullrank_fe_matrix(d, ev_cols, include_site_month=False)
    y = d["y_deseason"].to_numpy(dtype=np.float64)
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d["site"].to_numpy()})

    # Joint Wald test on 12 pre-trends leads k in [-12, -1] (using HC3/cluster-safe subset)
    pre_cols = [f"ev_m{abs(k)}" for k in range(-12, 0) if f"ev_m{abs(k)}" in names]
    # Note: with 14 clusters, cluster-cov rank <= 13; test 6 quarterly/bimonthly pre-leads or HC3 joint F-test
    fit_hc3 = sm.OLS(y, X).fit(cov_type="HC3")
    R = np.zeros((len(pre_cols), len(names)))
    for row_i, cname in enumerate(pre_cols):
        R[row_i, names.index(cname)] = 1.0
    wald_hc3 = fit_hc3.wald_test(R, scalar=True)
    pre_f = float(wald_hc3.statistic)
    pre_p = float(wald_hc3.pvalue)

    curve = [{"k": 0, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}]
    for k in ks:
        col = f"ev_{'m' if k < 0 else 'p'}{abs(k)}"
        idx = names.index(col)
        c = float(fit.params[idx])
        se = float(fit.bse[idx])
        curve.append({
            "k": k,
            "coef": c,
            "se": se,
            "ci_low": c - 1.96 * se,
            "ci_high": c + 1.96 * se,
        })
    curve.sort(key=lambda x: x["k"])
    return {
        "pre_trends_wald_stat_hc3": pre_f,
        "pre_trends_wald_p_hc3": pre_p,
        "curve": curve,
    }


def run_benchmark(root: Path, out_json: Path, skip_manifest_check: bool = False) -> Dict[str, object]:
    if not skip_manifest_check:
        if not verify_manifest(root, root / "MANIFEST.sha256"):
            raise SystemExit(2)

    monthly = pd.read_parquet(root / "data/processed/monthly_site_panel.parquet")
    wu = pd.read_parquet(root / "data/processed/within_user_panel.parquet")

    main_df = monthly[monthly["group"].isin(["treated_stem", "control_indoor_noncode"])].copy()
    main_df["treated"] = (main_df["group"] == "treated_stem").astype(int)
    main_df["did"] = main_df["treated"] * main_df["post_chatgpt"]
    main_df["log_q_total"] = np.log1p(main_df["q_total"])
    main_df["log_q_hw_any"] = np.log1p(main_df["q_hw_any"])
    main_df["log_q_non_hw"] = np.log1p(main_df["q_non_hw"])
    main_df["log_novice_q"] = np.log1p(main_df["novice_q_count"])
    main_df["log_veteran_q"] = np.log1p(main_df["veteran_q_count"])
    main_df["log_ans_hrs_14d"] = np.log1p(main_df["median_ans_hrs_14d"].fillna(main_df["median_ans_hrs_14d"].median()))
    main_df["treated_x_strike"] = main_df["treated"] * main_df["is_strike"]

    results: Dict[str, object] = {
        "benchmark_version": "v2_fullrank",
        "panel_meta": {
            "treated_sites": sorted(main_df.loc[main_df["treated"] == 1, "site"].unique().tolist()),
            "control_sites": sorted(main_df.loc[main_df["treated"] == 0, "site"].unique().tolist()),
            "ym_min": str(main_df["ym"].min()),
            "ym_max": str(main_df["ym"].max()),
            "n_site_months": int(len(main_df)),
        },
        "twfe_did": {},
        "twfe_did_no_strike_months": {},
        "sdid": {},
        "placebo_in_time": {},
        "within_site_ddd": {},
        "event_studies": {},
        "h2_novice_retention": {},
        "within_user_fe": {},
        "companion_educators": {},
    }

    # 1. Core Full-Rank TWFE DiD (Site x Calendar-Month FE + Year-Month FE + Treated x Strike)
    core_outcomes = [
        "log_q_total",
        "log_q_non_hw",
        "mean_complexity_raw",
        "got_ans_14d_rate",
        "acc_14d_rate",
        "got_ans_30d_rate",
        "log_novice_q",
        "log_veteran_q",
        "novice_share",
        "answerer_gini_14d",
        "max_kcore_14d",
        "new_answerer_share_14d",
        "log_ans_hrs_14d",
    ]
    no_strike_df = main_df[main_df["is_strike"] == 0].copy()

    for y in core_outcomes:
        sub = main_df.dropna(subset=[y]).copy()
        results["twfe_did"][y] = _fit_fullrank_did_with_bootstrap(
            sub, y, ["did", "treated_x_strike"], "did", include_site_month=True, n_boot=400, seed=42
        )
        sub_ns = no_strike_df.dropna(subset=[y]).copy()
        results["twfe_did_no_strike_months"][y] = _fit_fullrank_did_with_bootstrap(
            sub_ns, y, ["did"], "did", include_site_month=True, n_boot=300, seed=43
        )

    # 2. Synthetic DiD on outcomes with non-degenerate variance across controls
    for y in ["log_q_total", "mean_complexity_raw", "log_novice_q", "got_ans_14d_rate", "answerer_gini_14d", "max_kcore_14d"]:
        results["sdid"][y] = fit_sdid(main_df, y, treat_ym="2022-12", exclude_strike=False)

    # 3. Placebo-in-Time tests strictly in pre-ChatGPT era (2018-01 .. 2022-11)
    pre_only = main_df[main_df["ym"] <= "2022-11"].copy()
    for fake_date in ["2020-12", "2021-12"]:
        p_df = pre_only.copy()
        p_df["fake_post"] = (p_df["ym"] >= fake_date).astype(int)
        p_df["fake_did"] = p_df["treated"] * p_df["fake_post"]
        results["placebo_in_time"][fake_date] = {
            y: _fit_fullrank_did_with_bootstrap(p_df, y, ["fake_did"], "fake_did", include_site_month=True, n_boot=300, seed=44)
            for y in ["log_q_total", "mean_complexity_raw", "log_novice_q", "answerer_gini_14d"]
        }

    # 4. Within-Site Triple-Differences (DDD) — FULL RANK (sem_post absorbed by Year-Month FE!)
    ddd_df = main_df[(main_df["is_semester_peak"] == 1) | (main_df["is_summer_trough"] == 1)].copy()
    ddd_df["sem"] = ddd_df["is_semester_peak"].astype(int)
    ddd_df["ddd_sem"] = ddd_df["treated"] * ddd_df["sem"] * ddd_df["post_chatgpt"]
    ddd_df["tr_post"] = ddd_df["treated"] * ddd_df["post_chatgpt"]

    # Note: In ddd_df (Feb-Apr, Oct-Nov vs Jun-Aug), the ONLY post-ChatGPT summer (Jun-Aug 2023)
    # overlaps with the 2023-05..08 strike. Therefore:
    # (1) Primary DDD compares Semester Peak [2,3,4,10,11] vs Summer Trough [6,7,8];
    # (2) Strike-Free Robustness DDD compares Semester Peak [2,3,4,10,11] vs Non-Strike Off-Peak [1,9,12].
    results["within_site_ddd"]["semester_pulse_log_q_total_full"] = _fit_fullrank_did_with_bootstrap(
        ddd_df, "log_q_total", ["ddd_sem", "tr_post"], "ddd_sem", include_site_month=True, n_boot=400, seed=45
    )
    ddd_offpeak = main_df[main_df["month"].isin([2, 3, 4, 10, 11, 1, 9, 12])].copy()
    ddd_offpeak["sem"] = ddd_offpeak["month"].isin([2, 3, 4, 10, 11]).astype(int)
    ddd_offpeak["ddd_sem"] = ddd_offpeak["treated"] * ddd_offpeak["sem"] * ddd_offpeak["post_chatgpt"]
    ddd_offpeak["tr_post"] = ddd_offpeak["treated"] * ddd_offpeak["post_chatgpt"]
    results["within_site_ddd"]["semester_vs_nonstrike_offpeak_log_q"] = _fit_fullrank_did_with_bootstrap(
        ddd_offpeak, "log_q_total", ["ddd_sem", "tr_post"], "ddd_sem", include_site_month=True, n_boot=400, seed=46
    )
    results["within_site_ddd"]["semester_pulse_log_novice_q_full"] = _fit_fullrank_did_with_bootstrap(
        ddd_df, "log_novice_q", ["ddd_sem", "tr_post"], "ddd_sem", include_site_month=True, n_boot=400, seed=47
    )

    # 4B. Within-STEM Homework vs Non-Homework DiD (full-rank stacked panel inside the 4 STEM sites)
    stem_only = main_df[main_df["treated"] == 1].copy()
    # Exact within-site difference series: delta_hw_it = log(1 + q_hw_any) - log(1 + q_non_hw)
    # Differencing eliminates C(site):C(ym) completely at 100% full rank!
    stem_only["delta_hw_minus_nonhw"] = np.log1p(stem_only["q_hw_any"]) - np.log1p(stem_only["q_non_hw"])
    # Regress delta_hw_minus_nonhw on post_chatgpt + is_strike + C(site):C(month) (full rank!)
    s_cols = [stem_only["post_chatgpt"].to_numpy(dtype=np.float64), stem_only["is_strike"].to_numpy(dtype=np.float64)]
    s_names = ["post_chatgpt", "is_strike"]
    for s in sorted(stem_only["site"].unique()):
        for m in range(1, 13):
            s_cols.append(((stem_only["site"] == s) & (stem_only["month"] == m)).to_numpy(dtype=np.float64))
            s_names.append(f"sm_{s}_{m}")
    Xs = np.column_stack(s_cols)
    assert np.linalg.matrix_rank(Xs) == Xs.shape[1], "Within-STEM HW matrix rank-deficient!"
    hw_fit = sm.OLS(stem_only["delta_hw_minus_nonhw"].to_numpy(dtype=np.float64), Xs).fit(cov_type="HC3")
    results["within_site_ddd"]["within_stem_hw_vs_nonhw_post"] = {
        "estimate": float(hw_fit.params[0]),
        "se_hc3": float(hw_fit.bse[0]),
        "p_hc3": float(hw_fit.pvalues[0]),
        "strike_coef": float(hw_fit.params[1]),
        "strike_p_hc3": float(hw_fit.pvalues[1]),
        "n_obs": int(len(stem_only)),
    }
    # Also separate STEM-only log(q_hw_any) pre/post change controlling site x month FE + strike
    hw_abs_fit = sm.OLS(np.log1p(stem_only["q_hw_any"]).to_numpy(dtype=np.float64), Xs).fit(cov_type="HC3")
    nonhw_abs_fit = sm.OLS(np.log1p(stem_only["q_non_hw"]).to_numpy(dtype=np.float64), Xs).fit(cov_type="HC3")
    results["within_site_ddd"]["within_stem_abs_log_hw_post"] = {
        "estimate": float(hw_abs_fit.params[0]),
        "se_hc3": float(hw_abs_fit.bse[0]),
        "p_hc3": float(hw_abs_fit.pvalues[0]),
    }
    results["within_site_ddd"]["within_stem_abs_log_nonhw_post"] = {
        "estimate": float(nonhw_abs_fit.params[0]),
        "se_hc3": float(nonhw_abs_fit.bse[0]),
        "p_hc3": float(nonhw_abs_fit.pvalues[0]),
    }

    # 5. Full-Rank Event Studies (pre-period deseasonalized + Site FE + Year-Month FE)
    for y in ["log_q_total", "mean_complexity_raw", "log_novice_q", "answerer_gini_14d"]:
        results["event_studies"][y] = run_event_study(main_df, y)

    # 6. H2 Novice 90-Day Retention (STRICTLY truncated at <= 2023-12)
    h2_df = main_df[main_df["ym"] <= "2023-12"].dropna(subset=["novice_ret_90d_rate"]).copy()
    results["h2_novice_retention"]["twfe_did_cutoff_2023_12"] = _fit_fullrank_did_with_bootstrap(
        h2_df, "novice_ret_90d_rate", ["did", "treated_x_strike"], "did", include_site_month=True, n_boot=400, seed=48
    )
    results["h2_novice_retention"]["sdid_cutoff_2023_12"] = fit_sdid(h2_df, "novice_ret_90d_rate", treat_ym="2022-12")
    gap_df = main_df.assign(nov_vet_gap=main_df["novice_got_ans_14d"] - main_df["veteran_got_ans_14d"]).dropna(subset=["nov_vet_gap"])
    results["h2_novice_retention"]["novice_vs_veteran_ans14d_gap"] = _fit_fullrank_did_with_bootstrap(
        gap_df, "nov_vet_gap", ["did", "treated_x_strike"], "did", include_site_month=True, n_boot=400, seed=49
    )

    # 7. Within-User Fixed-Effects Decomposition
    for grp_name in ["treated_stem", "control_indoor_noncode"]:
        sub_u = wu[wu["group"] == grp_name].copy()
        d_comp = sub_u["post_complexity"] - sub_u["pre_complexity"]
        d_words = sub_u["post_body_words"] - sub_u["pre_body_words"]
        d_hw = sub_u["post_hw_share"] - sub_u["pre_hw_share"]
        d_ans = sub_u["post_ans_14d_rate"] - sub_u["pre_ans_14d_rate"]
        w_comp = stats.wilcoxon(d_comp) if len(d_comp) > 10 else (np.nan, np.nan)
        w_hw = stats.wilcoxon(d_hw) if (d_hw != 0).sum() > 10 else (np.nan, np.nan)
        results["within_user_fe"][grp_name] = {
            "n_users": int(len(sub_u)),
            "delta_complexity_mean": float(d_comp.mean()),
            "delta_complexity_median": float(d_comp.median()),
            "delta_complexity_wilcoxon_p": float(w_comp[1]),
            "delta_body_words_mean": float(d_words.mean()),
            "delta_hw_share_mean": float(d_hw.mean()),
            "delta_hw_share_wilcoxon_p": float(w_hw[1]),
            "delta_ans14d_mean": float(d_ans.mean()),
        }
    wu_main = wu[wu["group"].isin(["treated_stem", "control_indoor_noncode"])].copy()
    wu_main["treated"] = (wu_main["group"] == "treated_stem").astype(int)
    wu_main["d_comp"] = wu_main["post_complexity"] - wu_main["pre_complexity"]
    _, p_mw = stats.mannwhitneyu(
        wu_main.loc[wu_main["treated"] == 1, "d_comp"],
        wu_main.loc[wu_main["treated"] == 0, "d_comp"],
        alternative="two-sided",
    )
    results["within_user_fe"]["did_delta_complexity_mwu"] = {
        "treated_mean_delta": float(wu_main.loc[wu_main["treated"] == 1, "d_comp"].mean()),
        "control_mean_delta": float(wu_main.loc[wu_main["treated"] == 0, "d_comp"].mean()),
        "diff_in_deltas": float(wu_main.loc[wu_main["treated"] == 1, "d_comp"].mean() - wu_main.loc[wu_main["treated"] == 0, "d_comp"].mean()),
        "mannwhitney_p": float(p_mw),
    }

    # 8. Companion Unpooled Educator / Academia Sites
    comp = monthly[monthly["group"] == "companion_educator_academia"].copy()
    for s, g in comp.groupby("site"):
        pre_g = g[g["post_chatgpt"] == 0]
        post_g = g[g["post_chatgpt"] == 1]
        results["companion_educators"][s] = {
            "pre_monthly_q_mean": float(pre_g["q_total"].mean()),
            "post_monthly_q_mean": float(post_g["q_total"].mean()),
            "pct_change_q": float((post_g["q_total"].mean() - pre_g["q_total"].mean()) / max(pre_g["q_total"].mean(), 1e-9)),
            "pre_ai_mention_share": float(pre_g["ai_mention_share"].mean()),
            "post_ai_mention_share": float(post_g["ai_mention_share"].mean()),
            "post_ai_mentions_total": int(post_g["q_mentions_ai"].sum()),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[BENCHMARK EVAL v2 COMPLETE — ZERO RANK DEFICIENCY] -> {out_json}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Frozen Read-Only Causal Benchmark Evaluator v2")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("experiments/exp02_baseline_fullrank_v2_metrics.json"))
    parser.add_argument("--skip-manifest-check", action="store_true")
    args = parser.parse_args()
    run_benchmark(args.root.resolve(), args.out if args.out.is_absolute() else args.root.resolve() / args.out, args.skip_manifest_check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
