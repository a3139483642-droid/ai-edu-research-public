"""Exp 11: Distributional Quantile Shift, Lifecycle-Aging Placebo, Cohort Decomposition, & Causal Mediation.

Phase 3 deep-dive closing three fundamental mechanism questions on Pillars 1 & 2
using the verified 14-site v2 question panel (N = 390,627, 2018-01..2024-02, zero
modification to MANIFEST.sha256 frozen files):

  Part A — Whole-Distribution Quantile DiD (Q10, Q25, Q50, Q75, Q90):
    Tests Floor-Filtering / Bottom-Truncation (Q10 shifts > Q90) vs. Whole-Distribution /
    Upper-Tail Escalation (Q50, Q75, Q90 shift upward) using both 14-site TWFE + exact
    210-combo Alg-4 SDID and within-user min/median/max shifts.

  Part B — Symmetric-Window & Pre-AI Lifecycle/Tenure-Aging Placebo:
    Rules out natural user maturation ("students graduating from intro to advanced courses")
    by comparing Real ChatGPT split (both full and symmetric 15m-vs-15m) against strictly
    pre-ChatGPT within-user aging placebos (2018-01..2020-11 vs 2020-12..2022-11, and
    symmetric 15m-vs-15m 2020-06..2021-08 vs 2021-09..2022-11).

  Part C — Cohort Composition vs. Within-User Behavioral Decomposition:
    Explains why continuing STEM users lose -12.2 pp in 14d answerability while aggregate
    site-level answerability TWFE is muted (-2.2 pp, null), decomposing Pre->Post changes
    across Continuing Users, Churned Pre-Only Users, New Post-Only Entrants, and Deleted/Anon.

  Part D — Exact Two-Way (User FE + Year-Month FE) Causal Mediation of Answerability Drop:
    Uses Frisch-Waugh-Lovell exact User-FE absorption + YM FE + User-Clustered SEs and
    user-block bootstrap (B=300) to quantify how much of the within-user STEM answerability
    compression is mediated by question elaboration/structure/novelty vs. residual direct effect.
"""
from __future__ import annotations

import json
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
from exp06_corrected_sdid_and_heterogeneity import fit_sdid_alg4_exact  # noqa: E402


def run_twfe_did(panel: pd.DataFrame, outcome: str, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    df = panel.dropna(subset=[outcome]).copy()
    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    df["is_strike"] = df["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"}).astype(np.float64)
    df["tr_strike"] = df["treated"] * df["is_strike"]

    X, _ = _build_fullrank_fe_matrix(df, reg_cols=["tr_post", "tr_strike"], include_site_month=True)
    y = df[outcome].to_numpy(dtype=np.float64)

    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["site"].to_numpy()})
    beta = float(fit.params[0])
    se_cl = float(fit.bse[0])
    p_cl = float(fit.pvalues[0])

    # Ultra-fast exact site-block bootstrap via FWL site-x-month absorption:
    # Demeaning y and [tr_post, tr_strike, ym_dummies] within each (site, month) is
    # algebraically identical to assigning each resampled site copy its own Site x Month FE!
    yms = sorted(df["ym"].unique())
    ym_mat = np.column_stack([(df["ym"] == ym).to_numpy(dtype=np.float64) for ym in yms[1:]])
    X_raw = np.column_stack([df["tr_post"].to_numpy(), df["tr_strike"].to_numpy(), ym_mat])
    sm_key = df["site"].astype(str) + "_" + df["month"].astype(str)
    sm_codes = pd.Categorical(sm_key).codes
    n_sm = int(sm_codes.max()) + 1
    counts = np.bincount(sm_codes).astype(np.float64)
    y_dem = y - (np.bincount(sm_codes, weights=y) / counts)[sm_codes]
    X_dem = X_raw.copy()
    for j in range(X_raw.shape[1]):
        X_dem[:, j] -= (np.bincount(sm_codes, weights=X_raw[:, j]) / counts)[sm_codes]

    sites_all = sorted(df["site"].unique())
    tr_idx = [i for i, s in enumerate(sites_all) if int(df.loc[df["site"] == s, "treated"].iloc[0]) == 1]
    co_idx = [i for i, s in enumerate(sites_all) if int(df.loc[df["site"] == s, "treated"].iloc[0]) == 0]
    p = X_dem.shape[1]
    XtX_s = np.empty((len(sites_all), p, p), dtype=np.float64)
    Xty_s = np.empty((len(sites_all), p), dtype=np.float64)
    for i, s in enumerate(sites_all):
        m = (df["site"] == s).to_numpy()
        Xs, ys = X_dem[m], y_dem[m]
        XtX_s[i] = Xs.T @ Xs
        Xty_s[i] = Xs.T @ ys

    # Exact parity check against full-rank OLS
    beta_fwl = float(np.linalg.lstsq(XtX_s.sum(axis=0), Xty_s.sum(axis=0), rcond=None)[0][0])
    assert abs(beta_fwl - beta) < 1e-8, f"FWL parity mismatch: {beta_fwl} vs {beta}"

    rng = np.random.default_rng(seed)
    boot_betas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.zeros(len(sites_all), dtype=np.float64)
        for idx in rng.choice(tr_idx, size=len(tr_idx), replace=True):
            w[idx] += 1.0
        for idx in rng.choice(co_idx, size=len(co_idx), replace=True):
            w[idx] += 1.0
        coef = np.linalg.lstsq(np.tensordot(w, XtX_s, axes=1), w @ Xty_s, rcond=None)[0]
        boot_betas[b] = float(coef[0])

    arr = boot_betas
    se_boot = float(arr.std(ddof=1))
    p_boot = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    ci_lo, ci_hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    return {
        "twfe_beta": round(beta, 5),
        "se_cluster": round(se_cl, 5),
        "p_cluster": round(p_cl, 4),
        "se_boot": round(se_boot, 5),
        "p_boot": round(p_boot, 4),
        "ci95_boot": [round(ci_lo, 5), round(ci_hi, 5)],
    }


def compute_within_user_window(
    df: pd.DataFrame,
    pre_start: str,
    pre_end: str,
    post_start: str,
    post_end: str,
    min_posts: int = 2,
) -> Dict[str, object]:
    sub = df[(df["owner_user_id"] > 0) & (
        ((df["ym"] >= pre_start) & (df["ym"] <= pre_end)) |
        ((df["ym"] >= post_start) & (df["ym"] <= post_end))
    )].copy()
    sub["period"] = np.where(sub["ym"] >= post_start, "post", "pre")
    sub["uid_key"] = sub["site"] + "_" + sub["owner_user_id"].astype(str)

    agg = sub.groupby(["uid_key", "treated", "period"]).agg(
        n=("post_id", "size"),
        mean_lw=("log_words", "mean"),
        med_lw=("log_words", "median"),
        min_lw=("log_words", "min"),
        max_lw=("log_words", "max"),
        mean_si=("struct_index", "mean"),
        med_si=("struct_index", "median"),
        min_si=("struct_index", "min"),
        max_si=("struct_index", "max"),
        ans14=("answered_14d", "mean"),
        hw=("has_hw_any", "mean"),
    ).reset_index()

    pre = agg[(agg["period"] == "pre") & (agg["n"] >= min_posts)].set_index("uid_key")
    post = agg[(agg["period"] == "post") & (agg["n"] >= min_posts)].set_index("uid_key")
    both = pre.join(post, lsuffix="_pre", rsuffix="_post", how="inner").reset_index()

    res: Dict[str, object] = {
        "window": f"{pre_start}..{pre_end} vs {post_start}..{post_end}",
        "min_posts_each": min_posts,
        "n_stem_users": int((both["treated_pre"] == 1).sum()),
        "n_ctrl_users": int((both["treated_pre"] == 0).sum()),
        "metrics": {},
    }
    for col in ["mean_lw", "med_lw", "min_lw", "max_lw", "mean_si", "med_si", "min_si", "max_si", "ans14", "hw"]:
        d_all = both[f"{col}_post"] - both[f"{col}_pre"]
        d_s = d_all[both["treated_pre"] == 1].to_numpy(dtype=np.float64)
        d_c = d_all[both["treated_pre"] == 0].to_numpy(dtype=np.float64)
        _, p_ws = stats.wilcoxon(d_s) if np.any(d_s != 0) else (0.0, 1.0)
        _, p_wc = stats.wilcoxon(d_c) if np.any(d_c != 0) else (0.0, 1.0)
        _, p_mwu = stats.mannwhitneyu(d_s, d_c, alternative="two-sided")
        t_stat, p_welch = stats.ttest_ind(d_s, d_c, equal_var=False)
        res["metrics"][col] = {
            "stem_delta_mean": round(float(d_s.mean()), 5),
            "stem_delta_med": round(float(np.median(d_s)), 5),
            "stem_wilcoxon_p": float(f"{p_ws:.3e}"),
            "ctrl_delta_mean": round(float(d_c.mean()), 5),
            "ctrl_delta_med": round(float(np.median(d_c)), 5),
            "ctrl_wilcoxon_p": float(f"{p_wc:.3e}"),
            "did_mean": round(float(d_s.mean() - d_c.mean()), 5),
            "did_mwu_p": float(f"{p_mwu:.3e}"),
            "did_welch_p": float(f"{p_welch:.3e}"),
        }
    return res


def run_twoway_user_mediation(df_in: pd.DataFrame, mediator_cols: List[str], label: str, n_boot: int = 300, seed: int = 42) -> Dict[str, object]:
    """Exact User-FE + Year-Month-FE causal mediation via Frisch-Waugh-Lovell absorption.

    Demeaning y, treated*post, YM dummies, and mediators strictly within each user_id
    gives the exact OLS solution for `y ~ treated*post + mediators + user_fe + ym_fe`.
    """
    df = df_in.copy()
    df["uid_key"] = df["site"] + "_" + df["owner_user_id"].astype(str)
    # Keep continuing users with >=2 posts pre and >=2 posts post
    cnts = df.groupby(["uid_key", "post"]).size().unstack(fill_value=0)
    keep_uids = cnts[(cnts.get(0, 0) >= 2) & (cnts.get(1, 0) >= 2)].index
    df = df[df["uid_key"].isin(keep_uids)].copy()

    df["tr_post"] = (df["treated"] * df["post"]).astype(np.float64)
    # YM dummies (drop first YM as reference)
    yms = sorted(df["ym"].unique())
    ref_ym = yms[0]
    ym_cols = []
    for ym in yms[1:]:
        cname = f"ym_{ym}"
        df[cname] = (df["ym"] == ym).astype(np.float64)
        ym_cols.append(cname)

    # Also add site x calendar_month seasonality adjustment via treated x calendar_month (11 cols;
    # main calendar_month absorbed by ym_fe, site main effect absorbed by user_fe!)
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    seas_cols = []
    for m in range(2, 13):
        cname = f"tr_m{m:02d}"
        df[cname] = ((df["treated"] == 1) & (df["month"] == m)).astype(np.float64)
        seas_cols.append(cname)

    all_cols = ["answered_14d", "tr_post"] + mediator_cols + ym_cols + seas_cols
    # Exact within-user demeaning (FWL theorem)
    gmeans = df.groupby("uid_key")[all_cols].transform("mean")
    dem = df[all_cols] - gmeans

    y = dem["answered_14d"].to_numpy(dtype=np.float64)
    X_tot = dem[["tr_post"] + ym_cols + seas_cols].to_numpy(dtype=np.float64)
    X_dir = dem[["tr_post"] + mediator_cols + ym_cols + seas_cols].to_numpy(dtype=np.float64)

    uid_codes = pd.Categorical(df["uid_key"]).codes
    sm_codes = pd.Categorical(df["site"] + "_" + df["ym"]).codes

    fit_tot_u = sm.OLS(y, X_tot).fit(cov_type="cluster", cov_kwds={"groups": uid_codes})
    fit_dir_u = sm.OLS(y, X_dir).fit(cov_type="cluster", cov_kwds={"groups": uid_codes})
    fit_tot_sm = sm.OLS(y, X_tot).fit(cov_type="cluster", cov_kwds={"groups": sm_codes})
    fit_dir_sm = sm.OLS(y, X_dir).fit(cov_type="cluster", cov_kwds={"groups": sm_codes})

    b_tot = float(fit_tot_u.params[0])
    b_dir = float(fit_dir_u.params[0])
    b_ind = b_tot - b_dir
    prop_med = float(b_ind / b_tot) if abs(b_tot) > 1e-8 else np.nan

    # Individual mediator path contributions: fit each mediator M_j ~ tr_post + ym + seas (+ user FE)
    med_paths = {}
    for j, mcol in enumerate(mediator_cols):
        ym_j = dem[mcol].to_numpy(dtype=np.float64)
        a_fit = sm.OLS(ym_j, X_tot).fit(cov_type="cluster", cov_kwds={"groups": uid_codes})
        a_j = float(a_fit.params[0])
        b_j = float(fit_dir_u.params[1 + j])
        med_paths[mcol] = {
            "a_path_tr_post_to_med": round(a_j, 5),
            "a_path_p": float(f"{a_fit.pvalues[0]:.3e}"),
            "b_path_med_to_ans14d": round(b_j, 5),
            "b_path_p": float(f"{fit_dir_u.pvalues[1 + j]:.3e}"),
            "indirect_a_times_b": round(a_j * b_j, 5),
            "share_of_total_pct": round(100.0 * (a_j * b_j) / b_tot, 2) if abs(b_tot) > 1e-8 else np.nan,
        }

    # User-cluster block bootstrap for indirect effect & proportion mediated
    rng = np.random.default_rng(seed)
    # Pre-group row indices by user for fast resampling
    order = np.argsort(uid_codes)
    sorted_u = uid_codes[order]
    splits = np.flatnonzero(np.diff(sorted_u)) + 1
    user_chunks = np.split(order, splits)
    n_u = len(user_chunks)

    # Pre-compute per-user sufficient cross-products (XtX, Xty) for ultra-fast exact cluster bootstrap!
    p_tot = X_tot.shape[1]
    p_dir = X_dir.shape[1]
    XtX_t_list = np.empty((n_u, p_tot, p_tot), dtype=np.float64)
    Xty_t_list = np.empty((n_u, p_tot), dtype=np.float64)
    XtX_d_list = np.empty((n_u, p_dir, p_dir), dtype=np.float64)
    Xty_d_list = np.empty((n_u, p_dir), dtype=np.float64)

    for i, idx in enumerate(user_chunks):
        xt = X_tot[idx]
        xd = X_dir[idx]
        yi = y[idx]
        XtX_t_list[i] = xt.T @ xt
        Xty_t_list[i] = xt.T @ yi
        XtX_d_list[i] = xd.T @ xd
        Xty_d_list[i] = xd.T @ yi

    boot_ind = np.empty(n_boot, dtype=np.float64)
    boot_prop = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u)).astype(np.float64)
        bt = np.linalg.lstsq(np.tensordot(w, XtX_t_list, axes=1), w @ Xty_t_list, rcond=None)[0][0]
        bd = np.linalg.lstsq(np.tensordot(w, XtX_d_list, axes=1), w @ Xty_d_list, rcond=None)[0][0]
        bi = bt - bd
        boot_ind[b] = bi
        boot_prop[b] = bi / bt if abs(bt) > 1e-6 else np.nan

    p_ind_boot = float(2.0 * min(np.mean(boot_ind <= 0.0), np.mean(boot_ind >= 0.0)))
    return {
        "label": label,
        "n_posts": int(len(df)),
        "n_users": int(n_u),
        "n_stem_users": int(df.loc[df["treated"] == 1, "uid_key"].nunique()),
        "n_ctrl_users": int(df.loc[df["treated"] == 0, "uid_key"].nunique()),
        "total_effect": {
            "beta": round(b_tot, 5),
            "se_user_cluster": round(float(fit_tot_u.bse[0]), 5),
            "p_user_cluster": float(f"{fit_tot_u.pvalues[0]:.3e}"),
            "se_sitemonth_cluster": round(float(fit_tot_sm.bse[0]), 5),
            "p_sitemonth_cluster": float(f"{fit_tot_sm.pvalues[0]:.3e}"),
        },
        "direct_effect": {
            "beta": round(b_dir, 5),
            "se_user_cluster": round(float(fit_dir_u.bse[0]), 5),
            "p_user_cluster": float(f"{fit_dir_u.pvalues[0]:.3e}"),
            "se_sitemonth_cluster": round(float(fit_dir_sm.bse[0]), 5),
            "p_sitemonth_cluster": float(f"{fit_dir_sm.pvalues[0]:.3e}"),
        },
        "indirect_mediated_effect": {
            "beta_indirect": round(b_ind, 5),
            "se_boot": round(float(np.nanstd(boot_ind, ddof=1)), 5),
            "ci95_boot": [round(float(np.nanquantile(boot_ind, 0.025)), 5), round(float(np.nanquantile(boot_ind, 0.975)), 5)],
            "p_boot": round(p_ind_boot, 4),
            "proportion_mediated_pct": round(100.0 * prop_med, 2),
            "prop_mediated_ci95_pct": [
                round(100.0 * float(np.nanquantile(boot_prop, 0.025)), 2),
                round(100.0 * float(np.nanquantile(boot_prop, 0.975)), 2),
            ],
        },
        "mediator_paths": med_paths,
    }


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(
        v2_dir / "v2_questions_2018_2024.parquet",
        columns=[
            "site", "group", "treated", "post_id", "ym", "owner_user_id",
            "n_words", "log_words", "has_code", "has_latex", "n_tags",
            "has_hw_tag", "has_hw_cue", "has_att_cue", "answered_14d", "closed_14d",
        ],
    )
    df = df_q[df_q["treated"].isin([0, 1])].copy()
    df["post"] = (df["ym"] >= "2022-12").astype(int)
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["has_hw_any"] = np.maximum(df["has_hw_tag"], df["has_hw_cue"]).astype(np.float64)
    df["struct_index"] = df["log_words"] + 0.5 * df["has_code"] + 0.5 * df["has_latex"]
    df["log_words_sq"] = df["log_words"] ** 2

    out: Dict[str, object] = {
        "experiment": "exp11_mechanism_mediation_and_quantile_shift",
        "n_main_panel_questions": int(len(df)),
    }

    # =========================================================================
    # PART A: Whole-Distribution Quantile DiD (14 sites x 74 months = 1,036)
    # =========================================================================
    print("[Part A] Computing 14-site monthly quantile DiD (Q10..Q90)...", flush=True)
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
            q_label = f"q{int(round(q * 100))}"
            row[f"lw_{q_label}"] = float(v_lw)
            row[f"si_{q_label}"] = float(v_si)
        q_rows.append(row)
    q_panel = pd.DataFrame(q_rows).sort_values(["site", "ym"]).reset_index(drop=True)

    quantile_did: Dict[str, Dict[str, object]] = {"log_words": {}, "struct_index": {}}
    for prefix, key in [("lw", "log_words"), ("si", "struct_index")]:
        for q_label in ["q10", "q25", "q50", "q75", "q90"]:
            col = f"{prefix}_{q_label}"
            twfe = run_twfe_did(q_panel, col, n_boot=1000, seed=42)
            sdid = fit_sdid_alg4_exact(q_panel, col, treat_ym="2022-12", n_placebo=210)
            quantile_did[key][q_label] = {
                **twfe,
                "sdid_tau": round(float(sdid["tau_sdid"]), 5),
                "sdid_se_alg4": round(float(sdid["se_placebo_alg4"]), 5),
                "sdid_p_exact": round(float(sdid["p_exact_randomization"]), 4),
            }
    out["part_a_quantile_did_14sites"] = quantile_did

    # =========================================================================
    # PART B: Within-User Real vs. Symmetric-Window vs. Pre-AI Aging Placebo
    # =========================================================================
    print("[Part B] Computing within-user real vs. symmetric & pre-AI aging placebos...", flush=True)
    out["part_b_within_user_and_aging_placebos"] = {
        "real_full_window": compute_within_user_window(df, "2018-01", "2022-11", "2022-12", "2024-02", min_posts=2),
        "real_symmetric_15m": compute_within_user_window(df, "2021-09", "2022-11", "2022-12", "2024-02", min_posts=2),
        "placebo_pre_ai_split_2020_12": compute_within_user_window(df, "2018-01", "2020-11", "2020-12", "2022-11", min_posts=2),
        "placebo_pre_ai_symmetric_15m": compute_within_user_window(df, "2020-06", "2021-08", "2021-09", "2022-11", min_posts=2),
    }

    # =========================================================================
    # PART C: Cohort Composition vs. Within-User Behavioral Decomposition
    # =========================================================================
    print("[Part C] Computing Cohort Composition vs. Behavioral Decomposition...", flush=True)
    df["uid_key"] = df["site"] + "_" + df["owner_user_id"].astype(str)
    valid_u = df[df["owner_user_id"] > 0]
    u_periods = valid_u.groupby("uid_key")["post"].agg(["min", "max"])
    cont_uids = set(u_periods[(u_periods["min"] == 0) & (u_periods["max"] == 1)].index)

    def assign_cohort(sub_df: pd.DataFrame) -> np.ndarray:
        coh = np.where(
            sub_df["owner_user_id"] <= 0,
            "anon_deleted",
            np.where(
                sub_df["uid_key"].isin(cont_uids),
                "continuing",
                np.where(sub_df["post"] == 0, "churned_pre_only", "new_post_only"),
            ),
        )
        return coh

    df["cohort"] = assign_cohort(df)
    decomp: Dict[str, object] = {}
    for dom_name, tr_val in [("stem", 1), ("control", 0)]:
        sub = df[df["treated"] == tr_val]
        pre = sub[sub["post"] == 0]
        post = sub[sub["post"] == 1]

        dom_info: Dict[str, object] = {
            "n_pre_posts": int(len(pre)),
            "n_post_posts": int(len(post)),
            "cohorts": {},
            "kitagawa_decomposition": {},
        }
        for cname in ["continuing", "churned_pre_only", "new_post_only", "anon_deleted"]:
            g0 = pre[pre["cohort"] == cname]
            g1 = post[post["cohort"] == cname]
            dom_info["cohorts"][cname] = {
                "share_pre": round(len(g0) / len(pre), 5),
                "share_post": round(len(g1) / len(post), 5),
                "n_pre": int(len(g0)),
                "n_post": int(len(g1)),
                "lw_pre": round(float(g0["log_words"].mean()), 5) if len(g0) else None,
                "lw_post": round(float(g1["log_words"].mean()), 5) if len(g1) else None,
                "si_pre": round(float(g0["struct_index"].mean()), 5) if len(g0) else None,
                "si_post": round(float(g1["struct_index"].mean()), 5) if len(g1) else None,
                "ans14_pre": round(float(g0["answered_14d"].mean()), 5) if len(g0) else None,
                "ans14_post": round(float(g1["answered_14d"].mean()), 5) if len(g1) else None,
            }

        # Exact 2-bucket Kitagawa decomposition: Continuing vs Non-Continuing (Turnover + Anon)
        c0 = pre[pre["cohort"] == "continuing"]
        c1 = post[post["cohort"] == "continuing"]
        o0 = pre[pre["cohort"] != "continuing"]
        o1 = post[post["cohort"] != "continuing"]
        w0_c, w1_c = len(c0) / len(pre), len(c1) / len(post)
        w0_o, w1_o = 1.0 - w0_c, 1.0 - w1_c

        for mcol in ["log_words", "struct_index", "answered_14d"]:
            agg_pre = float(pre[mcol].mean())
            agg_post = float(post[mcol].mean())
            total_delta = agg_post - agg_pre
            mc0, mc1 = float(c0[mcol].mean()), float(c1[mcol].mean())
            mo0, mo1 = float(o0[mcol].mean()), float(o1[mcol].mean())

            # Kitagawa symmetric weights:
            # Δ = 0.5*(w0_c+w1_c)*(mc1-mc0) + 0.5*(w0_o+w1_o)*(mo1-mo0) + (w1_c-w0_c)*0.5*(mc0+mc1 - mo0-mo1)
            within_cont = 0.5 * (w0_c + w1_c) * (mc1 - mc0)
            turnover_diff = 0.5 * (w0_o + w1_o) * (mo1 - mo0)
            share_shift = (w1_c - w0_c) * 0.5 * ((mc0 + mc1) - (mo0 + mo1))
            dom_info["kitagawa_decomposition"][mcol] = {
                "agg_pre": round(agg_pre, 5),
                "agg_post": round(agg_post, 5),
                "total_delta": round(total_delta, 5),
                "continuing_pre": round(mc0, 5),
                "continuing_post": round(mc1, 5),
                "continuing_delta": round(mc1 - mc0, 5),
                "non_continuing_pre": round(mo0, 5),
                "non_continuing_post": round(mo1, 5),
                "non_continuing_delta": round(mo1 - mo0, 5),
                "comp_within_continuing": round(within_cont, 5),
                "comp_turnover_entrants_vs_churned": round(turnover_diff, 5),
                "comp_continuing_share_shift": round(share_shift, 5),
                "check_sum_err": round((within_cont + turnover_diff + share_shift) - total_delta, 8),
            }
        decomp[dom_name] = dom_info
    out["part_c_cohort_decomposition"] = decomp

    # =========================================================================
    # PART D: Two-Way (User FE + YM FE) Causal Mediation of Answerability Drop
    # =========================================================================
    print("[Part D] Running Exact Two-Way FE Causal Mediation (Full 2018-2024 + Hash-Novelty 2019-2024)...", flush=True)
    med_base = ["log_words", "has_code", "has_latex", "n_tags", "has_hw_any", "has_att_cue"]
    med_full_res = run_twoway_user_mediation(
        df[df["owner_user_id"] > 0],
        mediator_cols=med_base,
        label="full_2018_2024_structural_mediators",
        n_boot=300,
        seed=42,
    )

    df_h = pd.read_parquet(v2_dir / "v2_question_hash_novelty.parquet")
    df_sub = df[df["owner_user_id"] > 0].merge(df_h[["site", "post_id", "hash_nn5_novelty"]], on=["site", "post_id"], how="inner")
    med_nov_res = run_twoway_user_mediation(
        df_sub,
        mediator_cols=med_base + ["hash_nn5_novelty"],
        label="2019_07_2024_02_with_zero_oov_hash_novelty",
        n_boot=300,
        seed=42,
    )
    out["part_d_causal_mediation"] = {
        "full_2018_2024": med_full_res,
        "with_zero_oov_hash_novelty_2019_2024": med_nov_res,
    }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = ROOT / "experiments" / "exp11_mechanism_mediation_and_quantile_shift_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
