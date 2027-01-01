"""Exp 10: Expanded G>=10 (All 4 STEM + Expanded Controls) 2018-2026 Multi-Wave Causal Panel.

Upgrades Pillar 4 (Exp 05 / 05B, G=5: 3 STEM vs 2 Controls) using the expanded Stack Exchange
API v2.3 cache (`data/processed_v2/se_api_17sites_cache.json` produced by `exp05c_expand_17sites_api.py`).

Zero modification to MANIFEST.sha256 frozen files. Computes:
  1. Seam-continuity audit across all complete sites (2023-01..2024-02 14-month overlap:
     Pearson r, mean API/Dump ratio, end-of-overlap ratio, and Roomba deletion age slope).
  2. Multi-Wave Full-Rank TWFE DiD (Site x Month FE + YM FE) for Wave 1 (2022-12..2024-04),
     Wave 2 (2024-05..2026-11), and split Wave 2a (2024-05..2025-12) vs Wave 2b (2026-01..11),
     with Site-Clustered SEs, Stratified Site-Block Bootstrap (B=1000), and Newey-West HAC(6,12).
  3. Roomba Deletion-Slope Sensitivity Bounds across 3 seam scalings (Uncalibrated Raw API,
     Mean-Overlap-Ratio, End-of-Overlap-Ratio).
  4. Strictly Valid Arkhangelsky (AER 2021) Algorithm-4 SDID (exact enumeration of all
     C(N_co, N_tr) combinations when <=210, zero lambda leakage!) on Wave 1, Wave 2, Wave 2a, Wave 2b.
  5. Per-site 2018-2022 vs 2026 volume contraction table (adding `stats` and all newly fetched controls).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402
from exp06_corrected_sdid_and_heterogeneity import fit_sdid_alg4_exact  # noqa: E402


def boot_multiwave(df: pd.DataFrame, y_col: str, reg_cols: List[str], n_boot: int = 1000, seed: int = 42) -> Dict[str, Dict[str, object]]:
    yms = sorted(df["ym"].unique())
    ym_mat = np.column_stack([(df["ym"] == ym).to_numpy(dtype=np.float64) for ym in yms[1:]])
    X_raw = np.column_stack([df[c].to_numpy(dtype=np.float64) for c in reg_cols] + [ym_mat])
    y = df[y_col].to_numpy(dtype=np.float64)
    sm_codes = pd.Categorical(df["site"].astype(str) + "_" + df["month"].astype(str)).codes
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
    X_chk, _ = _build_fullrank_fe_matrix(df, reg_cols=reg_cols, include_site_month=True)
    coef_chk = np.linalg.lstsq(X_chk, y, rcond=None)[0][:len(reg_cols)]
    coef_fwl = np.linalg.lstsq(XtX_s.sum(axis=0), Xty_s.sum(axis=0), rcond=None)[0][:len(reg_cols)]
    assert np.allclose(coef_fwl, coef_chk, atol=1e-8), f"FWL boot parity mismatch: {coef_fwl} vs {coef_chk}"

    rng = np.random.default_rng(seed)
    k = len(reg_cols)
    draws = np.empty((n_boot, k), dtype=np.float64)
    for b in range(n_boot):
        w = np.zeros(len(sites_all), dtype=np.float64)
        for idx in rng.choice(tr_idx, size=len(tr_idx), replace=True):
            w[idx] += 1.0
        for idx in rng.choice(co_idx, size=len(co_idx), replace=True):
            w[idx] += 1.0
        coef = np.linalg.lstsq(np.tensordot(w, XtX_s, axes=1), w @ Xty_s, rcond=None)[0]
        draws[b, :] = coef[:k]

    res = {}
    for j, rc in enumerate(reg_cols):
        arr = draws[:, j]
        p_boot = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        res[rc] = {
            "se_boot": round(float(arr.std(ddof=1)), 4),
            "p_boot": round(p_boot, 4),
            "ci95_boot": [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)],
        }
    return res


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    treated_set = set(cfg["treated_stem"])
    control_set = set(cfg["control_indoor_noncode"])
    companion_set = set(cfg["companion_educator_academia"])

    cache_path = ROOT / "data" / "processed_v2" / "se_api_17sites_cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing API cache: {cache_path}. Run exp05c_expand_17sites_api.py first.")
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    target_yms = [f"{y:04d}-{m:02d}" for y in range(2023, 2027) for m in range(1, 13) if f"{y:04d}-{m:02d}" <= "2026-11"]
    n_target = len(target_yms)

    # Identify all sites with 100% complete 2023-01..2026-11 coverage
    all_sites = cfg["treated_stem"] + cfg["control_indoor_noncode"] + cfg["companion_educator_academia"]
    complete_sites = []
    partial_counts = {}
    for s in all_sites:
        cnt = sum(1 for ym in target_yms if f"{s}|{ym}" in cache)
        partial_counts[s] = cnt
        if cnt == n_target:
            complete_sites.append(s)

    main_complete = [s for s in complete_sites if s in treated_set or s in control_set]
    tr_complete = [s for s in main_complete if s in treated_set]
    co_complete = [s for s in main_complete if s in control_set]
    comp_complete = [s for s in complete_sites if s in companion_set]
    print(f"[Coverage] Complete main sites: G={len(main_complete)} ({len(tr_complete)} STEM: {tr_complete} | {len(co_complete)} Controls: {co_complete}) + {len(comp_complete)} companion", flush=True)

    monthly = pd.read_parquet(ROOT / "data" / "processed" / "monthly_site_panel.parquet")

    # Build API dataframe for all complete sites
    api_rows = []
    for s in complete_sites:
        grp = "treated_stem" if s in treated_set else ("control_indoor_noncode" if s in control_set else "companion_educator_academia")
        for ym in target_yms:
            api_rows.append({
                "site": s,
                "group": grp,
                "ym": ym,
                "year": int(ym[:4]),
                "month": int(ym[5:7]),
                "api_q_total": int(cache[f"{s}|{ym}"]),
            })
    api_df = pd.DataFrame(api_rows)

    # 1. Seam Overlap Audit (2023-01..2024-02, 14 months)
    overlap = monthly[monthly["site"].isin(complete_sites) & monthly["ym"].between("2023-01", "2024-02")].merge(
        api_df, on=["site", "group", "ym", "year", "month"], how="inner"
    ).sort_values(["site", "ym"]).reset_index(drop=True)
    overlap["ratio"] = overlap["api_q_total"] / overlap["q_total"].clip(lower=1)
    overlap["t_idx"] = overlap.groupby("site").cumcount()

    seam_audit = {}
    mean_ratios = {}
    end_ratios = {}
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
            "n_overlap_months": int(len(g)),
            "pearson_r": round(r_val, 4),
            "mean_api_dump_ratio": round(mr, 4),
            "end_overlap_ratio": round(er, 4),
            "roomba_age_slope_per_mo": round(slope, 5),
        }

    # 2. Construct unified 2018-01..2026-11 panel (Archive <= 2024-02, SE API >= 2024-03)
    arch_part = monthly[monthly["site"].isin(complete_sites) & (monthly["ym"] <= "2024-02")][
        ["site", "group", "ym", "year", "month", "q_total"]
    ].copy()
    arch_part["source"] = "archive_dump"
    arch_part["q_total_raw"] = arch_part["q_total"].astype(float)
    arch_part["q_total_cal"] = arch_part["q_total"].astype(float)
    arch_part["q_total_end_cal"] = arch_part["q_total"].astype(float)

    api_part = api_df[api_df["ym"] >= "2024-03"].copy()
    api_part["source"] = "se_api_v23"
    api_part["q_total_raw"] = api_part["api_q_total"].astype(float)
    api_part["q_total_cal"] = api_part["api_q_total"] / api_part["site"].map(mean_ratios)
    api_part["q_total_end_cal"] = api_part["api_q_total"] / api_part["site"].map(end_ratios)

    ext_all = pd.concat([
        arch_part[["site", "group", "ym", "year", "month", "source", "q_total_raw", "q_total_cal", "q_total_end_cal"]],
        api_part[["site", "group", "ym", "year", "month", "source", "q_total_raw", "q_total_cal", "q_total_end_cal"]],
    ], ignore_index=True).sort_values(["site", "ym"]).reset_index(drop=True)

    ext_all["treated"] = np.where(ext_all["group"] == "treated_stem", 1, np.where(ext_all["group"] == "control_indoor_noncode", 0, -1))
    ext_all["log_q_raw"] = np.log1p(ext_all["q_total_raw"])
    ext_all["log_q_cal"] = np.log1p(ext_all["q_total_cal"])
    ext_all["log_q_end_cal"] = np.log1p(ext_all["q_total_end_cal"])
    ext_all["wave1"] = ((ext_all["ym"] >= "2022-12") & (ext_all["ym"] <= "2024-04")).astype(int)
    ext_all["wave2"] = (ext_all["ym"] >= "2024-05").astype(int)
    ext_all["wave2a"] = ((ext_all["ym"] >= "2024-05") & (ext_all["ym"] <= "2025-12")).astype(int)
    ext_all["wave2b"] = (ext_all["ym"] >= "2026-01").astype(int)
    ext_all["did_w1"] = ext_all["treated"] * ext_all["wave1"]
    ext_all["did_w2"] = ext_all["treated"] * ext_all["wave2"]
    ext_all["did_w2a"] = ext_all["treated"] * ext_all["wave2a"]
    ext_all["did_w2b"] = ext_all["treated"] * ext_all["wave2b"]

    panel_out = ROOT / "data" / "processed_v2" / "expanded_2018_2026_panel_v2.parquet"
    ext_all.to_parquet(panel_out, index=False)

    # Per-site contraction summary (Pre 2018-2022 vs W1 vs 2025 vs 2026)
    site_summary = {}
    for s in complete_sites:
        g = ext_all[ext_all["site"] == s]
        pre_m = float(g[g["ym"] <= "2022-11"]["q_total_cal"].mean())
        w1_m = float(g[(g["ym"] >= "2022-12") & (g["ym"] <= "2024-04")]["q_total_cal"].mean())
        y25_m = float(g[(g["ym"] >= "2025-01") & (g["ym"] <= "2025-12")]["q_total_cal"].mean())
        y26_m = float(g[g["ym"] >= "2026-01"]["q_total_cal"].mean())
        y26_raw = float(g[g["ym"] >= "2026-01"]["q_total_raw"].mean())
        site_summary[s] = {
            "group": str(g["group"].iloc[0]),
            "pre_q_per_mo": round(pre_m, 1),
            "w1_q_per_mo": round(w1_m, 1),
            "y2025_q_per_mo": round(y25_m, 1),
            "y2026_q_per_mo_cal": round(y26_m, 1),
            "y2026_q_per_mo_raw": round(y26_raw, 1),
            "pct_change_2026_vs_pre": round(100.0 * (y26_m - pre_m) / pre_m, 1),
            "log_change_2026_vs_pre": round(float(np.log1p(y26_m) - np.log1p(pre_m)), 4),
        }

    # Main Causal Panel (treated in {0, 1})
    ext = ext_all[ext_all["treated"].isin([0, 1])].copy().reset_index(drop=True)

    # 3. Full-Rank TWFE DiD: (a) W1 + W2, (b) W1 + W2a + W2b
    print("[TWFE] Running expanded G-site Multi-Wave TWFE + Clustered + Bootstrap + HAC...", flush=True)
    X_w12, _ = _build_fullrank_fe_matrix(ext, ["did_w1", "did_w2"], include_site_month=True)
    y_cal = ext["log_q_cal"].to_numpy(dtype=np.float64)
    fit_cl = sm.OLS(y_cal, X_w12).fit(cov_type="cluster", cov_kwds={"groups": ext["site"].to_numpy()})
    fit_hac6 = sm.OLS(y_cal, X_w12).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    fit_hac12 = sm.OLS(y_cal, X_w12).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    boot_w12 = boot_multiwave(ext, "log_q_cal", ["did_w1", "did_w2"], n_boot=1000, seed=42)

    R_acc = np.zeros((1, X_w12.shape[1]))
    R_acc[0, 0] = -1.0
    R_acc[0, 1] = 1.0
    acc_p_cl = float(fit_cl.wald_test(R_acc, scalar=True).pvalue)
    acc_p_hac12 = float(fit_hac12.wald_test(R_acc, scalar=True).pvalue)

    # Split W1 / W2a / W2b
    X_sp, _ = _build_fullrank_fe_matrix(ext, ["did_w1", "did_w2a", "did_w2b"], include_site_month=True)
    f_sp_cl = sm.OLS(y_cal, X_sp).fit(cov_type="cluster", cov_kwds={"groups": ext["site"].to_numpy()})
    f_sp_hac12 = sm.OLS(y_cal, X_sp).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    boot_sp = boot_multiwave(ext, "log_q_cal", ["did_w1", "did_w2a", "did_w2b"], n_boot=1000, seed=42)

    # Roomba Bounds across 3 scalings
    roomba_bounds = {}
    for spec, ycol in [
        ("uncalibrated_raw_api", "log_q_raw"),
        ("mean_overlap_ratio_cal", "log_q_cal"),
        ("end_overlap_ratio_bound", "log_q_end_cal"),
    ]:
        yv = ext[ycol].to_numpy(dtype=np.float64)
        fc = sm.OLS(yv, X_w12).fit(cov_type="cluster", cov_kwds={"groups": ext["site"].to_numpy()})
        fh = sm.OLS(yv, X_w12).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        fsp_c = sm.OLS(yv, X_sp).fit(cov_type="cluster", cov_kwds={"groups": ext["site"].to_numpy()})
        fsp_h = sm.OLS(yv, X_sp).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        roomba_bounds[spec] = {
            "w1_est": round(float(fc.params[0]), 4),
            "w2_est": round(float(fc.params[1]), 4),
            "w2_p_cluster": round(float(fc.pvalues[1]), 4),
            "w2_p_hac12": round(float(fh.pvalues[1]), 4),
            "w2b_2026_est": round(float(fsp_c.params[2]), 4),
            "w2b_2026_p_cluster": round(float(fsp_c.pvalues[2]), 4),
            "w2b_2026_p_hac12": round(float(fsp_h.pvalues[2]), 4),
        }

    # 4. Exact Arkhangelsky Algorithm-4 SDID across expanded G sites!
    print("[SDID] Running strictly valid Arkhangelsky Alg-4 SDID on Wave 1, Wave 2, Wave 2a, Wave 2b...", flush=True)
    sdid_res = {}
    if len(co_complete) >= len(tr_complete) + 2:
        # For each post window, subset strictly to Pre (<=2022-11) + that post window
        sdid_windows = [
            ("wave1_2022_12_to_2024_04", (ext["ym"] <= "2022-11") | (ext["wave1"] == 1), "2022-12"),
            ("wave2_full_2024_05_to_2026_11", (ext["ym"] <= "2022-11") | (ext["wave2"] == 1), "2024-05"),
            ("wave2a_2024_05_to_2025_12", (ext["ym"] <= "2022-11") | (ext["wave2a"] == 1), "2024-05"),
            ("wave2b_2026_01_to_2026_11", (ext["ym"] <= "2022-11") | (ext["wave2b"] == 1), "2026-01"),
        ]
        for wname, mask, tym in sdid_windows:
            sub = ext[mask].copy()
            s_out = fit_sdid_alg4_exact(sub, "log_q_cal", treat_ym=tym, n_placebo=210)
            sdid_res[wname] = {
                "tau": round(float(s_out["tau_sdid"]), 4),
                "tau_lam_ridge01": round(float(s_out["tau_sdid_lam_ridge01"]), 4),
                "se_alg4": round(float(s_out["se_placebo_alg4"]), 4),
                "p_norm": round(float(s_out["p_normal_alg4"]), 4),
                "p_exact_rand": round(float(s_out["p_exact_randomization"]), 4),
                "n_placebo_combos": int(s_out["n_placebo_combos"]),
                "exact_enumeration": bool(s_out["exact_enumeration"]),
            }

    out = {
        "experiment": "exp10_expanded_2026_panel_causal",
        "coverage": {
            "G_main": len(main_complete),
            "n_treated_stem": len(tr_complete),
            "n_control_indoor": len(co_complete),
            "treated_sites": tr_complete,
            "control_sites": co_complete,
            "companion_sites_complete": comp_complete,
            "n_site_months_main": int(len(ext)),
            "cached_cells_per_site": partial_counts,
        },
        "seam_overlap_audit": seam_audit,
        "per_site_volume_summary": site_summary,
        "multiwave_twfe_w1_w2": {
            "w1_est": round(float(fit_cl.params[0]), 4),
            "w2_est": round(float(fit_cl.params[1]), 4),
            "w2_minus_w1": round(float(fit_cl.params[1] - fit_cl.params[0]), 4),
            "site_clustered": {
                "w1_se": round(float(fit_cl.bse[0]), 4), "w1_p": round(float(fit_cl.pvalues[0]), 4),
                "w2_se": round(float(fit_cl.bse[1]), 4), "w2_p": round(float(fit_cl.pvalues[1]), 4),
                "acc_w2_minus_w1_p": round(acc_p_cl, 4),
            },
            "site_block_bootstrap": boot_w12,
            "newey_west_hac6": {
                "w1_se": round(float(fit_hac6.bse[0]), 4), "w1_p": round(float(fit_hac6.pvalues[0]), 4),
                "w2_se": round(float(fit_hac6.bse[1]), 4), "w2_p": round(float(fit_hac6.pvalues[1]), 4),
            },
            "newey_west_hac12": {
                "w1_se": round(float(fit_hac12.bse[0]), 4), "w1_p": round(float(fit_hac12.pvalues[0]), 4),
                "w2_se": round(float(fit_hac12.bse[1]), 4), "w2_p": round(float(fit_hac12.pvalues[1]), 4),
                "acc_w2_minus_w1_p": round(acc_p_hac12, 4),
            },
        },
        "multiwave_twfe_split_w1_w2a_w2b": {
            "w1_2022_12_to_2024_04": {
                "est": round(float(f_sp_cl.params[0]), 4),
                "se_cl": round(float(f_sp_cl.bse[0]), 4), "p_cl": round(float(f_sp_cl.pvalues[0]), 4),
                "p_hac12": round(float(f_sp_hac12.pvalues[0]), 4), **boot_sp["did_w1"],
            },
            "w2a_2024_05_to_2025_12": {
                "est": round(float(f_sp_cl.params[1]), 4),
                "se_cl": round(float(f_sp_cl.bse[1]), 4), "p_cl": round(float(f_sp_cl.pvalues[1]), 4),
                "p_hac12": round(float(f_sp_hac12.pvalues[1]), 4), **boot_sp["did_w2a"],
            },
            "w2b_2026_01_to_2026_11": {
                "est": round(float(f_sp_cl.params[2]), 4),
                "se_cl": round(float(f_sp_cl.bse[2]), 4), "p_cl": round(float(f_sp_cl.pvalues[2]), 4),
                "p_hac12": round(float(f_sp_hac12.pvalues[2]), 4), **boot_sp["did_w2b"],
            },
        },
        "roomba_deletion_sensitivity_bounds": roomba_bounds,
        "alg4_sdid_expanded": sdid_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = ROOT / "experiments" / "exp10_expanded_2026_panel_causal_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
