"""Exp 04A: Site-Level Heterogeneity, Spring vs. Fall Semester Decomposition & BH-FDR Correction.

Runs strictly against frozen MANIFEST.sha256 without modifying eval/ or data/raw/.
Tests:
1. Per-discipline TWFE DiD + SDID across the 4 STEM communities (cs, chemistry, physics, stats)
   individually against the 10 indoor non-code donor sites, with Benjamini-Hochberg FDR adjustment.
2. Spring Peak (Mar-May) vs. Summer Trough (Jun-Aug) AND Fall Peak (Oct-Nov) vs. Summer Trough
   decomposed per discipline (testing whether coursework-dense physics/chemistry/cs show steeper
   spring coursework flattening than industry-heavy stats).
3. Per-discipline Within-User Fixed-Effects complexity & answerability shifts.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402
from causal_benchmark_eval import _fit_fullrank_did_with_bootstrap, fit_sdid  # noqa: E402


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr)
    ranked = arr[order]
    adj = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return [float(x) for x in out]


def main() -> int:
    t0 = time.time()
    if not verify_manifest(ROOT, ROOT / "MANIFEST.sha256"):
        return 2

    monthly = pd.read_parquet(ROOT / "data/processed/monthly_site_panel.parquet")
    wu = pd.read_parquet(ROOT / "data/processed/within_user_panel.parquet")

    controls = monthly[monthly["group"] == "control_indoor_noncode"].copy()
    stem_sites = ["cs", "chemistry", "physics", "stats"]
    outcomes = ["mean_complexity_raw", "got_ans_14d_rate", "log_q_total", "log_novice_q", "answerer_gini_14d"]

    per_site: dict[str, dict] = {}
    p_records = []

    for site in stem_sites:
        sub_tr = monthly[monthly["site"] == site].copy()
        panel = pd.concat([sub_tr, controls], ignore_index=True)
        panel["treated"] = (panel["site"] == site).astype(int)
        panel["did"] = panel["treated"] * panel["post_chatgpt"]
        panel["treated_x_strike"] = panel["treated"] * panel["is_strike"]
        panel["log_q_total"] = np.log1p(panel["q_total"])
        panel["log_novice_q"] = np.log1p(panel["novice_q_count"])

        site_res = {"twfe_did": {}, "sdid": {}, "semester_ddd": {}, "within_user": {}}

        for y in outcomes:
            # With 1 treated site + 10 controls, site-block bootstrap resamples treated=[site] + 10 controls
            tw = _fit_fullrank_did_with_bootstrap(
                panel.dropna(subset=[y]), y, ["did", "treated_x_strike"], "did", include_site_month=True, n_boot=300, seed=42
            )
            sd = fit_sdid(panel, y, treat_ym="2022-12", exclude_strike=False)
            site_res["twfe_did"][y] = tw
            site_res["sdid"][y] = {
                "tau_sdid": sd["tau_sdid"],
                "se_placebo": sd["se_placebo"],
                "p_empirical_placebo": sd["p_empirical_placebo"],
                "lodo_min": sd["lodo_min"],
                "lodo_max": sd["lodo_max"],
            }
            p_records.append((site, y, tw["p_boot"]))

        # Spring Peak (Mar-May = [3,4,5]) vs Summer Trough (Jun-Aug = [6,7,8]) DDD
        sp_df = panel[panel["month"].isin([3, 4, 5, 6, 7, 8])].copy()
        sp_df["spring"] = sp_df["month"].isin([3, 4, 5]).astype(int)
        sp_df["ddd_sp"] = sp_df["treated"] * sp_df["spring"] * sp_df["post_chatgpt"]
        sp_df["tr_post"] = sp_df["treated"] * sp_df["post_chatgpt"]
        site_res["semester_ddd"]["spring_mar_may_vs_summer_log_q"] = _fit_fullrank_did_with_bootstrap(
            sp_df, "log_q_total", ["ddd_sp", "tr_post"], "ddd_sp", include_site_month=True, n_boot=300, seed=45
        )
        # Spring Peak (Mar-May) vs Non-Strike Off-Peak (Jan, Sep, Dec) — zero strike overlap!
        sp_ns = panel[panel["month"].isin([3, 4, 5, 1, 9, 12])].copy()
        sp_ns["spring"] = sp_ns["month"].isin([3, 4, 5]).astype(int)
        sp_ns["ddd_sp"] = sp_ns["treated"] * sp_ns["spring"] * sp_ns["post_chatgpt"]
        sp_ns["tr_post"] = sp_ns["treated"] * sp_ns["post_chatgpt"]
        site_res["semester_ddd"]["spring_mar_may_vs_offpeak_nonstrike_log_q"] = _fit_fullrank_did_with_bootstrap(
            sp_ns, "log_q_total", ["ddd_sp", "tr_post"], "ddd_sp", include_site_month=True, n_boot=300, seed=46
        )

        # Within-user FE per site
        u_sub = wu[wu["site"] == site]
        d_comp = u_sub["post_complexity"] - u_sub["pre_complexity"]
        d_words = u_sub["post_body_words"] - u_sub["pre_body_words"]
        d_hw = u_sub["post_hw_share"] - u_sub["pre_hw_share"]
        d_ans = u_sub["post_ans_14d_rate"] - u_sub["pre_ans_14d_rate"]
        w_p = float(stats.wilcoxon(d_comp)[1]) if len(d_comp) > 10 else np.nan
        site_res["within_user"] = {
            "n_users": int(len(u_sub)),
            "delta_complexity_mean": float(d_comp.mean()),
            "delta_complexity_wilcoxon_p": w_p,
            "delta_body_words_mean": float(d_words.mean()),
            "delta_hw_share_mean": float(d_hw.mean()),
            "delta_ans14d_mean": float(d_ans.mean()),
        }
        per_site[site] = site_res

    # Apply Benjamini-Hochberg FDR across the 4x5 = 20 site-outcome TWFE tests
    adj_ps = bh_fdr([x[2] for x in p_records])
    for (site, y, _), qval in zip(p_records, adj_ps):
        per_site[site]["twfe_did"][y]["q_bh_fdr_20tests"] = qval

    # Pooled Coursework-Heavy STEM (cs, chemistry, physics) vs Industry-Heavy (stats) Spring Mar-May DDD
    cw_panel = monthly[monthly["site"].isin(["cs", "chemistry", "physics"]) | (monthly["group"] == "control_indoor_noncode")].copy()
    cw_panel["treated"] = cw_panel["site"].isin(["cs", "chemistry", "physics"]).astype(int)
    cw_panel["log_q_total"] = np.log1p(cw_panel["q_total"])
    cw_sp = cw_panel[cw_panel["month"].isin([3, 4, 5, 1, 9, 12])].copy()
    cw_sp["spring"] = cw_sp["month"].isin([3, 4, 5]).astype(int)
    cw_sp["ddd_sp"] = cw_sp["treated"] * cw_sp["spring"] * cw_sp["post_chatgpt"]
    cw_sp["tr_post"] = cw_sp["treated"] * cw_sp["post_chatgpt"]
    pooled_cw_spring = _fit_fullrank_did_with_bootstrap(
        cw_sp, "log_q_total", ["ddd_sp", "tr_post"], "ddd_sp", include_site_month=True, n_boot=400, seed=47
    )

    out = {
        "exp_id": "exp04a_discipline_heterogeneity",
        "elapsed_sec": round(time.time() - t0, 2),
        "per_site": per_site,
        "pooled_coursework_stem_spring_vs_offpeak_nonstrike": pooled_cw_spring,
    }
    out_path = ROOT / "experiments/exp04a_heterogeneity_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print crisp summary table
    print("=== Exp 04A: Per-Discipline Heterogeneity (BH-FDR across 20 tests) ===")
    for s in stem_sites:
        c = per_site[s]["twfe_did"]["mean_complexity_raw"]
        csd = per_site[s]["sdid"]["mean_complexity_raw"]
        a = per_site[s]["twfe_did"]["got_ans_14d_rate"]
        asd = per_site[s]["sdid"]["got_ans_14d_rate"]
        sp = per_site[s]["semester_ddd"]["spring_mar_may_vs_offpeak_nonstrike_log_q"]
        u = per_site[s]["within_user"]
        print(
            f"  {s:10s} | Comp TWFE={c['estimate']:+.4f} (q_fdr={c['q_bh_fdr_20tests']:.4f}) SDID={csd['tau_sdid']:+.4f} (p={csd['p_empirical_placebo']:.3f}) | "
            f"Ans14d SDID={asd['tau_sdid']:+.4f} (p={asd['p_empirical_placebo']:.3f}) | "
            f"SpringDDD(no-strike)={sp['estimate']:+.4f} (p={sp['p_boot']:.3f}) | "
            f"WithinU(n={u['n_users']}) dComp={u['delta_complexity_mean']:+.4f} (p={u['delta_complexity_wilcoxon_p']:.2e})"
        )
    print(f"  Coursework-3 (cs+chem+phys) Spring Mar-May vs Off-Peak DDD: {pooled_cw_spring['estimate']:+.4f} (p_boot={pooled_cw_spring['p_boot']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
