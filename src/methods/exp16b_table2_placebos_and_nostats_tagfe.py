"""Exp 16B: Complete Table 2 Word-Count Placebos/No-Strike/SDID & Stats-Excluded Tag-FE / Homework Placebo.

Closes the final two remaining Kill-Argument Run 2 Adjudicator demands (P_2, P_3)
without modifying any MANIFEST.sha256 frozen files:
  1. No-Strike Est., Alg-4 SDID (210-combo), Placebo 2020-12, and Placebo 2021-12
     (with site-clustered, exact C(14,4)=1,001 RI, and Webb-6 WCB) for 14-site
     `mean_lw` and `lw_q25`.
  2. `stats`-excluded (G=13, exact C(13,3)=286 RI & Webb-6 WCB) Top-100 Tag-FE
     on `log_words` and `struct_index` (real + pre-AI placebos).
  3. `stats`-excluded User+YM FE symmetric 15m Real vs Pre-AI Placebo on `has_hw_any`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src" / "methods"))
from verify_manifest import verify_manifest  # noqa: E402
from exp06_corrected_sdid_and_heterogeneity import fit_sdid_alg4_exact  # noqa: E402
from exp16_kill_argument_falsification_suite import (  # noqa: E402
    exact_ri_and_wcb_general,
    fit_user_ym_fe_with_site_wcb,
    run_14site_tag_fe_exact_ri_wcb,
)


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"

    v2_dir = ROOT / "data" / "processed_v2"
    df_q = pd.read_parquet(
        v2_dir / "v2_questions_2018_2024.parquet",
        columns=[
            "site", "treated", "post_id", "ym", "owner_user_id",
            "log_words", "has_code", "has_latex", "top_tag", "has_hw_tag", "has_hw_cue",
        ],
    )
    df = df_q[df_q["treated"].isin([0, 1])].copy()
    df["post"] = (df["ym"] >= "2022-12").astype(int)
    df["month"] = df["ym"].str.slice(5, 7).astype(int)
    df["has_hw_any"] = np.maximum(df["has_hw_tag"], df["has_hw_cue"]).astype(np.float64)
    df["struct_index"] = df["log_words"] + 0.5 * df["has_code"] + 0.5 * df["has_latex"]
    df["uid_key"] = df["site"] + "_" + df["owner_user_id"].astype(str)

    # Build monthly 14-site quantile/mean panel
    rows = []
    for (site, ym), g in df.groupby(["site", "ym"]):
        arr = g["log_words"].to_numpy()
        rows.append({
            "site": site,
            "ym": ym,
            "treated": int(g["treated"].iloc[0]),
            "post": int(g["post"].iloc[0]),
            "month": int(g["month"].iloc[0]),
            "mean_lw": float(arr.mean()),
            "lw_q25": float(np.quantile(arr, 0.25)),
        })
    qp = pd.DataFrame(rows).sort_values(["site", "ym"]).reset_index(drop=True)
    qp_nostrike = qp[~qp["ym"].isin({"2023-05", "2023-06", "2023-07", "2023-08"})].copy().reset_index(drop=True)
    qp_pre = qp[qp["ym"] <= "2022-11"].copy().reset_index(drop=True)

    # 1. Table 2 missing checks for mean_lw and lw_q25
    t2_checks = {}
    for col in ["mean_lw", "lw_q25"]:
        ns = exact_ri_and_wcb_general(qp_nostrike, col, n_treated=4, n_wcb=4999, seed=42)
        sdid = fit_sdid_alg4_exact(qp, col, treat_ym="2022-12", n_placebo=210)
        p20_df = qp_pre.copy()
        p20_df["post"] = (p20_df["ym"] >= "2020-12").astype(int)
        p20 = exact_ri_and_wcb_general(p20_df, col, n_treated=4, n_wcb=4999, seed=42)
        p21_df = qp_pre.copy()
        p21_df["post"] = (p21_df["ym"] >= "2021-12").astype(int)
        p21 = exact_ri_and_wcb_general(p21_df, col, n_treated=4, n_wcb=4999, seed=42)
        t2_checks[col] = {
            "no_strike": ns,
            "sdid_alg4": {
                "tau_sdid": round(float(sdid["tau_sdid"]), 5),
                "se_alg4": round(float(sdid["se_placebo_alg4"]), 5),
                "p_exact": round(float(sdid["p_exact_randomization"]), 4),
            },
            "placebo_2020_12": p20,
            "placebo_2021_12": p21,
        }
        print(
            f"[T2] {col:8s} | NoStrike={ns['twfe_beta']:+.5f} (p_WCB={ns['p_wcb_webb6']:.4f}) | "
            f"SDID={sdid['tau_sdid']:+.5f} (p={sdid['p_exact_randomization']:.4f}) | "
            f"P20={p20['twfe_beta']:+.5f} (p_cl={p20['p_cluster_norm']:.3f}, p_WCB={p20['p_wcb_webb6']:.3f}) | "
            f"P21={p21['twfe_beta']:+.5f} (p_cl={p21['p_cluster_norm']:.3f}, p_WCB={p21['p_wcb_webb6']:.3f})",
            flush=True,
        )

    # 2. stats-excluded (G=13) Top-100 Tag-FE
    df_ns = df[df["site"] != "stats"].copy()
    nostats_tagfe = {
        "real_log_words": run_14site_tag_fe_exact_ri_wcb(df_ns, "log_words", "2022-12", "2024-02", True),
        "real_struct_index": run_14site_tag_fe_exact_ri_wcb(df_ns, "struct_index", "2022-12", "2024-02", True),
    }
    for k, v in nostats_tagfe.items():
        print(
            f"[NoStats-TagFE] {k:18s} | beta={v['beta_tr_post']:+.5f} | p_site_t12={v['p_site_t_g1']:.4f} | "
            f"p_RI={v['p_ri_two_sided']:.4f} | p_WCB={v['p_wcb_webb6']:.4f}",
            flush=True,
        )

    # 3. stats-excluded symmetric 15m Real vs Pre-AI Placebo on User+YM FE has_hw_any
    hw_ns_real = fit_user_ym_fe_with_site_wcb(df_ns, "has_hw_any", "2021-09", "2022-11", "2022-12", "2024-02", min_posts=2)
    hw_ns_plac = fit_user_ym_fe_with_site_wcb(df_ns, "has_hw_any", "2020-06", "2021-08", "2021-09", "2022-11", min_posts=2)
    print(
        f"[NoStats-HW Sym15m] Real={hw_ns_real['beta']:+.5f} (p_u={hw_ns_real['p_user_dof']:.3e}, p_WCB={hw_ns_real['p_wcb_site_webb6']:.4f}) vs "
        f"Placebo={hw_ns_plac['beta']:+.5f} (p_u={hw_ns_plac['p_user_dof']:.3e}, p_WCB={hw_ns_plac['p_wcb_site_webb6']:.4f})",
        flush=True,
    )

    out = {
        "experiment": "exp16b_table2_placebos_and_nostats_tagfe",
        "table2_wordcount_checks": t2_checks,
        "nostats_13site_tagfe": nostats_tagfe,
        "nostats_hw_user_ym_fe_sym15m": {
            "real_sym15m": hw_ns_real,
            "placebo_sym15m": hw_ns_plac,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "exp16b_table2_placebos_and_nostats_tagfe_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
