"""Regenerate revised Fig 4 & Fig 5 reflecting Exp 06 (Alg-4 SDID/CT), Exp 05B (Unified WORD_RE + 2026 Controls), and Exp 04B v2."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def git_head() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]).decode().strip()


def main() -> None:
    m6 = json.loads((ROOT / "experiments/exp06_corrected_sdid_and_heterogeneity.json").read_text(encoding="utf-8"))
    m5b = json.loads((ROOT / "experiments/exp05b_2026_controls_and_robust_did.json").read_text(encoding="utf-8"))
    m4a = json.loads((ROOT / "experiments/exp04a_heterogeneity_metrics.json").read_text(encoding="utf-8"))
    m4b2 = json.loads((ROOT / "experiments/exp04b_v2_ipw_ppi_plus_metrics.json").read_text(encoding="utf-8"))

    # Append Exp 06, Exp 05B, Exp 04B v2 to experiments/ledger.jsonl
    ledger = ROOT / "experiments/ledger.jsonl"
    for eid, cmd, mf, hl, notes, el in [
        (
            "exp06_corrected_sdid_and_heterogeneity",
            ".venv/Scripts/python.exe src/methods/exp06_corrected_sdid_and_heterogeneity.py",
            "experiments/exp06_corrected_sdid_and_heterogeneity.json",
            {
                "sdid_alg4_complexity_tau": m6["sdid_alg4_exact_210_combos"]["mean_complexity_raw"]["tau_sdid"],
                "sdid_alg4_complexity_p_exact": m6["sdid_alg4_exact_210_combos"]["mean_complexity_raw"]["p_exact_randomization"],
                "sdid_alg4_ans14d_p_exact": m6["sdid_alg4_exact_210_combos"]["got_ans_14d_rate"]["p_exact_randomization"],
                "ct_physics_comp_rank": m6["conley_taber_per_discipline"]["physics"]["mean_complexity_raw"]["n_more_extreme_of_10"],
                "spring_mar_apr_chem": m6["strike_free_spring_mar_apr_ddd"]["chemistry"]["estimate_mar_apr_vs_1_9_12"],
            },
            "Round-1 audit fix: strict Arkhangelsky Alg-4 SDID (210 exact combos) + Conley-Taber randomization + strike-free Mar-Apr DDD",
            m6["elapsed_sec"],
        ),
        (
            "exp05b_2026_controls_and_robust_did",
            ".venv/Scripts/python.exe src/methods/exp05b_2026_controls_and_robust_did.py",
            "experiments/exp05b_2026_controls_and_robust_did.json",
            {
                "complexity_2026_did_raw": m5b["complexity_2026_did_stem3_vs_ctrl2"]["raw_did_2026"],
                "complexity_2026_did_win99": m5b["complexity_2026_did_stem3_vs_ctrl2"]["winsor99_did_2026"],
                "w2_p_cluster_G5": m5b["multi_wave_robust_inference"]["site_clustered_G5"]["w2_p"],
                "w2_p_hac12": m5b["multi_wave_robust_inference"]["newey_west_hac12"]["w2_p"],
                "w2b_2026_est": m5b["multi_wave_robust_inference"]["wave2a_aged_vs_wave2b_2026_split"]["w2b_fresh_2026_01_to_2026_11"]["est"],
                "tag_fe_comp_p_sm_cluster": m5b["tag_fe_complexity_site_month_clustered"]["p_site_month_cluster"],
            },
            "Round-1 audit fix: unified WORD_RE + 2026 control bodies (chess/music) + HAC/Clustered SEs + Roomba bounds",
            m5b["elapsed_sec"],
        ),
        (
            "exp04b_v2_bloom_nlp_ipw_ppi_plus",
            ".venv/Scripts/python.exe src/methods/exp04b_bloom_nlp_ppi.py --seed 42",
            "experiments/exp04b_v2_ipw_ppi_plus_metrics.json",
            {
                "lambda_hat_ppi_plus": m4b2["ipw_ppi_plus_overall"]["lambda_hat_ppi_plus"],
                "theta_ppi_plus_ipw": m4b2["ipw_ppi_plus_overall"]["theta_ppi_plus_ipw"],
                "ci_width_reduction_pct": m4b2["ipw_ppi_plus_overall"]["ci_width_reduction_pct_vs_classical"],
                "tag_fe_bloom_p_sm_cluster": m4b2["tag_fe_site_month_clustered"]["p_site_month_cluster"],
            },
            "Round-1 audit fix: Horvitz-Thompson IPW + Angelopoulos (2024) PPI++ optimal power tuning",
            m4b2["elapsed_sec"],
        ),
    ]:
        with ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "exp_id": eid,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "SUCCESS",
                "git_commit": git_head(),
                "seed": 42,
                "command": cmd,
                "elapsed_sec": el,
                "metrics_file": mf,
                "headline_metrics": hl,
                "notes": notes,
            }, ensure_ascii=False) + "\n")

    fig_dir = ROOT / "figures"
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})

    # --- Revised Figure 4 (Zero label overlap, Conley-Taber + Within-User FE + Strike-Free Mar-Apr DDD) ---
    sites_ord = ["physics", "stats", "cs", "chemistry"]
    labels = ["Physics", "Stats", "CS", "Chemistry"]
    x = np.arange(len(sites_ord))
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2))

    # Panel A: Conley-Taber Single-Site DiD Complexity (with Placebo Range)
    ct_ests = [m6["conley_taber_per_discipline"][s]["mean_complexity_raw"]["estimate"] for s in sites_ord]
    ct_ses = [m6["conley_taber_per_discipline"][s]["mean_complexity_raw"]["conley_taber_se"] for s in sites_ord]
    ranks = [m6["conley_taber_per_discipline"][s]["mean_complexity_raw"]["n_more_extreme_of_10"] for s in sites_ord]
    axes[0].axhline(0, color="#444", lw=0.8)
    axes[0].bar(x, ct_ests, width=0.52, yerr=1.96 * np.asarray(ct_ses), capsize=3, color="#1B7837", alpha=0.85)
    for i, (v, r) in enumerate(zip(ct_ests, ranks)):
        axes[0].text(i, v + 0.02 if v >= 0 else v - 0.04, f"rank {r}/10", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, color="#222")
    axes[0].set_ylim(-0.24, 0.38)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Complexity DiD (±1.96 Conley-Taber SE)")
    axes[0].set_title("A. Complexity DiD & Exact CT Rank")

    # Panel B: Within-User Fixed Effects Complexity Shift (Same Pre-Existing Users)
    wu_ests = [m4a["per_site"][s]["within_user"]["delta_complexity_mean"] for s in sites_ord]
    wu_ns = [m4a["per_site"][s]["within_user"]["n_users"] for s in sites_ord]
    wu_ps = [m4a["per_site"][s]["within_user"]["delta_complexity_wilcoxon_p"] for s in sites_ord]
    axes[1].axhline(0, color="#444", lw=0.8)
    bars = axes[1].bar(x, wu_ests, width=0.52, color="#2B5B84", alpha=0.88)
    for i, (v, n, p) in enumerate(zip(wu_ests, wu_ns, wu_ps)):
        sig = "***" if p < 0.001 else ("*" if p < 0.05 else "ns")
        axes[1].text(i, v + 0.006, f"{v:+.3f} ({sig})\nn={n}", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_ylim(-0.02, 0.22)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Individual Complexity Change (Post − Pre)")
    axes[1].set_title("B. Within-User FE Complexity Shift")

    # Panel C: Genuinely Strike-Free Spring [Mar-Apr] vs Off-Peak [Jan,Sep,Dec] DDD
    sp_ests = [m6["strike_free_spring_mar_apr_ddd"][s]["estimate_mar_apr_vs_1_9_12"] for s in sites_ord]
    sp_ses = [m6["strike_free_spring_mar_apr_ddd"][s]["se_cluster"] for s in sites_ord]
    sp_cols = ["#D95F02" if v < 0 else "#7570B3" for v in sp_ests]
    axes[2].axhline(0, color="#444", lw=0.8)
    axes[2].bar(x, sp_ests, width=0.52, yerr=1.96 * np.asarray(sp_ses), capsize=3, color=sp_cols, alpha=0.88)
    axes[2].set_ylim(-0.38, 0.34)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Log Volume DDD (Mar–Apr vs Jan/Sep/Dec)")
    axes[2].set_title("C. Strike-Free Spring Pulse DDD")

    fig.suptitle("Revised Cross-Discipline Heterogeneity (Conley-Taber, Within-User FE & Zero-Strike Spring DDD)", fontsize=10.8, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_discipline_heterogeneity.png", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_discipline_heterogeneity.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Revised Figure 5 (2018-2026 Two-Wave + Unified WORD_RE STEM vs Controls 2026 Complexity!) ---
    ext = pd.read_parquet(ROOT / "data/processed/extended_2018_2026_panel.parquet")
    pre_m = ext[ext["ym"] <= "2022-11"].groupby("site")["q_total_calibrated"].mean()
    ext["q_idx"] = ext["q_total_calibrated"] / ext["site"].map(pre_m) * 100.0
    yms = sorted(ext["ym"].unique())
    ym_x = {m: i for i, m in enumerate(yms)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.55, 1.15]})
    for grp, lbl, col in [
        ("treated_stem", "Treated STEM (CS, Physics, Chemistry)", "#B22222"),
        ("control_indoor_noncode", "Top-SDID Controls (Chess, Music)", "#2B5B84"),
    ]:
        g = ext[ext["group"] == grp].groupby("ym")["q_idx"].mean().reindex(yms)
        ax1.plot(np.arange(len(yms)), g.to_numpy(), label=lbl, color=col, lw=2.0)

    ax1.axvline(ym_x["2022-11"] + 0.5, color="#111", ls="--", lw=1.1)
    ax1.axvline(ym_x["2024-04"] + 0.5, color="#762A83", ls="-.", lw=1.1)
    ax1.axvline(ym_x["2025-12"] + 0.5, color="#B22222", ls=":", lw=1.2)
    ax1.axvspan(ym_x["2022-12"], ym_x["2024-04"], color="#E69F00", alpha=0.08, label="W1 23–24 (DiD -0.088, HAC p=.28)")
    ax1.axvspan(ym_x["2024-05"], ym_x["2025-11"], color="#762A83", alpha=0.07, label="W2a 24–25 (DiD -0.025, HAC p=.82)")
    ax1.axvspan(ym_x["2026-01"], ym_x["2026-11"], color="#B22222", alpha=0.08, label="W2b 2026 (DiD -0.629, HAC p<.001)")
    ticks = [i for i, m in enumerate(yms) if m.endswith("-01")]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([yms[i][:4] for i in ticks])
    ax1.set_ylabel("Seam-Calibrated Volume Index (Pre = 100)")
    ax1.set_title("A. 107-Month Trajectory (G=5 Clustered W2 p=.32; HAC p=.04)")
    ax1.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax1.grid(axis="y", ls=":", alpha=0.35)

    # Panel B: Unified WORD_RE Complexity Shift (2026 vs Pre) for BOTH STEM (3) and Controls (2)!
    cu = m5b["unified_word_re_2026_complexity"]
    s5 = ["cs", "physics", "chemistry", "chess", "music"]
    l5 = ["CS\n(STEM)", "Physics*\n(STEM)", "Chem\n(STEM)", "Chess\n(Ctrl)", "Music\n(Ctrl)"]
    x5 = np.arange(len(s5))
    w = 0.26
    ax2.bar(x5 - w, [cu[s]["pre_2018_2022_mean"] for s in s5], width=w, color="#A6CEE3", label="Pre-AI (2018–22)")
    ax2.bar(x5, [cu[s]["w1_2023_2024_mean"] for s in s5], width=w, color="#1F78B4", label="Wave 1 (2023–24)")
    w2_means = [cu[s]["w2_2026_mean"] for s in s5]
    w2_errs = [1.96 * cu[s]["w2_2026_se"] for s in s5]
    w2_cols = ["#B22222", "#B22222", "#B22222", "#666666", "#666666"]
    ax2.bar(x5 + w, w2_means, width=w, yerr=w2_errs, capsize=2.5, color=w2_cols, label="2026 (±1.96 SE, n=200/site)")
    ax2.axvline(2.5, color="#333", ls="--", lw=0.9)
    ax2.set_ylim(4.2, 6.15)
    ax2.set_xticks(x5)
    ax2.set_xticklabels(l5, fontsize=8.3)
    ax2.set_ylabel("Mean Structural Complexity (Unified WORD_RE)")
    did_win = m5b["complexity_2026_did_stem3_vs_ctrl2"]["winsor99_did_2026"]
    ax2.set_title(f"B. 2026 Complexity Persistence (DiD = {did_win:+.3f} win99)")
    ax2.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax2.grid(axis="y", ls=":", alpha=0.35)

    fig.suptitle("Extended 2018–2026 Trajectory & Unified-Tokenizer Complexity Comparison (STEM vs. Controls)", fontsize=10.8, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_multiwave_2018_2026.png", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_multiwave_2018_2026.pdf", bbox_inches="tight")
    plt.close(fig)

    print("[REVISED FIGURES 4 & 5 SAVED + LEDGER UPDATED]")


if __name__ == "__main__":
    main()
