"""Redraw Figure 4 (`figures/fig4_discipline_heterogeneity.{pdf,png}`) with Kitagawa Delta_NC in Panel B.

Replaces the aging-confounded raw within-user complexity shift in Panel B with per-site
full-window Kitagawa non-continuing cohort turnover (`Delta_NC` in log-words, from `exp16`),
achieving 100% alignment with Table 3 (`tab:heterogeneity`) while preserving Panel A
(Conley-Taber single-site Complexity DiD) and Panel C (genuinely strike-free Mar-Apr DDD).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"
    m6 = json.loads((ROOT / "experiments" / "exp06_corrected_sdid_and_heterogeneity.json").read_text(encoding="utf-8"))
    m16 = json.loads((ROOT / "experiments" / "exp16_kill_argument_falsification_metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    ctrl_sites = cfg["control_indoor_noncode"]

    sites_ord = ["physics", "stats", "cs", "chemistry"]
    labels = ["Physics", "Stats", "CS", "Chemistry"]
    x = np.arange(len(sites_ord))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.25))

    # --- Panel A: Conley-Taber Single-Site Complexity DiD ---
    ct_ests = [m6["conley_taber_per_discipline"][s]["mean_complexity_raw"]["estimate"] for s in sites_ord]
    ct_ses = [m6["conley_taber_per_discipline"][s]["mean_complexity_raw"]["conley_taber_se"] for s in sites_ord]
    ranks = [m6["conley_taber_per_discipline"][s]["mean_complexity_raw"]["n_more_extreme_of_10"] for s in sites_ord]
    axes[0].axhline(0, color="#475569", lw=0.9, ls="--")
    axes[0].bar(x, ct_ests, width=0.52, yerr=1.96 * np.asarray(ct_ses), capsize=3, color="#1B7837", alpha=0.88)
    for i, (v, se, r) in enumerate(zip(ct_ests, ct_ses, ranks)):
        y_pos = v + 1.96 * se + 0.015 if v >= 0 else v - 1.96 * se - 0.015
        axes[0].text(i, y_pos, f"{v:+.3f}\n(rank {r}/10)", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color="#1e293b")
    axes[0].set_ylim(-0.31, 0.44)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Complexity DiD (±1.96 Conley-Taber SE)")
    axes[0].set_title("A. Complexity DiD & Exact CT Rank", pad=10)
    axes[0].grid(axis="y", ls=":", alpha=0.3)

    # --- Panel B: Kitagawa Non-Continuing Cohort Turnover (Delta_NC, aligned with Table 3) ---
    kit = m16["part2a_kitagawa_placebo_and_site_ri"]["real_full_log_words"]["site_ri_non_continuing_delta"]
    per_site = kit["per_site"]
    nc_vals = [per_site[s] for s in sites_ord]
    ctrl_vals = np.array([per_site[s] for s in ctrl_sites], dtype=float)
    ctrl_mean = float(kit["control_mean"])
    ctrl_q25, ctrl_q75 = np.quantile(ctrl_vals, [0.25, 0.75])
    p_ri = float(kit["p_ri_two_sided"])

    axes[1].axhspan(ctrl_q25, ctrl_q75, color="#94a3b8", alpha=0.22, label=f"10-Ctrl IQR [{ctrl_q25:+.3f}, {ctrl_q75:+.3f}]")
    axes[1].axhline(ctrl_mean, color="#475569", lw=1.2, ls="--", label=f"10-Ctrl mean ({ctrl_mean:+.4f})")
    axes[1].axhline(0, color="#94a3b8", lw=0.7, ls=":")
    axes[1].bar(x, nc_vals, width=0.52, color="#2563eb", alpha=0.90, zorder=3, label=f"STEM (RI p = {p_ri:.3f})")
    for i, v in enumerate(nc_vals):
        axes[1].text(i, v + 0.005, f"{v:+.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")
    axes[1].set_ylim(-0.045, 0.185)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel(r"Non-Continuing Shift $\Delta_{\mathrm{NC}}$ ($\ln$ words)")
    axes[1].set_title(r"B. Kitagawa Cohort Turnover ($\Delta_{\mathrm{NC}}$)", pad=10)
    axes[1].legend(frameon=False, fontsize=7.2, loc="upper left")
    axes[1].grid(axis="y", ls=":", alpha=0.3)

    # --- Panel C: Genuinely Strike-Free Spring [Mar-Apr] vs Off-Peak [Jan,Sep,Dec] DDD ---
    sp_ests = [m6["strike_free_spring_mar_apr_ddd"][s]["estimate_mar_apr_vs_1_9_12"] for s in sites_ord]
    sp_ses = [m6["strike_free_spring_mar_apr_ddd"][s]["se_cluster"] for s in sites_ord]
    sp_pcls = [m6["strike_free_spring_mar_apr_ddd"][s]["p_cluster"] for s in sites_ord]
    sp_cols = ["#D95F02" if v < 0 else "#7570B3" for v in sp_ests]
    axes[2].axhline(0, color="#475569", lw=0.9, ls="--")
    axes[2].bar(x, sp_ests, width=0.52, yerr=1.96 * np.asarray(sp_ses), capsize=3, color=sp_cols, alpha=0.88)
    for i, (v, se, pc) in enumerate(zip(sp_ests, sp_ses, sp_pcls)):
        y_pos = v + 1.96 * se + 0.015 if v >= 0 else v - 1.96 * se - 0.015
        p_txt = "<0.001" if pc < 0.001 else f"={pc:.3f}"
        axes[2].text(i, y_pos, f"{v:+.3f}\n($p_{{cl}}${p_txt})", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.3, color="#1e293b")
    axes[2].set_ylim(-0.46, 0.39)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Log Volume DDD (Mar–Apr vs Jan/Sep/Dec)")
    axes[2].set_title("C. Strike-Free Spring Pulse DDD", pad=10)
    axes[2].grid(axis="y", ls=":", alpha=0.3)

    fig.suptitle(
        "Cross-Discipline Heterogeneity: Conley-Taber Complexity DiD, Kitagawa Cohort Turnover, & Strike-Free Spring DDD",
        fontsize=10.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    fig_dir = ROOT / "figures"
    paper_fig_dir = ROOT / "paper" / "figures"
    fig.savefig(fig_dir / "fig4_discipline_heterogeneity.png", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_discipline_heterogeneity.pdf", bbox_inches="tight")
    shutil.copy2(fig_dir / "fig4_discipline_heterogeneity.pdf", paper_fig_dir / "fig4_discipline_heterogeneity.pdf")
    plt.close(fig)
    print("[OK] Redrew figures/fig4_discipline_heterogeneity.{pdf,png} and synced paper/figures/fig4_discipline_heterogeneity.pdf")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
