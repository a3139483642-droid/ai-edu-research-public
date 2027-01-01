"""Generate Publication-Grade Phase 3 (v3) Vector Figures (Fig 8 & Fig 9).

- Fig 8 (3-panel): Mechanism Deep-Dive (`exp11`)
    (a) 14-Site Quantile DiD (Q10..Q90 on log_words): bottom-up floor filtering peak at Q25
    (b) Kitagawa Cohort Decomposition (STEM vs Control log_words): Turnover New-Entrants (+0.077 vs -0.003)
    (c) Exact User+YM FE Causal Mediation of -6.48 pp Answerability Drop (>95% unobserved difficulty)
- Fig 9 (2-panel): Delay-Aware Online Calibration & Subgroup Fairness (`exp12`)
    (a) 15-Month Strictly 14-Day-Embargoed ECE Trajectory (Static vs Quarterly Retrain vs Online Platt/EWMA)
    (b) Subgroup Calibration Fairness Audit (Disciplines, Causal User Tenure, & Complexity Quartiles)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def make_fig8() -> None:
    d11 = json.loads((ROOT / "experiments" / "exp11_mechanism_mediation_and_quantile_shift_metrics.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]})

    # Panel A: Quantile DiD on log_words (Q10..Q90)
    q_keys = ["q10", "q25", "q50", "q75", "q90"]
    q_lbls = ["Q10", "Q25", "Q50", "Q75", "Q90"]
    q_data = d11["part_a_quantile_did_14sites"]["log_words"]
    x = np.arange(len(q_keys))
    betas = [q_data[k]["twfe_beta"] for k in q_keys]
    lo = [q_data[k]["twfe_beta"] - q_data[k]["ci95_boot"][0] for k in q_keys]
    hi = [q_data[k]["ci95_boot"][1] - q_data[k]["twfe_beta"] for k in q_keys]
    sdids = [q_data[k]["sdid_tau"] for k in q_keys]

    ax1.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    ax1.errorbar(x - 0.08, betas, yerr=[lo, hi], fmt="o-", color="#1d4ed8", capsize=3.5, lw=1.7, ms=5.5, label="TWFE DiD (95% Boot CI)")
    ax1.plot(x + 0.08, sdids, "D--", color="#0f766e", lw=1.3, ms=4.8, label="Exact Alg-4 SDID")
    for i, (b, k) in enumerate(zip(betas, q_keys)):
        p_b = q_data[k]["p_boot"]
        star = "**" if p_b < 0.01 else ("*" if p_b <= 0.05 else "")
        ax1.text(i - 0.08, q_data[k]["ci95_boot"][1] + 0.006, f"+{b:.3f}{star}", ha="center", va="bottom", fontsize=7.5, color="#1e3a8a", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(q_lbls)
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(-0.015, 0.195)
    ax1.set_ylabel(r"DiD Shift in $\ln(1+\text{words})$")
    ax1.set_title("(a) Quantile DiD: Floor-Filtering Peak at Q25", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    # Panel B: Kitagawa Cohort Decomposition (STEM vs Controls on log_words)
    ks = d11["part_c_cohort_decomposition"]["stem"]["kitagawa_decomposition"]["log_words"]
    kc = d11["part_c_cohort_decomposition"]["control"]["kitagawa_decomposition"]["log_words"]
    comps = [
        ("Total\nShift", ks["total_delta"], kc["total_delta"]),
        ("New Entrants\nvs. Churned", ks["comp_turnover_entrants_vs_churned"], kc["comp_turnover_entrants_vs_churned"]),
        ("Within-User\nContinuing", ks["comp_within_continuing"], kc["comp_within_continuing"]),
        ("Continuing\nShare Shift", ks["comp_continuing_share_shift"], kc["comp_continuing_share_shift"]),
    ]
    xb = np.arange(len(comps))
    w = 0.35
    b_s = ax2.bar(xb - w / 2, [c[1] for c in comps], width=w, color="#2563eb", alpha=0.9, label="Treated STEM")
    b_c = ax2.bar(xb + w / 2, [c[2] for c in comps], width=w, color="#94a3b8", alpha=0.9, label="Indoor Controls")
    ax2.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    for rect in b_s:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.03, h + (0.003 if h >= 0 else -0.008), f"{h:+.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.2, color="#1e3a8a", fontweight="bold")
    for rect in b_c:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.03, h + (0.003 if h >= 0 else -0.008), f"{h:+.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.2, color="#475569")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[0] for c in comps])
    ax2.set_ylim(-0.025, 0.160)
    ax2.set_ylabel(r"Contribution to $\Delta\ln(1+\text{words})$")
    ax2.set_title("(b) Kitagawa Cohort Decomposition", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    # Panel C: Two-Way User+YM FE Causal Mediation of Within-User 14d Answerability Drop
    med = d11["part_d_causal_mediation"]["full_2018_2024"]
    mp = med["mediator_paths"]
    items = [
        ("Total Within-U\nDiD Effect", med["total_effect"]["beta"] * 100, med["total_effect"]["se_user_cluster"] * 100, "#dc2626"),
        ("Direct Effect\n(Unobserved)", med["direct_effect"]["beta"] * 100, med["direct_effect"]["se_user_cluster"] * 100, "#b91c1c"),
        ("Net Surface\nMediation", med["indirect_mediated_effect"]["beta_indirect"] * 100, med["indirect_mediated_effect"]["se_boot"] * 100, "#64748b"),
        ("via log_words\n(+length)", mp["log_words"]["indirect_a_times_b"] * 100, 0.0, "#f59e0b"),
        ("via LaTeX +\nExtra Tags", (mp["has_latex"]["indirect_a_times_b"] + mp["n_tags"]["indirect_a_times_b"]) * 100, 0.0, "#16a34a"),
    ]
    yy = np.arange(len(items))
    vals = [it[1] for it in items]
    errs = [1.96 * it[2] if it[2] > 0 else 0.0 for it in items]
    cols = [it[3] for it in items]

    ax3.axvline(0.0, color="#64748b", lw=0.9, ls="--")
    ax3.barh(yy, vals, color=cols, alpha=0.86, height=0.58)
    for i, (v, e) in enumerate(zip(vals, errs)):
        if e > 0:
            ax3.errorbar(v, i, xerr=e, fmt="none", ecolor="#0f172a", capsize=3, lw=1.2)
        off = -0.25 if v < 0 else 0.20
        ha = "right" if v < 0 else "left"
        ax3.text(v + (-(e + 0.2) if v < 0 else (e + 0.2)), i, f"{v:+.2f} pp", va="center", ha=ha, fontsize=7.6, fontweight="bold", color="#0f172a")

    ax3.set_yticks(yy)
    ax3.set_yticklabels([it[0] for it in items])
    ax3.invert_yaxis()
    ax3.set_xlim(-12.4, 3.8)
    ax3.set_xlabel("Effect on 14-Day Answerability (pp)")
    ax3.set_title("(c) User+YM FE Causal Mediation", pad=22)

    plt.tight_layout(w_pad=1.8)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig8_v3_mechanism_quantiles_and_mediation.{ext}", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "figures" / "fig8_v3_mechanism_quantiles_and_mediation.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] fig8_v3_mechanism_quantiles_and_mediation.{pdf,png}")


def make_fig9() -> None:
    d12 = json.loads((ROOT / "experiments" / "exp12_online_adaptive_calibration_metrics.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A: Monthly 14-day-embargoed ECE trajectory across 2022-12..2024-02
    traj = d12["monthly_trajectory"]
    yms = [r["ym"] for r in traj]
    x = np.arange(len(yms))

    # Shaded moderator strike band (2023-05..2023-08 -> indices 5..8)
    ax1.axvspan(4.6, 8.4, color="#fef3c7", alpha=0.65, label="Mod. Strike (May–Aug 2023)")
    ax1.plot(x, [r["ece_M0_static_pre_ai"] * 100 for r in traj], "o-", color="#dc2626", lw=1.9, ms=4.8, label="M0: Static Pre-AI (10.64%)")
    ax1.plot(x, [r["ece_M6_quarterly_full_retrain"] * 100 for r in traj], "s--", color="#ea580c", lw=1.6, ms=4.5, label="M6: Quarterly 24m Retrain (8.92%)")
    ax1.plot(x, [r["ece_M3_online_platt_60d"] * 100 for r in traj], "^-", color="#1d4ed8", lw=1.7, ms=4.8, label="M3: Online Platt 60d (1.59%)")
    ax1.plot(x, [r["ece_M5_online_ewma_site_30d"] * 100 for r in traj], "D-", color="#16a34a", lw=1.8, ms=4.5, label="M5: Online Site EWMA 30d (2.27%)")

    ax1.set_xticks(x[::2])
    ax1.set_xticklabels([yms[i][2:] for i in range(0, len(yms), 2)], rotation=0)
    ax1.set_ylabel("Monthly Expected Calibration Error (ECE, %)")
    ax1.set_xlabel("Post-ChatGPT Test Month (14-Day Maturation Embargo)")
    ax1.set_ylim(0, 17.5)
    ax1.set_title("(a) Strictly Delay-Aware Monthly ECE Trajectory", pad=48)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.3)

    # Panel B: Subgroup Calibration Fairness Audit (M0 Static vs M6 Quarterly Retrain vs M5 Online Site EWMA)
    sg = d12["subgroup_fairness_audit"]
    groups = [
        ("stats", sg["by_site"]["stats"]),
        ("physics", sg["by_site"]["physics"]),
        ("cs", sg["by_site"]["cs"]),
        ("chemistry", sg["by_site"]["chemistry"]),
        ("1st-Time\nAsker", sg["by_causal_tenure"]["first_time_asker_0prior"]),
        ("Veteran\n(5+ Prior)", sg["by_causal_tenure"]["veteran_5plus_prior"]),
        ("Q4 Long\nQuery", sg["by_complexity_quartile"]["Q4_long_elaborate"]),
    ]
    xg = np.arange(len(groups))
    w = 0.26
    e0 = [g[1]["M0_static"]["ece"] * 100 for g in groups]
    e6 = [g[1]["M6_quarterly_retrain"]["ece"] * 100 for g in groups]
    e5 = [g[1]["M5_online_ewma_site"]["ece"] * 100 for g in groups]

    ax2.bar(xg - w, e0, width=w, color="#dc2626", alpha=0.88, label="M0: Static Pre-AI")
    ax2.bar(xg, e6, width=w, color="#f59e0b", alpha=0.88, label="M6: Quarterly Retrain")
    b5 = ax2.bar(xg + w, e5, width=w, color="#16a34a", alpha=0.90, label="M5: Online Site EWMA")
    for rect in b5:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.25, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#15803d", fontweight="bold")

    ax2.axvline(3.5, color="#475569", lw=0.8, ls=":")
    ax2.axvline(5.5, color="#475569", lw=0.8, ls=":")
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax2.set_ylabel("Post-ChatGPT Subgroup ECE (%)")
    ax2.set_ylim(0, 15.2)
    ax2.set_title("(b) Subgroup Calibration Fairness Across Disciplines & Tenure", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.4)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig9_v3_online_recalibration_and_fairness.{ext}", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "figures" / "fig9_v3_online_recalibration_and_fairness.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] fig9_v3_online_recalibration_and_fairness.{pdf,png}")


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"
    make_fig8()
    make_fig9()


if __name__ == "__main__":
    main()
