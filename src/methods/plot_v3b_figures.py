"""Generate Publication-Grade Phase 3B Vector Figure (Fig 10: Recalibration Ablations & 4-Block Mediation).

- Fig 10 (3-panel):
    (a) Retraining vs. Zero-Retraining vs. Hybrid Pareto Comparison (`exp14` Part A):
        Shows M4/M5 beat even aggressive 6m monthly full retraining (M7) on ECE, Brier, & AUC,
        while Hybrid M8 (Qtr-24m + O(1) EWMA) reaches the Pareto optimum (1.43% ECE, 0.2309 Brier).
    (b) Cross-Architecture & Cross-Task Generalization (`exp14` Part C):
        M0 Static vs M4 Online Site Platt across all 4 model families (answered_14d) + 2 families (closed_14d).
    (c) Decomposing the Unobserved Difficulty Drop (`exp15` Parts A & B):
        4-block sequential User+YM FE mediation (89.0% residual after 44 syntax/reception/supply/SVD features)
        + clean non-closed/zero-downvote vs upvoted restrictions.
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
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def make_fig10() -> None:
    d14 = json.loads((ROOT / "experiments" / "exp14_recalibration_ablations_metrics.json").read_text(encoding="utf-8"))
    d15 = json.loads((ROOT / "experiments" / "exp15_unobserved_difficulty_and_supply_metrics.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.35), gridspec_kw={"width_ratios": [1.05, 1.15, 1.12]})

    # -------------------------------------------------------------------------
    # Panel A: Fair Retraining vs Zero-Retraining vs Hybrid (ECE & ROC-AUC)
    # -------------------------------------------------------------------------
    pa = d14["part_a_fair_retraining_and_hybrid"]
    proto_specs = [
        ("M0 Static\nPre-AI", "M0_static_pre_ai", "#dc2626"),
        ("M6 Qtr-24m\nRetrain", "M6_quarterly_retrain_24m", "#ea580c"),
        ("M7 Mon-6m\nRetrain", "M7_monthly_retrain_6m", "#f59e0b"),
        ("M5 Site\nEWMA 30d", "M5_online_ewma_site_30d", "#16a34a"),
        ("M4 Site\nPlatt 90d", "M4_online_site_platt_90d", "#0f766e"),
        ("M3 Global\nPlatt 60d", "M3_online_platt_60d", "#2563eb"),
        ("M8 Hybrid\nQtr+EWMA", "M8_hybrid_qtr24m_plus_ewma30d", "#7c3aed"),
    ]
    yy = np.arange(len(proto_specs))
    eces = [pa[k]["ece"] * 100 for _, k, _ in proto_specs]
    aucs = [pa[k]["roc_auc"] for _, k, _ in proto_specs]
    cols = [c for _, _, c in proto_specs]

    bars = ax1.barh(yy, eces, color=cols, alpha=0.88, height=0.62)
    for i, (e_v, a_v) in enumerate(zip(eces, aucs)):
        e_disp = np.floor(e_v * 100.0 + 0.5 + 1e-9) / 100.0
        ax1.text(e_v + 0.25, i, f"{e_disp:.2f}% (AUC {a_v:.3f})", va="center", ha="left", fontsize=7.2, fontweight="bold", color="#0f172a")
    ax1.set_yticks(yy)
    ax1.set_yticklabels([lbl for lbl, _, _ in proto_specs])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 16.5)
    ax1.set_xlabel("Full 15-Month Post-ChatGPT ECE (%)")
    ax1.set_title("(a) Online Calibration vs. Full Retraining", pad=14)

    # -------------------------------------------------------------------------
    # Panel B: Cross-Architecture & Cross-Task Generalization (M0 vs M4)
    # -------------------------------------------------------------------------
    pc = d14["part_c_cross_architecture_and_tasks"]
    arch_specs = [
        ("LogReg\n(Ans)", pc["answered_14d"]["logreg_hash"]),
        ("GBDT\nBase\n(Ans)", pc["answered_14d"]["hgbdt_base"]),
        ("GBDT\n+Hash\n(Ans)", pc["answered_14d"]["hgbdt_hash"]),
        ("TF-IDF\n(Ans)", pc["answered_14d"]["tfidf_lexical_logreg"]),
        ("GBDT\n+Hash\n(Close)", pc["closed_14d"]["hgbdt_hash"]),
        ("TF-IDF\n(Close)", pc["closed_14d"]["tfidf_lexical_logreg"]),
    ]
    xb = np.arange(len(arch_specs))
    w = 0.36
    m0_e = [s[1]["M0_static"]["ece"] * 100 for s in arch_specs]
    m4_e = [s[1]["M4_online_site_platt_90d"]["ece"] * 100 for s in arch_specs]

    b0 = ax2.bar(xb - w / 2, m0_e, width=w, color="#dc2626", alpha=0.85, label="M0: Static Pre-AI")
    b4 = ax2.bar(xb + w / 2, m4_e, width=w, color="#0f766e", alpha=0.92, label="M4: Online Site Platt (90d)")
    for rect in b0:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#991b1b")
    for rect in b4:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.2, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, color="#115e59", fontweight="bold")

    ax2.axvline(3.5, color="#475569", lw=0.9, ls=":")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in arch_specs], fontsize=7.4)
    ax2.set_ylim(0, 12.6)
    ax2.set_ylabel("Post-ChatGPT ECE (%)")
    ax2.set_title("(b) Cross-Architecture & Closure Task Generalization", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    # -------------------------------------------------------------------------
    # Panel C: Exp 15 Four-Block Sequential Mediation + Clean-Post Restrictions
    # -------------------------------------------------------------------------
    st = d15["part_b_four_block_sequential_mediation"]["stages"]
    pa15 = d15["part_a_clean_question_restrictions"]
    rows_c = [
        ("M0: Total Within-U\n(All 63.1k Posts)", st["M0_total_no_mediators"]["beta_tr_post"] * 100, st["M0_total_no_mediators"]["se_user_cluster_dof"] * 100, "#dc2626"),
        ("+B1: Surface Syntax\n(6 features)", st["B1_surface_syntax"]["beta_tr_post"] * 100, st["B1_surface_syntax"]["se_user_cluster_dof"] * 100, "#ea580c"),
        ("+B2: Mod. & Reception\n(+5 features)", st["B2_moderation_reception"]["beta_tr_post"] * 100, st["B2_moderation_reception"]["se_user_cluster_dof"] * 100, "#d97706"),
        ("+B3: Supply Capacity\n(+3 ratios, 11.1% med.*)", st["B3_supply_capacity_load"]["beta_tr_post"] * 100, st["B3_supply_capacity_load"]["se_user_cluster_dof"] * 100, "#2563eb"),
        ("+B4: Latent SVD-30\n(89.0% Residual!)", st["B4_latent_semantic_svd30"]["beta_tr_post"] * 100, st["B4_latent_semantic_svd30"]["se_user_cluster_dof"] * 100, "#1d4ed8"),
        ("Clean Non-Closed &\nZero-Downvote", pa15["non_closed_zero_downvote"]["beta"] * 100, pa15["non_closed_zero_downvote"]["se_user_cluster_dof"] * 100, "#7c3aed"),
        ("Upvoted Clean\n(q_up >= 1)", pa15["upvoted_clean_high_quality"]["beta"] * 100, pa15["upvoted_clean_high_quality"]["se_user_cluster_dof"] * 100, "#16a34a"),
    ]
    yc = np.arange(len(rows_c))
    vals_c = [r[1] for r in rows_c]
    errs_c = [1.96 * r[2] for r in rows_c]
    cols_c = [r[3] for r in rows_c]

    ax3.axvline(0.0, color="#64748b", lw=0.9, ls="--")
    ax3.axhline(4.5, color="#475569", lw=0.9, ls=":")
    ax3.barh(yc, vals_c, color=cols_c, alpha=0.86, height=0.58)
    for i, (v, e) in enumerate(zip(vals_c, errs_c)):
        ax3.errorbar(v, i, xerr=e, fmt="none", ecolor="#0f172a", capsize=2.8, lw=1.15)
        ax3.text(v - e - 0.25, i, f"{v:+.2f}", va="center", ha="right", fontsize=7.2, fontweight="bold", color="#0f172a")

    ax3.set_yticks(yc)
    ax3.set_yticklabels([r[0] for r in rows_c], fontsize=7.4)
    ax3.invert_yaxis()
    ax3.set_xlim(-11.8, 3.2)
    ax3.set_xlabel("User+YM FE Effect on 14-Day Answerability (pp)")
    ax3.set_title("(c) 4-Block Mediation & Quality Restrictions", pad=14)

    plt.tight_layout(w_pad=1.8)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig10_v3b_recal_ablations_and_missing95.{ext}", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "figures" / "fig10_v3b_recal_ablations_and_missing95.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] fig10_v3b_recal_ablations_and_missing95.{pdf,png}")


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"
    make_fig10()


if __name__ == "__main__":
    main()
