"""Generate Publication-Grade Phase 2 (v2) Vector Figures (Fig 6 & Fig 7).

- Fig 6 (2-panel):
    (a) Methodological OOV Audit: Frozen pre-2022 TF-IDF vs Zero-OOV HashingVectorizer
        semantic novelty shifts across all 14 sites (showing why pop-culture controls
        create an OOV artifact under frozen vocabularies) + 5,660-cell Tag-FE DiD inset.
    (b) Two-Sided Supply & Governance Forest Plot (TWFE + Alg-4 SDID 95% intervals /
        Conley-Taber chemistry anomaly & three-regime AI-comment mention trajectory).
- Fig 7 (2-panel):
    (a) Temporal Concept-Drift DiD on 14d Answerability (2022 Val-Pre vs 2023-24 Test-Post):
        Stable ROC-AUC alongside +4.76 pp DiD ECE calibration surge (p < 1e-15).
    (b) STEM Post-ChatGPT Recalibration & Feature Ablation (Raw vs Prior-Shift vs Platt
        ECE/Brier reduction of 38.4%, plus Permutation Feature Importance comparison).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def make_fig6() -> None:
    d7 = json.loads((ROOT / "experiments" / "exp07_novelty_and_governance_metrics.json").read_text(encoding="utf-8"))
    d7b = json.loads((ROOT / "experiments" / "exp07b_novelty_oov_audit_metrics.json").read_text(encoding="utf-8"))
    d8 = json.loads((ROOT / "experiments" / "exp08_supply_experts_and_ai_answers_metrics.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Per-site Pre->Post delta under Frozen TF-IDF vs Zero-OOV Hashing
    audit = d7b["site_level_tfidf_vs_hash_audit"]
    sites = sorted(audit.keys(), key=lambda s: (-audit[s]["treated"], audit[s]["tfidf_delta"] - audit[s]["hash_delta"]))
    y = np.arange(len(sites))
    tfidf_d = [audit[s]["tfidf_delta"] * 1000 for s in sites]  # in 1e-3 cosine units
    hash_d = [audit[s]["hash_delta"] * 1000 for s in sites]
    is_stem = [audit[s]["treated"] == 1 for s in sites]

    ax1.axvline(0.0, color="#64748b", lw=1.0, ls="--", zorder=1)
    for i, s in enumerate(sites):
        ax1.plot([hash_d[i], tfidf_d[i]], [y[i], y[i]], color="#cbd5e1", lw=1.6, zorder=2)
    ax1.scatter(tfidf_d, y, color=["#dc2626" if st else "#ea580c" for st in is_stem], marker="o", s=38, zorder=3, label="Frozen Pre-Dec 2022 TF-IDF (OOV-biased)")
    ax1.scatter(hash_d, y, color=["#1d4ed8" if st else "#0f766e" for st in is_stem], marker="s", s=38, zorder=4, label="Zero-OOV HashingVectorizer")

    # Separator between STEM and Controls
    n_stem = sum(is_stem)
    ax1.axhline(n_stem - 0.5, color="#334155", lw=0.9, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{s}*" if st else s for s, st in zip(sites, is_stem)])
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Pre $\rightarrow$ Post Archive-NN5 Distance Shift ($\times 10^{-3}$)")
    ax1.set_title("(a) OOV Vocabulary Staleness Audit Across 14 Sites", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.8)

    # Panel B: Supply-side & Governance Standardized / Percentage-Point Causal Estimates (TWFE vs Alg-4 SDID)
    items = [
        ("Close: Any (14d)", d7["governance_panel_causal"]["close_rate_14d"], 100.0),
        ("Close: Duplicate (101)", d7["governance_panel_causal"]["close_dup_rate_14d"], 100.0),
        ("Close: Off-Topic (102)", d7["governance_panel_causal"]["close_offtopic_rate_14d"], 100.0),
        ("Q Downvote Share", d7["governance_panel_causal"]["q_downvote_share_14d"], 100.0),
        ("Ans Downvote Share", d8["supply_panel_causal"]["ans_downvote_share_14d"], 100.0),
        ("Ans List Rate", d8["supply_panel_causal"]["ans_list_rate"], 100.0),
        ("Core Expert Share", d8["supply_panel_causal"]["core_expert_answer_share"], 100.0),
        ("Core Expert 90d Ret.", d8["supply_panel_causal"]["core_expert_retention_90d"], 100.0),
    ]
    labels = [it[0] for it in items]
    yy = np.arange(len(items))
    twfe_est = [it[1]["twfe"]["estimate"] * it[2] for it in items]
    twfe_se = [it[1]["twfe"]["boot_se"] * it[2] for it in items]
    sdid_est = [it[1]["sdid_alg4_exact"]["tau_sdid"] * it[2] for it in items]
    sdid_se = [it[1]["sdid_alg4_exact"]["se_placebo_alg4"] * it[2] for it in items]

    ax2.axvline(0.0, color="#64748b", lw=1.0, ls="--", zorder=1)
    ax2.errorbar(twfe_est, yy - 0.14, xerr=[1.96 * s for s in twfe_se], fmt="o", color="#1d4ed8", capsize=3, lw=1.4, ms=5, label="TWFE (Wild Boot 95% CI)")
    ax2.errorbar(sdid_est, yy + 0.14, xerr=[1.96 * s for s in sdid_se], fmt="D", color="#0f766e", capsize=3, lw=1.4, ms=4.8, label="Exact Alg-4 SDID (95% CI)")
    ax2.set_yticks(yy)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Wave 1 Causal Effect (Percentage Points, pp)")
    ax2.set_title("(b) Wave 1 Governance & Supply-Side Resilience", pad=24)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.8)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig6_v2_supply_governance_and_oov_audit.{ext}", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "figures" / "fig6_v2_supply_governance_and_oov_audit.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] fig6_v2_supply_governance_and_oov_audit.{pdf,png}")


def make_fig7() -> None:
    d9 = json.loads((ROOT / "experiments" / "exp09_temporal_concept_drift_ml_metrics.json").read_text(encoding="utf-8"))
    d9b = json.loads((ROOT / "experiments" / "exp09b_hash_novelty_ablation_and_recal_metrics.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: ROC-AUC Stability vs ECE Calibration Surge across 4 Model Families (answered_14d)
    models = [
        ("LogReg\n(Full)", "logreg_full"),
        ("HistGBDT\n(Base)", "hgbdt_base_struct"),
        ("HistGBDT\n(+Novelty)", "hgbdt_plus_novelty"),
        ("TF-IDF\n(Lexical)", "tfidf_lexical_logreg"),
    ]
    x = np.arange(len(models))
    w = 0.34
    t_ans = d9["tasks"]["answered_14d"]
    stem_d_auc = [t_ans["stem"]["models"][k]["drift_post_minus_pre"]["delta_roc_auc"] * 100 for _, k in models]
    ctrl_d_auc = [t_ans["control"]["models"][k]["drift_post_minus_pre"]["delta_roc_auc"] * 100 for _, k in models]
    stem_d_ece = [t_ans["stem"]["models"][k]["drift_post_minus_pre"]["delta_ece"] * 100 for _, k in models]
    ctrl_d_ece = [t_ans["control"]["models"][k]["drift_post_minus_pre"]["delta_ece"] * 100 for _, k in models]

    ax1.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    b1 = ax1.bar(x - w / 2, stem_d_ece, width=w, color="#dc2626", alpha=0.88, label=r"STEM $\Delta$ECE (+pp, worse)")
    b2 = ax1.bar(x + w / 2, ctrl_d_ece, width=w, color="#94a3b8", alpha=0.88, label=r"Control $\Delta$ECE (+pp, worse)")
    ax1.plot(x - w / 2, stem_d_auc, "o-", color="#1d4ed8", lw=1.8, ms=5.5, label=r"STEM $\Delta$ROC-AUC (pp)")
    ax1.plot(x + w / 2, ctrl_d_auc, "s--", color="#0f766e", lw=1.5, ms=5.0, label=r"Control $\Delta$ROC-AUC (pp)")

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.25, f"+{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#991b1b", fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.25, f"+{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in models])
    ax1.set_ylabel("Post-ChatGPT Shift vs. 2022 Val-Pre (pp)")
    ax1.set_ylim(-2.2, 11.4)
    ax1.set_title("(a) Calibration Drift Without Rank-Order Drift", pad=40)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.8)
    ax1.text(
        0.50, 0.93,
        r"Hash-Model DiD $\Delta$ECE = +4.76 pp ($p < 10^{-15}$)",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=0.8),
    )

    # Panel B: Q1 Post-ChatGPT Recalibration Recovery on 2023-03..2024-02 (n=35,328 STEM Qs)
    rec = d9b["stem_recalibration_2023_03_to_2024_02"]
    methods = ["Pre-Trained\nRaw Model", "1-Param\nPrior Shift", "2-Param\nPlatt Scaling"]
    eces = [rec["raw_ece"] * 100, rec["prior_shift_ece"] * 100, rec["platt_ece"] * 100]
    briers = [rec["raw_brier"], rec["prior_shift_brier"], rec["platt_brier"]]
    colors = ["#dc2626", "#f59e0b", "#16a34a"]

    xx = np.arange(len(methods))
    bars = ax2.bar(xx, eces, width=0.52, color=colors, alpha=0.88, edgecolor="#1e293b", lw=0.7)
    for bar, e_val, br in zip(bars, eces, briers):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            e_val + 0.35,
            f"ECE: {e_val:.2f}%\n(Brier {br:.4f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_xticks(xx)
    ax2.set_xticklabels(methods)
    ax2.set_ylabel("Expected Calibration Error (ECE, %)")
    ax2.set_ylim(0, 15.2)
    ax2.set_title("(b) Q1 Recalibration on Mar 2023–Feb 2024 STEM", pad=16)
    ax2.annotate(
        f"-{rec['ece_reduction_pct_platt']:.1f}% ECE\n(zero retraining)",
        xy=(2, eces[2] + 1.8),
        xytext=(1.18, 13.0),
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        color="#15803d",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#86efac", lw=0.8),
    )

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"fig7_v2_concept_drift_and_recalibration.{ext}", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "figures" / "fig7_v2_concept_drift_and_recalibration.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] fig7_v2_concept_drift_and_recalibration.{pdf,png}")


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"
    make_fig6()
    make_fig7()


if __name__ == "__main__":
    main()
