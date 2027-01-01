"""Generate Publication-Grade Phase 4 Vector Figure (Fig 11: Expanded G=14 -> G=18 Small-Cluster Power Audit).

Visualizes `exp17b_phase4_expanded_causal_metrics.json`:
  (a) Nested STEM Expansion Ladder (G=14 Baseline -> G=15 +Math -> G=17 +SciEng -> G=18 Full -> G=17 No-Stats):
      Shows how expanding N1 from 4 to 8 (1.30M posts, C(18,8)=43,758 exact Fisher RI) moves
      Structural Complexity, Mean log(words), and Q25 log(words) decisively below alpha=0.05
      under BOTH Webb-6 WCB and two-sided exact Fisher RI while all pre-AI placebos stay null.
  (b) Per-Site Post-vs-Pre Elaboration Shifts across all 8 STEM communities vs. 10 Locked Indoor Controls:
      Shows uniform positive elaboration across all 8 STEM disciplines (led by math +0.312,
      physics +0.164, stats +0.151, biology +0.130, astronomy +0.127) vs centered controls.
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
    "font.size": 9.1,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"
    d = json.loads((ROOT / "experiments" / "exp17b_phase4_expanded_causal_metrics.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # --- Panel A: Exact Two-Sided Fisher RI & Webb-6 WCB p-values across Nested Expansion Ladder ---
    tier_keys = [
        ("tier0_base_G14", "Base\nG=14\n(N1=4)"),
        ("tier4a_plus_math_G15", "+Math\nG=15\n(N1=5)"),
        ("tier4b_plus_sci_eng_G17", "+Bio/Ast/EE\nG=17\n(N1=7)"),
        ("tier4c_full_expanded_G18", "Full STEM\nG=18\n(N1=8)"),
        ("tier4d_full_nostats_G17", "No-Stats\nG=17\n(N1=7)"),
    ]
    x = np.arange(len(tier_keys))
    w = 0.25

    comp_ri = [d["tiers"][k]["twfe_ri_wcb"]["mean_complexity_raw"]["p_ri_two_sided"] for k, _ in tier_keys]
    mlw_ri = [d["tiers"][k]["twfe_ri_wcb"]["mean_log_words"]["p_ri_two_sided"] for k, _ in tier_keys]
    q25_ri = [d["tiers"][k]["twfe_ri_wcb"]["q25_log_words"]["p_ri_two_sided"] for k, _ in tier_keys]
    comp_wcb = [d["tiers"][k]["twfe_ri_wcb"]["mean_complexity_raw"]["p_wcb_webb6"] for k, _ in tier_keys]

    b1 = ax1.bar(x - w, comp_ri, width=w, color="#2563eb", alpha=0.88, label="Complexity (Exact 2s RI)")
    b2 = ax1.bar(x, mlw_ri, width=w, color="#7c3aed", alpha=0.88, label=r"Mean $\ln W$ (Exact 2s RI)")
    b3 = ax1.bar(x + w, q25_ri, width=w, color="#0f766e", alpha=0.88, label=r"$Q_{25}\ \ln W$ (Exact 2s RI)")
    ax1.plot(x - w, comp_wcb, "D", color="#dc2626", ms=4.8, zorder=5, label="Complexity (Webb-6 WCB)")

    ax1.axhline(0.05, color="#dc2626", ls="--", lw=1.1, label=r"$\alpha = 0.05$ threshold")
    for bars, col, is_comp in [(b1, "#1e3a8a", True), (b2, "#5b21b6", False), (b3, "#115e59", False)]:
        for idx_r, rect in enumerate(bars):
            h = rect.get_height()
            y_txt = max(h, comp_wcb[idx_r]) + 0.004 if is_comp else h + 0.003
            ax1.text(rect.get_x() + rect.get_width() / 2, y_txt, f"{h:.3f}", ha="center", va="bottom", fontsize=6.7, color=col, fontweight="bold" if h < 0.05 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tier_keys])
    ax1.set_ylim(0, 0.145)
    ax1.set_ylabel("Two-Sided Exact Fisher RI / WCB p-value")
    ax1.set_title(r"(a) Breaking the $N_1=4$ Power Ceiling ($1{,}001 \to 43{,}758$ RI)", pad=10)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.0)
    ax1.grid(axis="y", ls=":", alpha=0.35)

    # --- Panel B: Per-Site Post-vs-Pre Elaboration (Delta Q25 log_words) across 8 STEM vs 10 Controls ---
    ps = d["per_site_summary"]
    stem_sites = sorted([s for s, v in ps.items() if v["group"] == "treated_stem"], key=lambda s: ps[s]["delta_q25_lw"], reverse=True)
    ctrl_sites = sorted([s for s, v in ps.items() if v["group"] != "treated_stem"], key=lambda s: ps[s]["delta_q25_lw"], reverse=True)
    ctrl_vals = np.array([ps[s]["delta_q25_lw"] for s in ctrl_sites], dtype=float)
    ctrl_mean = float(ctrl_vals.mean())
    ctrl_q25, ctrl_q75 = np.quantile(ctrl_vals, [0.25, 0.75])

    yy = np.arange(len(stem_sites))
    vals = [ps[s]["delta_q25_lw"] for s in stem_sites]
    new_set = {"math", "biology", "astronomy", "electronics"}
    cols = ["#0f766e" if s in new_set else "#2563eb" for s in stem_sites]

    ax2.axvspan(ctrl_q25, ctrl_q75, color="#94a3b8", alpha=0.22, label=f"10-Ctrl IQR [{ctrl_q25:+.3f}, {ctrl_q75:+.3f}]")
    ax2.axvline(ctrl_mean, color="#475569", lw=1.1, ls="--", label=f"10-Ctrl mean ({ctrl_mean:+.3f})")
    ax2.axvline(0.0, color="#94a3b8", lw=0.7, ls=":")
    ax2.barh(yy, vals, color=cols, alpha=0.90, height=0.62, zorder=3)
    for i, (s, v) in enumerate(zip(stem_sites, vals)):
        tag = " (v4)" if s in new_set else ""
        ax2.text(v + 0.005, i, f"{v:+.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax2.set_yticks(yy)
    ax2.set_yticklabels([f"{s}{' *' if s in new_set else ''}" for s in stem_sites])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.04, 0.295)
    ax2.set_xlabel(r"Raw Post $-$ Pre Shift in $Q_{25}\ \ln(1+\mathrm{words})$")
    ax2.set_title("(b) All 8 STEM Sites vs. 10 Locked Indoor Controls", pad=10)
    # Custom legend entries for Base vs v4
    from matplotlib.patches import Patch
    handles, labels = ax2.get_legend_handles_labels()
    handles = [Patch(facecolor="#2563eb", label="Core STEM (4)"), Patch(facecolor="#0f766e", label="Expanded STEM (4)*")] + handles
    ax2.legend(handles=handles, loc="lower right", ncol=1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.1)
    ax2.grid(axis="x", ls=":", alpha=0.35)

    fig.tight_layout()
    fig_dir = ROOT / "figures"
    paper_fig_dir = ROOT / "paper" / "figures"
    fig.savefig(fig_dir / "fig11_v4_expanded_panel_power.png", bbox_inches="tight")
    fig.savefig(fig_dir / "fig11_v4_expanded_panel_power.pdf", bbox_inches="tight")
    shutil.copy2(fig_dir / "fig11_v4_expanded_panel_power.pdf", paper_fig_dir / "fig11_v4_expanded_panel_power.pdf")
    plt.close(fig)
    print("[OK] Saved figures/fig11_v4_expanded_panel_power.{pdf,png} and synced paper/figures/")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
