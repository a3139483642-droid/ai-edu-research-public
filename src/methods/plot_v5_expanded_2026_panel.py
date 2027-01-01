"""Generate Publication Vector Figure for Expanded 2018-2026 Multi-Wave Causal Panel (Exp 10B).

Works seamlessly on both interim G=11 and full G=14 (+3 companion) outputs of
`src/methods/exp10b_full_2026_small_cluster_audit.py`:
  (a) Pre-period deseasonalized Quarterly Event-Study (2019Q1..2026Q4, ref 2022Q3) with 95%
      site-clustered CIs showing Wave 1 / Wave 2a stability followed by 2026 Wave 2b decoupling.
  (b) Per-Site 2026 vs. Pre-AI Volume Contraction (%) comparing all complete STEM sites vs.
      complete indoor non-code controls (and companion educator sites when cached).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"
    d = json.loads((ROOT / "experiments" / "exp10b_full_2026_small_cluster_metrics.json").read_text(encoding="utf-8"))
    cov = d["coverage"]
    G = cov["G_main"]
    n_tr, n_co = cov["n_treated_stem"], cov["n_control_indoor"]
    w2b = d["multiwave_split_small_cluster"]["w2b_2026_01_to_2026_11"]
    w2a = d["multiwave_split_small_cluster"]["w2a_2024_05_to_2025_12"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.5), gridspec_kw={"width_ratios": [1.28, 1.0]})

    # --- Panel A: Quarterly Deseasonalized Event-Study (2019Q1..2026Q4, ref 2022Q3) ---
    q_list = list(d["quarterly_event_study"]["quarterly_series"])
    ref_q = d["quarterly_event_study"]["ref_qtr"]
    q_list.append({"qtr": ref_q, "est": 0.0, "se_cl": 0.0, "ci95": [0.0, 0.0]})
    q_list.sort(key=lambda r: r["qtr"])

    qtrs = [r["qtr"] for r in q_list]
    ests = np.array([r["est"] for r in q_list], dtype=float)
    lo = np.array([r["ci95"][0] for r in q_list], dtype=float)
    hi = np.array([r["ci95"][1] for r in q_list], dtype=float)
    x = np.arange(len(qtrs))

    idx_gpt = qtrs.index("2022Q4") - 0.5
    idx_w2 = qtrs.index("2024Q2") - 0.5
    idx_26 = qtrs.index("2026Q1") - 0.5

    ax1.axvspan(idx_gpt, idx_w2, color="#dbeafe", alpha=0.35, label="Wave 1 (22Q4–24Q1)")
    ax1.axvspan(idx_w2, idx_26, color="#fef3c7", alpha=0.35, label="Wave 2a (24Q2–25Q4)")
    ax1.axvspan(idx_26, len(qtrs) - 0.5, color="#fee2e2", alpha=0.42, label="Wave 2b (2026)")
    ax1.axhline(0.0, color="#475569", lw=0.9, ls="--")
    ax1.axvline(idx_gpt, color="#1d4ed8", lw=1.0, ls=":")
    ax1.axvline(idx_26, color="#b91c1c", lw=1.0, ls=":")

    ax1.fill_between(x, lo, hi, color="#1e3a8a", alpha=0.14)
    ax1.plot(x, ests, "-o", color="#1e3a8a", lw=1.7, ms=3.8, zorder=4)
    ref_i = qtrs.index(ref_q)
    ax1.plot(ref_i, 0.0, "s", color="#0f172a", ms=5.0, zorder=5)

    # Annotate W2a and W2b TWFE stats cleanly in lower-left box
    stat_txt = (
        f"Multi-Wave TWFE (G={G}: {n_tr} STEM vs {n_co} Ctrl)\n"
        f"W2a (24–25): {w2a['est']:+.3f} (p_WCB={w2a['p_wcb_webb6']:.3f})\n"
        f"W2b (2026):  {w2b['est']:+.3f} (p_WCB={w2b['p_wcb_webb6']:.3f}, p_RI={w2b['p_ri_2s']:.3f})"
    )
    ax1.text(
        0.025, 0.05, stat_txt, transform=ax1.transAxes, fontsize=7.2,
        va="bottom", ha="left", family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
    )

    tick_idx = [i for i, q in enumerate(qtrs) if q.endswith("Q1") or q == "2026Q4"]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([qtrs[i] for i in tick_idx], rotation=30, ha="right")
    ax1.set_ylim(-1.42, 0.96)
    ax1.set_ylabel(r"Deseasonalized Log-Volume DiD ($\Delta \ln(1+Q)$)")
    ax1.set_title(f"(a) 2019–2026 Quarterly Event-Study (G={G}, Ref={ref_q})", pad=9)
    ax1.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", fontsize=6.9)
    ax1.grid(axis="y", ls=":", alpha=0.35)

    # --- Panel B: Per-Site 2026 vs Pre-AI Contraction (%) ---
    ps = d["per_site_volume_summary"]
    order = sorted(ps.keys(), key=lambda s: ps[s]["pct_change_2026_vs_pre"])
    vals = [ps[s]["pct_change_2026_vs_pre"] for s in order]
    grp_colors = {
        "treated_stem": "#2563eb",
        "control_indoor_noncode": "#64748b",
        "companion_educator_academia": "#d97706",
    }
    cols = [grp_colors.get(ps[s]["group"], "#64748b") for s in order]
    yy = np.arange(len(order))

    ax2.barh(yy, vals, color=cols, alpha=0.90, height=0.64, zorder=3)
    for i, v in enumerate(vals):
        ax2.text(v + 1.5, i, f"{v:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="white")
    ax2.set_yticks(yy)
    ax2.set_yticklabels(order)
    ax2.invert_yaxis()
    ax2.set_xlim(-102, 0)
    ax2.set_xlabel("2026 Calibrated Monthly Volume vs. Pre-AI Mean (%)")
    ax2.set_title(f"(b) Per-Site 2026 Contraction ({len(order)} Complete Sites)", pad=9)
    handles = [Patch(facecolor="#2563eb", label=f"Treated STEM ({n_tr})"), Patch(facecolor="#64748b", label=f"Indoor Controls ({n_co})")]
    if cov["companion_sites_complete"]:
        handles.append(Patch(facecolor="#d97706", label=f"Companion ({len(cov['companion_sites_complete'])})"))
    ax2.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.1)
    ax2.grid(axis="x", ls=":", alpha=0.35)

    fig.tight_layout()
    out_png = ROOT / "figures" / "fig12_v5_expanded_2026_panel.png"
    out_pdf = ROOT / "figures" / "fig12_v5_expanded_2026_panel.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_png} & {out_pdf} (G={G})")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
