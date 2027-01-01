"""Generate publication-quality diagnostic & causal-effect figures from real experiment outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    monthly = pd.read_parquet(root / "data/processed/monthly_site_panel.parquet")
    metrics = json.loads((root / "experiments/exp03_baseline_fullrank_verified_metrics.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })

    # Figure 1: Normalized Monthly Question Volume Trajectory (STEM Treated vs Indoor Controls)
    main_df = monthly[monthly["group"].isin(["treated_stem", "control_indoor_noncode"])].copy()
    pre_means = main_df[main_df["ym"] < "2022-12"].groupby("site")["q_total"].mean()
    main_df["q_norm"] = main_df["q_total"] / main_df["site"].map(pre_means) * 100.0

    grp_ts = main_df.groupby(["group", "ym"])["q_norm"].agg(["mean", "sem"]).reset_index()
    yms = sorted(main_df["ym"].unique())
    x_idx = np.arange(len(yms))
    ym_to_x = {ym: i for i, ym in enumerate(yms)}

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for grp, label, color in [
        ("treated_stem", "Treated STEM Student Sites (CS, Physics, Stats, Chem)", "#B22222"),
        ("control_indoor_noncode", "Control Indoor Non-Code Sites (10 Donor Sites)", "#2B5B84"),
    ]:
        sub = grp_ts[grp_ts["group"] == grp].sort_values("ym")
        xs = [ym_to_x[m] for m in sub["ym"]]
        ax.plot(xs, sub["mean"], label=label, color=color, linewidth=2.0)
        ax.fill_between(xs, sub["mean"] - 1.96 * sub["sem"], sub["mean"] + 1.96 * sub["sem"], color=color, alpha=0.14)

    chat_x = ym_to_x["2022-11"] + 0.5
    ax.axvline(chat_x, color="#111111", linestyle="--", linewidth=1.3, label="ChatGPT Launch (2022-11-30)")
    # Shade Moderator Strike (2023-05 to 2023-08)
    ax.axvspan(ym_to_x["2023-05"], ym_to_x["2023-08"], color="#E69F00", alpha=0.16, label="SE Moderator Strike (2023-05..08)")

    tick_idx = [i for i, m in enumerate(yms) if m.endswith("-01") or m.endswith("-07")]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([yms[i] for i in tick_idx], rotation=35, ha="right")
    ax.set_ylabel("Monthly Question Volume Index (Pre-ChatGPT Mean = 100)")
    ax.set_title("Normalized Question Volume: Academic STEM vs. Year-Round Indoor Control Communities")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_volume_trajectories.png")
    fig.savefig(fig_dir / "fig1_volume_trajectories.pdf")
    plt.close(fig)

    # Figure 2: 2x2 Event-Study Panel (Volume, Complexity, Novice Count, Answerer Gini)
    panels = [
        ("log_q_total", "A. Log Monthly Questions (Volume)", "#B22222"),
        ("mean_complexity_raw", "B. Structural Complexity Score", "#1B7837"),
        ("log_novice_q", "C. Log Novice First-Time Askers", "#762A83"),
        ("answerer_gini_14d", "D. 14-Day Answerer Gini Concentration", "#D95F02"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), sharex=True)
    for ax, (key, title, color) in zip(axes.flat, panels):
        ev = metrics["event_studies"][key]
        curve = pd.DataFrame(ev["curve"])
        ax.axhline(0, color="#444444", linewidth=0.9, linestyle="-")
        ax.axvline(0.5, color="#111111", linewidth=1.1, linestyle="--")
        ax.errorbar(
            curve["k"], curve["coef"],
            yerr=1.96 * curve["se"],
            fmt="o-", color=color, ecolor=color, elinewidth=1.0, capsize=2.5, markersize=3.8, linewidth=1.4,
        )
        p_pre = ev["pre_trends_wald_p_hc3"]
        ax.set_title(f"{title}\n(Pre-trends HC3 Wald p = {p_pre:.3f})", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.35)
    for ax in axes[1]:
        ax.set_xlabel("Months Relative to ChatGPT Launch (k = 0 is 2022-11)")
    axes[0, 0].set_ylabel("Event-Study ATT (95% Site-Clustered CI)")
    axes[1, 0].set_ylabel("Event-Study ATT (95% Site-Clustered CI)")
    fig.suptitle("Dynamic Event-Study Estimates (Site × Calendar-Month FE + Year-Month FE)", fontsize=11.5, y=0.99)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_event_studies_2x2.png")
    fig.savefig(fig_dir / "fig2_event_studies_2x2.pdf")
    plt.close(fig)

    # Figure 3: Academic Semester Pulse Flattening (Pre vs Post by Calendar Month in STEM sites)
    stem = main_df[main_df["group"] == "treated_stem"].copy()
    stem["period"] = np.where(stem["post_chatgpt"] == 1, "Post-ChatGPT (2022-12..2024-02)", "Pre-ChatGPT (2018-01..2022-11)")
    m_avg = stem.groupby(["period", "month"])["q_norm"].agg(["mean", "sem"]).reset_index()

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for period, color, marker in [
        ("Pre-ChatGPT (2018-01..2022-11)", "#2B5B84", "o"),
        ("Post-ChatGPT (2022-12..2024-02)", "#B22222", "s"),
    ]:
        sub = m_avg[m_avg["period"] == period].sort_values("month")
        ax.errorbar(sub["month"], sub["mean"], yerr=1.96 * sub["sem"], marker=marker, color=color, linewidth=2.0, capsize=3, label=period)

    ax.axvspan(5.6, 8.4, color="#888888", alpha=0.14, label="Summer Trough (Jun–Aug)")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Normalized STEM Monthly Questions (Pre Mean = 100)")
    ax.set_xlabel("Calendar Month")
    ddd_est = metrics["within_site_ddd"]["semester_pulse_log_q_total_full"]["estimate"]
    ddd_p = metrics["within_site_ddd"]["semester_pulse_log_q_total_full"]["p_boot"]
    hw_est = metrics["within_site_ddd"]["within_stem_hw_vs_nonhw_post"]["estimate"]
    hw_p = metrics["within_site_ddd"]["within_stem_hw_vs_nonhw_post"]["p_hc3"]
    ax.set_title(f"STEM Semester Pulse Flattening (DDD = {ddd_est:+.3f}, p = {ddd_p:.3f}; HW vs Non-HW = {hw_est:+.3f}, p = {hw_p:.1e})", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_semester_pulse_flattening.png")
    fig.savefig(fig_dir / "fig3_semester_pulse_flattening.pdf")
    plt.close(fig)

    print(f"[FIGURES SAVED] {fig_dir}")


if __name__ == "__main__":
    main()
