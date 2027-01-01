"""Reproducible Baseline Runner + Experiment Ledger Logger (Track C — Scheme 3)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def git_head(root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "uncommitted"


def git_dirty(root: Path) -> bool:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], stderr=subprocess.DEVNULL)
        return bool(out.decode().strip())
    except Exception:
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen causal benchmark and append to experiments/ledger.jsonl")
    parser.add_argument("--exp-id", default="exp01_baseline_causal_panel")
    parser.add_argument("--notes", default="Initial verified full-panel baseline (4 STEM vs 10 indoor controls + 3 companion sites)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    py = sys.executable
    out_json = root / "experiments" / f"{args.exp_id}_metrics.json"
    cmd = [py, str(root / "eval" / "causal_benchmark_eval.py"), "--root", str(root), "--out", str(out_json)]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)

    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)

    status = "SUCCESS" if proc.returncode == 0 else "FAILED"
    summary_metrics = {}
    if proc.returncode == 0 and out_json.exists():
        m = json.loads(out_json.read_text(encoding="utf-8"))
        summary_metrics = {
            "did_log_q_total": m["twfe_did"]["log_q_total"]["estimate"],
            "did_log_q_total_p_boot": m["twfe_did"]["log_q_total"]["p_boot"],
            "sdid_log_q_total": m["sdid"]["log_q_total"]["tau_sdid"],
            "sdid_log_q_total_p_emp": m["sdid"]["log_q_total"]["p_empirical_placebo"],
            "ddd_semester_log_q_full": m["within_site_ddd"]["semester_pulse_log_q_total_full"]["estimate"],
            "ddd_semester_p_boot": m["within_site_ddd"]["semester_pulse_log_q_total_full"]["p_boot"],
            "within_stem_hw_vs_nonhw": m["within_site_ddd"]["within_stem_hw_vs_nonhw_post"]["estimate"],
            "within_stem_hw_p_hc3": m["within_site_ddd"]["within_stem_hw_vs_nonhw_post"]["p_hc3"],
            "did_complexity": m["twfe_did"]["mean_complexity_raw"]["estimate"],
            "did_log_novice_q": m["twfe_did"]["log_novice_q"]["estimate"],
            "h2_novice_ret90d_did": m["h2_novice_retention"]["twfe_did_cutoff_2023_12"]["estimate"],
            "did_answerer_gini": m["twfe_did"]["answerer_gini_14d"]["estimate"],
            "did_max_kcore": m["twfe_did"]["max_kcore_14d"]["estimate"],
            "pre_trends_p_log_q_total": m["event_studies"]["log_q_total"]["pre_trends_wald_p_hc3"],
        }

    entry = {
        "exp_id": args.exp_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "git_commit": git_head(root),
        "git_dirty": git_dirty(root),
        "seed": args.seed,
        "command": " ".join(cmd),
        "elapsed_sec": elapsed,
        "metrics_file": out_json.relative_to(root).as_posix(),
        "headline_metrics": summary_metrics,
        "notes": args.notes,
    }
    ledger = root / "experiments" / "ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[LEDGER APPENDED] {ledger} (status={status}, elapsed={elapsed}s)")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
