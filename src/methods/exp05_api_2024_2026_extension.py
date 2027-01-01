"""Exp 05: 2024-2026 Multi-Wave Extension via Stack Exchange REST API v2.3 with Strict Overlap Seam Audit.

Uses official SE API v2.3 (`filter=total`) to pull exact monthly question counts for
2023-01..2026-11 (47 months x 5 sites = 235 requests, strictly within the 300/day free quota):
  - Treated STEM (3): cs, chemistry, physics
  - Top-SDID-Weighted Indoor Controls (2): chess (w=0.146), music (w=0.132)
Plus 600 real 2025-2026 questions (`filter=withbody`, 6 requests) on cs/chemistry/physics
to test whether the Exp 03 Structural Complexity Ratchet persisted into the GPT-4o/o1/R1 era.

Validates seam integrity on the 14 overlapping months (2023-01..2024-02) against Archive.org XML dumps.
"""
from __future__ import annotations

import calendar
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
import scipy.stats as stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

API_URL = "https://api.stackexchange.com/2.3/questions"
HEADERS = {"User-Agent": "ARIS-Academic-Research/1.0"}
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_BLOCK_RE = re.compile(r"<pre[^>]*><code|<code>", re.I)
LATEX_RE = re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$|\\begin\{")
WORD_RE = re.compile(r"\b\w+\b")


def month_unix_bounds(year: int, month: int) -> tuple[int, int]:
    start = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
    last_day = calendar.monthrange(year, month)[1]
    end = datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc)
    return int(start.timestamp()), int(end.timestamp())


def fetch_json_polite(params: dict, max_retries: int = 4) -> dict:
    for attempt in range(1, max_retries + 1):
        r = requests.get(API_URL, params=params, headers=HEADERS, timeout=20)
        if r.status_code == 200:
            data = r.json()
            if "backoff" in data:
                time.sleep(int(data["backoff"]) + 0.5)
            else:
                time.sleep(0.22)
            return data
        print(f"[WARN] HTTP {r.status_code} attempt {attempt} params={params}: {r.text[:150]}", flush=True)
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"SE API failed after {max_retries} attempts: {params}")


def main() -> int:
    t0 = time.time()
    if not verify_manifest(ROOT, ROOT / "MANIFEST.sha256"):
        return 2

    cache_counts = ROOT / "data/processed/se_api_2023_2026_monthly.parquet"
    cache_bodies = ROOT / "data/processed/se_api_2025_2026_bodies.parquet"

    sites = [
        ("cs", "treated_stem"),
        ("chemistry", "treated_stem"),
        ("physics", "treated_stem"),
        ("chess", "control_indoor_noncode"),
        ("music", "control_indoor_noncode"),
    ]

    # Build 2023-01 .. 2026-11 month list (47 months)
    ym_list: List[tuple[int, int, str]] = []
    for yr in range(2023, 2027):
        max_m = 11 if yr == 2026 else 12
        for mo in range(1, max_m + 1):
            ym_list.append((yr, mo, f"{yr:04d}-{mo:02d}"))

    if cache_counts.exists():
        api_df = pd.read_parquet(cache_counts)
        print(f"[CACHE] Loaded {len(api_df)} API site-months from {cache_counts}")
    else:
        rows = []
        quota_rem = None
        for site, grp in sites:
            for yr, mo, ym in ym_list:
                f_ts, t_ts = month_unix_bounds(yr, mo)
                d = fetch_json_polite({
                    "site": site,
                    "fromdate": f_ts,
                    "todate": t_ts,
                    "filter": "total",
                })
                quota_rem = d.get("quota_remaining")
                rows.append({
                    "site": site,
                    "group": grp,
                    "ym": ym,
                    "year": yr,
                    "month": mo,
                    "api_q_total": int(d.get("total", 0)),
                })
            print(f"[API-TOTALS] {site:12s} fetched 47 months (2023-01..2026-11), quota_remaining={quota_rem}", flush=True)
        api_df = pd.DataFrame(rows)
        api_df.to_parquet(cache_counts, index=False)

    # Fetch 200 real recent 2025-2026 question bodies per STEM site (6 API calls total)
    if cache_bodies.exists():
        body_df = pd.read_parquet(cache_bodies)
        print(f"[CACHE] Loaded {len(body_df)} 2025-2026 bodies from {cache_bodies}")
    else:
        b_rows = []
        from_2025, _ = month_unix_bounds(2025, 1)
        _, to_2026 = month_unix_bounds(2026, 11)
        for site in ["cs", "chemistry", "physics"]:
            for page in (1, 2):
                d = fetch_json_polite({
                    "site": site,
                    "fromdate": from_2025,
                    "todate": to_2026,
                    "order": "desc",
                    "sort": "creation",
                    "pagesize": 100,
                    "page": page,
                    "filter": "withbody",
                })
                for it in d.get("items", []):
                    body_html = it.get("body", "") or ""
                    code_cnt = len(CODE_BLOCK_RE.findall(body_html))
                    plain = html.unescape(HTML_TAG_RE.sub(" ", body_html))
                    words = len(WORD_RE.findall(plain))
                    latex_cnt = len(LATEX_RE.findall(plain))
                    comp = float(np.log1p(words) + 0.5 * np.log1p(latex_cnt) + 0.5 * np.log1p(code_cnt))
                    dt_s = datetime.fromtimestamp(it["creation_date"], timezone.utc).strftime("%Y-%m-%d")
                    b_rows.append({
                        "site": site,
                        "question_id": int(it["question_id"]),
                        "creation_date": dt_s,
                        "ym": dt_s[:7],
                        "body_words": words,
                        "latex_cnt": latex_cnt,
                        "code_blocks": code_cnt,
                        "complexity_raw": comp,
                        "is_answered": int(bool(it.get("is_answered", False))),
                        "answer_count": int(it.get("answer_count", 0)),
                    })
            print(f"[API-BODIES] {site:12s} fetched recent 2025-2026 bodies (total={len(b_rows)})", flush=True)
        body_df = pd.DataFrame(b_rows)
        body_df.to_parquet(cache_bodies, index=False)

    # 1. Overlap Seam Audit on 2023-01 .. 2024-02 (14 months)
    dump_df = pd.read_parquet(ROOT / "data/processed/monthly_site_panel.parquet")
    site_names = [s for s, _ in sites]
    dump_sub = dump_df[dump_df["site"].isin(site_names)].copy()

    overlap = dump_sub[dump_sub["ym"].between("2023-01", "2024-02")].merge(
        api_df, on=["site", "group", "ym", "year", "month"], how="inner"
    )
    overlap["ratio_api_to_dump"] = overlap["api_q_total"] / overlap["q_total"].clip(lower=1)

    seam_audit = {}
    for s, g in overlap.groupby("site"):
        r_corr = float(np.corrcoef(g["q_total"], g["api_q_total"])[0, 1])
        seam_audit[s] = {
            "n_overlap_months": int(len(g)),
            "mean_ratio_api_to_dump": float(g["ratio_api_to_dump"].mean()),
            "std_ratio": float(g["ratio_api_to_dump"].std(ddof=1)),
            "pearson_r": r_corr,
        }

    # 2. Seam-Calibrated Continuous 2018-01..2026-11 Panel (107 months x 5 sites)
    # Rescale API counts post-2024-02 by each site's exact 14-month overlap survival ratio
    # so there is ZERO level jump at 2024-03; also compute raw uncalibrated for transparency!
    ratio_map = {s: v["mean_ratio_api_to_dump"] for s, v in seam_audit.items()}
    post_ext = api_df[api_df["ym"] > "2024-02"].copy()
    post_ext["q_total_calibrated"] = post_ext["api_q_total"] / post_ext["site"].map(ratio_map)
    post_ext["q_total_raw"] = post_ext["api_q_total"].astype(float)

    base_part = dump_sub[["site", "group", "ym", "year", "month", "q_total"]].copy()
    base_part["q_total_calibrated"] = base_part["q_total"].astype(float)
    base_part["q_total_raw"] = base_part["q_total"].astype(float)
    base_part["source"] = "archive_dump"
    post_ext["source"] = "se_api_v23"

    full_ts = pd.concat(
        [base_part[["site", "group", "ym", "year", "month", "q_total_calibrated", "q_total_raw", "source"]],
         post_ext[["site", "group", "ym", "year", "month", "q_total_calibrated", "q_total_raw", "source"]]],
        ignore_index=True,
    ).sort_values(["site", "ym"]).reset_index(drop=True)
    full_ts["treated"] = (full_ts["group"] == "treated_stem").astype(int)
    full_ts["log_q_cal"] = np.log1p(full_ts["q_total_calibrated"])
    full_ts["wave1"] = ((full_ts["ym"] >= "2022-12") & (full_ts["ym"] <= "2024-04")).astype(int)
    full_ts["wave2_reasoning"] = (full_ts["ym"] >= "2024-05").astype(int)
    full_ts["did_w1"] = full_ts["treated"] * full_ts["wave1"]
    full_ts["did_w2"] = full_ts["treated"] * full_ts["wave2_reasoning"]
    full_ts.to_parquet(ROOT / "data/processed/extended_2018_2026_panel.parquet", index=False)

    # Full-rank Multi-Wave TWFE DiD (Site x Calendar-Month FE + Year-Month FE)
    sys.path.insert(0, str(ROOT / "eval"))
    from causal_benchmark_eval import _build_fullrank_fe_matrix  # noqa: E402

    X, names = _build_fullrank_fe_matrix(full_ts, ["did_w1", "did_w2"], include_site_month=True)
    fit_hc3 = sm.OLS(full_ts["log_q_cal"].to_numpy(dtype=np.float64), X).fit(cov_type="HC3")
    multi_wave_did = {
        "wave1_2022_12_to_2024_04": {
            "estimate": float(fit_hc3.params[0]),
            "se_hc3": float(fit_hc3.bse[0]),
            "p_hc3": float(fit_hc3.pvalues[0]),
        },
        "wave2_2024_05_to_2026_11": {
            "estimate": float(fit_hc3.params[1]),
            "se_hc3": float(fit_hc3.bse[1]),
            "p_hc3": float(fit_hc3.pvalues[1]),
        },
        "wave2_minus_wave1_acceleration": float(fit_hc3.params[1] - fit_hc3.params[0]),
        "n_site_months": int(len(full_ts)),
    }

    # Per-site 3-wave monthly volume means (Wave 0 Pre vs Wave 1 ChatGPT vs Wave 2 GPT-4o/o1/R1)
    wave_means = {}
    for s, g in full_ts.groupby("site"):
        w0 = float(g[g["ym"] <= "2022-11"]["q_total_calibrated"].mean())
        w1 = float(g[(g["ym"] >= "2022-12") & (g["ym"] <= "2024-04")]["q_total_calibrated"].mean())
        w2 = float(g[g["ym"] >= "2024-05"]["q_total_calibrated"].mean())
        w2026 = float(g[g["ym"] >= "2026-01"]["q_total_calibrated"].mean())
        wave_means[s] = {
            "wave0_pre_mean": round(w0, 1),
            "wave1_23_24_mean": round(w1, 1),
            "wave2_24_26_mean": round(w2, 1),
            "yr2026_mean": round(w2026, 1),
            "pct_w1_vs_w0": round((w1 - w0) / w0 * 100, 1),
            "pct_w2_vs_w0": round((w2 - w0) / w0 * 100, 1),
            "pct_2026_vs_w0": round((w2026 - w0) / w0 * 100, 1),
        }

    # 3. 2025-2026 Complexity Ratchet Persistence Check vs Pre-ChatGPT & Wave 1 (Archive dump)
    comp_check = {}
    for s in ["cs", "chemistry", "physics"]:
        d_pre = dump_sub[(dump_sub["site"] == s) & (dump_sub["post_chatgpt"] == 0)]["mean_complexity_raw"].mean()
        d_w1 = dump_sub[(dump_sub["site"] == s) & (dump_sub["post_chatgpt"] == 1)]["mean_complexity_raw"].mean()
        b_s = body_df[body_df["site"] == s]
        comp_check[s] = {
            "pre_2018_2022_mean_complexity": round(float(d_pre), 4),
            "wave1_2023_2024_mean_complexity": round(float(d_w1), 4),
            "wave2_2025_2026_sample_n": int(len(b_s)),
            "wave2_2025_2026_mean_complexity": round(float(b_s["complexity_raw"].mean()), 4),
            "wave2_2025_2026_mean_words": round(float(b_s["body_words"].mean()), 1),
            "wave2_2025_2026_date_range": f"{b_s['creation_date'].min()}..{b_s['creation_date'].max()}",
        }

    out = {
        "exp_id": "exp05_api_2024_2026_extension",
        "elapsed_sec": round(time.time() - t0, 2),
        "overlap_seam_audit_2023_01_to_2024_02": seam_audit,
        "multi_wave_twfe_did": multi_wave_did,
        "per_site_wave_volume_means": wave_means,
        "wave2_2025_2026_complexity_persistence": comp_check,
    }
    out_path = ROOT / "experiments/exp05_2024_2026_extension_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Exp 05: Seam Audit (2023-01..2024-02 Overlap) ===")
    for s, v in seam_audit.items():
        print(f"  {s:12s} | API/Dump ratio={v['mean_ratio_api_to_dump']:.3f} (sd={v['std_ratio']:.3f}) | Pearson r={v['pearson_r']:.4f}")
    print("\n=== Exp 05: Multi-Wave Volume Trajectory (2018 -> 2023-24 -> 2024-26 -> 2026) ===")
    for s, v in wave_means.items():
        print(f"  {s:12s} | Pre={v['wave0_pre_mean']:6.1f} -> W1={v['wave1_23_24_mean']:6.1f} ({v['pct_w1_vs_w0']:+.1f}%) -> W2={v['wave2_24_26_mean']:6.1f} ({v['pct_w2_vs_w0']:+.1f}%) -> 2026={v['yr2026_mean']:5.1f} ({v['pct_2026_vs_w0']:+.1f}%)")
    print("\n=== Exp 05: Multi-Wave TWFE DiD (STEM 3 vs Controls 2) ===")
    print(json.dumps(multi_wave_did, indent=2))
    print("\n=== Exp 05: 2025-2026 Complexity Ratchet Persistence ===")
    for s, v in comp_check.items():
        print(f"  {s:12s} | Pre={v['pre_2018_2022_mean_complexity']:.4f} -> W1={v['wave1_2023_2024_mean_complexity']:.4f} -> W2(25-26, n={v['wave2_2025_2026_sample_n']})={v['wave2_2025_2026_mean_complexity']:.4f} ({v['wave2_2025_2026_date_range']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
