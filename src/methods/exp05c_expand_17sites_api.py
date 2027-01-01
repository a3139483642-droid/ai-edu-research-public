"""Resumable Multi-Day Stack Exchange API v2.3 Expander (G=5 -> G=17 Sites, 2023-01..2026-11).

Respects Stack Exchange anonymous daily IP quota (300/day) cleanly without hammering:
- Reads existing cache data/processed_v2/se_api_17sites_cache.json
- Fetches monthly question counts (total_only) for missing (site, month) cells across all
  14 main sites (4 STEM + 10 Controls) + 3 companion educator sites
- Stops gracefully when quota_remaining <= 15 and saves progress so re-running tomorrow
  resumes exactly where it left off until all 17 sites have full 2023-2026 coverage!
"""
from __future__ import annotations

import calendar
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402


def month_epoch_bounds(ym: str) -> tuple[int, int]:
    y, m = int(ym[:4]), int(ym[5:7])
    last_day = calendar.monthrange(y, m)[1]
    t0 = int(datetime(y, m, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(y, m, last_day, 23, 59, 59, tzinfo=timezone.utc).timestamp())
    return t0, t1


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"
    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    sites = cfg["treated_stem"] + cfg["control_indoor_noncode"] + cfg["companion_educator_academia"]

    cache_path = ROOT / "data" / "processed_v2" / "se_api_17sites_cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    # Seed from existing v1 API monthly parquet if present
    v1_api = ROOT / "data" / "processed" / "se_api_2023_2026_monthly.parquet"
    if v1_api.exists():
        df_old = pd.read_parquet(v1_api)
        val_col = "api_q_total" if "api_q_total" in df_old.columns else "api_n_questions"
        for _, r in df_old.iterrows():
            key = f"{r['site']}|{r['ym']}"
            if key not in cache and pd.notna(r.get(val_col, None)):
                cache[key] = int(r[val_col])

    # Target months: 2023-01 .. 2026-11 (47 months per site)
    target_yms = [f"{y:04d}-{m:02d}" for y in range(2023, 2027) for m in range(1, 13) if f"{y:04d}-{m:02d}" <= "2026-11"]

    # Check current quota
    info = requests.get("https://api.stackexchange.com/2.3/info?site=physics", timeout=15).json()
    quota_rem = int(info.get("quota_remaining", 0))
    print(f"[API] Starting quota_remaining={quota_rem}, cached_cells={len(cache)}/{len(sites) * len(target_yms)}")

    fetched = 0
    for site in sites:
        for ym in target_yms:
            key = f"{site}|{ym}"
            if key in cache:
                continue
            if quota_rem <= 15:
                print(f"[PAUSE] quota_remaining={quota_rem} <= 15 safety floor. Saved {fetched} new cells. Re-run after UTC quota reset.")
                cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
                return
            t0, t1 = month_epoch_bounds(ym)
            url = (
                f"https://api.stackexchange.com/2.3/questions"
                f"?site={site}&fromdate={t0}&todate={t1}&filter=total"
            )
            resp = requests.get(url, timeout=20).json()
            if "total" in resp:
                cache[key] = int(resp["total"])
                quota_rem = int(resp.get("quota_remaining", quota_rem - 1))
                fetched += 1
                if fetched % 10 == 0:
                    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
                    print(f"  fetched={fetched}, latest={key}={cache[key]}, quota_rem={quota_rem}", flush=True)
                backoff = int(resp.get("backoff", 0))
                time.sleep(max(0.35, backoff + 0.5))
            else:
                print(f"  [STOP] Unexpected API response for {key}: {resp}")
                cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
                return

    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[COMPLETE] Cached {len(cache)}/{len(sites) * len(target_yms)} cells (+{fetched} new).")


if __name__ == "__main__":
    main()
