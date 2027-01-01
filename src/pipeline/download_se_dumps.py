"""Download verified Archive.org Stack Exchange .7z dumps with resume and SHA-256 logging."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import requests

BASE_URL = "https://archive.org/download/stackexchange/{site}.stackexchange.com.7z"
HEADERS = {"User-Agent": "ARIS-Academic-Research/1.0"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(site: str, out_dir: Path, max_retries: int = 4) -> Tuple[str, Path, int, str]:
    url = BASE_URL.format(site=site)
    dest = out_dir / f"{site}.stackexchange.com.7z"
    tmp = out_dir / f"{site}.stackexchange.com.7z.part"

    for attempt in range(1, max_retries + 1):
        try:
            head = requests.head(url, allow_redirects=True, timeout=20, headers=HEADERS)
            head.raise_for_status()
            expected_size = int(head.headers.get("Content-Length", "0"))

            if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
                digest = sha256_file(dest)
                print(f"[SKIP] {site:15s} already complete ({expected_size / 1e6:6.1f} MB) sha256={digest[:12]}", flush=True)
                return site, dest, expected_size, digest

            resume_from = tmp.stat().st_size if tmp.exists() else 0
            if expected_size > 0 and resume_from > expected_size:
                tmp.unlink(missing_ok=True)
                resume_from = 0

            req_headers = dict(HEADERS)
            if resume_from > 0:
                req_headers["Range"] = f"bytes={resume_from}-"

            t0 = time.time()
            with requests.get(url, stream=True, timeout=(20, 60), headers=req_headers) as r:
                if resume_from > 0 and r.status_code == 200:
                    resume_from = 0
                r.raise_for_status()
                mode = "ab" if resume_from > 0 and r.status_code == 206 else "wb"
                downloaded = resume_from
                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)

            if expected_size > 0 and downloaded != expected_size:
                raise IOError(f"Size mismatch for {site}: got {downloaded}, expected {expected_size}")

            tmp.replace(dest)
            dt = max(time.time() - t0, 1e-6)
            mbps = (downloaded / 1e6) / dt
            digest = sha256_file(dest)
            print(
                f"[OK]   {site:15s} {downloaded / 1e6:6.1f} MB in {dt:5.1f}s ({mbps:4.1f} MB/s) sha256={digest[:12]}",
                flush=True,
            )
            return site, dest, downloaded, digest
        except Exception as e:
            print(f"[WARN] {site} attempt {attempt}/{max_retries} failed: {e}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Unreachable for {site}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Stack Exchange Archive.org dumps")
    parser.add_argument("--config", type=Path, default=Path("configs/sites.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--groups", nargs="+", default=["treated_stem", "control_indoor_noncode", "companion_educator_academia"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sites: List[str] = []
    for g in args.groups:
        sites.extend(cfg[g])

    print(f"Downloading {len(sites)} Stack Exchange archives into {args.out_dir} (workers={args.workers})...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_one, s, args.out_dir): s for s in sites}
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda x: x[0])
    meta_path = args.out_dir / "download_receipt.json"
    receipt = [
        {"site": s, "file": p.name, "bytes": sz, "sha256": dig}
        for s, p, sz, dig in results
    ]
    meta_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    total_mb = sum(x[2] for x in results) / 1e6
    print(f"All {len(results)} archives verified ({total_mb:.1f} MB total). Receipt: {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
