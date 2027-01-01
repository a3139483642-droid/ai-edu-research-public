"""Build a clean, double-blind anonymous replication package ZIP.

Packages all reproducible source code, frozen benchmark receipts, cached
2023-2026 Stack Exchange API v2.3 monthly counts (799/799), offline human
annotation workbench, and verified raw JSON experiment receipts into
`dist/anonymous_replication_package.zip`.

Enforces a strict anonymization and local-path leak check over every text
file embedded into the archive before finalizing.
"""

from __future__ import annotations

import argparse
import os
import hashlib
import re
import sys
import zipfile
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]

# Optional private terms are read locally. Do not commit names or identifiers.
FORBIDDEN_PATTERNS = [
    *(re.escape(x.strip()) for x in os.environ.get("REVIEW_EXCLUDE_TERMS", "").splitlines() if x.strip()),
    r"(?<!\w)[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
    r"(?<!\d)20\d{10}(?!\d)",
    r"(?i)(?<![\w])[a-z]:[\\/]+(?:Users|Program Files|Windows)[\\/]",
    r"(?i)/(?:Users|home)/[^/\s]+/",
    r"\.aris\b",
    r"NARRATIVE_REPORT",
    r"PAPER_CLAIM_AUDIT",
    r"CITATION_AUDIT",
    r"SUBMISSION_READINESS_AUDIT",
    r"antigravity",
    r"codex",
]

TEXT_EXTS = {".py", ".json", ".csv", ".md", ".txt", ".html", ".sha256"}

REQUIREMENTS_TXT = """# Verified core scientific Python dependencies for replication
numpy>=1.26
pandas>=2.2
scipy>=1.12
statsmodels>=0.14
scikit-learn>=1.5
matplotlib>=3.8
pyarrow>=16.0
requests>=2.31
py7zr>=0.22
lxml>=5.0
networkx>=3.0
"""

README_ANONYMOUS = """# Anonymous Replication Package

**Paper:** *Floor-Filtered Elaboration and Operational Calibration Drift: Multi-Platform Evidence from Public STEM Q&A Communities (2018--2026)*

This supplementary archive provides the complete code, SHA-256 frozen benchmark manifest, cached 2023--2026 Stack Exchange API v2.3 monthly counts (`799/799` site-months), verified raw experiment JSON receipts, and offline double-blind human annotation tooling needed to audit and reproduce every table and figure in the paper.

## 1. Repository Layout

- `MANIFEST.sha256` & `configs/sites.json`: Immutable SHA-256 checksums for all 23 frozen primary benchmark files (17 Archive.org `.7z` dumps, `download_receipt.json`, `sites.json`, blinded/sealed PPI++ splits, and `eval/*.py`).
- `data/raw/download_receipt.json`: Provenance receipt for the 17 frozen March 2024 Archive.org Stack Exchange XML dumps (CC BY-SA 4.0). Raw `.7z` archives (~2.88 GB total) are omitted from this ZIP and can be re-downloaded directly from Archive.org via `src/pipeline/download_se_dumps.py`.
- `data/splits/`: Blinded 480-post stratified sample (`ppi_gold_sample_blinded.csv`) and sealed evaluation key (`ppi_key_sealed.parquet`) for Bloom cognitive-tier IPW + PPI++ auditing.
- `data/processed_v2/se_api_17sites_cache.json`: Complete `799/799` monthly Stack Exchange API v2.3 question counts across all 17 communities (`2023-01` through `2026-11`).
- `eval/`: Frozen benchmark evaluator (`causal_benchmark_eval.py`) and integrity checker (`verify_manifest.py`).
- `src/pipeline/`: Stream-XML downloaders and zero-leakage parsers (`download_se_dumps.py`, `parse_se_dumps.py`, `parse_se_v2_ecosystem.py`, `backfill_v2_tags.py`).
- `src/methods/`: All empirical causal, falsification, operational ML recalibration, expanded `G=18` validation, 2018--2026 multi-wave API scripts, and publication figure generators.
- `tools/`: Offline double-blind human annotation workbench (`bloom_annotation_workbench.html`, `build_bloom_annotation_workbench.py`) and stratified IPW + PPI++ evaluator (`evaluate_human_gold_ppi.py`).
- `experiments/`: All verified raw JSON metric receipts (`exp*.json`) backing every numerical claim and table in the manuscript.

## 2. Environment Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\\Scripts\\activate
pip install -r requirements.txt
```

## 3. End-to-End Reproduction Steps

### Step A: Download & Verify the 17 Frozen Archive.org Dumps
```bash
python src/pipeline/download_se_dumps.py
python eval/verify_manifest.py verify
# Expected: [INTEGRITY OK] (23/23 frozen files verified)
```

### Step B: Zero-Leakage Stream Parsing (2008--2024)
```bash
python src/pipeline/parse_se_dumps.py --splits-dir dist/rebuilt_splits
python src/pipeline/parse_se_v2_ecosystem.py
python src/pipeline/backfill_v2_tags.py
```

### Step C: Primary Frozen `G=14` Causal, Governance, Supply, and ML Audits
```bash
python src/methods/run_baseline_suite.py
python src/methods/exp04a_heterogeneity.py
python src/methods/exp04b_bloom_nlp_ppi.py
python src/methods/exp04c_tag_fe_complexity_and_plots.py
python src/methods/exp06_corrected_sdid_and_heterogeneity.py
python src/methods/exp07_novelty_and_governance.py
python src/methods/exp07b_novelty_oov_audit_and_tagfe.py
python src/methods/exp08_supply_experts_and_ai_answers.py
python src/methods/exp09_temporal_concept_drift_ml.py
python src/methods/exp09b_hash_novelty_ablation_and_recal.py
python src/methods/exp11_mechanism_mediation_and_quantile_shift.py
python src/methods/exp12_online_adaptive_calibration_benchmark.py
python src/methods/exp13_small_cluster_ri_and_lodo_audit.py
python src/methods/exp14_recalibration_ablations_and_closed14d.py
python src/methods/exp15_unobserved_difficulty_and_supply_channel.py
python src/methods/exp16_kill_argument_falsification_suite.py
python src/methods/exp16b_table2_placebos_and_nostats_tagfe.py
```

### Step D: Isolated `G=18` Expansion (`math`, `electronics`, `biology`, `astronomy`)
```bash
python src/methods/exp17a_build_phase4_expanded_panel.py
python src/methods/exp17b_phase4_expanded_causal_inference.py
python src/methods/exp18_phase4_event_study_eqtagfe_and_hw_exit.py
python src/methods/exp19_g18_construct_validity_and_calibration.py
```

### Step E: Full 17-Site 2018--2026 Multi-Wave API v2.3 Causal Audit
All `799/799` monthly API cells are already cached in `data/processed_v2/se_api_17sites_cache.json`, so the causal analysis runs offline immediately once the processed archive panels exist (or `exp05c` can refresh counts respecting Stack Exchange API v2.3 quotas):
```bash
python src/methods/exp10_expanded_2026_panel_causal.py
python src/methods/exp10b_full_2026_small_cluster_audit.py
```

### Step F: Regenerating Publication Figures
```bash
python src/methods/plot_revised_figures.py
python src/methods/plot_v2_figures.py
python src/methods/plot_v3_figures.py
python src/methods/plot_v3b_figures.py
python src/methods/plot_v4_expanded_power.py
python src/methods/plot_v4_fig4_kitagawa.py
python src/methods/plot_v5_expanded_2026_panel.py
```

### Step G: Optional Double-Blind Human Bloom Cognitive-Tier Annotation
Open `tools/bloom_annotation_workbench.html` in any local browser (no server or network required) to score the 480 blinded posts, export the CSV, and evaluate stratified Horvitz-Thompson IPW + PPI++ via:
```bash
python tools/evaluate_human_gold_ppi.py --gold-csv path/to/exported_gold.csv
```

## 4. Data Ethics & Licensing

All Archive.org Stack Exchange XML dumps and Stack Exchange API v2.3 aggregate counts are public user-contributed content licensed under CC BY-SA 4.0. All analyses operate exclusively on pseudonymous numeric `OwnerUserId` integers in aggregate form without deanonymization, external linkage, or user intervention.
"""


def scan_text(arcname: str, text: str) -> list[str]:
    issues: list[str] = []
    for pat in FORBIDDEN_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            issues.append(f"{arcname}: matched an exclusion rule")
    return issues


def collect_files() -> list[Path]:
    files: list[Path] = []
    explicit = [
        ROOT / "MANIFEST.sha256",
        ROOT / "configs" / "sites.json",
        ROOT / "data" / "raw" / "download_receipt.json",
        ROOT / "data" / "splits" / "ppi_gold_sample_blinded.csv",
        ROOT / "data" / "splits" / "ppi_key_sealed.parquet",
        ROOT / "data" / "processed_v2" / "se_api_17sites_cache.json",
        ROOT / "eval" / "causal_benchmark_eval.py",
        ROOT / "eval" / "verify_manifest.py",
        ROOT / "tools" / "bloom_annotation_workbench.html",
        ROOT / "tools" / "build_bloom_annotation_workbench.py",
        ROOT / "tools" / "evaluate_human_gold_ppi.py",
    ]
    for p in explicit:
        if not p.exists():
            raise FileNotFoundError(f"Required replication file missing: {p}")
        files.append(p)

    for folder, glob_pat in [
        (ROOT / "src" / "pipeline", "*.py"),
        (ROOT / "src" / "methods", "*.py"),
        (ROOT / "experiments", "exp*.json"),
    ]:
        for p in sorted(folder.glob(glob_pat)):
            if p.is_file():
                files.append(p)

    return files


def build_zip(out_zip: Path, files: Iterable[Path]) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()

    all_issues: list[str] = []
    all_issues.extend(scan_text("README_ANONYMOUS.md", README_ANONYMOUS))
    all_issues.extend(scan_text("requirements.txt", REQUIREMENTS_TXT))

    file_list = list(files)
    for p in file_list:
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() in TEXT_EXTS:
            text = p.read_text(encoding="utf-8", errors="ignore")
            all_issues.extend(scan_text(rel, text))

    if all_issues:
        print("[FAIL] Forbidden identity / local-path / internal-harness leak(s) detected:")
        for issue in all_issues:
            print("  -", issue)
        sys.exit(1)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("README_ANONYMOUS.md", README_ANONYMOUS)
        zf.writestr("requirements.txt", REQUIREMENTS_TXT)
        for p in file_list:
            rel = p.relative_to(ROOT).as_posix()
            zf.write(p, arcname=rel)

    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    size_kb = out_zip.stat().st_size / 1024.0
    print(f"[OK] Built clean anonymous replication package: {out_zip}")
    print(f"     Files archived : {len(file_list) + 2}")
    print(f"     Archive size   : {size_kb:,.1f} KB")
    print(f"     Archive SHA256 : {digest}")
    print("     Leak scan      : 0 forbidden matches across all embedded text/code/JSON/HTML files")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anonymous replication package ZIP.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist" / "anonymous_replication_package.zip",
        help="Output ZIP path.",
    )
    args = parser.parse_args()
    files = collect_files()
    build_zip(args.out, files)


if __name__ == "__main__":
    main()
