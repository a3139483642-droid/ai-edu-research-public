"""Build a clean double-blind anonymous LaTeX source & PDF submission bundle.

Strictly includes ONLY clean manuscript files (`main.tex`, `references.bib`, `main.pdf`,
and `figures/*.pdf`) inside `dist/anonymous_submission_src.zip`, explicitly excluding
all internal audit/harness files (`paper/.aris/`, `paper/*_AUDIT.*`, `PAPER_IMPROVEMENT_LOG.md`).
Checks manuscript text against exclusion patterns before creating the ZIP.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "anonymous_submission_src.zip"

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
    r"KILL_ARGUMENT",
    r"CITATION_AUDIT",
    r"PROOF_AUDIT",
    r"ledger\.jsonl",
    r"FAILURE_LESSONS",
    r"processed_v4",
    r"src/methods",
    r"tools/",
    r"\bexp\d+[a-z]*\b",
    r"Phase[- ~]\d+[A-Za-z]*",
    r"Pillar[~ ]\d",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean anonymous LaTeX source + PDF ZIP bundle.")
    parser.add_argument("--source-dir", type=Path, default=PAPER_DIR, help="Directory with main.tex, references.bib, main.pdf, figures/")
    parser.add_argument("--out", type=Path, default=OUT_ZIP, help="Output ZIP path")
    args = parser.parse_args()

    src_dir = args.source_dir if args.source_dir.is_absolute() else (ROOT / args.source_dir)
    out_zip = args.out if args.out.is_absolute() else (ROOT / args.out)

    tex_path = src_dir / "main.tex"
    bib_path = src_dir / "references.bib"
    pdf_path = src_dir / "main.pdf"
    fig_dir = src_dir / "figures"

    for p in (tex_path, bib_path, pdf_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required manuscript file: {p}")

    # Verify zero forbidden strings in main.tex and references.bib
    for p in (tex_path, bib_path):
        txt = p.read_text(encoding="utf-8")
        for pat in FORBIDDEN_PATTERNS:
            hits = re.findall(pat, txt)
            if hits:
                raise AssertionError(f"An exclusion rule matched {p.name}")

    figs = sorted(fig_dir.glob("*.pdf"))
    if len(figs) < 11:
        raise AssertionError(f"Expected >=11 figure PDFs in {fig_dir}, found {len(figs)}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, "main.tex")
        zf.write(bib_path, "references.bib")
        zf.write(pdf_path, "main.pdf")
        for fig in figs:
            zf.write(fig, f"figures/{fig.name}")

    # Verify ZIP contents strictly exclude audit/harness files
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        for n in names:
            if any(bad in n for bad in (".aris", "AUDIT", "KILL_ARGUMENT", "IMPROVEMENT_LOG")):
                raise AssertionError(f"Audit file leaked into bundle: {n}")

    size_kb = out_zip.stat().st_size / 1024.0
    print(f"[OK] Built clean anonymous submission bundle: {out_zip} ({len(names)} files, {size_kb:.1f} KB)")
    for n in names:
        print(f"  - {n}")


if __name__ == "__main__":
    main()
