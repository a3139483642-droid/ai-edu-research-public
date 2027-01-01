"""Stream-extract 2018-01..2024-02 question texts for the 4 Treated STEM sites (for Bloom NLP + PPI)."""
from __future__ import annotations

import html
import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import py7zr
from lxml import etree

TAG_RE = re.compile(r"<([^>]+)>")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_BLOCK_RE = re.compile(r"<pre[^>]*><code|<code>", re.I)
LATEX_RE = re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$|\\begin\{")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402


def main() -> int:
    if not verify_manifest(ROOT, ROOT / "MANIFEST.sha256"):
        return 2

    cfg = json.loads((ROOT / "configs/sites.json").read_text(encoding="utf-8"))
    start_dt = datetime.fromisoformat(cfg["panel_start"])
    end_dt = datetime.fromisoformat(cfg["h1_cutoff_date"] + "T23:59:59")
    treat_dt = datetime.fromisoformat(cfg["treatment_date"] + "T00:00:00")

    rows = []
    for site in cfg["treated_stem"]:
        t0 = time.time()
        arc = ROOT / "data/raw" / f"{site}.stackexchange.com.7z"
        tmp = Path(tempfile.mkdtemp(prefix=f"nlp_{site}_"))
        try:
            with py7zr.SevenZipFile(arc, mode="r") as z:
                target = next(n for n in z.getnames() if n.lower().endswith("posts.xml"))
                z.extract(path=tmp, targets=[target])
            xml_path = tmp / target
            cnt = 0
            ctx = etree.iterparse(str(xml_path), events=("end",), tag="row", recover=True)
            for _, elem in ctx:
                if elem.attrib.get("PostTypeId") == "1":
                    cdate = elem.attrib.get("CreationDate")
                    if cdate:
                        dt = datetime.fromisoformat(cdate[:19])
                        if start_dt <= dt <= end_dt:
                            pid = int(elem.attrib["Id"])
                            owner_s = elem.attrib.get("OwnerUserId")
                            uid = int(owner_s) if owner_s and owner_s.lstrip("-").isdigit() else -1
                            title = elem.attrib.get("Title", "") or ""
                            body_html = elem.attrib.get("Body", "") or ""
                            code_cnt = len(CODE_BLOCK_RE.findall(body_html))
                            plain = " ".join(html.unescape(HTML_TAG_RE.sub(" ", body_html)).split())
                            latex_cnt = len(LATEX_RE.findall(plain))
                            tags_raw = elem.attrib.get("Tags", "")
                            tags = [t.lower() for t in TAG_RE.findall(tags_raw)] if "<" in tags_raw else [t.lower() for t in tags_raw.strip("|").split("|") if t]
                            rows.append({
                                "site": site,
                                "post_id": pid,
                                "owner_id": uid,
                                "ym": dt.strftime("%Y-%m"),
                                "month": dt.month,
                                "post_chatgpt": int(dt >= treat_dt),
                                "code_blocks": code_cnt,
                                "latex_cnt": latex_cnt,
                                "word_count": len(plain.split()),
                                "tags_str": "|".join(tags[:6]),
                                "text": (title + " [SEP] " + plain[:900]).strip(),
                            })
                            cnt += 1
                elem.clear()
                while elem.getprevious() is not None:
                    del elem.getparent()[0]
            del ctx
            print(f"[NLP-EXTRACT] {site:12s} extracted {cnt:6d} questions in {time.time()-t0:.1f}s", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    df = pd.DataFrame(rows)
    out_path = ROOT / "data/processed/stem_questions_nlp.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[DONE] Saved {len(df)} STEM question texts -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
