"""Fast targeted tag backfill for data/processed_v2/v2_questions_2018_2024.parquet.

Fixes the pipe-delimited |tag1|tag2| format in 2024-04 Stack Exchange Posts.xml dumps
and updates n_tags, top_tag, and has_hw_tag across all 17 sites without re-parsing
PostHistory/Votes/Comments.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import py7zr
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

TAG_RE = re.compile(r"<([^>]+)>")
HOMEWORK_TAGS = {
    "homework", "homework-and-exercises", "self-study", "exercise", "exercises",
    "textbook", "exam", "assignment", "coursework", "problem-solving",
}


def main() -> None:
    t0 = time.time()
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"
    v2_path = ROOT / "data" / "processed_v2" / "v2_questions_2018_2024.parquet"
    df = pd.read_parquet(v2_path)
    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    sites = cfg["treated_stem"] + cfg["control_indoor_noncode"] + cfg["companion_educator_academia"]

    needed_by_site = {s: set(g["post_id"].tolist()) for s, g in df.groupby("site")}
    tag_map = {}

    for site in sites:
        needed = needed_by_site.get(site, set())
        if not needed:
            continue
        arch = ROOT / "data" / "raw" / f"{site}.stackexchange.com.7z"
        with tempfile.TemporaryDirectory(prefix=f"tag_{site}_") as td:
            with py7zr.SevenZipFile(arch, "r") as z:
                target = [n for n in z.getnames() if n.lower().endswith("posts.xml")][0]
                z.extract(path=td, targets=[target])
            xml_p = Path(td) / target
            found = 0
            for _, elem in etree.iterparse(str(xml_p), events=("end",), tag="row"):
                if elem.attrib.get("PostTypeId") == "1":
                    pid = int(elem.attrib["Id"])
                    if pid in needed:
                        raw = elem.attrib.get("Tags", "")
                        if "<" in raw:
                            tags = [t.lower() for t in TAG_RE.findall(raw)]
                        else:
                            tags = [t.lower() for t in raw.strip("|").split("|") if t]
                        tag_map[(site, pid)] = (
                            len(tags),
                            tags[0] if tags else "__none__",
                            1 if any(t in HOMEWORK_TAGS for t in tags) else 0,
                        )
                        found += 1
                elem.clear()
        print(f"  [{site:14s}] backfilled {found}/{len(needed)} tags", flush=True)

    keys = list(zip(df["site"], df["post_id"]))
    df["n_tags"] = [tag_map[k][0] for k in keys]
    df["top_tag"] = [tag_map[k][1] for k in keys]
    df["has_hw_tag"] = [tag_map[k][2] for k in keys]
    df.to_parquet(v2_path, index=False)
    print(f"[DONE] Backfilled tags in {time.time() - t0:.1f}s | unique top_tags={df['top_tag'].nunique()}, hw_tag_rate={df['has_hw_tag'].mean():.4f}")
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST check failed!"


if __name__ == "__main__":
    main()
