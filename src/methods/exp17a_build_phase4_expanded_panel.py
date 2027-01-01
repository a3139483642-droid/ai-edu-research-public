"""Exp 17A: Phase 4 Zero-Leakage Expanded STEM Panel Builder (data/raw_v4/ & data/processed_v4/).

Strictly preserves MANIFEST.sha256 (zero modifications to configs/sites.json, data/raw/*,
data/splits/*, eval/*). Downloads additional public STEM Stack Exchange Archive.org dumps
into isolated `data/raw_v4/` and stream-parses them with exact metric parity against
`src/pipeline/parse_se_dumps.py` and `src/pipeline/parse_se_v2_ecosystem.py`:
  - Full site-inception scan (zero left-truncation, zero Users.Reputation leakage)
  - Exact unified WORD_RE / LATEX_RE / CODE_BLOCK_RE / HOMEWORK_TAGS / HOMEWORK_TEXT_CUES
  - Exact 14-day & 30-day fixed answer windows (panel cutoff 2024-02-29, answer ceiling 2024-03-31)
  - Exact 90-day novice retention cutoff (2023-12-31)
  - Outputs per-site parquets in `data/processed_v4/sites/<site>_{monthly,questions}.parquet`
    plus combined Phase 4 panels merging the 14 frozen baseline sites with all parsed v4 STEM sites.
"""
from __future__ import annotations

import argparse
import bisect
import gc
import hashlib
import html
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import py7zr
import requests
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

BASE_URL = "https://archive.org/download/stackexchange/{site}.stackexchange.com.7z"
HEADERS = {"User-Agent": "ARIS-Academic-Research/1.0"}

# Exact regex & tag definitions matching parse_se_dumps.py and parse_se_v2_ecosystem.py
TAG_RE = re.compile(r"<([^>]+)>")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_BLOCK_RE = re.compile(r"<pre[^>]*><code|<code>", re.I)
LATEX_RE = re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$|\\begin\{")
WORD_RE = re.compile(r"\b\w+\b")

HOMEWORK_TAGS = {
    "homework",
    "homework-and-exercises",
    "self-study",
    "exercise",
    "exercises",
    "textbook",
    "exam",
    "assignment",
    "coursework",
    "problem-solving",
}

HOMEWORK_TEXT_CUES = re.compile(
    r"\b(homework|assignment|exam|midterm|final\s+exam|quiz|textbook|exercise\s+\d|"
    r"problem\s+set|coursework|professor|lecture\s+notes|syllabus|due\s+tomorrow|"
    r"my\s+solution|stuck\s+on\s+step|verify\s+my\s+proof)\b",
    re.I,
)

CONCEPTUAL_TEXT_CUES = re.compile(
    r"\b(intuition|conceptual|why\s+does|proof\s+of|theorem|asymptotic|convergence|"
    r"generalize|counterexample|trade-?off|fundamental|underlying|formally|"
    r"relationship\s+between|difference\s+between|research|paper|citation)\b",
    re.I,
)

ATTEMPT_CUES = re.compile(
    r"\b(i\s+tried|my\s+attempt|so\s+far\s+i\s+have|here\s+is\s+what\s+i|"
    r"i\s+attempted|i\s+got\s+stuck|my\s+approach|i\s+derived)\b",
    re.I,
)

AI_POLICY_CUES = re.compile(
    r"\b(chatgpt|gpt-?4|gpt-?3|llm|large\s+language\s+model|generative\s+ai|"
    r"copilot|ai[- ]generated|ai\s+detector|plagiarism|academic\s+integrity)\b",
    re.I,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_iso_ts(s: str) -> Tuple[int, str, int, int]:
    """Fast ISO parser returning (epoch_sec_naive_utc, ym, year, month)."""
    # Format: YYYY-MM-DDTHH:MM:SS(.fff)
    y = int(s[0:4])
    m = int(s[5:7])
    d = int(s[8:10])
    hh = int(s[11:13])
    mm = int(s[14:16])
    ss = int(s[17:19])
    dt = datetime(y, m, d, hh, mm, ss)
    # Use fixed epoch offset (naive UTC -> seconds since 1970-01-01)
    ts = int((dt - datetime(1970, 1, 1)).total_seconds())
    return ts, s[0:7], y, m


def gini_coefficient(values: List[int]) -> float:
    if not values:
        return np.nan
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = arr.size
    total = arr.sum()
    if n == 0 or total <= 0:
        return np.nan
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * total) - (n + 1.0) / n)


def download_site(site: str, raw_dir: Path, max_retries: int = 5) -> Tuple[Path, int, str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    url = BASE_URL.format(site=site)
    dest = raw_dir / f"{site}.stackexchange.com.7z"
    tmp = raw_dir / f"{site}.stackexchange.com.7z.part"

    for attempt in range(1, max_retries + 1):
        try:
            head = requests.head(url, allow_redirects=True, timeout=25, headers=HEADERS)
            head.raise_for_status()
            expected_size = int(head.headers.get("Content-Length", "0"))

            if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
                digest = sha256_file(dest)
                print(f"[SKIP-DL] {site:14s} complete ({expected_size/1e6:7.1f} MB) sha256={digest[:12]}", flush=True)
                return dest, expected_size, digest

            resume_from = tmp.stat().st_size if tmp.exists() else 0
            if expected_size > 0 and resume_from > expected_size:
                tmp.unlink(missing_ok=True)
                resume_from = 0

            req_headers = dict(HEADERS)
            if resume_from > 0:
                req_headers["Range"] = f"bytes={resume_from}-"

            t0 = time.time()
            last_log = t0
            with requests.get(url, stream=True, timeout=(25, 90), headers=req_headers) as r:
                if resume_from > 0 and r.status_code == 200:
                    resume_from = 0
                r.raise_for_status()
                mode = "ab" if resume_from > 0 and r.status_code == 206 else "wb"
                downloaded = resume_from
                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if expected_size > 200_000_000 and now - last_log >= 15.0:
                                pct = 100.0 * downloaded / expected_size
                                mbps = ((downloaded - resume_from) / 1e6) / max(now - t0, 1e-6)
                                print(f"  [DL] {site:12s} {downloaded/1e6:7.1f}/{expected_size/1e6:7.1f} MB ({pct:5.1f}%, {mbps:4.1f} MB/s)", flush=True)
                                last_log = now

            if expected_size > 0 and downloaded != expected_size:
                raise IOError(f"Size mismatch for {site}: got {downloaded}, expected {expected_size}")

            tmp.replace(dest)
            dt = max(time.time() - t0, 1e-6)
            mbps = ((downloaded - resume_from) / 1e6) / dt
            digest = sha256_file(dest)
            print(f"[OK-DL]   {site:14s} {downloaded/1e6:7.1f} MB in {dt:5.1f}s ({mbps:4.1f} MB/s) sha256={digest[:12]}", flush=True)
            return dest, downloaded, digest
        except Exception as e:
            print(f"[WARN-DL] {site} attempt {attempt}/{max_retries} failed: {e}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(3.0 * attempt)
    raise RuntimeError(f"Download failed for {site}")


def extract_posts_xml(archive_path: Path, tmp_dir: Path) -> Path:
    with py7zr.SevenZipFile(archive_path, mode="r") as z:
        names = z.getnames()
        target = None
        for n in names:
            if n.lower().endswith("posts.xml"):
                target = n
                break
        if target is None:
            raise FileNotFoundError(f"Posts.xml not found in {archive_path}")
        print(f"  [EXTRACT] Extracting {target} from {archive_path.name} into {tmp_dir}...", flush=True)
        z.extract(path=tmp_dir, targets=[target])
    return tmp_dir / target


def parse_v4_site(
    site: str,
    group: str,
    archive_path: Path,
    cfg: dict,
    tmp_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stream-parse Posts.xml with full-history zero-leakage tracking & exact v1/v2 parity."""
    t0 = time.time()
    epoch0 = datetime(1970, 1, 1)
    panel_start_ts = int((datetime.fromisoformat(cfg["panel_start"]) - epoch0).total_seconds())
    buf_start_ts = int((datetime(2017, 10, 1) - epoch0).total_seconds())
    h1_cutoff_ts = int((datetime.fromisoformat(cfg["h1_cutoff_date"] + "T23:59:59") - epoch0).total_seconds())
    h2_cutoff_ts = int((datetime.fromisoformat(cfg["h2_retention_cutoff_date"] + "T23:59:59") - epoch0).total_seconds())
    # Cap observation ceiling at 2024-03-31T23:59:59 for exact parity with frozen 2024-03-31 dumps
    dump_ceiling_ts = int((datetime(2024, 3, 31, 23, 59, 59) - epoch0).total_seconds())
    treat_ts = int((datetime.fromisoformat(cfg["treatment_date"] + "T00:00:00") - epoch0).total_seconds())
    win14_sec = int(cfg["answer_window_days_primary"]) * 86400
    win30_sec = int(cfg["answer_window_days_robustness"]) * 86400
    ret90_sec = int(cfg["retention_window_days"]) * 86400
    strike_months = set(cfg["moderator_strike_months"])
    sem_months = set(cfg["semester_peak_months"])
    sum_months = set(cfg["summer_trough_months"])

    tmp_dir = tmp_root / f"se_v4_{site}_{int(time.time())}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        xml_path = extract_posts_xml(archive_path, tmp_dir)
        xml_mb = xml_path.stat().st_size / 1e6
        print(f"  [PARSE]   {site}: Posts.xml = {xml_mb:.1f} MB (streaming from inception)...", flush=True)

        # Compact tuple storage for RAM efficiency (handles math.se 1.5M+ Q cleanly)
        # Question tuple:
        # (pid, ts, ym, month, owner_id, is_hw_tag, is_hw_cue, is_concept, has_att, mentions_ai,
        #  n_words, code_blocks, latex_cnt, n_tags, top_tag, acc_id)
        questions: List[tuple] = []
        answers_by_parent: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)

        first_q_by_user: Dict[int, Tuple[int, int]] = {}
        first_a_by_user: Dict[int, int] = {}
        all_post_ts_by_user: Dict[int, List[int]] = defaultdict(list)

        min_iso: Optional[str] = None
        max_iso_raw: Optional[str] = None
        total_q = 0
        total_a = 0
        null_owner_q = 0
        row_cnt = 0

        context = etree.iterparse(str(xml_path), events=("end",), tag="row", recover=True)
        for _, elem in context:
            row_cnt += 1
            if row_cnt % 500_000 == 0:
                print(f"    [{site}] scanned {row_cnt/1e6:.2f}M XML rows (Q={total_q:,}, A={total_a:,})...", flush=True)

            ptype = elem.attrib.get("PostTypeId")
            if ptype == "1" or ptype == "2":
                cdate_s = elem.attrib.get("CreationDate")
                if not cdate_s:
                    elem.clear()
                    continue
                ts, ym, _y, month = parse_iso_ts(cdate_s)
                iso19 = cdate_s[:19]
                if min_iso is None or iso19 < min_iso:
                    min_iso = iso19
                if max_iso_raw is None or iso19 > max_iso_raw:
                    max_iso_raw = iso19

                # Enforce strict dump ceiling parity (<= 2024-03-31) if Archive.org refreshed later
                if ts > dump_ceiling_ts:
                    elem.clear()
                    while elem.getprevious() is not None:
                        del elem.getparent()[0]
                    continue

                pid = int(elem.attrib["Id"])
                owner_s = elem.attrib.get("OwnerUserId")
                owner_id = int(owner_s) if owner_s and owner_s.lstrip("-").isdigit() else -1

                if owner_id > 0:
                    all_post_ts_by_user[owner_id].append(ts)

                if ptype == "1":
                    total_q += 1
                    if owner_id <= 0:
                        null_owner_q += 1
                    else:
                        prev = first_q_by_user.get(owner_id)
                        if prev is None or (ts, pid) < prev:
                            first_q_by_user[owner_id] = (ts, pid)

                    if panel_start_ts <= ts <= h1_cutoff_ts:
                        tags_raw = elem.attrib.get("Tags", "")
                        if "<" in tags_raw:
                            tags = [t.lower() for t in TAG_RE.findall(tags_raw)]
                        else:
                            tags = [t.lower() for t in tags_raw.strip("|").split("|") if t]
                        top_tag = tags[0] if tags else ""
                        is_hw_tag = 1 if (set(tags) & HOMEWORK_TAGS) else 0

                        title = elem.attrib.get("Title", "") or ""
                        body_html = elem.attrib.get("Body", "") or ""
                        code_blocks = len(CODE_BLOCK_RE.findall(body_html))
                        body_plain = html.unescape(HTML_TAG_RE.sub(" ", body_html))
                        latex_cnt = len(LATEX_RE.findall(body_plain))
                        full_text = f"{title} {body_plain}"
                        n_words = len(WORD_RE.findall(body_plain))
                        is_hw_cue = 1 if HOMEWORK_TEXT_CUES.search(full_text) else 0
                        is_concept = 1 if CONCEPTUAL_TEXT_CUES.search(full_text) else 0
                        has_att = 1 if ATTEMPT_CUES.search(body_plain) else 0
                        mentions_ai = 1 if AI_POLICY_CUES.search(full_text) else 0

                        acc_s = elem.attrib.get("AcceptedAnswerId")
                        acc_id = int(acc_s) if acc_s and acc_s.isdigit() else -1

                        questions.append((
                            pid, ts, ym, month, owner_id,
                            is_hw_tag, is_hw_cue, is_concept, has_att, mentions_ai,
                            n_words, code_blocks, latex_cnt, len(tags), top_tag, acc_id,
                        ))
                else:
                    total_a += 1
                    if owner_id > 0:
                        prev_a = first_a_by_user.get(owner_id)
                        if prev_a is None or ts < prev_a:
                            first_a_by_user[owner_id] = ts
                    parent_s = elem.attrib.get("ParentId")
                    if parent_s and parent_s.isdigit() and ts >= buf_start_ts:
                        answers_by_parent[int(parent_s)].append((ts, pid, owner_id))

            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
        del context
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Sort each user's post timestamps once for binary-search 90-day retention
    for uid in all_post_ts_by_user:
        all_post_ts_by_user[uid].sort()

    n_panel_q = len(questions)
    print(f"  [AGG]     {site}: building {n_panel_q:,} panel questions + monthly network metrics...", flush=True)

    monthly_edges: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    monthly_answerer_counts: Dict[str, Counter] = defaultdict(Counter)
    monthly_new_answerers: Dict[str, set] = defaultdict(set)

    # Pre-allocate column lists for fast DataFrame construction
    c_pid, c_ym, c_month, c_post, c_strike, c_uid = [], [], [], [], [], []
    c_hw_tag, c_hw_cue, c_hw_any, c_concept, c_att, c_ai = [], [], [], [], [], []
    c_words, c_lw, c_code_b, c_has_code, c_latex_c, c_has_latex = [], [], [], [], [], []
    c_comp, c_struct, c_ntags, c_toptag = [], [], [], []
    c_nov, c_vet, c_nov_ret = [], [], []
    c_ans14, c_acc14, c_ans30, c_acc30, c_hrs14 = [], [], [], [], []

    for q in questions:
        (
            pid, ts, ym, month, uid,
            is_hw_tag, is_hw_cue, is_concept, has_att, mentions_ai,
            n_words, code_blocks, latex_cnt, n_tags, top_tag, acc_id,
        ) = q

        is_nov = 0
        is_vet = 0
        nov_ret = np.nan
        if uid > 0:
            fq_ts, fq_id = first_q_by_user[uid]
            if fq_id == pid:
                is_nov = 1
                if ts <= h2_cutoff_ts:
                    u_ts = all_post_ts_by_user[uid]
                    idx = bisect.bisect_right(u_ts, ts)
                    if idx < len(u_ts) and (u_ts[idx] - ts) <= ret90_sec:
                        nov_ret = 1.0
                    else:
                        nov_ret = 0.0
            elif (ts - fq_ts) >= ret90_sec:
                is_vet = 1

        ans_list = answers_by_parent.get(pid, ())
        ans14 = 0
        ans30 = 0
        acc14 = 0
        acc30 = 0
        first_hrs = np.nan

        for a_ts, a_id, a_uid in ans_list:
            delta = a_ts - ts
            if delta < 0:
                continue
            if delta <= win14_sec:
                ans14 += 1
                hrs = delta / 3600.0
                if np.isnan(first_hrs) or hrs < first_hrs:
                    first_hrs = hrs
                if a_id == acc_id:
                    acc14 = 1
                if a_uid > 0:
                    monthly_answerer_counts[ym][a_uid] += 1
                    fa_ts = first_a_by_user.get(a_uid)
                    if fa_ts is not None:
                        fa_ym = (epoch0 + timedelta(seconds=fa_ts)).strftime("%Y-%m")
                        if fa_ym == ym:
                            monthly_new_answerers[ym].add(a_uid)
                    if uid > 0 and uid != a_uid:
                        monthly_edges[ym].append((uid, a_uid))
            if delta <= win30_sec:
                ans30 += 1
                if a_id == acc_id:
                    acc30 = 1

        lw = float(np.log1p(n_words))
        hc = 1 if code_blocks > 0 else 0
        hl = 1 if latex_cnt > 0 else 0
        comp_raw = lw + 0.5 * float(np.log1p(latex_cnt)) + 0.5 * float(np.log1p(code_blocks))
        struct_idx = lw + 0.5 * hc + 0.5 * hl

        c_pid.append(pid)
        c_ym.append(ym)
        c_month.append(month)
        c_post.append(1 if ts >= treat_ts else 0)
        c_strike.append(1 if ym in strike_months else 0)
        c_uid.append(uid)
        c_hw_tag.append(is_hw_tag)
        c_hw_cue.append(is_hw_cue)
        c_hw_any.append(1 if (is_hw_tag or is_hw_cue) else 0)
        c_concept.append(is_concept)
        c_att.append(has_att)
        c_ai.append(mentions_ai)
        c_words.append(n_words)
        c_lw.append(lw)
        c_code_b.append(code_blocks)
        c_has_code.append(hc)
        c_latex_c.append(latex_cnt)
        c_has_latex.append(hl)
        c_comp.append(comp_raw)
        c_struct.append(struct_idx)
        c_ntags.append(n_tags)
        c_toptag.append(top_tag)
        c_nov.append(is_nov)
        c_vet.append(is_vet)
        c_nov_ret.append(nov_ret)
        c_ans14.append(1 if ans14 > 0 else 0)
        c_acc14.append(acc14)
        c_ans30.append(1 if ans30 > 0 else 0)
        c_acc30.append(acc30)
        c_hrs14.append(first_hrs)

    del questions, answers_by_parent, all_post_ts_by_user, first_q_by_user, first_a_by_user
    gc.collect()

    qdf = pd.DataFrame({
        "site": site,
        "group": group,
        "treated": 1 if group == "treated_stem" else 0,
        "post_id": np.asarray(c_pid, dtype=np.int64),
        "ym": c_ym,
        "month": np.asarray(c_month, dtype=np.int16),
        "post_chatgpt": np.asarray(c_post, dtype=np.int8),
        "is_strike": np.asarray(c_strike, dtype=np.int8),
        "owner_user_id": np.asarray(c_uid, dtype=np.int64),
        "has_hw_tag": np.asarray(c_hw_tag, dtype=np.int8),
        "has_hw_cue": np.asarray(c_hw_cue, dtype=np.int8),
        "is_hw_any": np.asarray(c_hw_any, dtype=np.int8),
        "is_concept_cue": np.asarray(c_concept, dtype=np.int8),
        "has_attempt": np.asarray(c_att, dtype=np.int8),
        "mentions_ai": np.asarray(c_ai, dtype=np.int8),
        "n_words": np.asarray(c_words, dtype=np.int32),
        "log_words": np.asarray(c_lw, dtype=np.float32),
        "code_blocks": np.asarray(c_code_b, dtype=np.int16),
        "has_code": np.asarray(c_has_code, dtype=np.int8),
        "latex_cnt": np.asarray(c_latex_c, dtype=np.int16),
        "has_latex": np.asarray(c_has_latex, dtype=np.int8),
        "complexity_raw": np.asarray(c_comp, dtype=np.float32),
        "struct_index": np.asarray(c_struct, dtype=np.float32),
        "n_tags": np.asarray(c_ntags, dtype=np.int8),
        "top_tag": c_toptag,
        "is_novice": np.asarray(c_nov, dtype=np.int8),
        "is_veteran": np.asarray(c_vet, dtype=np.int8),
        "novice_ret_90d": np.asarray(c_nov_ret, dtype=np.float32),
        "answered_14d": np.asarray(c_ans14, dtype=np.int8),
        "accepted_14d": np.asarray(c_acc14, dtype=np.int8),
        "answered_30d": np.asarray(c_ans30, dtype=np.int8),
        "accepted_30d": np.asarray(c_acc30, dtype=np.int8),
        "first_ans_hrs_14d": np.asarray(c_hrs14, dtype=np.float32),
    })

    # Monthly aggregation with exact column parity to monthly_site_panel.parquet + quantiles
    monthly_rows = []
    for ym, g in qdf.groupby("ym", sort=True):
        nov = g[g["is_novice"] == 1]
        vet = g[g["is_veteran"] == 1]
        nov_h2 = nov[nov["novice_ret_90d"].notna()]

        edges = monthly_edges.get(ym, [])
        ans_counts = list(monthly_answerer_counts.get(ym, Counter()).values())
        ans_gini = gini_coefficient(ans_counts)
        if ans_counts:
            s_arr = np.sort(np.asarray(ans_counts, dtype=np.float64))[::-1]
            k_top = max(1, int(np.ceil(0.05 * len(s_arr))))
            top5_share = float(s_arr[:k_top].sum() / s_arr.sum())
            new_ans_share = float(len(monthly_new_answerers.get(ym, set())) / len(ans_counts))
        else:
            top5_share = np.nan
            new_ans_share = np.nan

        if edges:
            B = nx.Graph()
            for u, v in set(edges):
                B.add_edge(f"Q_{u}", f"A_{v}")
            core_nums = nx.core_number(B)
            max_kcore = int(max(core_nums.values())) if core_nums else 0
            avg_kcore = float(np.mean(list(core_nums.values()))) if core_nums else 0.0
            n_unique_edges = B.number_of_edges()
        else:
            max_kcore = 0
            avg_kcore = 0.0
            n_unique_edges = 0

        lw_arr = g["log_words"].to_numpy(dtype=np.float64)
        si_arr = g["struct_index"].to_numpy(dtype=np.float64)
        m_num = int(ym.split("-")[1])
        monthly_rows.append({
            "site": site,
            "group": group,
            "ym": ym,
            "year": int(ym.split("-")[0]),
            "month": m_num,
            "post_chatgpt": int(ym >= "2022-12"),
            "is_strike": int(ym in strike_months),
            "is_semester_peak": int(m_num in sem_months),
            "is_summer_trough": int(m_num in sum_months),
            "q_total": int(len(g)),
            "q_hw_tag": int(g["has_hw_tag"].sum()),
            "q_hw_any": int(g["is_hw_any"].sum()),
            "q_non_hw": int(len(g) - g["is_hw_any"].sum()),
            "q_concept": int(g["is_concept_cue"].sum()),
            "q_mentions_ai": int(g["mentions_ai"].sum()),
            "hw_any_share": float(g["is_hw_any"].mean()),
            "concept_share": float(g["is_concept_cue"].mean()),
            "attempt_share": float(g["has_attempt"].mean()),
            "ai_mention_share": float(g["mentions_ai"].mean()),
            "mean_body_words": float(g["n_words"].mean()),
            "median_body_words": float(g["n_words"].median()),
            "mean_latex_cnt": float(g["latex_cnt"].mean()),
            "mean_code_blocks": float(g["code_blocks"].mean()),
            "mean_complexity_raw": float(g["complexity_raw"].mean()),
            "mean_log_words": float(lw_arr.mean()),
            "q10_log_words": float(np.quantile(lw_arr, 0.10)),
            "q25_log_words": float(np.quantile(lw_arr, 0.25)),
            "q50_log_words": float(np.quantile(lw_arr, 0.50)),
            "q75_log_words": float(np.quantile(lw_arr, 0.75)),
            "q90_log_words": float(np.quantile(lw_arr, 0.90)),
            "mean_struct_index": float(si_arr.mean()),
            "q25_struct_index": float(np.quantile(si_arr, 0.25)),
            "got_ans_14d_rate": float(g["answered_14d"].mean()),
            "acc_14d_rate": float(g["accepted_14d"].mean()),
            "got_ans_30d_rate": float(g["answered_30d"].mean()),
            "acc_30d_rate": float(g["accepted_30d"].mean()),
            "median_ans_hrs_14d": float(g["first_ans_hrs_14d"].median()) if g["first_ans_hrs_14d"].notna().any() else np.nan,
            "novice_q_count": int(len(nov)),
            "veteran_q_count": int(len(vet)),
            "novice_share": float(len(nov) / len(g)) if len(g) else np.nan,
            "novice_got_ans_14d": float(nov["answered_14d"].mean()) if len(nov) else np.nan,
            "veteran_got_ans_14d": float(vet["answered_14d"].mean()) if len(vet) else np.nan,
            "novice_ret_90d_n": int(len(nov_h2)),
            "novice_ret_90d_rate": float(nov_h2["novice_ret_90d"].mean()) if len(nov_h2) else np.nan,
            "unique_answerers_14d": int(len(ans_counts)),
            "bipartite_edges_14d": int(n_unique_edges),
            "answerer_gini_14d": ans_gini,
            "top5pct_ans_share_14d": top5_share,
            "new_answerer_share_14d": new_ans_share,
            "max_kcore_14d": max_kcore,
            "avg_kcore_14d": avg_kcore,
        })

    mdf = pd.DataFrame(monthly_rows)
    audit = {
        "site": site,
        "group": group,
        "total_questions_full_history_capped_20240331": total_q,
        "total_answers_full_history_capped_20240331": total_a,
        "null_owner_question_share": round(null_owner_q / max(total_q, 1), 4),
        "panel_questions_2018_202402": int(len(qdf)),
        "min_dt": min_iso,
        "max_dt_raw_archive": max_iso_raw,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"[PARSED-V4] {site:12s} | full_Q={total_q:9,d} panel_Q={len(qdf):7,d} "
        f"span={str(min_iso)[:10]}..{str(max_iso_raw)[:10]} ({audit['elapsed_sec']}s)",
        flush=True,
    )
    return mdf, qdf, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 4 expanded STEM panel into data/processed_v4/")
    parser.add_argument("--sites", nargs="+", default=["biology", "astronomy", "electronics", "math"])
    parser.add_argument("--skip-existing", action="store_true", help="Skip sites whose v4 site parquets already exist")
    parser.add_argument("--parity-check-cs", action="store_true", help="Run read-only parity check against frozen cs dump")
    args = parser.parse_args()

    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"
    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))

    raw_v4 = ROOT / "data" / "raw_v4"
    proc_v4 = ROOT / "data" / "processed_v4"
    sites_dir = proc_v4 / "sites"
    tmp_root = ROOT / "data" / "tmp_v4"
    raw_v4.mkdir(parents=True, exist_ok=True)
    sites_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    # Optional read-only parity check against frozen cs.stackexchange.com.7z
    if args.parity_check_cs:
        print("[PARITY] Running read-only parser parity check on frozen cs.stackexchange.com.7z...", flush=True)
        cs_mdf, _, _ = parse_v4_site("cs", "treated_stem", ROOT / "data" / "raw" / "cs.stackexchange.com.7z", cfg, tmp_root)
        base_m = pd.read_parquet(ROOT / "data" / "processed" / "monthly_site_panel.parquet")
        base_cs = base_m[base_m["site"] == "cs"].sort_values("ym").reset_index(drop=True)
        cs_mdf = cs_mdf.sort_values("ym").reset_index(drop=True)
        for col in ["q_total", "mean_complexity_raw", "got_ans_14d_rate", "novice_ret_90d_rate", "answerer_gini_14d", "max_kcore_14d"]:
            diff = np.nanmax(np.abs(cs_mdf[col].to_numpy(dtype=float) - base_cs[col].to_numpy(dtype=float)))
            print(f"  [PARITY] {col:22s} max_abs_diff = {diff:.2e}", flush=True)
            assert diff < 1e-6, f"Parity mismatch on {col}: {diff}"
        print("[PARITY OK] 100% exact numeric match with frozen parse_se_dumps.py!", flush=True)

    receipt_path = raw_v4 / "download_receipt_v4.json"
    receipts: Dict[str, dict] = {}
    if receipt_path.exists():
        for item in json.loads(receipt_path.read_text(encoding="utf-8")):
            receipts[item["site"]] = item

    audit_path = proc_v4 / "v4_site_audit.json"
    audits: Dict[str, dict] = {}
    if audit_path.exists():
        for item in json.loads(audit_path.read_text(encoding="utf-8")):
            audits[item["site"]] = item

    for site in args.sites:
        m_out = sites_dir / f"{site}_monthly.parquet"
        q_out = sites_dir / f"{site}_questions.parquet"
        if args.skip_existing and m_out.exists() and q_out.exists() and site in audits:
            print(f"[SKIP-PARSE] {site} already built in {sites_dir}", flush=True)
            continue

        arc, sz, digest = download_site(site, raw_v4)
        receipts[site] = {"site": site, "file": arc.name, "bytes": sz, "sha256": digest}
        receipt_path.write_text(json.dumps(list(receipts.values()), indent=2), encoding="utf-8")

        mdf, qdf, audit = parse_v4_site(site, "treated_stem", arc, cfg, tmp_root)
        mdf.to_parquet(m_out, index=False)
        qdf.to_parquet(q_out, index=False)
        audits[site] = audit
        audit_path.write_text(json.dumps(list(audits.values()), indent=2), encoding="utf-8")
        del mdf, qdf
        gc.collect()

    # Clean empty tmp_root
    shutil.rmtree(tmp_root, ignore_errors=True)

    # Assemble combined v4 monthly panel (14 frozen baseline sites + all built v4 sites)
    base_m = pd.read_parquet(ROOT / "data" / "processed" / "monthly_site_panel.parquet")
    base_m = base_m[base_m["group"].isin(["treated_stem", "control_indoor_noncode"])].copy()

    # Enrich baseline 14 sites with exact monthly log_words & struct_index quantiles from v2_questions
    v2q = pd.read_parquet(
        ROOT / "data" / "processed_v2" / "v2_questions_2018_2024.parquet",
        columns=["site", "ym", "treated", "log_words", "has_code", "has_latex"],
    )
    v2q = v2q[v2q["treated"].isin([0, 1])].copy()
    v2q["struct_index"] = v2q["log_words"] + 0.5 * v2q["has_code"] + 0.5 * v2q["has_latex"]
    q_agg = v2q.groupby(["site", "ym"], as_index=False).agg(
        mean_log_words=("log_words", "mean"),
        q10_log_words=("log_words", lambda x: float(np.quantile(x, 0.10))),
        q25_log_words=("log_words", lambda x: float(np.quantile(x, 0.25))),
        q50_log_words=("log_words", lambda x: float(np.quantile(x, 0.50))),
        q75_log_words=("log_words", lambda x: float(np.quantile(x, 0.75))),
        q90_log_words=("log_words", lambda x: float(np.quantile(x, 0.90))),
        mean_struct_index=("struct_index", "mean"),
        q25_struct_index=("struct_index", lambda x: float(np.quantile(x, 0.25))),
    )
    base_m = base_m.merge(q_agg, on=["site", "ym"], how="left")

    v4_parts = [base_m]
    v4_sites_found = []
    for p in sorted(sites_dir.glob("*_monthly.parquet")):
        sname = p.name.replace("_monthly.parquet", "")
        if sname not in set(base_m["site"].unique()):
            v4_parts.append(pd.read_parquet(p))
            v4_sites_found.append(sname)

    comb_m = pd.concat(v4_parts, ignore_index=True).sort_values(["site", "ym"]).reset_index(drop=True)
    comb_m["treated"] = (comb_m["group"] == "treated_stem").astype(int)
    comb_m["log_q_total"] = np.log1p(comb_m["q_total"].astype(float))
    comb_path = proc_v4 / "v4_monthly_expanded_panel.parquet"
    comb_m.to_parquet(comb_path, index=False)

    print(
        f"\n[COMPLETE-V4] Saved {comb_path} | sites={comb_m['site'].nunique()} "
        f"(baseline 14 + v4 STEM {v4_sites_found}) | rows={len(comb_m)}",
        flush=True,
    )
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity failed!"


if __name__ == "__main__":
    main()
