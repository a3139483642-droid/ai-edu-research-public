"""Phase 2 (v2) Zero-Leakage Streaming ETL for Full 17-Site Stack Exchange Ecosystem.

Strictly read-only on frozen data/raw/*.7z and configs/sites.json (verified via MANIFEST.sha256).
Writes all v2 outputs strictly into data/processed_v2/.

Extracts four previously untapped behavioral & governance dimensions with strict fixed
14-day post-creation observation windows (zero right-censoring bias) and strictly
pre-treatment (2018-01-01..2022-11-29) expert stratification (zero temporal leakage):
  1. Governance & Close-Reason Decomposition (PostHistory.xml Type=10 + PostLinks.xml Type=3):
     Duplicate (101), Off-Topic/Homework (102), Unclear (103), Too Broad (104), Opinion (105),
     plus 14-day question edit rate (PostHistory Type=4,5).
  2. Supply-Side Answers & AI-Style Structure (Posts.xml Type=2):
     Answer volume, response latency (hours to first/accepted answer within 14d),
     answer length, bullet/ordered list rate, bold/header rate, code/LaTeX rate,
     and within-answerer pre/post longitudinal panel (>=2 answers pre & >=2 post).
  3. Zero-Leakage Veteran Expert Retention & Concentration:
     Pre-treatment Core Experts = top 10% pre-ChatGPT answerers (2018-01..2022-11-29) per site
     (never uses Users.Reputation snapshot!). Tracks monthly active expert count, share of
     answers written by core experts, and 90-day expert retention (strictly cutoff 2023-12-31).
  4. Community Friction & Quality Signals (Votes.xml + Comments.xml):
     14-day question & answer upvote/downvote ratios, comment counts, and explicit AI/ChatGPT
     mention rates in comments (separately on questions vs. answers).
  5. Compact Question-Level Dataset (2018-01..2024-02) for Exp 07 (Zero-Leakage Archive-NN
     Semantic Novelty) & Exp 09 (Temporal Concept-Drift ML Prediction).
"""
from __future__ import annotations

import gc
import html
import json
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import py7zr
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from verify_manifest import verify_manifest  # noqa: E402

TAG_RE = re.compile(r"<([^>]+)>")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_BLOCK_RE = re.compile(r"<pre[^>]*><code|<code>", re.I)
LATEX_RE = re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$|\\begin\{")
WORD_RE = re.compile(r"\b\w+\b")
LIST_RE = re.compile(r"<(ul|ol)\b", re.I)
BOLD_HDR_RE = re.compile(r"<(strong|h1|h2|h3)\b", re.I)
WS_RE = re.compile(r"\s+")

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

ATTEMPT_CUES = re.compile(
    r"\b(i\s+tried|my\s+attempt|so\s+far\s+i\s+have|here\s+is\s+what\s+i|"
    r"i\s+attempted|i\s+got\s+stuck|my\s+approach|i\s+derived)\b",
    re.I,
)

AI_COMMENT_RE = re.compile(
    r"\b(chatgpt|chat\s*gpt|gpt-?3(?:\.5)?|gpt-?4|openai|llm|large\s+language\s+model|"
    r"ai[- ]generated|generated\s+by\s+ai|ai\s+answer|chatbot|copilot|bard|claude)\b",
    re.I,
)


def parse_iso_dt(s: str) -> datetime:
    return datetime.fromisoformat(s[:19])


def clean_text(raw: str, max_chars: int = 1200) -> str:
    txt = html.unescape(HTML_TAG_RE.sub(" ", raw or ""))
    txt = WS_RE.sub(" ", txt).strip()
    return txt[:max_chars]


def extract_xmls(archive_path: Path, tmp_dir: Path, wanted: List[str]) -> Dict[str, Path]:
    with py7zr.SevenZipFile(archive_path, mode="r") as z:
        names = z.getnames()
        lookup = {n.lower(): n for n in names}
        targets = []
        mapping = {}
        for w in wanted:
            wl = w.lower()
            if wl in lookup:
                targets.append(lookup[wl])
                mapping[w] = lookup[wl]
        if targets:
            z.extract(path=tmp_dir, targets=targets)
    return {w: tmp_dir / mapping[w] for w in mapping}


def process_site(site: str, group: str, treated: int, archive_path: Path, cfg: dict) -> Tuple[List[dict], List[dict], List[dict], dict]:
    t0 = time.time()
    panel_start = datetime.fromisoformat(cfg["panel_start"])
    treat_dt = datetime.fromisoformat(cfg["treatment_date"])
    h1_cutoff = datetime.fromisoformat(cfg["h1_cutoff_date"] + "T23:59:59")
    h2_cutoff = datetime.fromisoformat(cfg["h2_retention_cutoff_date"] + "T23:59:59")
    # Need posts up to h1_cutoff + 14d (and 90d for retention checks through 2024-03-31)
    win14 = timedelta(days=14)
    win90 = timedelta(days=90)

    with tempfile.TemporaryDirectory(prefix=f"se_v2_{site}_") as td_str:
        td = Path(td_str)
        xmls = extract_xmls(
            archive_path,
            td,
            ["Posts.xml", "PostHistory.xml", "PostLinks.xml", "Votes.xml", "Comments.xml"],
        )

        # ---- PASS 1: Posts.xml (Questions & Answers) ----
        # Store lightweight metadata for panel questions (2018-01..2024-02-29)
        # and ALL answers (2018-01..2024-03-31) for 14d latency, supply, and 90d retention.
        q_meta: Dict[int, dict] = {}
        q_ts: Dict[int, datetime] = {}  # all 2018..2024-02 questions for fast join
        a_meta: Dict[int, dict] = {}  # answers created in 2018-01..2024-02-29
        a_ts: Dict[int, datetime] = {}
        # For zero-leakage veteran expert stratification & 90d retention:
        pre_ans_counts: Counter = Counter()
        user_ans_dates: Dict[int, List[datetime]] = defaultdict(list)

        # First-answer latency tracker per question
        q_first_ans_sec: Dict[int, float] = {}
        q_ans_count_14d: Counter = Counter()
        q_acc_ans_sec: Dict[int, float] = {}
        # Map accepted answer ID -> parent Q id (filled when scanning Q, resolved when scanning A)
        acc_id_to_qid: Dict[int, int] = {}

        # First scan: questions & answers in single pass; remember SE Posts.xml is sorted by Id
        # (so parent Q almost always precedes child A, but we keep a small buffer if any out-of-order)
        pending_answers: List[Tuple[int, int, datetime]] = []

        for _, elem in etree.iterparse(str(xmls["Posts.xml"]), events=("end",), tag="row"):
            ptype = elem.attrib.get("PostTypeId")
            cdate_str = elem.attrib.get("CreationDate")
            if not cdate_str:
                elem.clear()
                continue
            dt = parse_iso_dt(cdate_str)
            pid = int(elem.attrib["Id"])
            uid_str = elem.attrib.get("OwnerUserId")
            uid = int(uid_str) if uid_str and uid_str.lstrip("-").isdigit() else None

            if ptype == "1":
                if panel_start <= dt <= h1_cutoff:
                    body = elem.attrib.get("Body", "")
                    title = elem.attrib.get("Title", "")
                    tags_raw = elem.attrib.get("Tags", "")
                    if "<" in tags_raw:
                        tags = [t.lower() for t in TAG_RE.findall(tags_raw)]
                    else:
                        tags = [t.lower() for t in tags_raw.strip("|").split("|") if t]
                    text_body = html.unescape(HTML_TAG_RE.sub(" ", body))
                    words = WORD_RE.findall(text_body)
                    n_words = len(words)
                    has_code = 1 if CODE_BLOCK_RE.search(body) else 0
                    has_latex = 1 if LATEX_RE.search(body) else 0
                    has_hw_tag = 1 if any(t.lower() in HOMEWORK_TAGS for t in tags) else 0
                    has_hw_cue = 1 if HOMEWORK_TEXT_CUES.search(title + " " + text_body) else 0
                    has_att_cue = 1 if ATTEMPT_CUES.search(text_body) else 0
                    acc_id_str = elem.attrib.get("AcceptedAnswerId")
                    if acc_id_str and acc_id_str.isdigit():
                        acc_id_to_qid[int(acc_id_str)] = pid

                    q_ts[pid] = dt
                    q_meta[pid] = {
                        "site": site,
                        "group": group,
                        "treated": treated,
                        "post_id": pid,
                        "ym": dt.strftime("%Y-%m"),
                        "creation_ts": dt.isoformat(),
                        "owner_user_id": uid if uid is not None else -1,
                        "n_words": n_words,
                        "log_words": float(np.log1p(n_words)),
                        "has_code": has_code,
                        "has_latex": has_latex,
                        "n_tags": len(tags),
                        "top_tag": tags[0].lower() if tags else "__none__",
                        "has_hw_tag": has_hw_tag,
                        "has_hw_cue": has_hw_cue,
                        "has_att_cue": has_att_cue,
                        "text_clean": clean_text(title + " . " + text_body, max_chars=1000),
                    }
            elif ptype == "2":
                # Track pre-treatment answer counts STRICTLY before 2022-11-30 (zero leakage!)
                if uid is not None and uid > 0:
                    if panel_start <= dt < treat_dt:
                        pre_ans_counts[uid] += 1
                    if panel_start <= dt:
                        user_ans_dates[uid].append(dt)

                parent_str = elem.attrib.get("ParentId")
                parent_id = int(parent_str) if parent_str and parent_str.isdigit() else -1

                if parent_id in q_ts:
                    delta_s = (dt - q_ts[parent_id]).total_seconds()
                    if 0.0 <= delta_s <= 14.0 * 86400.0:
                        q_ans_count_14d[parent_id] += 1
                        prev = q_first_ans_sec.get(parent_id)
                        if prev is None or delta_s < prev:
                            q_first_ans_sec[parent_id] = delta_s
                        if acc_id_to_qid.get(pid) == parent_id:
                            q_acc_ans_sec[parent_id] = delta_s
                elif dt >= panel_start:
                    pending_answers.append((pid, parent_id, dt))

                if panel_start <= dt <= h1_cutoff:
                    body = elem.attrib.get("Body", "")
                    text_body = html.unescape(HTML_TAG_RE.sub(" ", body))
                    n_words = len(WORD_RE.findall(text_body))
                    has_code = 1 if CODE_BLOCK_RE.search(body) else 0
                    has_latex = 1 if LATEX_RE.search(body) else 0
                    has_list = 1 if LIST_RE.search(body) else 0
                    has_bold_hdr = 1 if BOLD_HDR_RE.search(body) else 0
                    a_ts[pid] = dt
                    a_meta[pid] = {
                        "ym": dt.strftime("%Y-%m"),
                        "post_chatgpt": 1 if dt >= treat_dt else 0,
                        "owner_user_id": uid if uid is not None else -1,
                        "parent_id": parent_id,
                        "n_words": n_words,
                        "log_words": float(np.log1p(n_words)),
                        "has_code": has_code,
                        "has_latex": has_latex,
                        "has_list": has_list,
                        "has_bold_hdr": has_bold_hdr,
                    }

            elem.clear()

        # Resolve any rare out-of-order answers
        for pid, parent_id, dt in pending_answers:
            if parent_id in q_ts:
                delta_s = (dt - q_ts[parent_id]).total_seconds()
                if 0.0 <= delta_s <= 14.0 * 86400.0:
                    q_ans_count_14d[parent_id] += 1
                    prev = q_first_ans_sec.get(parent_id)
                    if prev is None or delta_s < prev:
                        q_first_ans_sec[parent_id] = delta_s
                    if acc_id_to_qid.get(pid) == parent_id:
                        q_acc_ans_sec[parent_id] = delta_s
        del pending_answers, acc_id_to_qid

        # Define Zero-Leakage Core Experts: top 10% of pre-treatment answerers (min threshold >= 5 answers)
        if pre_ans_counts:
            counts_arr = np.array(list(pre_ans_counts.values()), dtype=np.float64)
            p90 = float(np.percentile(counts_arr, 90))
            expert_thresh = max(5.0, p90)
            core_experts = {u for u, c in pre_ans_counts.items() if c >= expert_thresh}
        else:
            expert_thresh = 5.0
            core_experts = set()

        # Sort user_ans_dates for fast 90-day retention lookup
        for u in user_ans_dates:
            user_ans_dates[u].sort()

        # ---- PASS 2: PostHistory.xml (Closures & Edits within 14d) ----
        q_close_reason_14d: Dict[int, str] = {}
        q_edited_14d: set = set()
        if "PostHistory.xml" in xmls:
            for _, elem in etree.iterparse(str(xmls["PostHistory.xml"]), events=("end",), tag="row"):
                htype = elem.attrib.get("PostHistoryTypeId")
                if htype in ("10", "4", "5"):
                    pid_s = elem.attrib.get("PostId")
                    if pid_s and pid_s.isdigit():
                        pid = int(pid_s)
                        if pid in q_ts:
                            dt = parse_iso_dt(elem.attrib["CreationDate"])
                            delta_s = (dt - q_ts[pid]).total_seconds()
                            if 0.0 <= delta_s <= 14.0 * 86400.0:
                                if htype == "10" and pid not in q_close_reason_14d:
                                    q_close_reason_14d[pid] = elem.attrib.get("Comment", "other")
                                elif htype in ("4", "5"):
                                    q_edited_14d.add(pid)
                elem.clear()

        # ---- PASS 3: PostLinks.xml (Duplicate links within 14d) ----
        q_dup_link_14d: set = set()
        if "PostLinks.xml" in xmls:
            for _, elem in etree.iterparse(str(xmls["PostLinks.xml"]), events=("end",), tag="row"):
                if elem.attrib.get("LinkTypeId") == "3":
                    pid_s = elem.attrib.get("PostId")
                    if pid_s and pid_s.isdigit():
                        pid = int(pid_s)
                        if pid in q_ts:
                            dt = parse_iso_dt(elem.attrib["CreationDate"])
                            delta_s = (dt - q_ts[pid]).total_seconds()
                            if -86400.0 <= delta_s <= 14.0 * 86400.0:
                                q_dup_link_14d.add(pid)
                elem.clear()

        # ---- PASS 4: Votes.xml (Upvotes & Downvotes within 14d, date-level precision) ----
        q_up_14d: Counter = Counter()
        q_down_14d: Counter = Counter()
        a_up_14d: Counter = Counter()
        a_down_14d: Counter = Counter()
        if "Votes.xml" in xmls:
            for _, elem in etree.iterparse(str(xmls["Votes.xml"]), events=("end",), tag="row"):
                vtype = elem.attrib.get("VoteTypeId")
                if vtype in ("2", "3"):
                    pid_s = elem.attrib.get("PostId")
                    if pid_s and pid_s.isdigit():
                        pid = int(pid_s)
                        if pid in q_ts:
                            vdt = parse_iso_dt(elem.attrib["CreationDate"]).date()
                            pdt = q_ts[pid].date()
                            dd = (vdt - pdt).days
                            if 0 <= dd <= 14:
                                if vtype == "2":
                                    q_up_14d[pid] += 1
                                else:
                                    q_down_14d[pid] += 1
                        elif pid in a_ts:
                            vdt = parse_iso_dt(elem.attrib["CreationDate"]).date()
                            pdt = a_ts[pid].date()
                            dd = (vdt - pdt).days
                            if 0 <= dd <= 14:
                                if vtype == "2":
                                    a_up_14d[pid] += 1
                                else:
                                    a_down_14d[pid] += 1
                elem.clear()

        # ---- PASS 5: Comments.xml (Comment volume & explicit AI mentions within 14d) ----
        q_comm_14d: Counter = Counter()
        q_comm_ai_14d: set = set()
        a_comm_14d: Counter = Counter()
        a_comm_ai_14d: set = set()
        if "Comments.xml" in xmls:
            for _, elem in etree.iterparse(str(xmls["Comments.xml"]), events=("end",), tag="row"):
                pid_s = elem.attrib.get("PostId")
                if pid_s and pid_s.isdigit():
                    pid = int(pid_s)
                    if pid in q_ts:
                        dt = parse_iso_dt(elem.attrib["CreationDate"])
                        delta_s = (dt - q_ts[pid]).total_seconds()
                        if 0.0 <= delta_s <= 14.0 * 86400.0:
                            q_comm_14d[pid] += 1
                            if AI_COMMENT_RE.search(elem.attrib.get("Text", "")):
                                q_comm_ai_14d.add(pid)
                    elif pid in a_ts:
                        dt = parse_iso_dt(elem.attrib["CreationDate"])
                        delta_s = (dt - a_ts[pid]).total_seconds()
                        if 0.0 <= delta_s <= 14.0 * 86400.0:
                            a_comm_14d[pid] += 1
                            if AI_COMMENT_RE.search(elem.attrib.get("Text", "")):
                                a_comm_ai_14d.add(pid)
                elem.clear()

    # ---- Aggregate Monthly Site Panel + Question Rows + Within-Answerer Panel ----
    ym_q_buckets: Dict[str, List[int]] = defaultdict(list)
    question_rows: List[dict] = []

    for pid, q in q_meta.items():
        ym = q["ym"]
        ym_q_buckets[ym].append(pid)
        cr = q_close_reason_14d.get(pid, "")
        q["answered_14d"] = 1 if q_ans_count_14d[pid] > 0 else 0
        q["accepted_14d"] = 1 if pid in q_acc_ans_sec else 0
        q["first_ans_hr"] = float(q_first_ans_sec[pid] / 3600.0) if pid in q_first_ans_sec else np.nan
        q["acc_ans_hr"] = float(q_acc_ans_sec[pid] / 3600.0) if pid in q_acc_ans_sec else np.nan
        q["closed_14d"] = 1 if cr != "" else 0
        q["close_reason_14d"] = cr
        q["closed_dup_14d"] = 1 if cr == "101" else 0
        q["closed_offtopic_14d"] = 1 if cr == "102" else 0
        q["closed_unclear_14d"] = 1 if cr == "103" else 0
        q["closed_broad_14d"] = 1 if cr == "104" else 0
        q["closed_opinion_14d"] = 1 if cr == "105" else 0
        q["dup_link_14d"] = 1 if pid in q_dup_link_14d else 0
        q["edited_14d"] = 1 if pid in q_edited_14d else 0
        q["q_up_14d"] = int(q_up_14d[pid])
        q["q_down_14d"] = int(q_down_14d[pid])
        q["q_comm_14d"] = int(q_comm_14d[pid])
        q["q_comm_ai_14d"] = 1 if pid in q_comm_ai_14d else 0
        question_rows.append(q)

    ym_a_buckets: Dict[str, List[int]] = defaultdict(list)
    ans_user_pre_post: Dict[int, Dict[int, List[dict]]] = defaultdict(lambda: {0: [], 1: []})

    # For monthly core expert 90d retention (strictly through 2023-12)
    ym_expert_first_dt: Dict[str, Dict[int, datetime]] = defaultdict(dict)

    for aid, a in a_meta.items():
        ym = a["ym"]
        ym_a_buckets[ym].append(aid)
        uid = a["owner_user_id"]
        up = int(a_up_14d[aid])
        dn = int(a_down_14d[aid])
        tot_v = up + dn
        a["a_up_14d"] = up
        a["a_down_14d"] = dn
        a["a_down_share_14d"] = (dn / tot_v) if tot_v > 0 else np.nan
        a["a_comm_14d"] = int(a_comm_14d[aid])
        a["a_comm_ai_14d"] = 1 if aid in a_comm_ai_14d else 0
        a["is_core_expert"] = 1 if uid in core_experts else 0

        if uid > 0:
            ans_user_pre_post[uid][a["post_chatgpt"]].append(a)
            if uid in core_experts and a_ts[aid] <= h2_cutoff:
                prev_dt = ym_expert_first_dt[ym].get(uid)
                if prev_dt is None or a_ts[aid] < prev_dt:
                    ym_expert_first_dt[ym][uid] = a_ts[aid]

    # Build monthly rows
    all_yms = sorted(set(ym_q_buckets.keys()) | set(ym_a_buckets.keys()))
    monthly_rows: List[dict] = []
    strike_months = set(cfg["moderator_strike_months"])

    for ym in all_yms:
        qids = ym_q_buckets.get(ym, [])
        aids = ym_a_buckets.get(ym, [])
        nq = len(qids)
        na = len(aids)

        q_list = [q_meta[pid] for pid in qids]
        a_list = [a_meta[aid] for aid in aids]

        latencies = [q["first_ans_hr"] for q in q_list if np.isfinite(q["first_ans_hr"])]
        acc_lats = [q["acc_ans_hr"] for q in q_list if np.isfinite(q["acc_ans_hr"])]

        q_ups = sum(q["q_up_14d"] for q in q_list)
        q_dns = sum(q["q_down_14d"] for q in q_list)
        a_ups = sum(a["a_up_14d"] for a in a_list)
        a_dns = sum(a["a_down_14d"] for a in a_list)

        active_answerers = {a["owner_user_id"] for a in a_list if a["owner_user_id"] > 0}
        active_experts = {u for u in active_answerers if u in core_experts}

        # 90-day core expert retention: among core experts active in month ym (ym <= 2023-12),
        # fraction who post another answer within (dt_first + 1 day, dt_first + 90 days]
        exp_ret_90d = np.nan
        n_exp_elig = 0
        if ym <= "2023-12" and ym in ym_expert_first_dt:
            elig = ym_expert_first_dt[ym]
            n_exp_elig = len(elig)
            if n_exp_elig > 0:
                retained = 0
                for u, dt0 in elig.items():
                    lo = dt0 + timedelta(days=1)
                    hi = dt0 + win90
                    # binary search in sorted user_ans_dates[u]
                    dates_u = user_ans_dates[u]
                    idx = int(np.searchsorted(dates_u, lo, side="left"))
                    if idx < len(dates_u) and dates_u[idx] <= hi:
                        retained += 1
                exp_ret_90d = retained / n_exp_elig

        row = {
            "site": site,
            "group": group,
            "treated": treated,
            "ym": ym,
            "year": int(ym[:4]),
            "month": int(ym[5:7]),
            "post_chatgpt": 1 if ym >= "2022-12" else 0,
            "is_strike": 1 if ym in strike_months else 0,
            "n_questions": nq,
            "n_answers": na,
            "log_answers": float(np.log1p(na)),
            "answers_per_question": float(na / nq) if nq > 0 else np.nan,
            # Governance / Closures (14d)
            "close_rate_14d": float(np.mean([q["closed_14d"] for q in q_list])) if nq > 0 else np.nan,
            "close_dup_rate_14d": float(np.mean([q["closed_dup_14d"] for q in q_list])) if nq > 0 else np.nan,
            "close_offtopic_rate_14d": float(np.mean([q["closed_offtopic_14d"] for q in q_list])) if nq > 0 else np.nan,
            "close_unclear_rate_14d": float(np.mean([q["closed_unclear_14d"] for q in q_list])) if nq > 0 else np.nan,
            "close_broad_rate_14d": float(np.mean([q["closed_broad_14d"] for q in q_list])) if nq > 0 else np.nan,
            "close_opinion_rate_14d": float(np.mean([q["closed_opinion_14d"] for q in q_list])) if nq > 0 else np.nan,
            "dup_link_rate_14d": float(np.mean([q["dup_link_14d"] for q in q_list])) if nq > 0 else np.nan,
            "edit_rate_14d": float(np.mean([q["edited_14d"] for q in q_list])) if nq > 0 else np.nan,
            # Response Latency (14d answered)
            "median_first_ans_hr": float(np.median(latencies)) if latencies else np.nan,
            "mean_log_first_ans_hr": float(np.mean(np.log1p(latencies))) if latencies else np.nan,
            "median_acc_ans_hr": float(np.median(acc_lats)) if acc_lats else np.nan,
            # Question Votes & Comments (14d)
            "q_downvote_share_14d": float(q_dns / (q_ups + q_dns)) if (q_ups + q_dns) > 0 else np.nan,
            "q_mean_net_score_14d": float(np.mean([q["q_up_14d"] - q["q_down_14d"] for q in q_list])) if nq > 0 else np.nan,
            "q_mean_comm_14d": float(np.mean([q["q_comm_14d"] for q in q_list])) if nq > 0 else np.nan,
            "q_comm_ai_mention_rate_14d": float(np.mean([q["q_comm_ai_14d"] for q in q_list])) if nq > 0 else np.nan,
            # Supply-side Answers & AI-style Structure
            "ans_mean_log_words": float(np.mean([a["log_words"] for a in a_list])) if na > 0 else np.nan,
            "ans_list_rate": float(np.mean([a["has_list"] for a in a_list])) if na > 0 else np.nan,
            "ans_bold_hdr_rate": float(np.mean([a["has_bold_hdr"] for a in a_list])) if na > 0 else np.nan,
            "ans_code_rate": float(np.mean([a["has_code"] for a in a_list])) if na > 0 else np.nan,
            "ans_latex_rate": float(np.mean([a["has_latex"] for a in a_list])) if na > 0 else np.nan,
            "ans_downvote_share_14d": float(a_dns / (a_ups + a_dns)) if (a_ups + a_dns) > 0 else np.nan,
            "ans_mean_net_score_14d": float(np.mean([a["a_up_14d"] - a["a_down_14d"] for a in a_list])) if na > 0 else np.nan,
            "ans_mean_comm_14d": float(np.mean([a["a_comm_14d"] for a in a_list])) if na > 0 else np.nan,
            "ans_comm_ai_mention_rate_14d": float(np.mean([a["a_comm_ai_14d"] for a in a_list])) if na > 0 else np.nan,
            # Veteran Core Expert Supply & Retention
            "n_active_answerers": len(active_answerers),
            "log_active_answerers": float(np.log1p(len(active_answerers))),
            "n_active_core_experts": len(active_experts),
            "log_active_core_experts": float(np.log1p(len(active_experts))),
            "core_expert_answer_share": float(np.mean([a["is_core_expert"] for a in a_list])) if na > 0 else np.nan,
            "core_expert_retention_90d": float(exp_ret_90d) if np.isfinite(exp_ret_90d) else np.nan,
            "n_core_experts_eligible": n_exp_elig,
        }
        monthly_rows.append(row)

    # Build Within-Answerer Longitudinal Panel (>=2 answers pre & >=2 answers post)
    within_ans_rows: List[dict] = []
    for uid, d in ans_user_pre_post.items():
        if len(d[0]) >= 2 and len(d[1]) >= 2:
            pre_a = d[0]
            post_a = d[1]
            pre_up = sum(x["a_up_14d"] for x in pre_a)
            pre_dn = sum(x["a_down_14d"] for x in pre_a)
            post_up = sum(x["a_up_14d"] for x in post_a)
            post_dn = sum(x["a_down_14d"] for x in post_a)
            within_ans_rows.append({
                "site": site,
                "group": group,
                "treated": treated,
                "owner_user_id": uid,
                "is_core_expert": 1 if uid in core_experts else 0,
                "n_pre": len(pre_a),
                "n_post": len(post_a),
                "pre_log_words": float(np.mean([x["log_words"] for x in pre_a])),
                "post_log_words": float(np.mean([x["log_words"] for x in post_a])),
                "delta_log_words": float(np.mean([x["log_words"] for x in post_a]) - np.mean([x["log_words"] for x in pre_a])),
                "pre_list_rate": float(np.mean([x["has_list"] for x in pre_a])),
                "post_list_rate": float(np.mean([x["has_list"] for x in post_a])),
                "delta_list_rate": float(np.mean([x["has_list"] for x in post_a]) - np.mean([x["has_list"] for x in pre_a])),
                "pre_bold_hdr_rate": float(np.mean([x["has_bold_hdr"] for x in pre_a])),
                "post_bold_hdr_rate": float(np.mean([x["has_bold_hdr"] for x in post_a])),
                "delta_bold_hdr_rate": float(np.mean([x["has_bold_hdr"] for x in post_a]) - np.mean([x["has_bold_hdr"] for x in pre_a])),
                "pre_down_share": float(pre_dn / (pre_up + pre_dn)) if (pre_up + pre_dn) > 0 else np.nan,
                "post_down_share": float(post_dn / (post_up + post_dn)) if (post_up + post_dn) > 0 else np.nan,
            })

    audit = {
        "site": site,
        "group": group,
        "n_questions_panel": len(q_meta),
        "n_answers_panel": len(a_meta),
        "n_core_experts_pre": len(core_experts),
        "core_expert_pre_thresh": expert_thresh,
        "n_within_answerers": len(within_ans_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"[{site:14s}] Q={len(q_meta):6d}, A={len(a_meta):6d}, "
        f"CoreExp={len(core_experts):4d} (>={expert_thresh:.0f}), "
        f"WithinAns={len(within_ans_rows):4d}, {audit['elapsed_sec']:.1f}s",
        flush=True,
    )
    del q_meta, q_ts, a_meta, a_ts, pre_ans_counts, user_ans_dates
    gc.collect()
    return monthly_rows, within_ans_rows, question_rows, audit


def main() -> None:
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity check failed"
    cfg = json.loads((ROOT / "configs" / "sites.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "data" / "processed_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    site_specs = []
    for s in cfg["treated_stem"]:
        site_specs.append((s, "treated_stem", 1))
    for s in cfg["control_indoor_noncode"]:
        site_specs.append((s, "control_indoor_noncode", 0))
    for s in cfg["companion_educator_academia"]:
        site_specs.append((s, "companion_educator_academia", -1))

    all_monthly: List[dict] = []
    all_within_ans: List[dict] = []
    all_questions: List[dict] = []
    audits: List[dict] = []

    t_start = time.time()
    for site, group, treated in site_specs:
        arch = ROOT / "data" / "raw" / f"{site}.stackexchange.com.7z"
        m_rows, wa_rows, q_rows, aud = process_site(site, group, treated, arch, cfg)
        all_monthly.extend(m_rows)
        all_within_ans.extend(wa_rows)
        all_questions.extend(q_rows)
        audits.append(aud)

    df_m = pd.DataFrame(all_monthly)
    # Construct standardized AI-style answer composite index using strictly pre-period control+treated mean/std
    pre_mask = (df_m["post_chatgpt"] == 0) & (df_m["treated"].isin([0, 1]))
    for col in ["ans_mean_log_words", "ans_list_rate", "ans_bold_hdr_rate"]:
        mu = float(df_m.loc[pre_mask, col].mean())
        sd = float(df_m.loc[pre_mask, col].std(ddof=1))
        df_m[f"z_{col}"] = (df_m[col] - mu) / (sd if sd > 1e-8 else 1.0)
    df_m["ans_ai_style_index"] = (
        df_m["z_ans_mean_log_words"] + df_m["z_ans_list_rate"] + df_m["z_ans_bold_hdr_rate"]
    ) / 3.0

    df_wa = pd.DataFrame(all_within_ans)
    df_q = pd.DataFrame(all_questions)

    df_m.to_parquet(out_dir / "v2_monthly_ecosystem_panel.parquet", index=False)
    df_wa.to_parquet(out_dir / "v2_within_answerer_panel.parquet", index=False)
    df_q.to_parquet(out_dir / "v2_questions_2018_2024.parquet", index=False)
    (out_dir / "v2_etl_audit.json").write_text(
        json.dumps(
            {
                "total_elapsed_sec": round(time.time() - t_start, 2),
                "n_monthly_rows": len(df_m),
                "n_within_answerers": len(df_wa),
                "n_questions_panel": len(df_q),
                "sites": audits,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\n[DONE] v2 ETL finished in {time.time() - t_start:.1f}s: "
        f"monthly={len(df_m)}, within_answerers={len(df_wa)}, questions={len(df_q)}"
    )
    assert verify_manifest(ROOT, ROOT / "MANIFEST.sha256"), "MANIFEST integrity check failed"


if __name__ == "__main__":
    main()
