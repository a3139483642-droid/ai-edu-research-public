"""Zero-leakage streaming XML parser for Stack Exchange Archive.org .7z dumps.

Enforces all Stage-1 Round 1 & Round 2 methodological audit contracts:
1. Full site-inception scan (~2010-2012 -> 2024-04) to determine each user's true
   historical first-ever question & answer timestamp (eliminates left-truncation
   novice contamination; never uses Users.Reputation snapshot).
2. Drops null/deleted OwnerUserId from user-level retention & network metrics.
3. Fixed post-creation observation horizons: 14-day primary (30-day robustness)
   for answer rate, accepted-answer rate, response latency, and bipartite edges.
4. Separate right-censoring cutoffs:
   - H1 / 14d-30d answer panel truncated at 2024-02-29
   - H2 90-day novice retention truncated strictly at 2023-12-31
5. Explicit 2023 May-Aug Stack Exchange Moderator Strike flag.
6. Exports a date- & site-blinded stratified sample for PPI validation.
"""
from __future__ import annotations

import argparse
import gc
import html
import json
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import py7zr
from lxml import etree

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


def parse_iso_dt(s: str) -> datetime:
    # Stack Exchange format: 2022-11-30T14:23:11.123
    return datetime.fromisoformat(s[:19])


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
        z.extract(path=tmp_dir, targets=[target])
    return tmp_dir / target


def parse_single_site(
    site: str,
    group: str,
    archive_path: Path,
    cfg: dict,
    sample_seed: int = 42,
) -> dict:
    t0 = time.time()
    panel_start = datetime.fromisoformat(cfg["panel_start"])
    h1_cutoff = datetime.fromisoformat(cfg["h1_cutoff_date"] + "T23:59:59")
    h2_cutoff = datetime.fromisoformat(cfg["h2_retention_cutoff_date"] + "T23:59:59")
    treat_dt = datetime.fromisoformat(cfg["treatment_date"] + "T00:00:00")
    win14 = timedelta(days=int(cfg["answer_window_days_primary"]))
    win30 = timedelta(days=int(cfg["answer_window_days_robustness"]))
    ret90 = timedelta(days=int(cfg["retention_window_days"]))
    strike_months = set(cfg["moderator_strike_months"])
    sem_months = set(cfg["semester_peak_months"])
    sum_months = set(cfg["summer_trough_months"])

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"se_{site}_"))
    try:
        xml_path = extract_posts_xml(archive_path, tmp_dir)

        # Compact per-site storage across FULL history (no left-truncation!)
        questions: List[dict] = []
        answers_by_parent: Dict[int, List[Tuple[datetime, int, int]]] = defaultdict(list)

        # Full-history user timelines for exact zero-leakage novice & retention calculation
        first_q_by_user: Dict[int, Tuple[datetime, int]] = {}
        first_a_by_user: Dict[int, datetime] = {}
        all_post_dts_by_user: Dict[int, List[datetime]] = defaultdict(list)

        min_dt: Optional[datetime] = None
        max_dt: Optional[datetime] = None
        total_q = 0
        total_a = 0
        null_owner_q = 0

        context = etree.iterparse(str(xml_path), events=("end",), tag="row", recover=True)
        for _, elem in context:
            ptype = elem.attrib.get("PostTypeId")
            if ptype == "1" or ptype == "2":
                cdate_s = elem.attrib.get("CreationDate")
                if not cdate_s:
                    elem.clear()
                    continue
                dt = parse_iso_dt(cdate_s)
                if min_dt is None or dt < min_dt:
                    min_dt = dt
                if max_dt is None or dt > max_dt:
                    max_dt = dt

                pid = int(elem.attrib["Id"])
                owner_s = elem.attrib.get("OwnerUserId")
                owner_id = int(owner_s) if owner_s and owner_s.lstrip("-").isdigit() else -1

                if owner_id > 0:
                    all_post_dts_by_user[owner_id].append(dt)

                if ptype == "1":
                    total_q += 1
                    if owner_id <= 0:
                        null_owner_q += 1
                    else:
                        prev = first_q_by_user.get(owner_id)
                        if prev is None or (dt, pid) < prev:
                            first_q_by_user[owner_id] = (dt, pid)

                    # Only retain full question metadata from 2017-10 onward (buffer before 2018-01)
                    if dt >= datetime(2017, 10, 1):
                        tags_raw = elem.attrib.get("Tags", "")
                        # Handle both <tag> and |tag| formats (SE changed in late 2023/2024 dumps)
                        if "<" in tags_raw:
                            tags = [t.lower() for t in TAG_RE.findall(tags_raw)]
                        else:
                            tags = [t.lower() for t in tags_raw.strip("|").split("|") if t]
                        tag_set = set(tags)
                        is_hw_tag = int(bool(tag_set & HOMEWORK_TAGS))

                        title = elem.attrib.get("Title", "") or ""
                        body_html = elem.attrib.get("Body", "") or ""
                        code_blocks = len(CODE_BLOCK_RE.findall(body_html))
                        body_plain = html.unescape(HTML_TAG_RE.sub(" ", body_html))
                        latex_cnt = len(LATEX_RE.findall(body_plain))
                        full_text = f"{title} {body_plain}"
                        words = len(WORD_RE.findall(body_plain))
                        title_words = len(WORD_RE.findall(title))
                        qmarks = body_plain.count("?")
                        is_hw_cue = int(bool(HOMEWORK_TEXT_CUES.search(full_text)))
                        is_concept_cue = int(bool(CONCEPTUAL_TEXT_CUES.search(full_text)))
                        has_attempt = int(bool(ATTEMPT_CUES.search(body_plain)))
                        mentions_ai = int(bool(AI_POLICY_CUES.search(full_text)))

                        acc_s = elem.attrib.get("AcceptedAnswerId")
                        acc_id = int(acc_s) if acc_s and acc_s.isdigit() else -1

                        questions.append({
                            "post_id": pid,
                            "dt": dt,
                            "ym": dt.strftime("%Y-%m"),
                            "yw": f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}",
                            "month": dt.month,
                            "owner_id": owner_id,
                            "is_hw_tag": is_hw_tag,
                            "is_hw_cue": is_hw_cue,
                            "is_hw_any": int(is_hw_tag or is_hw_cue),
                            "is_concept_cue": is_concept_cue,
                            "has_attempt": has_attempt,
                            "mentions_ai": mentions_ai,
                            "body_words": words,
                            "title_words": title_words,
                            "code_blocks": code_blocks,
                            "latex_cnt": latex_cnt,
                            "qmarks": qmarks,
                            "tag_count": len(tags),
                            "acc_id": acc_id,
                            "title": title[:240],
                            "body_snippet": " ".join(body_plain.split())[:700],
                            "tags_str": "|".join(tags[:6]),
                        })
                else:
                    total_a += 1
                    if owner_id > 0:
                        prev_a = first_a_by_user.get(owner_id)
                        if prev_a is None or dt < prev_a:
                            first_a_by_user[owner_id] = dt
                    parent_s = elem.attrib.get("ParentId")
                    if parent_s and parent_s.isdigit() and dt >= datetime(2017, 10, 1):
                        answers_by_parent[int(parent_s)].append((dt, pid, owner_id))

            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
        del context
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Sort each user's post timestamps once for binary-search 90-day retention lookup
    for uid in all_post_dts_by_user:
        all_post_dts_by_user[uid].sort()

    # Build enriched question records strictly inside [panel_start, h1_cutoff]
    enriched = []
    # Monthly bipartite edges (14-day fixed window)
    monthly_edges: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    monthly_answerer_counts: Dict[str, Counter] = defaultdict(Counter)
    monthly_new_answerers: Dict[str, set] = defaultdict(set)

    # Track per-user pre/post complexity for Within-User Fixed-Effects panel
    user_pre_post = defaultdict(lambda: {"pre": [], "post": []})

    import bisect

    for q in questions:
        dt = q["dt"]
        if dt < panel_start or dt > h1_cutoff:
            continue
        pid = q["post_id"]
        uid = q["owner_id"]
        ym = q["ym"]

        # Exact dynamic novice / veteran classification (ZERO Users.Reputation usage)
        is_novice = 0
        is_veteran = 0
        novice_ret_90d = np.nan
        if uid > 0:
            fq_dt, fq_id = first_q_by_user[uid]
            if fq_id == pid:
                is_novice = 1
                # STRICT right-censoring guard: only evaluate 90d retention if dt <= 2023-12-31
                if dt <= h2_cutoff:
                    u_dts = all_post_dts_by_user[uid]
                    idx = bisect.bisect_right(u_dts, dt)
                    if idx < len(u_dts) and (u_dts[idx] - dt) <= ret90:
                        novice_ret_90d = 1.0
                    else:
                        novice_ret_90d = 0.0
            elif (dt - fq_dt).days >= 90:
                is_veteran = 1

        # Fixed 14-day and 30-day answer/acceptance alignment (ZERO right-censoring)
        ans_list = answers_by_parent.get(pid, [])
        ans_14d = 0
        ans_30d = 0
        acc_14d = 0
        acc_30d = 0
        first_ans_hrs_14d = np.nan
        acc_id = q["acc_id"]

        for a_dt, a_id, a_uid in ans_list:
            delta = a_dt - dt
            if delta.total_seconds() < 0:
                continue
            if delta <= win14:
                ans_14d += 1
                hrs = delta.total_seconds() / 3600.0
                if np.isnan(first_ans_hrs_14d) or hrs < first_ans_hrs_14d:
                    first_ans_hrs_14d = hrs
                if a_id == acc_id:
                    acc_14d = 1
                if a_uid > 0:
                    monthly_answerer_counts[ym][a_uid] += 1
                    if first_a_by_user.get(a_uid) is not None and first_a_by_user[a_uid].strftime("%Y-%m") == ym:
                        monthly_new_answerers[ym].add(a_uid)
                    if uid > 0 and uid != a_uid:
                        monthly_edges[ym].append((uid, a_uid))
            if delta <= win30:
                ans_30d += 1
                if a_id == acc_id:
                    acc_30d = 1

        # Structural complexity composite (z-scored later; raw features preserved)
        complexity_raw = (
            np.log1p(q["body_words"])
            + 0.5 * np.log1p(q["latex_cnt"])
            + 0.5 * np.log1p(q["code_blocks"])
        )

        # Within-user FE bucket (only users with known owner_id)
        if uid > 0:
            period_key = "post" if dt >= treat_dt else "pre"
            user_pre_post[uid][period_key].append((
                q["is_hw_any"],
                q["is_concept_cue"],
                q["body_words"],
                q["latex_cnt"],
                q["code_blocks"],
                complexity_raw,
                int(ans_14d > 0),
            ))

        enriched.append({
            "site": site,
            "group": group,
            "post_id": pid,
            "ym": ym,
            "yw": q["yw"],
            "month": q["month"],
            "post_chatgpt": int(dt >= treat_dt),
            "is_strike": int(ym in strike_months),
            "is_semester_peak": int(q["month"] in sem_months),
            "is_summer_trough": int(q["month"] in sum_months),
            "owner_valid": int(uid > 0),
            "is_novice": is_novice,
            "is_veteran": is_veteran,
            "novice_ret_90d": novice_ret_90d,
            "is_hw_tag": q["is_hw_tag"],
            "is_hw_cue": q["is_hw_cue"],
            "is_hw_any": q["is_hw_any"],
            "is_concept_cue": q["is_concept_cue"],
            "has_attempt": q["has_attempt"],
            "mentions_ai": q["mentions_ai"],
            "body_words": q["body_words"],
            "code_blocks": q["code_blocks"],
            "latex_cnt": q["latex_cnt"],
            "complexity_raw": complexity_raw,
            "ans_14d": ans_14d,
            "got_ans_14d": int(ans_14d > 0),
            "acc_14d": acc_14d,
            "first_ans_hrs_14d": first_ans_hrs_14d,
            "got_ans_30d": int(ans_30d > 0),
            "acc_30d": acc_30d,
            "title": q["title"],
            "body_snippet": q["body_snippet"],
            "tags_str": q["tags_str"],
        })

    qdf = pd.DataFrame(enriched)

    # Monthly aggregation + bipartite graph topology
    monthly_rows = []
    for ym, g in qdf.groupby("ym", sort=True):
        nov = g[g["is_novice"] == 1]
        vet = g[g["is_veteran"] == 1]
        nov_h2 = nov[nov["novice_ret_90d"].notna()]

        # Monthly bipartite graph metrics (14-day fixed window)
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
            "q_hw_tag": int(g["is_hw_tag"].sum()),
            "q_hw_any": int(g["is_hw_any"].sum()),
            "q_non_hw": int(len(g) - g["is_hw_any"].sum()),
            "q_concept": int(g["is_concept_cue"].sum()),
            "q_mentions_ai": int(g["mentions_ai"].sum()),
            "hw_any_share": float(g["is_hw_any"].mean()),
            "concept_share": float(g["is_concept_cue"].mean()),
            "attempt_share": float(g["has_attempt"].mean()),
            "ai_mention_share": float(g["mentions_ai"].mean()),
            "mean_body_words": float(g["body_words"].mean()),
            "median_body_words": float(g["body_words"].median()),
            "mean_latex_cnt": float(g["latex_cnt"].mean()),
            "mean_code_blocks": float(g["code_blocks"].mean()),
            "mean_complexity_raw": float(g["complexity_raw"].mean()),
            "got_ans_14d_rate": float(g["got_ans_14d"].mean()),
            "acc_14d_rate": float(g["acc_14d"].mean()),
            "got_ans_30d_rate": float(g["got_ans_30d"].mean()),
            "acc_30d_rate": float(g["acc_30d"].mean()),
            "median_ans_hrs_14d": float(g["first_ans_hrs_14d"].median()) if g["first_ans_hrs_14d"].notna().any() else np.nan,
            "novice_q_count": int(len(nov)),
            "veteran_q_count": int(len(vet)),
            "novice_share": float(len(nov) / len(g)) if len(g) else np.nan,
            "novice_got_ans_14d": float(nov["got_ans_14d"].mean()) if len(nov) else np.nan,
            "veteran_got_ans_14d": float(vet["got_ans_14d"].mean()) if len(vet) else np.nan,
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

    # Weekly aggregation (for sharp semester-pulse DDD & high-res event study)
    weekly_rows = []
    for yw, g in qdf.groupby("yw", sort=True):
        # Use modal month of posts in that ISO week
        m_num = int(g["month"].mode().iloc[0])
        ym_mode = str(g["ym"].mode().iloc[0])
        weekly_rows.append({
            "site": site,
            "group": group,
            "yw": yw,
            "ym": ym_mode,
            "month": m_num,
            "post_chatgpt": int(g["post_chatgpt"].mean() >= 0.5),
            "is_strike": int(ym_mode in strike_months),
            "is_semester_peak": int(m_num in sem_months),
            "is_summer_trough": int(m_num in sum_months),
            "q_total": int(len(g)),
            "q_hw_any": int(g["is_hw_any"].sum()),
            "q_non_hw": int(len(g) - g["is_hw_any"].sum()),
            "novice_q_count": int(g["is_novice"].sum()),
            "mean_complexity_raw": float(g["complexity_raw"].mean()),
            "got_ans_14d_rate": float(g["got_ans_14d"].mean()),
        })

    # Within-User Fixed-Effects panel (users active both pre & post with >=2 posts each)
    within_user_rows = []
    for uid, d in user_pre_post.items():
        if len(d["pre"]) >= 2 and len(d["post"]) >= 2:
            pre_arr = np.asarray(d["pre"], dtype=np.float64)
            post_arr = np.asarray(d["post"], dtype=np.float64)
            within_user_rows.append({
                "site": site,
                "group": group,
                "user_id": uid,
                "n_pre": len(d["pre"]),
                "n_post": len(d["post"]),
                "pre_hw_share": float(pre_arr[:, 0].mean()),
                "post_hw_share": float(post_arr[:, 0].mean()),
                "pre_concept_share": float(pre_arr[:, 1].mean()),
                "post_concept_share": float(post_arr[:, 1].mean()),
                "pre_body_words": float(pre_arr[:, 2].mean()),
                "post_body_words": float(post_arr[:, 2].mean()),
                "pre_complexity": float(pre_arr[:, 5].mean()),
                "post_complexity": float(post_arr[:, 5].mean()),
                "pre_ans_14d_rate": float(pre_arr[:, 6].mean()),
                "post_ans_14d_rate": float(post_arr[:, 6].mean()),
            })

    # Stratified sample for PPI gold annotation (only for treated_stem sites, balanced pre/post x hw)
    ppi_samples = []
    if group == "treated_stem":
        rng = np.random.default_rng(sample_seed + abs(hash(site)) % 10000)
        for post_flag in (0, 1):
            for hw_flag in (0, 1):
                sub = qdf[(qdf["post_chatgpt"] == post_flag) & (qdf["is_hw_any"] == hw_flag)]
                take = min(30, len(sub))
                if take > 0:
                    idx = rng.choice(sub.index.to_numpy(), size=take, replace=False)
                    for r_idx in idx:
                        row = qdf.loc[r_idx]
                        ppi_samples.append({
                            "site": site,
                            "post_id": int(row["post_id"]),
                            "ym": row["ym"],
                            "post_chatgpt": int(row["post_chatgpt"]),
                            "rule_hw_any": int(row["is_hw_any"]),
                            "rule_concept_cue": int(row["is_concept_cue"]),
                            "title": row["title"],
                            "body_snippet": row["body_snippet"],
                            "tags_str": row["tags_str"],
                        })

    audit = {
        "site": site,
        "group": group,
        "total_questions_full_history": total_q,
        "total_answers_full_history": total_a,
        "null_owner_question_share": round(null_owner_q / max(total_q, 1), 4),
        "panel_questions_2018_202402": int(len(qdf)),
        "min_dt": min_dt.isoformat() if min_dt else None,
        "max_dt": max_dt.isoformat() if max_dt else None,
        "within_user_fe_count": len(within_user_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    print(
        f"[PARSED] {site:14s} ({group:11s}) | full_Q={total_q:7d} panel_Q={len(qdf):6d} "
        f"within_U={len(within_user_rows):4d} span={audit['min_dt'][:10]}..{audit['max_dt'][:10]} "
        f"({audit['elapsed_sec']}s)",
        flush=True,
    )

    del qdf, enriched, questions, answers_by_parent, all_post_dts_by_user
    gc.collect()
    return {
        "monthly": monthly_rows,
        "weekly": weekly_rows,
        "within_user": within_user_rows,
        "ppi_samples": ppi_samples,
        "audit": audit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-leakage streaming parser for SE dumps")
    parser.add_argument("--config", type=Path, default=Path("configs/sites.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)

    site_groups: List[Tuple[str, str]] = []
    for gname in ("treated_stem", "control_indoor_noncode", "companion_educator_academia"):
        for s in cfg[gname]:
            site_groups.append((s, gname))

    all_monthly, all_weekly, all_wu, all_ppi, all_audits = [], [], [], [], []
    for site, grp in site_groups:
        arc = args.raw_dir / f"{site}.stackexchange.com.7z"
        if not arc.exists():
            print(f"[SKIP-MISSING] {arc}", file=sys.stderr)
            continue
        res = parse_single_site(site, grp, arc, cfg, sample_seed=args.seed)
        all_monthly.extend(res["monthly"])
        all_weekly.extend(res["weekly"])
        all_wu.extend(res["within_user"])
        all_ppi.extend(res["ppi_samples"])
        all_audits.append(res["audit"])

    pd.DataFrame(all_monthly).to_parquet(args.out_dir / "monthly_site_panel.parquet", index=False)
    pd.DataFrame(all_weekly).to_parquet(args.out_dir / "weekly_site_panel.parquet", index=False)
    pd.DataFrame(all_wu).to_parquet(args.out_dir / "within_user_panel.parquet", index=False)
    (args.out_dir / "site_summary_audit.json").write_text(json.dumps(all_audits, indent=2), encoding="utf-8")

    # Export date- & site-blinded PPI annotation sheet + sealed key
    if all_ppi:
        ppi_df = pd.DataFrame(all_ppi).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        ppi_df.insert(0, "blind_id", [f"PPI_{i:04d}" for i in range(1, len(ppi_df) + 1)])
        ppi_df.to_parquet(args.splits_dir / "ppi_key_sealed.parquet", index=False)
        blind_sheet = ppi_df[["blind_id", "title", "body_snippet", "tags_str"]].copy()
        blind_sheet["gold_bloom_tier"] = ""
        blind_sheet["gold_homework_intent"] = ""
        blind_sheet.to_csv(args.splits_dir / "ppi_gold_sample_blinded.csv", index=False, encoding="utf-8-sig")

    print(
        f"\n[DONE] Saved monthly ({len(all_monthly)} rows), weekly ({len(all_weekly)} rows), "
        f"within-user ({len(all_wu)} users), PPI blinded sample ({len(all_ppi)} posts)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
