"""Build an offline, zero-leakage HTML double-blind annotation workbench for the 480 frozen STEM questions.

Strictly reads ONLY data/splits/ppi_gold_sample_blinded.csv (never reads ppi_key_sealed.parquet!).
Generates tools/bloom_annotation_workbench.html for human annotators to label:
  - gold_bloom_tier: 0 (Lower-order Recall / Routine Calculation / Implementation)
                     vs 1 (Higher-order Proof / Conceptual Synthesis / Analysis / Evaluation)
  - gold_homework_intent: 0 (Non-homework / Research / Open Conceptual)
                          vs 1 (Coursework / Homework / Exam / Textbook Exercise)
Supports keyboard shortcuts, localStorage persistence, and clean CSV export.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    src_csv = ROOT / "data" / "splits" / "ppi_gold_sample_blinded.csv"
    rows = []
    with src_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "blind_id": r["blind_id"],
                "title": r["title"],
                "body_snippet": r["body_snippet"],
                "tags_str": r["tags_str"],
            })

    data_json = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Blinded STEM Bloom &amp; Homework Gold Annotation Workbench (N={len(rows)})</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --accent:#2563eb; --ok:#16a34a; --warn:#d97706; --border:#cbd5e1; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:20px; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:22px; box-shadow:0 2px 8px rgba(15,23,42,.05); }}
  .meta {{ display:flex; justify-content:space-between; align-items:center; color:var(--muted); font-size:14px; margin-bottom:10px; }}
  .tags {{ display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 14px; }}
  .tag {{ background:#e2e8f0; color:#1e293b; font-size:12px; padding:3px 8px; border-radius:6px; font-family:monospace; }}
  .title {{ font-size:20px; font-weight:700; margin:0 0 12px; }}
  .body {{ font-size:15px; line-height:1.65; white-space:pre-wrap; background:#f1f5f9; padding:14px; border-radius:8px; max-height:340px; overflow:auto; }}
  .controls {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:18px; }}
  .box {{ border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .box h3 {{ margin:0 0 8px; font-size:15px; }}
  .btn-row {{ display:flex; gap:8px; flex-wrap:wrap; }}
  button {{ border:1px solid var(--border); background:#fff; padding:8px 14px; border-radius:8px; cursor:pointer; font-size:14px; font-weight:600; }}
  button.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  button.primary {{ background:var(--ok); color:#fff; border-color:var(--ok); }}
  .nav {{ display:flex; justify-content:space-between; align-items:center; margin-top:18px; gap:10px; flex-wrap:wrap; }}
  .progress {{ height:8px; background:#e2e8f0; border-radius:999px; overflow:hidden; margin-bottom:16px; }}
  .progress > div {{ height:100%; background:var(--accent); transition:width .2s; }}
  .kbd {{ font-size:12px; color:var(--muted); margin-top:12px; }}
  input[type=text] {{ padding:6px 10px; border:1px solid var(--border); border-radius:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h2 style="margin:0;">Double-Blind STEM Bloom Gold Annotation Workbench</h2>
      <div style="color:var(--muted);font-size:13px;">Zero temporal &amp; site metadata shown &bull; Auto-saves locally in browser</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <label style="font-size:13px;">Annotator ID: <input id="annId" type="text" value="annotator_A" size="12" /></label>
      <button class="primary" onclick="exportCSV()">Export CSV</button>
    </div>
  </header>

  <div class="progress"><div id="progBar" style="width:0%"></div></div>

  <div class="card">
    <div class="meta">
      <span id="idLabel"></span>
      <span id="statusLabel"></span>
    </div>
    <div class="title" id="qTitle"></div>
    <div class="tags" id="qTags"></div>
    <div class="body" id="qBody"></div>

    <div class="controls">
      <div class="box">
        <h3>1. Bloom Cognitive Tier (Keys: 0 / 1)</h3>
        <div class="btn-row">
          <button id="b0" onclick="setBloom(0)">[0] Lower-Order (Recall / Routine / Compute)</button>
          <button id="b1" onclick="setBloom(1)">[1] Higher-Order (Proof / Conceptual / Evaluate)</button>
        </div>
      </div>
      <div class="box">
        <h3>2. Coursework / Homework Intent (Keys: N / H)</h3>
        <div class="btn-row">
          <button id="h0" onclick="setHW(0)">[N] Non-Homework / Open</button>
          <button id="h1" onclick="setHW(1)">[H] Homework / Exam / Exercise</button>
        </div>
      </div>
    </div>

    <div class="nav">
      <div class="btn-row">
        <button onclick="go(idx - 1)">&larr; Prev (Left)</button>
        <button onclick="go(idx + 1)">Next (Right) &rarr;</button>
        <button onclick="jumpNextUnlabeled()">Next Unlabeled (Space)</button>
      </div>
      <div style="font-size:13px;color:var(--muted);">
        Jump to #: <input id="jumpNum" type="number" min="1" max="{len(rows)}" style="width:64px;padding:4px;" onchange="go(parseInt(this.value,10)-1)" />
      </div>
    </div>
    <div class="kbd">Shortcuts: <b>0/1</b> Bloom Tier &bull; <b>N/H</b> Homework Intent &bull; <b>Left/Right</b> Navigate &bull; <b>Space</b> Next Unlabeled</div>
  </div>
</div>

<script>
const ITEMS = {data_json};
const STORE_KEY = "stem_bloom_gold_v1";
let labels = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let idx = 0;

function save() {{ localStorage.setItem(STORE_KEY, JSON.stringify(labels)); }}
function countDone() {{
  return ITEMS.filter(it => labels[it.blind_id] && labels[it.blind_id].bloom !== undefined && labels[it.blind_id].hw !== undefined).length;
}}

function render() {{
  const it = ITEMS[idx];
  const cur = labels[it.blind_id] || {{}};
  const done = countDone();
  document.getElementById("progBar").style.width = (100 * done / ITEMS.length).toFixed(1) + "%";
  document.getElementById("idLabel").textContent = `${{it.blind_id}}  (${{idx + 1}} / ${{ITEMS.length}})`;
  document.getElementById("statusLabel").textContent = `Completed: ${{done}} / ${{ITEMS.length}}`;
  document.getElementById("qTitle").textContent = it.title;
  document.getElementById("qBody").textContent = it.body_snippet;
  document.getElementById("jumpNum").value = idx + 1;

  const tagsDiv = document.getElementById("qTags");
  tagsDiv.innerHTML = "";
  (it.tags_str || "").split("|").filter(Boolean).forEach(t => {{
    const s = document.createElement("span");
    s.className = "tag";
    s.textContent = t;
    tagsDiv.appendChild(s);
  }});

  document.getElementById("b0").className = cur.bloom === 0 ? "active" : "";
  document.getElementById("b1").className = cur.bloom === 1 ? "active" : "";
  document.getElementById("h0").className = cur.hw === 0 ? "active" : "";
  document.getElementById("h1").className = cur.hw === 1 ? "active" : "";
}}

function setBloom(v) {{
  const id = ITEMS[idx].blind_id;
  labels[id] = Object.assign({{}}, labels[id], {{ bloom: v }});
  save(); render();
}}
function setHW(v) {{
  const id = ITEMS[idx].blind_id;
  labels[id] = Object.assign({{}}, labels[id], {{ hw: v }});
  save(); render();
}}
function go(n) {{
  if (Number.isNaN(n)) return;
  idx = Math.max(0, Math.min(ITEMS.length - 1, n));
  render();
}}
function jumpNextUnlabeled() {{
  for (let k = 1; k <= ITEMS.length; k++) {{
    const j = (idx + k) % ITEMS.length;
    const cur = labels[ITEMS[j].blind_id];
    if (!cur || cur.bloom === undefined || cur.hw === undefined) {{ go(j); return; }}
  }}
  alert("All 480 items are labeled! Click Export CSV.");
}}

function csvEsc(s) {{
  const str = String(s ?? "");
  return /[",\\n\\r]/.test(str) ? '"' + str.replace(/"/g, '""') + '"' : str;
}}
function exportCSV() {{
  const ann = document.getElementById("annId").value.trim() || "annotator_A";
  const lines = ["blind_id,gold_bloom_tier,gold_homework_intent,annotator_id"];
  ITEMS.forEach(it => {{
    const cur = labels[it.blind_id] || {{}};
    lines.push([it.blind_id, cur.bloom ?? "", cur.hw ?? "", ann].map(csvEsc).join(","));
  }});
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `gold_annotations_${{ann}}.csv`;
  a.click();
}}

document.addEventListener("keydown", e => {{
  if (document.activeElement.tagName === "INPUT") return;
  if (e.key === "0") setBloom(0);
  else if (e.key === "1") setBloom(1);
  else if (e.key.toLowerCase() === "n") setHW(0);
  else if (e.key.toLowerCase() === "h") setHW(1);
  else if (e.key === "ArrowLeft") go(idx - 1);
  else if (e.key === "ArrowRight") go(idx + 1);
  else if (e.key === " ") {{ e.preventDefault(); jumpNextUnlabeled(); }}
}});

render();
</script>
</body>
</html>
"""
    out_path = ROOT / "tools" / "bloom_annotation_workbench.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[SAVED] {out_path} ({len(rows)} blinded items, zero key leakage)")


if __name__ == "__main__":
    main()
