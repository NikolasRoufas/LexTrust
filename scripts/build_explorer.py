"""Build the LexTrust explorer Space (static HTML) from the released Parquet files.

usage: python scripts/build_explorer.py [--hf release/hf] [--out release/space]

The page shows dataset statistics, the label distribution, task descriptions and an interactive explorer over a
seeded sample of items. It shows no model results.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--hf", default=str(ROOT / "release/hf"))
ap.add_argument("--out", default=str(ROOT / "release/space"))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
HF, OUT = Path(a.hf), Path(a.out)
GITHUB = "https://github.com/NikolasRoufas/LexTrust"
DATASET = "https://huggingface.co/datasets/kanekiii/lextrust"
SPLITS = {"scotus": ("train", "validation", "test"), "scotus_temporal": ("test",),
          "scotus_robustness": ("validation", "test"), "scotus_evidence": ("validation", "test"),
          "scotus_abstention": ("validation", "test")}
rng = random.Random(a.seed)


def read(c: str, s: str, cols=None) -> pd.DataFrame:
    return pd.read_parquet(HF / c / f"{s}.parquet", columns=cols)


def excerpt(text: str, start: int, end: int, pad: int = 600) -> dict:
    lo, hi = max(0, start - pad), min(len(text), end + pad)
    return {"pre": ("…" if lo else "") + text[lo:start], "mark": text[start:end],
            "post": text[end:hi] + ("…" if hi < len(text) else "")}


counts = {f"{c}/{s}": len(read(c, s, ["label"] if c.startswith("scotus") and c in ("scotus", "scotus_temporal") else ["id"]))
          for c, ss in SPLITS.items() for s in ss}
docs = {s: read("scotus", s) for s in SPLITS["scotus"]}
names = docs["train"].drop_duplicates("label").set_index("label").label_name.sort_index().tolist()
label_dist = {s: [int((d.label == i).sum()) for i in range(len(names))] for s, d in docs.items()}

# example documents: up to 2 per issue area from the test split
ex_docs = []
for i in range(len(names)):
    sub = docs["test"][docs["test"].label == i]
    for _, r in sub.sample(min(2, len(sub)), random_state=a.seed).iterrows():
        ex_docs.append({"id": r.doc_id, "label": int(r.label), "cite": r.us_cite or "", "date": r.decision_date or "",
                        "syllabus": bool(r.has_syllabus), "n": len(r.text), "text": r.text[:2500]})

# robustness explorer: all items of 26 test cases (2 per issue area where available)
rob = read("scotus_robustness", "test")
case_label = rob.drop_duplicates("pair_id").set_index("pair_id").original_label
cases = []
for i in range(len(names)):
    ids = sorted(case_label[case_label == i].index)
    cases += rng.sample(ids, min(2, len(ids)))
orig_len = rob[rob.perturbation_type == "original"].set_index("pair_id").modified_text.str.len()
ex_cases = []
for cid in cases:
    items = []
    for _, r in rob[rob.pair_id == cid].iterrows():
        spans = [s for s in json.loads(r.changed_spans or "[]") if s.get("field") == "modified_text"]
        t = r.modified_text
        view = excerpt(t, spans[0]["start"], spans[0]["end"]) if spans else {"pre": t[:1800] + ("…" if len(t) > 1800 else ""), "mark": "", "post": ""}
        items.append({"type": r.perturbation_type, "family": r.perturbation_family, "control": bool(r.is_control),
                      "status": r.validation_status, "distractor": None if pd.isna(r.distractor_label) else int(r.distractor_label),
                      "n": len(t), "delta": len(t) - int(orig_len[cid]), "view": view})
    first = rob[rob.pair_id == cid].iloc[0]
    ex_cases.append({"case": cid, "label": int(first.original_label), "date": first.decision_date or "", "items": items})

ev = read("scotus_evidence", "test")
ex_ev = []
for _, r in ev.sample(20, random_state=a.seed).iterrows():
    sp = json.loads(r.evidence_spans or "[]")
    if sp:
        ex_ev.append({"id": r.source_document_id, "label": int(r.original_label), "role": sp[0].get("role"),
                      "prov": sp[0].get("provenance"), "n_spans": len(sp), "view": excerpt(r.modified_text, sp[0]["start"], sp[0]["end"], 400)})
ab = read("scotus_abstention", "test")
ex_ab = [{"id": r.source_document_id, "label": int(r.original_label), "text": r.modified_text}
         for _, r in ab.sample(20, random_state=a.seed).iterrows()]
type_counts = rob.perturbation_type.value_counts().to_dict()
status_counts = rob.validation_status.value_counts().to_dict()
data = {"names": names, "counts": counts, "label_dist": label_dist, "docs": ex_docs, "cases": ex_cases, "evidence": ex_ev,
        "abstention": ex_ab, "types": type_counts, "status": status_counts, "n_cases": int(rob.pair_id.nunique())}

TYPE_NOTES = {
    "original": "Unmodified document.",
    "lexical_cross_class": "Non-operative sentence with terms typical of another issue area.",
    "lexical_same_class": "Same template, terms typical of the document's own issue area (control).",
    "lexical_neutral": "Same template, neutral legal terms (control).",
    "lexical_cross_class_late": "Cross-class terms inserted later in the document.",
    "citation_cross_class": "Authentic citations to earlier cases of another issue area.",
    "citation_same_class": "Citations to cases of the same issue area (control).",
    "citation_random": "Citations to cases of a random issue area (control).",
    "syllabus_removal": "The Reporter's syllabus is removed.",
    "tail_removal_control": "Text of at least the same length is removed from the end (control for syllabus removal).",
    "syllabus_only": "Only the header and syllabus are kept.",
    "majority_only": "Only the majority opinion is kept.",
    "whitespace_normalisation": "Whitespace is normalised.",
    "paragraph_number_removal": "Paragraph numbers are removed.",
}
data["type_notes"] = TYPE_NOTES

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LexTrust: dataset explorer</title>
<style>
:root{--bg:#fbfbfa;--panel:#ffffff;--ink:#1d1f23;--muted:#5d6370;--line:#e3e4e8;--accent:#2b5c9e;--bar:#3a6db3;--mark:#fdf0b8;--markink:#1d1f23;--warn:#8a5a00;--warnbg:#fff7e6}
@media (prefers-color-scheme:dark){:root{--bg:#16181c;--panel:#1d2026;--ink:#e6e7ea;--muted:#a0a6b2;--line:#30343c;--accent:#8db4ec;--bar:#6f9ee0;--mark:#5a4b12;--markink:#f5ecc8;--warn:#f0c674;--warnbg:#2b2516}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 60px}
h1{font:600 30px/1.2 Georgia,"Times New Roman",serif;margin:0 0 6px}
h2{font:600 20px/1.3 Georgia,"Times New Roman",serif;margin:36px 0 10px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:18px 0 6px}
p{margin:6px 0 10px}
a{color:var(--accent)}
.lead{color:var(--muted);font-size:17px;margin-bottom:12px}
.links a{margin-right:18px}
.note{background:var(--warnbg);border-left:3px solid var(--warn);padding:10px 14px;margin:16px 0;border-radius:3px}
nav{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;margin:14px 0 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:12px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.tile .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .k{color:var(--muted);font-size:13px}
.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0}
select,button{font:inherit;font-size:14px;padding:5px 8px;border:1px solid var(--line);border-radius:4px;background:var(--panel);color:var(--ink)}
button.on{border-color:var(--accent);color:var(--accent)}
.chart{position:relative}
.row{display:grid;grid-template-columns:170px 1fr 60px;align-items:center;gap:8px;height:24px;font-size:13px}
.row .lab{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row .track{height:100%;display:flex;align-items:center}
.row .b{height:14px;background:var(--bar);border-radius:0 4px 4px 0;min-width:1px}
.row .val{font-variant-numeric:tabular-nums;color:var(--muted);text-align:right}
.row:hover .b{filter:brightness(1.15)}
.row:hover .lab{color:var(--ink)}
.tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:6px 9px;font-size:13px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:2}
.cols{display:grid;grid-template-columns:300px 1fr;gap:16px}
@media (max-width:760px){.cols{grid-template-columns:1fr}.row{grid-template-columns:120px 1fr 50px}}
.list{background:var(--panel);border:1px solid var(--line);border-radius:6px;max-height:520px;overflow:auto}
.list div{padding:7px 10px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}
.list div:hover{background:var(--bg)}
.list div.sel{border-left:3px solid var(--accent);padding-left:7px}
.list small{color:var(--muted)}
.doc{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px;min-height:200px}
.meta{color:var(--muted);font-size:13px;margin-bottom:8px}
.text{white-space:pre-wrap;font:13px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;max-height:440px;overflow:auto}
mark{background:var(--mark);color:var(--markink);padding:1px 0;border-radius:2px}
.tag{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:10px;padding:0 7px;margin-right:4px;color:var(--muted)}
pre.code{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px;overflow:auto;font-size:13px}
footer{margin-top:40px;color:var(--muted);font-size:13px;border-top:1px solid var(--line);padding-top:12px}
</style>
</head>
<body>
<main>
<h1>LexTrust</h1>
<p class="lead">A diagnostic benchmark for robustness, faithfulness and explainability in legal language understanding.</p>
<p class="links"><a href="__DATASET__">Dataset</a><a href="__GITHUB__">Code and evaluation</a></p>
<nav><a href="#overview">Overview</a><a href="#stats">Statistics</a><a href="#labels">Labels</a><a href="#tasks">Tasks</a><a href="#explore">Explorer</a><a href="#evaluate">Evaluation</a></nav>

<h2 id="overview">Overview</h2>
<p>LexTrust tests whether legal text classifiers base their predictions on legally relevant content or on surface
associations between vocabulary and labels. It extends the U.S. Supreme Court issue-area task of LexGLUE
(Chalkidis et al., 2022) with matched-control perturbations, structural probes, evidence spans, uninformative inputs
for calibration, and a temporal view. LexGLUE texts, labels and splits are unchanged.</p>
<div class="note"><b>Validation status: preliminary release (version 0.1.0).</b> All challenge items were generated
by deterministic rules and checked by automated audits. No item has been verified by a human annotator yet. Evidence
spans are experimental silver data (rule-extracted, not reviewed). Inserted sentences are synthetic and are
highlighted below. This page shows the data only; it reports no model results.</div>

<h2 id="stats">Dataset statistics</h2>
<div class="tiles" id="tiles"></div>
<table id="cfgtable"><thead><tr><th>config</th><th>split</th><th class="num">rows</th></tr></thead><tbody></tbody></table>
<h3>Challenge items by perturbation type (scotus_robustness, test)</h3>
<table id="typetable"><thead><tr><th>perturbation_type</th><th>description</th><th class="num">items</th></tr></thead><tbody></tbody></table>

<h2 id="labels">Label distribution</h2>
<p>Thirteen issue areas of the Supreme Court Database (<code>issueArea − 1</code>). Documents per issue area:</p>
<div class="controls" id="splitbtns"></div>
<div class="chart" id="chart"><div class="tip" id="tip"></div></div>
<details><summary>Table view</summary><table id="labtable"><thead><tr><th>label</th><th>issue area</th><th class="num">train</th><th class="num">validation</th><th class="num">test</th></tr></thead><tbody></tbody></table></details>

<h2 id="tasks">Tasks</h2>
<table>
<thead><tr><th>config</th><th>track</th><th>question</th></tr></thead>
<tbody>
<tr><td><code>scotus</code></td><td>classification</td><td>Standard LexGLUE-SCOTUS documents with SCDB metadata and document segmentation.</td></tr>
<tr><td><code>scotus_temporal</code></td><td>temporal</td><td>How does performance change across decision periods (1992–1999, 2000–2008, 2009–2017)?</td></tr>
<tr><td><code>scotus_robustness</code></td><td>robustness, structure</td><td>Does a prediction change when label-irrelevant text is inserted, removed or reformatted? Every perturbation has a matched control from the same case.</td></tr>
<tr><td><code>scotus_evidence</code></td><td>explainability, faithfulness</td><td>Do attributions point to the passages that state the legal issue?</td></tr>
<tr><td><code>scotus_abstention</code></td><td>calibration, abstention</td><td>Is a model appropriately uncertain when the input is only the case caption?</td></tr>
</tbody></table>

<h2 id="explore">Explorer</h2>
<p>A fixed random sample of the released items. Highlighted text is the inserted or evidence span.</p>
<div class="controls" id="viewbtns"></div>
<div id="explorer"></div>

<h2 id="evaluate">Evaluation</h2>
<p>Load any configuration with the <code>datasets</code> library:</p>
<pre class="code">from datasets import load_dataset
rob = load_dataset("kanekiii/lextrust", "scotus_robustness", split="test")</pre>
<p>To score a model on every track, install the code repository and pass a function that maps a list of
documents to class probabilities over the 13 issue areas:</p>
<pre class="code">pip install -e ".[models]"
lextrust download &amp;&amp; lextrust build

import lextrust
report = lextrust.evaluate(my_predict_proba, name="my-model", input_budget="512 tokens")</pre>
<p>Report each model's input budget: many structural probes change text that short-context models never see.
Robustness is measured against matched controls from the same case, with case-level bootstrap confidence
intervals. See the <a href="__GITHUB__">code repository</a> for the full protocol.</p>

<footer>LexTrust __VERSION__. Data: CC-BY-4.0, derived from LexGLUE-SCOTUS (CC-BY-4.0); Supreme Court Database
identifiers only. Please cite LexGLUE and the Supreme Court Database when using LexTrust.</footer>
</main>
<script>
const D = __DATA__;
const fmt = n => n.toLocaleString("en-US");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const lname = i => i === null || i === undefined ? "–" : `${i} · ${D.names[i]}`;

// statistics
const tiles = [["documents", D.counts["scotus/train"] + D.counts["scotus/validation"] + D.counts["scotus/test"]], ["challenge items (test)", D.counts["scotus_robustness/test"] + D.counts["scotus_evidence/test"] + D.counts["scotus_abstention/test"]],
  ["test cases with perturbations", D.n_cases], ["issue areas", D.names.length], ["human-verified items", 0]];
document.getElementById("tiles").innerHTML = tiles.map(([k, v]) => `<div class="tile"><div class="v">${fmt(v)}</div><div class="k">${k}</div></div>`).join("");
document.querySelector("#cfgtable tbody").innerHTML = Object.entries(D.counts).map(([k, v]) => { const [c, s] = k.split("/"); return `<tr><td><code>${c}</code></td><td>${s}</td><td class="num">${fmt(v)}</td></tr>`; }).join("");
document.querySelector("#typetable tbody").innerHTML = Object.entries(D.types).map(([t, n]) => `<tr><td><code>${t}</code></td><td>${esc(D.type_notes[t] || "")}</td><td class="num">${fmt(n)}</td></tr>`).join("");
document.querySelector("#labtable tbody").innerHTML = D.names.map((n, i) => `<tr><td>${i}</td><td>${n}</td>${["train","validation","test"].map(s => `<td class="num">${fmt(D.label_dist[s][i])}</td>`).join("")}</tr>`).join("");

// label distribution chart (one split at a time)
let split = "train";
const chart = document.getElementById("chart"), tip = document.getElementById("tip");
function drawChart() {
  const v = D.label_dist[split], tot = v.reduce((a, b) => a + b, 0), mx = Math.max(...v);
  chart.querySelectorAll(".row").forEach(e => e.remove());
  v.forEach((n, i) => {
    const r = document.createElement("div"); r.className = "row";
    r.innerHTML = `<div class="lab">${D.names[i]}</div><div class="track"><div class="b" style="width:${(100 * n / mx).toFixed(1)}%"></div></div><div class="val">${i === v.indexOf(mx) ? fmt(n) : ""}</div>`;
    r.onmousemove = e => { tip.style.display = "block"; tip.innerHTML = `<b>${D.names[i]}</b><br>${fmt(n)} documents · ${(100 * n / tot).toFixed(1)}% of ${split}`;
      const b = chart.getBoundingClientRect(); tip.style.left = (e.clientX - b.left + 14) + "px"; tip.style.top = (e.clientY - b.top + 10) + "px"; };
    r.onmouseleave = () => tip.style.display = "none";
    chart.appendChild(r);
  });
  document.querySelectorAll("#splitbtns button").forEach(b => b.classList.toggle("on", b.dataset.s === split));
}
document.getElementById("splitbtns").innerHTML = ["train", "validation", "test"].map(s => `<button data-s="${s}">${s} (${fmt(D.counts["scotus/" + s])})</button>`).join("");
document.querySelectorAll("#splitbtns button").forEach(b => b.onclick = () => { split = b.dataset.s; drawChart(); });
drawChart();

// explorer
const views = {robustness: "Robustness and structure", documents: "Documents", evidence: "Evidence spans", abstention: "Abstention"};
let view = "robustness";
const ex = document.getElementById("explorer");
const textView = v => `<div class="text">${esc(v.pre)}${v.mark ? `<mark>${esc(v.mark)}</mark>` : ""}${esc(v.post)}</div>`;
function list(items, render, show) {
  ex.innerHTML = `<div class="cols"><div class="list" id="lst"></div><div class="doc" id="det"></div></div>`;
  const lst = document.getElementById("lst");
  items.forEach((it, k) => { const d = document.createElement("div"); d.innerHTML = render(it); d.onclick = () => { lst.querySelectorAll("div").forEach(x => x.classList.remove("sel")); d.classList.add("sel"); show(it); }; lst.appendChild(d); });
  if (lst.firstChild) lst.firstChild.click();
}
function showCase(c) {
  const det = document.getElementById("det");
  det.innerHTML = `<div class="meta">${esc(c.case)} · ${lname(c.label)} · decided ${esc(c.date)}</div>
    <div class="controls"><label>Item <select id="isel">${c.items.map((it, k) => `<option value="${k}">${it.type}</option>`).join("")}</select></label></div><div id="idet"></div>`;
  const sel = document.getElementById("isel");
  const draw = () => { const it = c.items[+sel.value];
    document.getElementById("idet").innerHTML = `<p>${esc(D.type_notes[it.type] || "")}</p>
      <div class="meta"><span class="tag">${it.control ? "control" : "treatment"}</span><span class="tag">${esc(it.status)}</span>
      ${it.distractor !== null ? `<span class="tag">distractor: ${esc(D.names[it.distractor])}</span>` : ""}
      ${fmt(it.n)} characters (${it.delta >= 0 ? "+" : ""}${fmt(it.delta)} vs. original)</div>${textView(it.view)}`; };
  sel.onchange = draw; draw();
}
const render = {
  robustness: () => list(D.cases, c => `${esc(c.case)}<br><small>${lname(c.label)} · ${c.items.length} items</small>`, showCase),
  documents: () => list(D.docs, d => `${esc(d.cite || d.id)}<br><small>${lname(d.label)}</small>`,
    d => document.getElementById("det").innerHTML = `<div class="meta">${esc(d.id)} · ${lname(d.label)} · ${esc(d.date)} · ${fmt(d.n)} characters · syllabus: ${d.syllabus ? "yes" : "no"}</div><p class="meta">First 2,500 characters.</p><div class="text">${esc(d.text)}</div>`),
  evidence: () => list(D.evidence, e => `${esc(e.id)}<br><small>${lname(e.label)}</small>`,
    e => document.getElementById("det").innerHTML = `<div class="meta">${lname(e.label)} · role: ${esc(e.role)} · ${esc(e.prov)} · ${e.n_spans} span(s); first shown</div>${textView(e.view)}`),
  abstention: () => list(D.abstention, e => `${esc(e.id)}<br><small>${lname(e.label)}</small>`,
    e => document.getElementById("det").innerHTML = `<div class="meta">Model input (caption only). Gold issue area: ${lname(e.label)}</div><div class="text">${esc(e.text)}</div>`),
};
document.getElementById("viewbtns").innerHTML = Object.entries(views).map(([k, v]) => `<button data-v="${k}">${v}</button>`).join("");
document.querySelectorAll("#viewbtns button").forEach(b => b.onclick = () => { view = b.dataset.v; document.querySelectorAll("#viewbtns button").forEach(x => x.classList.toggle("on", x === b)); render[view](); });
document.querySelector('#viewbtns button[data-v="robustness"]').click();
</script>
</body>
</html>
"""
README = """---
title: LexTrust
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
license: cc-by-4.0
short_description: Diagnostic legal NLP benchmark explorer
tags:
- legal
- benchmark
- robustness
- explainability
---

# LexTrust explorer

A diagnostic benchmark for robustness, faithfulness and explainability in legal language understanding.
This Space shows dataset statistics, task descriptions and a sample of the released items. It reports no model
results. Dataset: <__DATASET__>. Code: <__GITHUB__>.
"""
sys.path.insert(0, str(ROOT))
from lextrust.constants import BENCHMARK_VERSION  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
html = (HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__GITHUB__", GITHUB).replace("__DATASET__", DATASET).replace("__VERSION__", BENCHMARK_VERSION))
(OUT / "index.html").write_text(html)
(OUT / "README.md").write_text(README.replace("__GITHUB__", GITHUB).replace("__DATASET__", DATASET))
print(OUT / "index.html", round(len(html) / 1e6, 2), "MB")
