"""Faithfulness of attribution methods on the silver-evidence test cases (scotus_evidence).

usage: python experiments/run_faithfulness.py --kind encoder|legalsenn --name roberta --run runs/roberta_L512_s13
Writes results/faithfulness/<name>_s<seed>.jsonl (one line per case) and a summary JSON.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.explainability.faithfulness import METHODS, evaluate_item  # noqa: E402
from lextrust.models.encoders import load_encoder_run, load_legalsenn_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["encoder", "legalsenn"], required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--set", choices=["pilot", "release"], default="release", help="release = 0.1.0 silver evidence (extractor 2.0.0)")
ap.add_argument("--tag", default="", help="suffix for output files, e.g. _embout (with LEXTRUST_FAITH_ATTR=embeddings_output)")
a = ap.parse_args()
cfg = json.load(open(Path(a.run) / "config.json"))
seed = cfg.get("seed")
out_dir = ROOT / ("results/faithfulness" if a.set == "pilot" else "results/faithfulness_release")
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / f"{a.name}{a.tag}_s{seed}.jsonl"
code = Path(os.path.expandvars(yaml.safe_load(open(ROOT / "configs/models.yaml"))["legalsenn_study"]["code"]))
m = load_encoder_run(Path(a.run), a.name) if a.kind == "encoder" else load_legalsenn_run(Path(a.run), code, a.name)
p = pd.read_parquet(ROOT / f"data/processed/{a.set}_test.parquet",
                    columns=["id", "source_document_id", "perturbation_type", "modified_text", "original_label", "evidence_spans"])
items = p[p.perturbation_type == "silver_evidence"].sort_values("id")
if a.limit:
    items = items.head(a.limit)
done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
rng = np.random.default_rng(20261214)
with open(out, "a") as f:
    for _, r in items.iterrows():
        if r.id in done:
            continue
        spans = [(s["start"], s["end"]) for s in json.loads(r.evidence_spans)]
        res = evaluate_item(m.module, m.tok, r.modified_text, m.max_input_tokens, m.device, rng, spans)
        res.update(id=r.id, source_document_id=r.source_document_id, label=int(r.original_label))
        f.write(json.dumps(res) + "\n")
        f.flush()
rows = [json.loads(line) for line in open(out)]
summ: dict = {"n_cases": len(rows), "model": a.name, "seed": seed, "attr_layer": os.environ.get("LEXTRUST_FAITH_ATTR", "word"),
              "methods": {}}
for meth in METHODS:
    rs = [r["methods"][meth] for r in rows if r["methods"].get(meth)]
    if not rs:
        summ["methods"][meth] = "unavailable"
        continue
    s = {f"{mode}_{k}": float(np.mean([x[mode][k] for x in rs])) for mode in ("delete", "replace") for k in ("aopc_comp", "aopc_suff")}
    for k in ("silver_auprc", "silver_topk_f1", "silver_base_rate"):
        v = [x[k] for x in rs if k in x]
        if v:
            s[k], s[k + "_n"] = float(np.mean(v)), len(v)
    s["n"] = len(rs)
    summ["methods"][meth] = s
json.dump(summ, open(out_dir / f"{a.name}{a.tag}_s{seed}_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
