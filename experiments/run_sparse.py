"""Train and evaluate TF-IDF + LR / LinearSVC baselines (CPU).

Two input budgets:
* ``full``    whole document (native capacity of a bag-of-words model);
* ``head512`` exactly the characters covered by the first 510 LegalBERT subword tokens, i.e. the same
             text a 512-token encoder sees (comparable budget).
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.evaluation.predictions import confirm_items, evaluation_items, release_items, run_predictions  # noqa: E402
from lextrust.models.sparse import select_and_fit  # noqa: E402


def head_chars_fn():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("nlpaueb/legal-bert-base-uncased", revision="15b570cbf88259610b082a167dacc190124f60f6")

    def clip(texts):
        out = []
        for t in texts:
            enc = tok(t[:20000], add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=510)
            off = enc["offset_mapping"]
            out.append(t[: off[-1][1]] if off else t)
        return out

    return clip


SET = sys.argv[1] if len(sys.argv) > 1 else "release"   # "release" = 0.1.0 release sets
docs = pd.read_parquet(ROOT / "data/processed/scotus_documents.parquet", columns=["lexglue_split", "text", "label"])
tr, va = docs[docs.lexglue_split == "train"], docs[docs.lexglue_split == "validation"]
items = {"pilot": evaluation_items, "confirm": confirm_items, "release": release_items}[SET](ROOT)
clip = head_chars_fn()
outdir = ROOT / {"pilot": "results/predictions", "confirm": "results/predictions_confirm",
                 "release": "results/predictions_release"}[SET]
log = {}
for budget in ("full", "head512"):
    f = (lambda x: list(x)) if budget == "full" else clip
    trx, vax = f(tr.text.tolist()), f(va.text.tolist())
    for kind in ("lr", "svm"):
        name = f"tfidf_{kind}_{budget}"
        if (outdir / f"{name}_s0.parquet").exists():
            continue
        m, sel = select_and_fit(kind, trx, tr.label.tolist(), vax, va.label.tolist(), seed=0)
        log[name] = {"selection": sel, "C": m.C}
        run_predictions(lambda t, m=m, f=f: m.predict_proba(f(t)), items, outdir / f"{name}_s0.parquet",
                        {"model": name, "seed": 0, "family": "sparse", "input_budget": budget,
                         "confidence_source": m.confidence_source})
        print(name, json.dumps(log[name]), flush=True)
json.dump(log, open(ROOT / {"pilot": "results/sparse_selection.json", "confirm": "results/sparse_selection_confirm.json",
                          "release": "results/sparse_selection_release.json"}[SET], "w"), indent=1)
