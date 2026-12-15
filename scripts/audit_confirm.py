"""Automated validity checks for the v0.2 held-out challenge set.

Checks: schema; no overlap with v0.1 pilot cases; donors come from the TRAIN split only; insertion and
replacement spans reproduce the edit exactly; length matching of the exact tail control (<= 2%) and of the
swaps (<= 5%); case names without capitalised connectives; citation reuse. Writes
reports/confirm_audit.json.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.datasets.schema import ChallengeExample  # noqa: E402

c = pd.read_parquet(ROOT / "data/processed/confirm_test.parquet")
docs = pd.read_parquet(ROOT / "data/processed/scotus_documents.parquet", columns=["doc_id", "lexglue_split", "text"]).set_index("doc_id")
segs = json.load(open(ROOT / "data/processed/scotus_segments.json"))
pilot = set(json.load(open(ROOT / "data/splits/pilot_manifest.json"))["splits"]["test"]["cases"])
fails: Counter = Counter()
checked: Counter = Counter()
examples: dict[str, list] = {}


def fail(k: str, item: str) -> None:
    fails[k] += 1
    examples.setdefault(k, []).append(item) if len(examples.get(k, [])) < 5 else None


for r in c.to_dict("records"):
    rr = dict(r)
    for k in ("evidence_spans", "changed_spans", "annotation_provenance"):
        rr[k] = json.loads(rr[k])
    for k in ("distractor_label", "expected_label"):
        if pd.isna(rr.get(k)):
            rr[k] = None
    try:
        ChallengeExample(**{k: v for k, v in rr.items() if k in ChallengeExample.model_fields})
    except Exception:  # noqa: BLE001
        fail("schema", r["id"])
    checked["schema"] += 1
    if r["source_document_id"] in pilot:
        fail("pilot_overlap", r["id"])
    if docs.loc[r["source_document_id"], "lexglue_split"] != "test":
        fail("source_not_test", r["id"])
    o = docs.loc[r["source_document_id"], "text"]
    t, m = r["perturbation_type"], r["modified_text"]
    sp = json.loads(r["changed_spans"])
    if t.startswith(("lexical", "citation")):
        checked["insertion"] += 1
        s = sp[0]
        if m[s["start"]:s["end"]] != s["text"] or m != o[: s["start"] - 1] + "\n" + s["text"] + "\n" + o[s["start"] - 1:]:
            fail("insertion_offsets", r["id"])
        if t.startswith("citation"):
            for cite in re.findall(r"([A-Z][^,()]+ v\. [^,()]+), \d+ U\.S\. \d+", s["text"]):
                checked["case_names"] += 1
                # connectives as standalone words only ('Sav-On-Drugs' is a party's actual hyphenated name)
                if re.search(r"(?<![-\w])(Of|The|And|For|In|On|At|By)(?![-\w])", cite.split(" ", 1)[-1]):
                    fail("case_name_casing", cite)
    if t in ("syllabus_swap_same", "syllabus_swap_cross", "syllabus_to_own_majority", "majority_span_swap_cross"):
        checked["replacement"] += 1
        meth = r["generation_method"]
        n = int(re.search(r"chars=(\d+)", meth).group(1))
        s = sp[0]
        rep = m[s["start"]:s["end"]]
        # the original text outside the replaced region is unchanged
        tail_len = len(m) - s["end"]
        orig_tail = o[len(o) - tail_len:] if tail_len else ""
        if m[: s["start"]] != o[: s["start"]] or m[s["end"]:] != orig_tail:
            fail("replacement_context", r["id"])
        if abs(len(rep) - n) > 0.05 * n:
            fail("replacement_length", r["id"])
        if t.startswith("syllabus"):
            syl = next(x for x in segs[r["source_document_id"]]["segments"] if x["kind"] == "syllabus")
            if s["start"] != syl["start"] or len(o) - syl["end"] != tail_len:
                fail("syllabus_position", r["id"])
        dm = re.search(r"donor=([\w-]+)", meth)
        if dm:
            checked["donor"] += 1
            if docs.loc[dm.group(1), "lexglue_split"] != "train":
                fail("donor_not_train", r["id"])
            if rep not in docs.loc[dm.group(1), "text"]:
                fail("donor_text_mismatch", r["id"])
    if t == "tail_removal_control_exact":
        checked["tail"] += 1
        n = int(re.search(r"chars=(\d+)", r["generation_method"]).group(1))
        removed = len(o) - len(m)
        if abs(removed - n) > 0.02 * n or not o.startswith(m):
            fail("tail_length", r["id"])
    if t == "syllabus_removal":
        checked["syllabus_removal"] += 1
        syl = next(x for x in segs[r["source_document_id"]]["segments"] if x["kind"] == "syllabus")
        if m != o[: syl["start"]] + o[syl["end"]:]:
            fail("syllabus_removal_contiguity", r["id"])

cite_counts: Counter = Counter()
for meth in c[c.perturbation_type.str.startswith("citation")].generation_method:
    for z in meth.split("cites=", 1)[1][:-1].split(" | "):
        cite_counts[z] += 1
tails = c[c.perturbation_type == "tail_removal_control_exact"].generation_method.str.extract(r"chars=(\d+),excess=(-?\d+)").astype(int)
rep = {
    "n_items": int(len(c)), "n_cases": int(c.source_document_id.nunique()),
    "checked": dict(checked), "failures": dict(fails), "failure_examples": examples,
    "tail_excess_relative": {"median": float((tails[1] / tails[0]).median()), "max_abs": float((tails[1] / tails[0]).abs().max())},
    "citation_reuse": {"distinct": len(cite_counts), "max": max(cite_counts.values()), "top5": cite_counts.most_common(5)},
    "pass": sum(fails.values()) == 0,
}
json.dump(rep, open(ROOT / "reports/confirm_audit.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
