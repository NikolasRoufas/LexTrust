"""Stage 1: build aligned source documents and integrity audits."""

import json
import logging
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lextrust.datasets.build_sources import build_source_documents  # noqa: E402
from lextrust.validation import integrity as I  # noqa: E402

logging.basicConfig(level=logging.INFO)
raw = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/scdb"
df = build_source_documents(raw, ROOT / "data/processed")
rep = ROOT / "reports"
rep.mkdir(exist_ok=True)
texts, splits = df.text.tolist(), df.lexglue_split.tolist()

align = {
    s: dict(Counter(df[df.lexglue_split == s].alignment_confidence)) for s in ("train", "validation", "test")
}
lab = df[df.label_matches_scdb.notna()]
mism = df[df.label_matches_scdb == False]  # noqa: E712
seg = {s: dict(Counter(df[df.lexglue_split == s].segmentation_status)) for s in ("train", "validation", "test")}
syl = {s: float(df[df.lexglue_split == s].has_syllabus.mean()) for s in ("train", "validation", "test")}
data_audit = {
    "n_documents": len(df),
    "split_sizes": dict(Counter(splits)),
    "alignment_confidence_by_split": align,
    "aligned_fraction": float(df.scdb_case_id.notna().mean()),
    "label_checked": int(len(lab)),
    "label_matches_scdb": int(lab.label_matches_scdb.sum()),
    "label_mismatches": mism[["doc_id", "lexglue_split", "scdb_case_id", "us_cite", "label", "scdb_issue_area"]].to_dict("records"),
    "label_distribution": I.label_distribution(df.label.tolist(), splits),
    "segmentation_status_by_split": seg,
    "syllabus_fraction_by_split": syl,
    "missing_metadata": {c: int(df[c].isna().sum()) for c in ["scdb_case_id", "decision_date", "us_cite", "docket", "case_name"]},
    "encoding": I.encoding_issues(texts),
    "temporal": I.temporal_order_violations(df.decision_date.tolist(), splits),
    "chars": {s: {"median": float(df[df.lexglue_split == s].n_chars.median()), "max": int(df[df.lexglue_split == s].n_chars.max())} for s in ("train", "validation", "test")},
}
qf = [I.quality_flags(t) for t in texts]
data_audit["quality_flags"] = {
    f: [{"doc_id": df.doc_id[i], "split": splits[i]} for i in range(len(df)) if f in qf[i]]
    for f in ("web_boilerplate", "statement_or_cert_denial", "very_short")
}
data_audit["unaligned"] = df[df.scdb_case_id.isna()][["doc_id", "lexglue_split", "alignment_method"]].to_dict("records")
df["quality_flags"] = [",".join(x) for x in qf]
df.to_parquet(ROOT / "data/processed/scotus_documents.parquet", index=False)
json.dump(data_audit, open(rep / "data_audit.json", "w"), indent=2, default=str)

ex = I.exact_duplicate_groups(texts)
nd = I.near_duplicate_pairs(texts, threshold=0.8)
cg = I.case_groups(df.scdb_case_id.tolist())
dup = {
    "exact_duplicate_groups": ex,
    "exact_cross_split": I.cross_split_violations(ex, splits),
    "near_duplicate_threshold_jaccard_5gram": 0.8,
    "near_duplicate_pairs": [
        {"a": df.doc_id[i], "b": df.doc_id[j], "jaccard": J, "split_a": splits[i], "split_b": splits[j],
         "case_a": df.scdb_case_id[i], "case_b": df.scdb_case_id[j]} for i, j, J in nd
    ],
    "near_duplicate_cross_split": [p for p in [(i, j) for i, j, _ in nd] if splits[p[0]] != splits[p[1]]],
    "same_case_groups": [[df.doc_id[i] for i in g] for g in cg],
    "same_case_cross_split": I.cross_split_violations(cg, splits),
}
json.dump(dup, open(rep / "duplicate_audit.json", "w"), indent=2, default=str)
print(json.dumps({k: v for k, v in data_audit.items() if k not in ("label_mismatches",)}, indent=1, default=str))
print("mismatches", len(mism), "exact groups", len(ex), "near pairs", len(nd), "cross-split near", len(dup["near_duplicate_cross_split"]), "same-case groups", len(cg), "same-case cross-split", len(dup["same_case_cross_split"]))
