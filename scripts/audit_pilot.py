"""Automated audits of the challenge sets: schema and traceability, leakage, perturbation validity.

Writes reports/leakage_audit.json, reports/perturbation_audit.json and data/splits/pilot_checksums.json.
usage: python scripts/audit_pilot.py
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.datasets.schema import ChallengeExample  # noqa: E402
from lextrust.validation.integrity import jaccard, shingles  # noqa: E402

JSON_COLS = ("evidence_spans", "changed_spans", "annotation_provenance")
INSERTIONS = ("lexical_cross_class", "lexical_same_class", "lexical_neutral", "lexical_cross_class_late",
              "citation_cross_class", "citation_same_class", "citation_random")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tsha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


docs = pd.read_parquet(ROOT / "data/processed/scotus_documents.parquet",
                       columns=["doc_id", "lexglue_split", "text_sha256", "scdb_case_id", "label", "text"]).set_index("doc_id")
lex = json.load(open(ROOT / "data/processed/lexicon_train.json"))
manifest = json.load(open(ROOT / "data/splits/pilot_manifest.json"))
leak: dict = {"generated_by": "scripts/audit_pilot.py", "sets": {}}
pert: dict = {"generated_by": "scripts/audit_pilot.py", "sets": {}}
checks: dict = {}
sources: dict[str, set] = {}

for name, lsplit in (("dev", "validation"), ("test", "test")):
    path = ROOT / f"data/processed/pilot_{name}.parquet"
    checks[path.name] = sha(path)
    p = pd.read_parquet(path)
    # ---- schema validity + traceability
    invalid = []
    for r in p.to_dict("records"):
        for c in JSON_COLS:
            r[c] = json.loads(r[c])
        for c in ("expected_label", "distractor_label"):  # parquet stores missing ints as NaN
            r[c] = None if pd.isna(r[c]) else int(r[c])
        for c in ("scdb_case_id", "decision_date", "counterfactual_rationale"):
            r[c] = None if r[c] is None or (isinstance(r[c], float) and pd.isna(r[c])) else r[c]
        r["matched_control_ids"] = list(r["matched_control_ids"])
        r["validation_notes"] = list(r["validation_notes"])
        try:
            ChallengeExample(**r)
        except ValidationError as e:
            invalid.append({"id": r["id"], "error": str(e)[:300]})
    srcs = set(p.source_document_id)
    sources[name] = srcs
    missing = sorted(srcs - set(docs.index))
    orig = p[p.perturbation_type == "original"].set_index("source_document_id")
    sha_mismatch = [d for d in orig.index if d in docs.index and docs.loc[d, "text_sha256"] != orig.loc[d, "original_text_sha256"]]
    orig_text_mismatch = [d for d in orig.index if tsha(orig.loc[d, "modified_text"]) != docs.loc[d, "text_sha256"]]
    label_mismatch = [d for d in orig.index if int(orig.loc[d, "original_label"]) != int(docs.loc[d, "label"])]
    # ---- split membership, uniqueness
    wrong_split = sorted(d for d in srcs if d in docs.index and docs.loc[d, "lexglue_split"] != lsplit)
    split_field = dict(Counter(p.split))
    dup_ids = int(p.id.duplicated().sum())
    leak["sets"][name] = {
        "n_examples": len(p), "n_source_documents": len(srcs), "expected_lexglue_split": lsplit,
        "source_documents_in_wrong_split": wrong_split, "split_field_values": split_field,
        "duplicate_example_ids": dup_ids, "source_documents_missing": missing,
        "original_sha_mismatch_vs_documents": sha_mismatch, "original_text_hash_mismatch": orig_text_mismatch,
        "original_label_mismatch": label_mismatch,
        "schema_invalid": len(invalid), "schema_invalid_examples": invalid[:20],
        "scdb_cases": int(p.drop_duplicates("source_document_id").scdb_case_id.nunique()),
    }
    # ---- D1: offset exactness and matched-control construction
    otext = orig.modified_text.to_dict()
    bad_offsets, control_mismatch, removal_bad, equal_len_bad = [], [], [], []
    ins_len: dict[str, list[int]] = {}
    for r in p[p.perturbation_type.isin(INSERTIONS)].itertuples():
        cs = json.loads(r.changed_spans)
        o = otext[r.source_document_id]
        if len(cs) != 1:
            bad_offsets.append({"id": r.id, "reason": f"{len(cs)} changed spans"})
            continue
        s = cs[0]
        pos = s["start"] - 1  # generator inserts "\n" + sentence + "\n" at pos; the span covers the sentence only
        ok = (r.modified_text[s["start"]: s["end"]] == s["text"]
              and r.modified_text == o[:pos] + "\n" + s["text"] + "\n" + o[pos:])
        if not ok:
            bad_offsets.append({"id": r.id, "reason": "text != original[:start] + inserted + original[start:]"})
        ins_len.setdefault(r.perturbation_type, []).append(s["end"] - s["start"])
    # controls: same case, same family -> same insertion offset and same template
    for fam, types in (("lexical", ("lexical_cross_class", "lexical_same_class", "lexical_neutral")),
                       ("citation", ("citation_cross_class", "citation_same_class", "citation_random"))):
        sub = p[p.perturbation_type.isin(types)]
        for d, g in sub.groupby("source_document_id"):
            starts = {json.loads(x)[0]["start"] for x in g.changed_spans}
            tmpl = {re.search(r"template=(\d+)", m).group(1) for m in g.generation_method}
            if len(g) != 3 or len(starts) != 1 or len(tmpl) != 1:
                control_mismatch.append({"source_document_id": d, "family": fam, "n": len(g),
                                         "starts": sorted(starts), "templates": sorted(tmpl)})
    # removals: modified text = original with one contiguous block removed; syllabus vs tail removal equal length
    removed: dict[tuple, int] = {}
    for r in p[p.perturbation_type.isin(["syllabus_removal", "tail_removal_control"])].itertuples():
        o, m = otext[r.source_document_id], r.modified_text
        i = 0
        while i < min(len(o), len(m)) and o[i] == m[i]:
            i += 1
        j = 0
        while j < min(len(o), len(m)) - i and o[len(o) - 1 - j] == m[len(m) - 1 - j]:
            j += 1
        if i + j < len(m):
            removal_bad.append(r.id)
        removed[(r.source_document_id, r.perturbation_type)] = len(o) - len(m)
    excess = []
    for d in sorted({k[0] for k in removed}):
        a, b = removed.get((d, "syllabus_removal")), removed.get((d, "tail_removal_control"))
        if a is None or b is None:
            equal_len_bad.append({"source_document_id": d, "syllabus_removed": a, "tail_removed": b, "reason": "unpaired"})
        else:
            excess.append((b - a) / a)
    # citation pool diversity
    div = {}
    for t in ("citation_cross_class", "citation_same_class", "citation_random"):
        c = p[p.perturbation_type == t].generation_method.str.extract(r"cites=(.*)\)$")[0].str.split(" | ", regex=False).explode()
        vc = c.value_counts()
        div[t] = {"n_insertions": int(len(c)), "distinct": int(c.nunique()), "max_reuse": int(vc.max()),
                  "top5": {k: int(v) for k, v in vc.head(5).items()}}
    lens = {t: {"min": min(v), "median": float(pd.Series(v).median()), "max": max(v)} for t, v in ins_len.items()}
    pert["sets"][name] = {
        "insertion_offset_errors": len(bad_offsets), "insertion_offset_error_examples": bad_offsets[:20],
        "matched_control_construction_errors": len(control_mismatch), "matched_control_error_examples": control_mismatch[:20],
        "removal_not_contiguous": len(removal_bad), "removal_examples": removal_bad[:20],
        "syllabus_vs_tail_unpaired": len(equal_len_bad), "unpaired_examples": equal_len_bad[:20],
        "tail_control_length_deviation": {
            "description": "tail_removal_control snaps the cut to the preceding line break, so it removes >= the syllabus "
                           "length instead of exactly the same number of characters.",
            "n_pairs": len(excess), "n_exactly_equal": int(sum(e == 0 for e in excess)),
            "n_tail_shorter": int(sum(e < 0 for e in excess)),
            "excess_relative": {q: float(pd.Series(excess).quantile(v)) for q, v in
                                (("min", 0), ("median", 0.5), ("p90", 0.9), ("max", 1))} if excess else None},
        "inserted_span_lengths": lens, "citation_diversity": div,
        "validation_status": dict(Counter(p.validation_status)), "human_verified": int(p.human_verified.sum()),
    }

# cross-set and train leakage
overlap = sorted(sources["dev"] & sources["test"])
leak["dev_test_source_overlap"] = overlap
leak["lexicon"] = {"method": lex.get("method"), "fit_on": "LexGLUE train split only (Builder: tr = lexglue_split == 'train')"}
leak["citation_pool"] = {"rule": "SCDB cases decided on or before the last LexGLUE-train decision date (1983-01-18)",
                         "note": "inserted citations may name train-period cases; they are citation strings only, no train text"}
# near-duplicate check between pilot test originals and all train/validation documents (Jaccard >= 0.8)
tr_val = docs[docs.lexglue_split != "test"]
from datasketch import MinHash, MinHashLSH  # noqa: E402

lsh = MinHashLSH(threshold=0.8, num_perm=128)
sh = {}
for d, t in tr_val.text.items():
    s = shingles(t)
    mh = MinHash(num_perm=128)
    for x in s:
        mh.update(x.encode())
    lsh.insert(d, mh)
    sh[d] = s
near = []
for d in sources["test"]:
    s = shingles(docs.loc[d, "text"])
    mh = MinHash(num_perm=128)
    for x in s:
        mh.update(x.encode())
    for c in lsh.query(mh):
        j = jaccard(s, sh[c])
        if j >= 0.8:
            near.append({"test_doc": d, "other_doc": c, "jaccard": j})
leak["pilot_test_vs_train_val_near_duplicates"] = near
leak["leakage_checks_pass"] = (not overlap and not near and all(
    not v["source_documents_in_wrong_split"] and v["duplicate_example_ids"] == 0 for v in leak["sets"].values()))
pert["perturbation_checks_definition"] = ("insertion spans offset-exact; neutral/same-class controls differ from "
                              "cross-class only in inserted terms (same case, offset, template). Removal contiguity is "
                              "checked additionally. The tail-control length deviation is reported separately.")
pert["perturbation_checks_pass"] = all(v["insertion_offset_errors"] == 0 and v["matched_control_construction_errors"] == 0
                           and v["removal_not_contiguous"] == 0
                           for v in pert["sets"].values())
leak["schema_and_traceability_pass"] = all(
    v["schema_invalid"] == 0 and not v["source_documents_missing"] and not v["original_sha_mismatch_vs_documents"]
    and not v["original_text_hash_mismatch"] and not v["original_label_mismatch"] for v in leak["sets"].values())
(ROOT / "reports").mkdir(exist_ok=True)
json.dump(leak, open(ROOT / "reports/leakage_audit.json", "w"), indent=1)
json.dump(pert, open(ROOT / "reports/perturbation_audit.json", "w"), indent=1)
json.dump({"files": checks, "pilot_manifest.json": sha(ROOT / "data/splits/pilot_manifest.json")},
          open(ROOT / "data/splits/pilot_checksums.json", "w"), indent=1)
print(json.dumps({"schema_and_traceability": leak["schema_and_traceability_pass"], "leakage_checks": leak["leakage_checks_pass"],
                  "perturbation_checks": pert["perturbation_checks_pass"],
                  "summary": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))} for k, v in pert["sets"].items()}},
                 indent=1))
