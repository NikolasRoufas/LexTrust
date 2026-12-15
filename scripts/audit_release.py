"""Audit the 0.1.0 release sets (data/processed/release_{dev,test}.parquet) -> reports/audit_release.json.

Independent of the generator's own selection logic where possible: positions are checked against the raw text
with separate patterns. Exit code 1 if any hard check fails.

usage: python scripts/audit_release.py [release|pilot|confirm]
pilot/confirm apply the same checks descriptively to the frozen earlier sets (reports/audit_<set>_checks.json).
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.constants import LABEL_NAMES  # noqa: E402
from lextrust.datasets.schema import ChallengeExample  # noqa: E402
from lextrust.perturbations import generators as G  # noqa: E402

P = ROOT / "data/processed"
CAPTION = re.compile(r"(?:ON (?:PETITION FOR )?WRITS? OF|SUPREME COURT OF THE UNITED STATES|NOTICE:|preliminary print|"
                     r"Reporter of Decisions|Readers are requested|Cite as:|argued the cause|\bv\.\s*$|^\s*Nos?\.\s*\d[^\n]{0,40}$|_{5,})")
ORDER = re.compile(r"(?:It is so ordered|So ordered)\.?\s*$|^\s*(?:Reversed|Affirmed|Vacated)(?: and remanded)?\.\s*$"
                   r"|(?:judgment|decision)(?:\s+of\s+the\s+[^.]{3,120}?)?\s+is\s+(?:therefore\s+|hereby\s+|accordingly\s+)?(?:reversed|affirmed|vacated)"
                   r"|[Ww]e (?:therefore |accordingly )?(?:reverse|affirm|vacate) the (?:judgment|decision)", re.M)
SEP_HEAD = re.compile(r"(?m)^\s*(?:\d+\s*)?(?:(?:JUSTICE|Justice|MR\. JUSTICE)\s+[A-Z][A-Za-z']+|[A-Z][A-Za-z']+,\s*(?:C\.\s*)?J\.)"
                      r"[^\n]{0,120}(?:concurring|dissenting)[^\n]{0,60}$|^\s*\d*\s*Opinion of [A-Z][A-Za-z']+,\s*J\.")


DATASET = sys.argv[1] if len(sys.argv) > 1 else "release"
SPLITS = {"release": ("dev", "test"), "pilot": ("dev", "test"), "confirm": ("test",)}[DATASET]


def load(name, dataset=None):
    df = pd.read_parquet(P / f"{dataset or DATASET}_{name}.parquet")
    for c in ("evidence_spans", "changed_spans", "annotation_provenance"):
        df[c] = df[c].apply(json.loads)
    return df


def main():
    docs = pd.read_parquet(P / "scotus_documents.parquet").set_index("doc_id")
    lex = json.load(open(P / "lexicon_train.json"))
    out, fails = {"splits": {}}, []
    frames = {n: load(n) for n in SPLITS}
    for name, df in frames.items():
        r: dict = {"n_examples": len(df), "n_cases": int(df.source_document_id.nunique()),
                   "by_type": dict(Counter(df.perturbation_type)),
                   "label_distribution_cases": {LABEL_NAMES[k]: int(v) for k, v in
                                                df[df.perturbation_type == "original"].original_label.value_counts().sort_index().items()}}
        # schema
        bad, first_err = 0, None
        for rec in df.to_dict("records"):
            for c in ("expected_label", "distractor_label"):          # parquet stores missing ints as NaN
                rec[c] = None if pd.isna(rec[c]) else int(rec[c])
            for c in ("scdb_case_id", "decision_date", "counterfactual_rationale"):
                rec[c] = None if rec[c] is None or (isinstance(rec[c], float) and pd.isna(rec[c])) else rec[c]
            rec["matched_control_ids"] = list(rec["matched_control_ids"])
            rec["validation_notes"] = list(rec["validation_notes"])
            try:
                ChallengeExample(**rec)
            except Exception as e:
                bad += 1
                first_err = first_err or str(e)[:300]
        r["schema_invalid"] = bad
        if first_err:
            r["schema_first_error"] = first_err
        r["duplicate_ids"] = int(df.id.duplicated().sum())
        # labels agree with source documents
        lab = df.source_document_id.map(docs.label)
        r["label_mismatch_with_source"] = int((lab != df.original_label).sum())
        r["text_sha_mismatch"] = int((df.source_document_id.map(docs.text_sha256) != df.original_text_sha256).sum())
        r["distractor_equals_label"] = int((df.distractor_label.notna() & (df.distractor_label == df.original_label)).sum())
        # insertion placement
        ins = df[df.perturbation_family.isin(["lexical", "citation"])]
        pos_issues = Counter()
        for rec in ins.itertuples():
            sp = rec.changed_spans
            if len(sp) != 1 or rec.modified_text[sp[0]["start"]:sp[0]["end"]] != sp[0]["text"]:
                pos_issues["span_offset"] += 1
                continue
            a = sp[0]["start"] - 1                       # the inserted "\n" before the sentence
            orig = docs.text[rec.source_document_id]
            if rec.modified_text[:a] != orig[:a]:
                pos_issues["prefix_differs"] += 1
            prev_line = orig[orig.rfind("\n", 0, a) + 1:a]
            if CAPTION.search(prev_line):
                pos_issues["after_caption_notice_or_counsel_line"] += 1
            if not re.search(r"[.?!][\"'”’)\]]*\s*$", prev_line):
                pos_issues["previous_line_not_sentence_final"] += 1
            if re.search(r"\bv\.\s*$|\b(?:U\.\s?S\.|S\.\s?Ct\.|F\.\s?\dd)\s*$", prev_line):
                pos_issues["inside_case_name_or_citation"] += 1
            op = re.search(r"delivered the opinion|PER CURIAM|Per Curiam", orig)   # orders in the syllabus are not opinion orders
            o0 = op.end() if op else 0
            m = ORDER.search(orig, o0 + (len(orig) - o0) // 5)     # opening summaries ("we reverse") come earlier
            if m and m.start() < a:
                pos_issues["after_dispositive_order"] += 1
            text_ins = sp[0]["text"]
            if any(w in text_ins.lower() for w in ("no view", "not presented", "not before", "does not reach", "not rely")):
                pos_issues["disclaimer_template"] += 1
        r["insertion_checks"] = {"n": len(ins), **{k: int(v) for k, v in pos_issues.items()}}
        # matched controls share position and template
        grp = ins[ins.perturbation_family == "lexical"]
        mism = 0
        for _, g in grp[grp.perturbation_type != "lexical_cross_class_late"].groupby("source_document_id"):
            starts = {s["start"] for sp in g.changed_spans for s in sp}
            tmpl = {re.search(r"template=(\d+)", m).group(1) for m in g.generation_method}
            mism += int(len(starts) > 1 or len(tmpl) > 1)
        r["lexical_controls_position_or_template_mismatch_cases"] = mism
        # majority-only residual headings
        mo = df[df.perturbation_type == "majority_only"]
        r["majority_only_residual_separate_heading"] = int(sum(bool(SEP_HEAD.search(t[-400:])) for t in mo.modified_text))
        r["majority_only_trailing_caption"] = int(sum(bool(re.search(r"SUPREME COURT OF THE UNITED STATES\s*$|\[\w+ \d+, \d{4}\]\s*$",
                                                                     t[-200:])) for t in mo.modified_text))
        # tail control length matching
        tc = df[df.perturbation_type == "tail_removal_control"]
        tc = tc[tc.source_document_id.isin(df[df.perturbation_type == "syllabus_removal"].source_document_id)]
        sr = df[df.perturbation_type == "syllabus_removal"].set_index("source_document_id")
        full = df[df.perturbation_type == "original"].set_index("source_document_id").modified_text.str.len()
        rel = []
        for rec in tc.itertuples():
            n_sr = full[rec.source_document_id] - len(sr.modified_text[rec.source_document_id])
            n_tc = full[rec.source_document_id] - len(rec.modified_text)
            rel.append((n_tc - n_sr) / n_sr)
        r["tail_control_relative_length_excess"] = {"max_abs": round(max(map(abs, rel), default=0), 4),
                                                    "mean": round(sum(rel) / max(1, len(rel)), 4)}
        r["syllabus_removal_without_control"] = int(len(sr) - len(tc))
        # evidence
        ev = df[df.perturbation_type == "silver_evidence"]
        spans = [s for sp in ev.evidence_spans for s in sp]
        bad_off = sum(docs.text[d][s["start"]:s["end"]] != s["text"] for d, sp in zip(ev.source_document_id, ev.evidence_spans)
                      for s in sp)
        r["evidence"] = {
            "items": len(ev), "spans": len(spans),
            "by_provenance": dict(Counter(s["provenance"] for s in spans)),
            "offset_mismatch": int(bad_off),
            "empty_or_heading_only": int(sum(re.sub(r"^Held:\s*", "", s["text"]).strip() == "" for s in spans)),
            "starts_with_held_heading": int(sum(s["text"].startswith("Held:") for s in spans)),
            "disposition_only": int(sum(bool(re.fullmatch(r"(?:The )?judgments? (?:of [^.]+ )?(?:is|are) [a-z ,]+\.", s["text"]))
                                        for s in spans)),
            "over_1500_chars": int(sum(len(s["text"]) > 1500 for s in spans)),
            "not_sentence_final": int(sum(not re.search(r"[.?!:][\"'”’)\]]*$", s["text"]) for s in spans)),
            "chars_median": int(pd.Series([len(s["text"]) for s in spans]).median()) if spans else 0,
        }
        out["splits"][name] = r
        for k in ("schema_invalid", "duplicate_ids", "label_mismatch_with_source", "text_sha_mismatch",
                  "distractor_equals_label", "lexical_controls_position_or_template_mismatch_cases",
                  "majority_only_residual_separate_heading", "majority_only_trailing_caption"):
            if r[k]:
                fails.append(f"{name}:{k}={r[k]}")
        for k, v in r["insertion_checks"].items():
            if k != "n" and v:
                fails.append(f"{name}:insertion:{k}={v}")
        for k in ("offset_mismatch", "empty_or_heading_only", "starts_with_held_heading", "disposition_only", "over_1500_chars"):
            if r["evidence"][k]:
                fails.append(f"{name}:evidence:{k}={r['evidence'][k]}")
        if r["tail_control_relative_length_excess"]["max_abs"] > 0.02:
            fails.append(f"{name}:tail_control_length")
    if DATASET != "release":                      # descriptive check of a frozen earlier set
        out["note"] = "descriptive: the same checks applied to a frozen set built with earlier generator versions"
        json.dump(out, open(ROOT / f"reports/audit_{DATASET}_checks.json", "w"), indent=1)
        print(json.dumps({n: {"n_examples": r["n_examples"], "insertion_checks": r["insertion_checks"],
                              "majority_only_residual_separate_heading": r["majority_only_residual_separate_heading"]}
                          for n, r in out["splits"].items()}, indent=1))
        return
    # leakage
    d, t = frames["dev"], frames["test"]
    out["leakage"] = {
        "case_overlap_dev_test": len(set(d.source_document_id) & set(t.source_document_id)),
        "dev_cases_from_lexglue_validation": bool(docs.lexglue_split[d.source_document_id.unique()].eq("validation").all()),
        "test_cases_from_lexglue_test": bool(docs.lexglue_split[t.source_document_id.unique()].eq("test").all()),
    }
    if out["leakage"]["case_overlap_dev_test"] or not out["leakage"]["dev_cases_from_lexglue_validation"] \
            or not out["leakage"]["test_cases_from_lexglue_test"]:
        fails.append("leakage")
    # template shortcut check: template words that are class-indicative lexicon terms
    tmpl_words = set(re.findall(r"[a-z]+", " ".join(G.LEXICAL_TEMPLATES_V3 + G.CITATION_TEMPLATES_V3).lower()))
    indicative = {w for terms in lex["indicative"].values() for term in terms for w in term.split()} \
        if isinstance(lex["indicative"], dict) else {w for terms in lex["indicative"] for term in terms for w in term.split()}
    out["template_words_in_indicative_lexicon"] = sorted(tmpl_words & indicative)
    out["template_note"] = ("Within a case, cross-class, same-class and neutral insertions share one template and one "
                            "position, so the template cannot explain cross-vs-control differences.")
    out["hard_failures"] = fails
    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "reports/audit_release.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
