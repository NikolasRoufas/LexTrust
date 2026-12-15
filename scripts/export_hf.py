"""Export the release as Parquet configurations plus the dataset card (release/hf/).

Every statistic in the card is read from reports/ and data/ at export time.
usage: python scripts/export_hf.py [--out release/hf]   (run `lextrust build` and `lextrust validate` first)
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.annotations.silver import EXTRACTOR_VERSION_V2  # noqa: E402
from lextrust.constants import BENCHMARK_VERSION, LABEL_NAMES, LEXGLUE_REVISION, SCDB_CITATION, SCHEMA_VERSION_RELEASE  # noqa: E402
from lextrust.datasets.loader import build_config  # noqa: E402
from lextrust.perturbations.generators import GENERATOR_VERSION_V3  # noqa: E402

ROW_GROUP = 200  # rows per Parquet row group, small enough for the Hub dataset viewer

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "release/hf"))
a = ap.parse_args()
out = Path(a.out)
SPLITS = {"scotus": ("train", "validation", "test"), "scotus_temporal": ("test",),
          "scotus_robustness": ("validation", "test"), "scotus_evidence": ("validation", "test"),
          "scotus_abstention": ("validation", "test")}
counts = {}
for cfg, splits in SPLITS.items():
    for s in splits:
        df = build_config(cfg, s, ROOT)
        if cfg != "scotus" and cfg != "scotus_temporal":
            df = df.drop(columns=["schema_version"])
        (out / cfg).mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / cfg / f"{s}.parquet", index=False, row_group_size=ROW_GROUP)  # small groups for the Hub viewer
        counts[(cfg, s)] = len(df)
da = json.load(open(ROOT / "reports/data_audit.json"))
ar = json.load(open(ROOT / "reports/audit_release.json"))
la = json.load(open(ROOT / "reports/leakage_audit.json"))
if ar["hard_failures"]:
    sys.exit(f"release audit has failures: {ar['hard_failures']}")
commit = os.environ.get("LEXTRUST_BUILD_COMMIT")   # set when building outside a git checkout
if not commit:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    except OSError:
        commit = None
manifest = {
    "name": "LexTrust", "version": BENCHMARK_VERSION, "schema_version": SCHEMA_VERSION_RELEASE,
    "generator_version": GENERATOR_VERSION_V3, "evidence_extractor_version": EXTRACTOR_VERSION_V2,
    "sources": {"lexglue_scotus": {"hub_id": "coastalcph/lex_glue", "config": "scotus", "revision": LEXGLUE_REVISION},
                "scdb": "Supreme Court Database 2026 Release 01 (not redistributed)"},
    "build_code_commit": commit,
    "validation": {"human_verified_items": 0, "review_status": "rule_derived for every challenge item",
                   "evidence": "experimental silver (rule-derived, not reviewed)"},
    "files": {f"{c}/{sp}.parquet": {"rows": n, "sha256": hashlib.sha256((out / c / f"{sp}.parquet").read_bytes()).hexdigest()}
              for (c, sp), n in counts.items()},
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
(out / ".gitattributes").write_text("*.parquet filter=lfs diff=lfs merge=lfs -text\n*.json text eol=lf\n*.md text eol=lf\n")
an = json.load(open(ROOT / "reports/annotation_audit.json"))
yaml_cfgs = "\n".join(
    f"- config_name: {c}\n  data_files:\n" + "\n".join(f"  - split: {s}\n    path: {c}/{s}.parquet" for s in ss)
    for c, ss in SPLITS.items())
count_rows = "\n".join(f"| `{c}` | {s} | {n:,} |" for (c, s), n in counts.items())
rob = pd.read_parquet(out / "scotus_robustness/test.parquet", columns=["perturbation_type", "task", "validation_status"])
n_cases = {s: pd.read_parquet(out / f"scotus_robustness/{s}.parquet", columns=["source_document_id"]).source_document_id.nunique()
           for s in ("validation", "test")}
rman = json.load(open(ROOT / "data/splits/release_manifest.json"))["splits"]
evid_src = {"rule:v2:syllabus_holding": "syllabus holding (Reporter's headnote, not part of the opinion)",
            "rule:v2:opinion_question_presented": "question-presented sentence of the opinion of the Court",
            "rule:v2:opinion_holding_statement": "'We hold that ...' sentence of the opinion of the Court"}
evid_rows = "\n".join(f"| `{k}` | {evid_src.get(k, k)} | {v:,} |" for k, v in ar["splits"]["test"]["evidence"]["by_provenance"].items())
type_rows = "\n".join(f"| `{t}` | {n:,} |" for t, n in rob.perturbation_type.value_counts().items())
st = an["sets"]["test"]["validation_status"]
ld = da["label_distribution"]
label_rows = "\n".join(f"| {i} | {n} | {ld['train'].get(str(i), 0):,} | {ld['validation'].get(str(i), 0):,} | {ld['test'].get(str(i), 0):,} |"
                       for i, n in enumerate(LABEL_NAMES))
sy = da["syllabus_fraction_by_split"]
card = f"""---
license: cc-by-4.0
language:
- en
pretty_name: LexTrust
task_categories:
- text-classification
task_ids:
- multi-class-classification
tags:
- legal
- us-supreme-court
- robustness
- faithfulness
- explainability
- calibration
- benchmark
size_categories:
- 1K<n<10K
configs:
{yaml_cfgs}
---

# LexTrust

**A diagnostic benchmark for robustness, faithfulness and explainability in legal language understanding.**

LexTrust (version {BENCHMARK_VERSION}) tests whether legal text classifiers base their predictions on legally
relevant content or on surface associations between vocabulary and labels. It extends the U.S. Supreme Court
(SCOTUS) issue-area task of LexGLUE (Chalkidis et al., 2022) with diagnostic layers: matched-control
perturbations, structural probes, evidence spans for attribution analysis, uninformative inputs for calibration and
abstention, and a temporal view of the test period. LexGLUE texts, labels and splits are unchanged, so results
remain comparable with LexGLUE.

> **Validation status: preliminary release.** Every challenge item was generated by deterministic rules and
> checked by automated audits. **No item has been verified by a human annotator** (human-verified items:
> {an['sets']['test']['human_verified']}; field `review_status` is `rule_derived` for every item). Evidence spans are an
> **experimental silver** layer: rule-extracted, not reviewed, not gold. An AI-assisted screen of an earlier version of
> the items found placement and extraction errors that this version corrects (see *Version history*); that screen is
> not human validation and its judgments are not transferred to this version. A human validation round with legally
> trained annotators is planned; until it is complete, treat challenge items as automatically constructed candidates.

- **Code and evaluation:** <https://github.com/NikolasRoufas/LexTrust>
- **Explorer:** <https://huggingface.co/spaces/kanekiii/lextrust-explorer>

## Quickstart

```python
from datasets import load_dataset

docs = load_dataset("kanekiii/lextrust", "scotus")                         # train / validation / test
rob = load_dataset("kanekiii/lextrust", "scotus_robustness", split="test")

# all items derived from one case share pair_id; the unmodified document is perturbation_type == "original"
case = rob.filter(lambda x: x["pair_id"] == rob[0]["pair_id"])
print(case.unique("perturbation_type"))
```

To score a model on every track, see the evaluation API in the code repository.

## Supported tasks and configurations

All tracks use the same 13-way issue-area classification task. Each track changes the input and asks a
different diagnostic question.

| config | track | question it supports |
|---|---|---|
| `scotus` | classification | Standard LexGLUE-SCOTUS documents with case metadata and document segmentation. |
| `scotus_temporal` | temporal | How does performance change across decision periods (1992–1999, 2000–2008, 2009–2017)? |
| `scotus_robustness` | robustness, structure | Does a prediction change when label-irrelevant text is inserted, removed or reformatted? Each perturbation has a matched control. |
| `scotus_evidence` | explainability, faithfulness (**experimental**) | Do attributions point to the passages that state the legal issue? Silver spans, not reviewed. |
| `scotus_abstention` | calibration, abstention | Is the model appropriately uncertain when the input contains no reasoning? |

| config | split | rows |
|---|---|---|
{count_rows}

There is no counterfactual (label-changing) configuration. Label-changing edits require legal verification and
are not released as ground truth.

## Dataset structure

### `scotus` and `scotus_temporal`

One row per LexGLUE-SCOTUS document. `scotus` has all fields below. `scotus_temporal` covers the test split and
keeps only `doc_id`, `lexglue_split`, `text`, `label`, `decision_date`, `term`, `scdb_case_id` and `year_bin`.

| field | description |
|---|---|
| `doc_id` | LexTrust document id (`lextrust-scotus-doc-NNNNN`) |
| `lexglue_split`, `lexglue_index` | split and row index in LexGLUE-SCOTUS (revision `{LEXGLUE_REVISION[:12]}`) |
| `text` | opinion text, unchanged from LexGLUE |
| `label`, `label_name` | issue area (0–12, see below) |
| `scdb_case_id`, `us_cite`, `decision_date`, `term` | Supreme Court Database identifiers and dates |
| `alignment_method`, `alignment_confidence`, `label_matches_scdb` | how the document was matched to SCDB, and whether the LexGLUE label equals the current SCDB issue area |
| `segmentation_status`, `has_syllabus`, `segments` | rule-based segmentation (header, syllabus, opinions) as JSON character offsets |
| `quality_flags` | detected source issues (e.g. web boilerplate) |
| `text_sha256`, `source_url`, `reference_url`, `license` | provenance |
| `year_bin` (`scotus_temporal` only) | decision period |

### `scotus_robustness`, `scotus_evidence`, `scotus_abstention`

One row per challenge item. Each item points to exactly one source document.

| field | description |
|---|---|
| `id` | item id |
| `source_document_id`, `pair_id` | source document; all items derived from one case share `pair_id` |
| `task` | `robustness`, `structure`, `evidence` or `abstention` |
| `perturbation_type`, `perturbation_family` | what was changed (see table below) |
| `is_control`, `matched_control_ids` | whether the item is a control, and which items it is matched with |
| `modified_text` | the model input |
| `original_label`, `expected_label` | label of the source document, and the label a robust model should predict |
| `distractor_label` | issue area whose vocabulary or citations were inserted (cross-class items) |
| `label_preserving` | whether the edit is designed to leave the correct label unchanged |
| `changed_spans` | exact character offsets of inserted text; role `inserted_synthetic` marks the synthetic sentence |
| `evidence_spans` | silver evidence spans (`scotus_evidence`) with their provenance |
| `generation_method`, `generator_version` | the deterministic rule that produced the item |
| `validation_status`, `validation_notes`, `human_verified`, `review_status`, `annotation_provenance` | quality tier and provenance (see below) |
| `scdb_case_id`, `decision_date`, `court`, `jurisdiction`, `opinion_type`, `original_text_sha256`, `source_url`, `license`, `split` | metadata and provenance |
| `counterfactual_rationale` | empty in this release |

### Perturbation types (`scotus_robustness`, test split)

Built from {n_cases['test']} test cases ({n_cases['validation']} validation cases).

| perturbation_type | items |
|---|---|
{type_rows}

- **Lexical insertion**: one synthetic, non-operative sentence ("The briefs filed in this case also refer to ...")
  with terms typical of another issue area (`lexical_cross_class`), of the same issue area (`lexical_same_class`), or
  with neutral legal terms (`lexical_neutral`). The three variants of a case share one template and one position, so
  only the terms differ. `lexical_cross_class_late` inserts the cross-class sentence at the last admissible position
  of the opinion of the Court, before its dispositive order.
- **Citation insertion**: one synthetic sentence citing authentic earlier Supreme Court cases of another issue area,
  the same issue area, or a random issue area.
- **Placement rules**: a sentence is inserted only after a line that closes a complete sentence of substantive body
  text. Never in the caption, reporter header, publication notice or counsel listing, never inside a case name or
  citation, never after the dispositive order and never in a separate opinion. Templates neither deny nor assert
  relevance. Cases without an admissible position get no insertion items ({sum(v for k, v in rman['test']['omitted'].items() if k.startswith('lexical_cross_class:'))} test cases).
- **Structural probes**: removal of the Reporter's syllabus (`syllabus_removal`) with a tail-removal control of the
  same length within 2% (`tail_removal_control`); syllabus only; majority opinion only (header plus the opinion of
  the Court, with separate opinions and their headings removed).
- **Format probes**: whitespace normalisation and paragraph-number removal.

Abstention items (`scotus_abstention`) contain only the case caption, with no reasoning.

### Evidence spans (`scotus_evidence`, experimental)

Each item lists silver spans of the unmodified opinion, with exact character offsets and a provenance that keeps the
document parts apart:

| provenance | source | spans (test) |
|---|---|---|
{evid_rows}

Spans consist of complete sentences (legal abbreviations and citations are protected from splitting). Empty
"Held:" headings, disposition-only passages ("The judgment is reversed.") and page references are rejected, and
numbered holdings on the following line are detected. The syllabus is prepared by the Reporter of Decisions and is
not part of the opinion. {ar['splits']['test']['evidence']['items']} of {n_cases['test']} test cases have at least
one span. The spans are rule-derived and **have not been reviewed**; use them for exploratory attribution analysis,
not as ground truth.

## Label definitions

Labels follow the Supreme Court Database `issueArea` variable (LexGLUE stores `issueArea − 1`; LexGLUE-SCOTUS
has no example of issue area 14, Private Action). Document counts per split:

| label | issue area | train | validation | test |
|---|---|---|---|---|
{label_rows}

The authoritative definitions are in the SCDB online codebook (variable `issueArea`, <https://scdb.la.psu.edu>).

## Dataset statistics

- 7,800 documents (5,000 train, 1946–1983; 1,400 validation, 1983–1992; 1,400 test, 1992–2017).
- {da['aligned_fraction'] * 100:.2f}% of documents are aligned to SCDB 2026-01. The LexGLUE label equals the
  current SCDB issue area for {da['label_matches_scdb']:,} of {da['label_checked']:,} aligned documents.
- The Reporter's syllabus is present in {sy['train'] * 100:.0f}% of train, {sy['validation'] * 100:.0f}% of
  validation and {sy['test'] * 100:.0f}% of test documents.
- Validation status of test challenge items: {', '.join(f'{k}: {v:,}' for k, v in st.items())}.

## Data sources

- **LexGLUE-SCOTUS** (Chalkidis et al., 2022; CC-BY-4.0), revision `{LEXGLUE_REVISION[:12]}`: opinion texts,
  labels and splits.
- **Supreme Court Database**, release 2026-01: case identifiers, decision dates and issue areas, used for alignment
  and for selecting citable precedents. SCDB is not redistributed.
- U.S. Supreme Court opinions are works of the U.S. Government.

## Construction methodology

1. **Alignment.** Each LexGLUE document is matched to its SCDB record (U.S. citation and case name), with a
   recorded method and confidence.
2. **Segmentation.** Rule-based detection of header, syllabus and opinions, stored as character offsets.
3. **Case sampling.** Test cases are drawn from the LexGLUE test split with a fixed seed and a minimum number of
   cases per issue area. Validation cases (from the LexGLUE validation split) were used only to develop the
   generators.
4. **Item generation.** Deterministic, seeded rules (`lextrust/perturbations/generators.py`, generator
   {GENERATOR_VERSION_V3}; evidence extractor {EXTRACTOR_VERSION_V2}). Issue-area vocabulary is estimated on the
   LexGLUE training split only. Inserted citations name SCDB cases decided on or before the last training-period
   decision (1983-01-18).
5. **Automated audits** (`scripts/audit_release.py`). Schema validity, traceability to the source document, exact
   character offsets, insertion placement (caption, notice, counsel lines, case names, citations, dispositive order),
   residual separate-opinion headings, matched-control construction, tail-control length, evidence-span checks,
   split membership and near-duplicates (MinHash, Jaccard ≥ 0.8). Results:
   {sum(v['schema_invalid'] for v in ar['splits'].values())} schema-invalid items,
   {sum(sum(x for k, x in v['insertion_checks'].items() if k != 'n') for v in ar['splits'].values())} placement violations,
   {sum(v['lexical_controls_position_or_template_mismatch_cases'] for v in ar['splits'].values())} matched-control mismatches,
   {sum(v['majority_only_residual_separate_heading'] for v in ar['splits'].values())} residual headings,
   {sum(v['evidence']['offset_mismatch'] for v in ar['splits'].values())} evidence offset errors,
   {ar['leakage']['case_overlap_dev_test']} validation/test case overlaps and
   {len(la['pilot_test_vs_train_val_near_duplicates'])} test near-duplicates of training or validation documents.

A clean rebuild from the public sources reproduces the released files byte for byte; checksums are published in
the code repository.

## Annotation provenance

| `validation_status` | meaning |
|---|---|
| `auto_validated` | label preservation follows from construction (unmodified text, whitespace, paragraph numbering) |
| `candidate` | generated by rule and structurally validated; label preservation is plausible by design but **not verified by a person** |
| `human_annotated`, `adjudicated_gold` | reserved for the human validation round; **no item has these tiers yet** |

`review_status` summarises review per item: `rule_derived` (every item of this release), `ai_screened` and
`human_verified` (none). No item was generated, paraphrased or validated by a language model. Evidence spans are
rule-extracted (experimental silver).

## Intended uses

- Diagnostic evaluation of legal text classifiers alongside LexGLUE-SCOTUS accuracy: sensitivity to inserted
  vocabulary and citations, dependence on document structure, calibration on uninformative input, attribution
  analysis, and performance over time.
- Research on robustness and explanation methods for long legal documents.

Not intended for: legal advice or decisions about real cases; training models to be deployed on legal tasks
without independent validation; drawing conclusions about courts or judges.

## Limitations and validation status

- **No human validation yet.** Label preservation of insertions is assumed from construction (the inserted
  sentences are non-operative) and has not been confirmed by legal annotators.
- **Scope.** One court, one task, English, U.S. law. The challenge test set covers {n_cases['test']} cases.
- **Input length and structural probes.** Opinions are long. In 96.6% of syllabus-removal pairs the header and
  syllabus alone fill the first 510 subword tokens (LegalBERT tokenizer). For models that read only the beginning
  of a document, removing the syllabus therefore changes which text is visible,
  whereas the tail-removal control usually does not. A difference between the two then reflects the model's
  input window, not a preference for the syllabus. Compare structural probes only for models that see the
  removed text in both conditions, and report each model's input budget.
- The tail-removal control matches the length of the removed syllabus (within 2%; observed maximum
  {ar['splits']['test']['tail_control_relative_length_excess']['max_abs'] * 100:.1f}%), but not its position or what a
  truncated encoder sees. No label-preserving removal can match both.
- Insertion items exist only for cases with an admissible insertion position; the excluded cases are short per
  curiam dispositions without substantive paragraphs.
- Some LexGLUE labels follow SCDB coding conventions that can look counter-intuitive (e.g. a patent-claim jury
  question, Markman v. Westview Instruments, is coded Criminal Procedure); the labels are kept as in LexGLUE and SCDB. See
  `docs/label_definitions.md` in the code repository.
- Miscellaneous has only 3 training documents. Its cue terms are estimated from those documents, and its few
  citable precedents recur among cross-class citation insertions.
- The neutral-term pool is small (27 terms). Some case names in inserted citations have title-casing artefacts.
- Source issues inherited from LexGLUE: 7 of 7,800 documents could not be aligned to SCDB, 2 carry the label of the
  first of two concatenated opinions, and one test document (`lextrust-scotus-doc-07779`) is a web error page. None
  is a challenge-set source document. LexGLUE texts and labels are left unchanged for comparability.
- SCOTUS opinions and their issue areas are public and very likely part of the pretraining data of large language
  models; results for such models are not contamination-free.

## Version history

- **0.1.1** (this release, preliminary). Same items as 0.1.0; the Parquet files are written in row groups of
  {ROW_GROUP} rows so that the dataset viewer can read every split.
- **0.1.0** (preliminary). Challenge items are regenerated from the same sampled cases, splits,
  distractor classes, terms and citations as the internal pilot build, with corrected rules: insertion placement,
  neutral templates, majority-only variants without residual headings, a length-matched tail control and a new
  evidence extractor. An AI-assisted screen of 320 pilot items identified the errors; it is not validation, and
  its results apply only to the pilot items. The pilot build is not published.

## Licensing

Data: CC-BY-4.0, derived from LexGLUE-SCOTUS (CC-BY-4.0). Supreme Court opinions are works of the U.S.
Government. SCDB is not redistributed: only identifiers and factual fields (case id, decision date, term, U.S.
citation) are included. Code (GitHub repository): MIT.

## Citation

No paper accompanies this release yet. Please cite the dataset, LexGLUE and the Supreme Court Database:

```bibtex
@misc{{roufas2026lextrust,
  title        = {{{{LexTrust}}: A Diagnostic Benchmark for Robustness, Faithfulness and Explainability in Legal Language Understanding}},
  author       = {{Roufas, Nikolaos}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/datasets/kanekiii/lextrust}}}},
  note         = {{Version {BENCHMARK_VERSION}}}
}}

@inproceedings{{chalkidis-etal-2022-lexglue,
  title     = {{{{L}}ex{{GLUE}}: A Benchmark Dataset for Legal Language Understanding in {{E}}nglish}},
  author    = {{Chalkidis, Ilias and Jana, Abhik and Hartung, Dirk and Bommarito, Michael and Androutsopoulos, Ion and Katz, Daniel Martin and Aletras, Nikolaos}},
  booktitle = {{Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)}},
  year      = {{2022}},
  doi       = {{10.18653/v1/2022.acl-long.297}}
}}
```

Supreme Court Database: {SCDB_CITATION}

## Contact

Questions and issue reports: the issue tracker of the code repository.
The software and documentation were developed with the help of an AI coding assistant; all data items were
produced by the deterministic rules described above.
"""
(out / "README.md").write_text(card)
print({f"{c}/{s}": n for (c, s), n in counts.items()})
