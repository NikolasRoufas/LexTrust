# Dataset documentation

This page documents how LexTrust is built and what its quality tiers mean. Field-level documentation and
per-split statistics are on the [dataset card](https://huggingface.co/datasets/kanekiii/lextrust).

## Sources

| source | use | licence |
|---|---|---|
| LexGLUE-SCOTUS, revision `c23fdff1a6bf` (Chalkidis et al., 2022) | opinion texts, issue-area labels, splits | CC-BY-4.0 |
| Supreme Court Database (SCDB), release 2026-01, case-centred docket CSV | alignment, decision dates, citable precedents | not redistributed |

The SCDB CSV is downloaded from its publisher by `lextrust download` and verified against a pinned SHA-256
(`lextrust/constants.py`). Released files contain only SCDB identifiers and factual fields.

## Construction

1. **Alignment** (`lextrust/preprocessing/alignment.py`). Each LexGLUE document is matched to its SCDB record by
   U.S. citation and case name. Method and confidence are recorded per document. 7,793 of 7,800 documents are
   aligned; the LexGLUE label equals the current SCDB issue area for 7,791 of them.
2. **Segmentation** (`lextrust/preprocessing/segment.py`). Rule-based detection of header, Reporter's syllabus and
   opinions, stored as character offsets.
3. **Case sampling** (`configs/pilot.yaml`). 500 test cases are drawn from the LexGLUE test split (150 validation
   cases from the validation split) with a fixed seed and a minimum number of cases per issue area. Cases flagged as
   web boilerplate or as statements on the denial of certiorari, cases without a high- or medium-confidence
   alignment and cases with failed segmentation are excluded. Validation cases were used only
   to develop the generators.
4. **Item generation** (`lextrust/perturbations/`, generator 3.0.0, `configs/release.yaml`). Deterministic, seeded
   rules:
   - issue-area vocabulary is estimated on the LexGLUE training split only (`lexicon.py`);
   - inserted sentences are neutral attributions ("(The briefs filed in this case also refer to …)"); they neither
     deny nor assert relevance, and no template word occurs in an issue-area lexicon;
   - an insertion goes only after a line that closes a complete sentence of substantive body text: never in the
     caption, reporter header, publication notice or counsel listing, never inside a case name or citation, never
     after the dispositive order, never into a separate opinion. The late variant goes before the dispositive order.
     Cases without an admissible position get no insertion items (validation 6, test 7 cases);
   - the inserted sentence is recorded in `changed_spans` with role `inserted_synthetic`;
   - inserted citations name real SCDB cases decided on or before the last training-period decision (1983-01-18);
   - treatment and control items of a case use the same position and template and differ only in the inserted
     content; `matched_control_ids` links them. The tail-removal control matches the syllabus length within 2%
     (items outside this tolerance are omitted);
   - majority-only variants use segmentation v2, which recognises short-form separate-opinion headings
     ("Souter, J., concurring"), and drop trailing headings.
5. **Evidence spans** (`lextrust/annotations/silver.py`, extractor 2.0.0). Complete sentences found by a legal
   sentence splitter that protects abbreviations and citations. Empty "Held:" headings, disposition-only passages
   and page references are rejected; numbered holdings are detected; spans never splice across a page reference.
   Each span records its source: `rule:v2:syllabus_holding`, `rule:v2:opinion_question_presented` or
   `rule:v2:opinion_holding_statement`. Cases without a passage get no evidence item (validation 15, test 76).
6. **Audits** (`lextrust validate`, written to `reports/`). Schema validity; traceability of every item to its
   source document and text hash; exact character offsets of every edit; matched-control construction; contiguity
   of removals; split membership; duplicate ids; MinHash near-duplicates (Jaccard ≥ 0.8) between test cases and
   training or validation documents; licence and provenance metadata. `scripts/audit_release.py` adds placement
   checks implemented independently of the generator (insertion after a caption, notice or counsel line, inside a
   case name or citation, after a non-final line or after the dispositive order; disclaimer templates; residual
   separate-opinion headings; tail-control length). Version 0.1.0 fails none of them.

### Earlier generator versions

Generators 1.0.0 (`configs/pilot.yaml`) and 2.0.0 (`configs/confirm.yaml`) remain in the code so that earlier
study sets rebuild byte for byte, but they are not released. They placed insertions at the end of the first
paragraph and used disclaimer templates ("…the Court does not reach, and expresses no view on, …"). A screening of a
sample of their items, followed by the placement checks above, found insertions in captions and counsel listings,
after the dispositive order and inside case names, disclaimers that contradict a case's topic, residual headings in
majority-only variants, and evidence passages that were empty headings, dispositions or fixed-length cuts. On the
500-case test set built with generator 1.0.0, 494 of 3,500 insertion items came after the dispositive order and 54
after a caption, notice or counsel line. Version 0.1.0 corrects these rules; see the
[changelog](../CHANGELOG.md).

## Quality tiers

| `validation_status` | meaning |
|---|---|
| `auto_validated` | label preservation follows from construction (unmodified text, whitespace, paragraph numbering) |
| `candidate` | rule-generated and structurally validated; label preservation plausible by design, **not verified by a person** |
| `auto_rejected` | failed an automated check; excluded from scoring (none in the release) |
| `human_annotated`, `adjudicated_gold` | reserved for human validation; **no item has these tiers yet** |

`human_verified` is `True` only for the last two tiers; it is `False` for every released item. The column
`review_status` states how each item was checked: `rule_derived` for every released item (built by rules, checked by
automated audits); `ai_screened` and `human_verified` are not used in 0.1.x. A sample of items built with an earlier
generator was screened with AI assistance to find construction errors; those judgements are not validation, are not
transferred to the 0.1.0 items and are not released.

Evidence spans (`scotus_evidence`) are **experimental silver** data from a new extractor whose output has not
been reviewed: use them for plausibility analyses, not as gold rationales.

## Limitations

- **No human validation yet.** Label preservation of inserted sentences and citations is assumed from
  construction and has not been confirmed by legal annotators.
- **Input windows.** In 96.6% of syllabus-removal pairs the header and syllabus alone fill the first 510 subword
  tokens (LegalBERT tokenizer), and the tail-removal control almost never reaches that window. For models that read
  only the beginning of a document, syllabus removal therefore changes the visible text while its control does
  not. Late-position lexical insertions are likewise outside a 512-token window in almost all items. Interpret
  structural contrasts only for models that see the edited text in both conditions.
- Inserted sentences are synthetic text in an otherwise authentic opinion; `changed_spans` marks them.
- Source labels follow SCDB coding conventions, which can differ from a reader's intuition (for example, the
  patent-claim jury question in *Markman v. Westview Instruments* is coded Criminal Procedure). We checked such
  cases against SCDB and changed no label; see [label definitions](label_definitions.md).
- Miscellaneous has 3 training documents; its cue terms and citable precedents are therefore few and recur.
- The neutral-term pool is small (27 terms); some inserted case names have title-casing artefacts.
- Inherited source issues: 7 documents are not aligned to SCDB, 2 documents concatenate two opinions and carry the
  label of the first, and one test document (`lextrust-scotus-doc-07779`) is a web error page. None is a
  challenge-set source. LexGLUE texts and labels are kept unchanged for comparability.
- One court, one task, English, U.S. law. Opinions and issue areas are public and likely present in the
  pretraining data of large language models.

## Intended and out-of-scope uses

Intended: diagnostic evaluation of legal text classifiers alongside LexGLUE accuracy; research on robustness,
calibration and attribution methods for long legal documents.

Out of scope: legal advice or decisions on real cases; deploying models trained on these data without
independent validation; conclusions about courts or judges.
