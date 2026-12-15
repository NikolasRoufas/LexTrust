# Changelog

All notable changes to LexTrust are documented here. Versions follow the released data: a change to any released
item or configuration increases the version.

## 0.1.1 (2026-12-15), preliminary

- The released Parquet files are written in row groups of 200 rows. In 0.1.0 the `scotus_robustness` test split
  was one 344 MB row group, which exceeded the Hugging Face dataset viewer's scan limit. Items and their content
  are identical to 0.1.0; only the file encoding and therefore the published checksums change.
- The dataset card documents the reduced field set of `scotus_temporal`.

## 0.1.0 (2026-12-15), preliminary

First public release (SCOTUS). No item has been verified by a human annotator.

- Five configurations: `scotus`, `scotus_temporal`, `scotus_robustness`, `scotus_evidence` (experimental),
  `scotus_abstention`.
- Alignment of all LexGLUE-SCOTUS documents to the Supreme Court Database (release 2026-01).
- Challenge items from 500 LexGLUE-SCOTUS test cases and 150 validation cases, with matched controls.
- Evaluation API for classification, calibration, robustness contrasts, structural probes, abstention and temporal
  analysis; attribution faithfulness for encoders, including an embedding-output attribution layer for models
  whose embedding LayerNorm makes word-level gradients vanish (DeBERTa-v3).
- Published checksums; a clean rebuild reproduces the released files byte for byte.

### Corrections relative to the unreleased development build

The challenge items were first built with generator 1.0.0 (`configs/pilot.yaml`). A screening of a sample of those
items, followed by independent placement checks, found construction errors. Version 0.1.0 keeps the same cases,
splits, distractor classes, terms and citations and corrects the rules:

- **Insertion placement** (generator 3.0.0). Sentences are inserted only after a line that ends a complete sentence
  of substantive body text: never in a caption, reporter header, publication notice or counsel listing, never
  inside a case name or citation, never after the dispositive order, never into a separate opinion. In the
  development build, 494 of 3,500 test insertion items came after the dispositive order, 54 after a caption, notice
  or counsel line and 6 inside a case name or citation. Cases without an admissible position get no insertion items.
- **Templates.** Disclaimers such as "the Court does not reach, and expresses no view on, …" contradicted the
  topic of some cases. They are replaced by neutral attributions ("The briefs filed in this case also refer to …"),
  and no template word occurs in an issue-area lexicon. The inserted sentence is marked as `inserted_synthetic` in
  `changed_spans`.
- **Majority-only variants.** Segmentation v2 recognises short-form separate-opinion headings ("Souter, J.,
  concurring"); residual headings are removed (44 test items affected before).
- **Tail-removal control.** Matches the syllabus length within 2%.
- **Evidence spans** (extractor 2.0.0). Complete sentences from a legal sentence splitter; empty "Held:" headings,
  disposition-only passages, page references, splices and fixed-length cuts are rejected; numbered holdings are
  detected; provenance distinguishes the syllabus from the opinion of the Court. Released as experimental silver.
- **Audits.** `scripts/audit_release.py` checks placement, templates, residual headings, tail-control length and
  evidence spans independently of the generator; the release must pass all of them to be exported.
- **Item metadata.** New field `review_status` (`rule_derived` for every item).
- **Annotation scorer** (`lextrust/annotations/agreement.py`, 2.0.0). Validates ids and answers, scores controls
  separately, reports κ as undefined when chance agreement is 1, counts blanks and unresolved items explicitly,
  applies adjudication only to disagreements, and reports denominators and case-level intervals. The acceptance
  criteria are unchanged. See [docs/evaluation.md](docs/evaluation.md#scoring-human-validation).
- **Source labels.** Items whose issue area looked questionable were checked against SCDB; every label equals the
  SCDB issue area, so no label was changed.

The screening judgements apply only to the development build. They are not validation and are not transferred to
0.1.0.

Generators 1.0.0 and 2.0.0 remain in the code so that earlier study sets rebuild exactly; they are not released.
