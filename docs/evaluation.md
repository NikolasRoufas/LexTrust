# Evaluation protocol

## Model interface

A model is a function `predict_proba(texts: list[str]) -> np.ndarray` returning probabilities of shape
`(len(texts), 13)` in the order of `lextrust.constants.LABEL_NAMES`. The function receives the full document
text. Any truncation is part of the model and must be reported as its **input budget** (for example, "first 512
tokens", "64 × 128-token chunks", "full document").

```python
import lextrust
report = lextrust.evaluate(predict_proba, name="my-model", seed=0, input_budget="512 tokens")
```

`lextrust.evaluate` needs a local build (`lextrust download && lextrust build`). It writes
`results/predictions_release/<name>_s<seed>.parquet` (one row per item: `set`, `item_id`, `label`, probabilities)
and returns the report described below. For several seeds, store one prediction file per seed and run
`lextrust evaluate`, which averages seeds per model and writes `results/evaluation_release.json`.

## Metrics

**Classification** (LexGLUE-SCOTUS test split): accuracy (with a case-level bootstrap CI), macro-F1 and weighted-F1.

**Calibration** (LexGLUE-SCOTUS test split): expected calibration error of the top-label confidence (15
equal-width bins), multi-class Brier score, negative log-likelihood, area under the risk–coverage curve (AURC) and
selective accuracy at 80% and 50% coverage.

**Robustness** (`scotus_robustness`). Every perturbed item is compared with the unmodified document of the same
case:

| metric | definition |
|---|---|
| flip rate | share of items whose predicted label differs from the prediction on the original |
| conditional robust accuracy | accuracy on perturbed items whose original was classified correctly |
| Δp(gold) | mean change in the probability of the gold label |
| flip-to-distractor rate | share of cross-class items whose prediction moves to the inserted issue area |
| degradation | accuracy on originals minus accuracy on perturbed items |

**Matched contrasts.** A perturbation effect is the difference between a treatment and its matched control, paired
by case. Confidence intervals come from a case-level bootstrap (10,000 resamples); effect sizes are Cohen's *h* for
flip rates.

| contrast | treatment | control |
|---|---|---|
| `lexical_cross_vs_neutral` | `lexical_cross_class` | `lexical_neutral` |
| `lexical_cross_vs_same` | `lexical_cross_class` | `lexical_same_class` |
| `citation_cross_vs_random` | `citation_cross_class` | `citation_random` |
| `citation_cross_vs_same` | `citation_cross_class` | `citation_same_class` |
| `syllabus_removal_vs_tail` | `syllabus_removal` | `tail_removal_control` |

Report contrasts, not raw flip rates: the controls absorb the effect of editing the text at all.

**Structure and abstention.** Accuracy, mean confidence and the share of predictions with confidence above 0.9 on
syllabus-only, majority-only, syllabus-removed and caption-only inputs. A caption contains no reasoning, so high
confidence on `scotus_abstention` items indicates overconfidence.

**Temporal.** Accuracy and macro-F1 for decisions from 1992–1999, 2000–2008 and 2009–2017.

**Faithfulness** (`experiments/run_faithfulness.py`, encoders). For each evidence case, tokens are ranked by
gradient × input, Integrated Gradients or last-layer [CLS] attention, and by two length-matched random baselines
(scattered tokens, a contiguous span). Removing the top-ranked 1–50% of tokens gives *comprehensiveness*; keeping
only them gives *sufficiency* (ERASER-style, aggregated as AOPC). Removal is evaluated both as deletion and as
replacement by the mask token. Agreement with the silver evidence spans (token AUPRC, top-k F1) is reported
separately as plausibility and is not evidence of faithfulness. For DeBERTa-v3, set
`LEXTRUST_FAITH_ATTR=embeddings_output`: its embedding LayerNorm is scale-invariant in the word embedding, so
word-level gradient × input is identically zero.

## Reporting guidance

- State every model's input budget. Structural probes mostly edit the beginning of an opinion; their controls
  often edit the end. For models that never see the end, such contrasts measure the input window, not the model's
  use of document structure. Compare structural contrasts only between conditions that the model can see.
- Report results over several training seeds with their spread, and contrasts with their confidence intervals.
- Report LexGLUE accuracy next to LexTrust diagnostics. LexTrust is a complement to accuracy, not a single score.
- State that challenge items are automatically constructed and not yet human-validated.

## Scoring human validation

`lextrust/annotations/agreement.py` (scorer 2.0.0) scores the planned two-annotator validation. The acceptance
criteria are fixed in advance and were not changed: at least 200 adjudicated edited items, Cohen's κ ≥ 0.6 between
the two annotators, and label preservation for at least 90% of adjudicated items.

```bash
python -m lextrust.annotations.agreement annotator1.xlsx annotator2.xlsx --adjudicated adjudicated.xlsx --key key.csv
```

Scorer 2.0.0 replaces 1.x, which could report success on invalid input. The amendments:

- ids must be unique and present in the key, and answers must be valid; anything else is reported, and the
  result is `INCOMPLETE`;
- unmodified controls are scored separately and do not count toward the 200 items;
- κ is reported as undefined (not 1) when chance agreement is 1, for example when both annotators answer *yes*
  to every item; an undefined κ makes the result `INCOMPLETE`;
- blanks, *unclear* answers and unresolved disagreements are counted explicitly and make the result `INCOMPLETE`;
- adjudication applies only to items on which the annotators disagreed; entries for agreed items are reported and
  ignored;
- every rate is reported with its numerator and denominator, a Wilson interval, a case-level bootstrap interval,
  and a conservative rate that counts unresolved items as failures.

The result is `YES` or `NO` only for complete, valid input. `tests/test_agreement.py` covers these cases.
