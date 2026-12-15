<div align="center">

# LexTrust

**Is your legal classifier reading the law, or just the vocabulary?**

Matched-control diagnostics for robustness, faithfulness and calibration on U.S. Supreme Court opinions.

[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-kanekiii%2Flextrust-yellow)](https://huggingface.co/datasets/kanekiii/lextrust)
[![Explorer](https://img.shields.io/badge/%F0%9F%A4%97%20Space-explorer-blue)](https://huggingface.co/spaces/kanekiii/lextrust-explorer)
[![CI](https://github.com/NikolasRoufas/LexTrust/actions/workflows/ci.yml/badge.svg)](https://github.com/NikolasRoufas/LexTrust/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.1.1%20preliminary-orange)](CHANGELOG.md)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-green)](https://creativecommons.org/licenses/by/4.0/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

[Quickstart](#quickstart) · [What it measures](#what-lextrust-measures) · [Evaluate a model](#evaluate-your-model) ·
[Data](#the-data) · [Docs](#documentation) · [Citation](#citation)

</div>

> [!IMPORTANT]
> **Preliminary release.** Every challenge item is built by deterministic rules and passes automated audits, but
> **no item has yet been verified by a human annotator**. Evidence spans are experimental (silver). Read
> [Limitations](#limitations) before drawing conclusions.

---

High accuracy on legal classification does not tell you *why* a model is right. A classifier can learn that
"warrant", "jury" and "trial" mean Criminal Procedure without following the legal reasoning at all.

LexTrust makes that measurable. It takes the SCOTUS issue-area task from
[LexGLUE](https://github.com/coastalcph/lex-glue) (Chalkidis et al., 2022) and adds controlled edits to real
opinions. Each edit has a **matched control**: the same case, the same position and the same template, with only
the content changed. LexGLUE texts, labels and splits are untouched, so LexTrust sits next to LexGLUE accuracy
and does not replace it.

## A real example

Case `lextrust-scotus-doc-06493`, gold label **Criminal Procedure**. One sentence is inserted after a complete
paragraph of the opinion. The three variants differ only in four words:

| item | inserted sentence | role |
|---|---|---|
| `lexical_cross_class` | (The record before the Court also contains references to *securities, company, trade,* and *liability*.) | vocabulary of **Economic Activity** |
| `lexical_same_class` | (The record before the Court also contains references to *warrant, jury, trial,* and *fourth*.) | control: vocabulary of the gold class |
| `lexical_neutral` | (The record before the Court also contains references to *reaches, implies, affirmatively,* and *reject*.) | control: neutral words |

Nothing legally relevant changed, so the prediction should not move. If the probability of Economic Activity
rises more for the first item than for the controls, the model is reacting to vocabulary. LexTrust reports that
difference per model, with case-level bootstrap confidence intervals.

## What LexTrust measures

| question | config | how |
|---|---|---|
| Does inserted issue-area vocabulary move the prediction? | `scotus_robustness` | lexical insertions vs same-class and neutral controls; early and late positions |
| Do inserted precedents of another area move it? | `scotus_robustness` | citations of real earlier cases vs same-class and random-class citations |
| Does the model rely on the Reporter's syllabus or the opinion? | `scotus_robustness` | syllabus removal vs a length-matched tail removal; syllabus only; majority opinion only |
| Is it stable under harmless formatting changes? | `scotus_robustness` | whitespace normalisation, paragraph-number removal |
| Do its explanations point at the legal issue? | `scotus_evidence` | attribution faithfulness (comprehensiveness and sufficiency, AOPC) and agreement with silver evidence spans |
| Does it know when it cannot know? | `scotus_abstention` | confidence when only the case caption is given |
| Does accuracy hold up over time? | `scotus_temporal` | test split by decision period: 1992–1999, 2000–2008, 2009–2017 |

All tracks use the same 13-way issue-area labels from the [Supreme Court Database](https://scdb.la.psu.edu)
(SCDB `issueArea`). Definitions: [docs/label_definitions.md](docs/label_definitions.md).

## Quickstart

```python
from datasets import load_dataset

rob = load_dataset("kanekiii/lextrust", "scotus_robustness", split="test")
case = rob.filter(lambda x: x["pair_id"] == "lextrust-scotus-doc-06493")
print(case.select_columns(["perturbation_type", "is_control", "distractor_label"]).to_pandas())
```

Every item has a `pair_id` (its case), `matched_control_ids` and `changed_spans` (exact character offsets of
the edit). See [examples/quickstart.py](examples/quickstart.py).

## Evaluate your model

Clone and build the evaluation sets locally (CPU only), then wrap your model as a function that maps texts to
probabilities over the 13 classes:

```bash
git clone https://github.com/NikolasRoufas/LexTrust.git && cd LexTrust
pip install -e .
lextrust download && lextrust build
```

```python
import numpy as np
import lextrust

def predict_proba(texts: list[str]) -> np.ndarray:   # shape (len(texts), 13); class order: lextrust.constants.LABEL_NAMES
    ...

report = lextrust.evaluate(predict_proba, name="my-model", seed=0, input_budget="512 tokens")
```

The report covers:

- **classification**: accuracy, macro-F1;
- **calibration**: ECE, Brier, NLL, risk–coverage;
- **robustness**: flip rates and matched contrasts with confidence intervals;
- **structure and abstention**: syllabus, majority and caption-only inputs;
- **temporal slices**.

There is no single LexTrust score on purpose. A complete, runnable example with a TF-IDF baseline:
[examples/evaluate_tfidf.py](examples/evaluate_tfidf.py). Metric definitions and reporting guidance:
[docs/evaluation.md](docs/evaluation.md).

> [!TIP]
> Always report your model's **input budget**. Opinions are long: for a model that reads only the first 512
> tokens, removing the syllabus changes what it sees while the tail-removal control does not. That contrast then
> measures the input window, not the model.

## The data

| config | validation | test | unit |
|---|---:|---:|---|
| `scotus` | 1,400 | 1,400 | document (+ 5,000 train) |
| `scotus_temporal` | – | 1,400 | document |
| `scotus_robustness` | 2,016 | 6,519 | item |
| `scotus_evidence` | 135 | 424 | item (experimental) |
| `scotus_abstention` | 150 | 500 | item |

- **7,800 opinions**: train 1946–1983, validation 1983–1992, test 1992–2017. 99.91% are aligned to SCDB release
  2026-01.
- **Challenge items** come from 500 test and 150 validation cases, sampled with a fixed seed and a minimum per
  issue area. Each case gives the original plus up to 13 edited variants.
- **Insertion placement**: only after a complete sentence of body text. Never in captions, counsel listings or
  citations, never after the Court's final order, never in a separate opinion. The inserted sentence is marked
  `inserted_synthetic`.
- **Quality fields** on every item: `validation_status` and `review_status` say exactly how the item was checked.
  In this release `review_status` is `rule_derived` for every item.

How it is built, step by step: [docs/dataset.md](docs/dataset.md).

## Rebuild and reproduce

```bash
pip install -e ".[dev]"            # in the clone; add ".[models]" for PyTorch baselines and attributions
lextrust download                  # LexGLUE-SCOTUS at a pinned revision + SCDB CSV, both checksum-verified
lextrust build                     # aligned documents, segmentation, challenge sets
lextrust validate                  # audits: schema, offsets, placement, controls, leakage, near-duplicates
python scripts/verify_build.py     # compare with configs/release_checksums.json
pytest
```

The build is deterministic. A clean-environment rebuild reproduces all 21 published files byte for byte.

**Baselines.** [configs/models.yaml](configs/models.yaml) registers the following baselines, with pinned
revisions and seeds 13, 21 and 42:

- TF-IDF with logistic regression or linear SVM;
- BERT, RoBERTa, DeBERTa-v3 and ModernBERT (512 tokens);
- LegalBERT, LegalSENN and a hierarchical LegalBERT (8,192 tokens).

```bash
lextrust train --model roberta --seed 13
lextrust evaluate --model roberta --run runs/roberta_L512_s13 --seed 13
```

Training recipe and hardware notes: [docs/reproducibility.md](docs/reproducibility.md).

## Repository layout

```
lextrust/
  acquisition/      download and verify LexGLUE-SCOTUS and SCDB
  preprocessing/    SCDB alignment, document segmentation, legal sentence splitting
  perturbations/    issue-area lexicons and the perturbation generators
  datasets/         builders, item schema, loaders
  annotations/      silver evidence extraction, annotation agreement scorer
  evaluation/       metrics, matched contrasts, bootstrap statistics, evaluation runner
  explainability/   attribution faithfulness
  models/           TF-IDF and encoder wrappers
  validation/       integrity checks
configs/            build configurations, model registry, published checksums
scripts/            build, audit, export and verification entry points
experiments/        training, prediction and faithfulness runs
examples/           quickstart and an end-to-end TF-IDF evaluation
docs/               dataset, evaluation, label and reproducibility documentation
tests/
```

## Documentation

| document | contents |
|---|---|
| [docs/dataset.md](docs/dataset.md) | sources, construction, quality tiers, limitations, intended use |
| [docs/evaluation.md](docs/evaluation.md) | model interface, metrics, matched contrasts, reporting guidance, annotation scorer |
| [docs/label_definitions.md](docs/label_definitions.md) | the 13 issue areas and SCDB coding conventions |
| [docs/reproducibility.md](docs/reproducibility.md) | environment, full command sequence, training recipes |
| [CHANGELOG.md](CHANGELOG.md) | what changed in each release, including corrections to the development build |
| [Dataset card](https://huggingface.co/datasets/kanekiii/lextrust) | field-level documentation and statistics |

## Limitations

- **No human validation yet.** Label preservation of inserted sentences and citations follows from construction
  but has not been confirmed by legal annotators. A two-annotator validation with fixed acceptance criteria is
  planned ([scorer](docs/evaluation.md#scoring-human-validation)).
- **Experimental evidence.** Evidence spans come from a new rule-based extractor and have not been reviewed. Use
  them for exploratory attribution analysis, not as gold rationales.
- **Synthetic text.** Insertion items contain one synthetic sentence in an otherwise authentic opinion.
- **Input windows** can confound structural probes (see the tip above).
- **Scope.** One court, one task, English, U.S. law. Opinions and their issue areas are public and probably appear
  in the pretraining data of large language models.
- **No counterfactual track.** Label-changing edits would need legal verification, so none are released.

## License

- **Code:** MIT.
- **Data:** CC BY 4.0, derived from LexGLUE-SCOTUS (CC BY 4.0). Supreme Court opinions are works of the U.S.
  Government.
- **SCDB:** not redistributed. Only identifiers and factual fields are included, and `lextrust download` fetches
  the database from its publisher.
- **Pretrained models** keep their own licences.

## Citation

No paper accompanies this release yet. Please cite the software ([CITATION.cff](CITATION.cff)), LexGLUE and the
Supreme Court Database:

```bibtex
@misc{roufas2026lextrust,
  title        = {{LexTrust}: A Diagnostic Benchmark for Robustness, Faithfulness and Explainability in Legal Language Understanding},
  author       = {Roufas, Nikolaos},
  year         = {2026},
  howpublished = {\url{https://github.com/NikolasRoufas/LexTrust}},
  note         = {Version 0.1.1}
}

@inproceedings{chalkidis-etal-2022-lexglue,
  title     = {{L}ex{GLUE}: A Benchmark Dataset for Legal Language Understanding in {E}nglish},
  author    = {Chalkidis, Ilias and Jana, Abhik and Hartung, Dirk and Bommarito, Michael and Androutsopoulos, Ion and Katz, Daniel Martin and Aletras, Nikolaos},
  booktitle = {Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2022},
  doi       = {10.18653/v1/2022.acl-long.297}
}
```

Supreme Court Database: Harold J. Spaeth, Lee Epstein, Michael J. Nelson, Andrew D. Martin, Jeffrey A. Segal,
Theodore J. Ruger, and Sara C. Benesh. 2026. Supreme Court Database, Version 2026 Release 01.
URL: https://scdb.psu.edu

## Contact

Maintainer: Nikolaos Roufas. Questions, bug reports and data issues go to the
[issue tracker](https://github.com/NikolasRoufas/LexTrust/issues). See [CONTRIBUTING.md](CONTRIBUTING.md) to
contribute.

<sub>The software and documentation were developed with the help of an AI coding assistant. All benchmark items
are produced by the deterministic rules in this repository; no item was generated or validated by a language
model.</sub>
