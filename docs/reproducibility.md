# Reproducibility

## Environment

Python 3.10 or later. CPU is sufficient for building the data, the audits, the TF-IDF baselines and evaluation
from stored predictions; training and scoring the neural baselines needs a GPU with bf16 support.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models,dev]"
```

Optional environment variables:

| variable | purpose | default |
|---|---|---|
| `HF_HOME` | Hugging Face cache | `~/.cache/huggingface` |
| `LEXTRUST_RUNS` | checkpoint directory | `<repo>/runs` |
| `LEGALSENN_CODE`, `LEGALSENN_RUNS` | code and checkpoints of the LegalSENN study (legal-domain baselines only) | unset |
| `LEXTRUST_FAITH_ATTR` | attribution layer for gradient-based methods (`word` or `embeddings_output`) | `word` |
| `LEXTRUST_FAITH_FP32` | `1` disables bf16 autocast in the faithfulness module | `0` |

## Data

```bash
lextrust download                 # LexGLUE-SCOTUS @ c23fdff1 and SCDB 2026-01 (SHA-256 verified)
lextrust build                    # data/processed/ (incl. release_{dev,test}.parquet), data/splits/
lextrust validate                 # reports/*.json; scripts/audit_release.py must report no failures
python scripts/verify_build.py    # compare with configs/release_checksums.json
python scripts/export_hf.py       # optional: Hub Parquet files and dataset card in release/hf/
python scripts/verify_build.py    # now also checks the released Parquet files
```

Every step is deterministic. The released Parquet files are reproduced byte for byte; `scotus_documents.parquet`
also records the download date (`acquisition_date`) and is therefore checked by a content checksum that ignores
this column (`ok*` in the output). If the SCDB download is blocked, `lextrust download` prints instructions for
placing the CSV manually; its checksum is still verified.

## Baselines

| model | recipe |
|---|---|
| TF-IDF + LR / linear SVM | word 1–2-grams, sublinear TF, `min_df=3`, `max_df=0.9`, 200k features; C ∈ {0.1, 1, 10} selected on validation macro-F1; full document or the text covered by the first 510 LegalBERT tokens |
| encoders | first-token representation → dropout 0.1 → linear; head truncation to 512 tokens; AdamW (weight decay 0.01), lr 2e-5, batch 16, constant schedule, bf16 autocast, at most 10 epochs, early stopping (patience 3) and checkpoint selection on validation macro-F1 |

Seeds: 13, 21 and 42 (`configs/models.yaml`). Pretrained checkpoints are pinned to Hub revisions.

```bash
lextrust train --model tfidf                      # TF-IDF baselines, predictions for all items
for s in 13 21 42; do
  lextrust train --model roberta --seed $s
  lextrust evaluate --model roberta --run runs/roberta_L512_s$s --seed $s
done
lextrust evaluate                                 # results/evaluation_release.json
LEXTRUST_FAITH_ATTR=embeddings_output \
  python experiments/run_faithfulness.py --set release --kind encoder --name deberta --run runs/deberta_L512_s13 --tag _embout
```

GPU kernels in bf16 are not bit-deterministic: re-scoring a checkpoint reproduces stored probabilities up to small
numerical differences (predicted labels agree for at least 99.8% of items in our checks). TF-IDF results are
exact.

## Tests

```bash
pytest -q
ruff check lextrust tests scripts experiments examples
```
