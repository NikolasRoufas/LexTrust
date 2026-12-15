"""One-call evaluation of a model on all LexTrust tracks.

>>> import numpy as np
>>> from lextrust import evaluate
>>> report = evaluate(lambda texts: my_model_probs(texts), name="my-model")   # (n, 13) probabilities

The callable receives raw document strings and must return class probabilities over the 13 issue areas
(lextrust.constants.LABEL_NAMES order). The model sees exactly the same text as every baseline: any truncation
is the model's own responsibility and should be reported as its input budget.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from lextrust.evaluation import analysis as A
from lextrust.evaluation.predictions import release_items, run_predictions


def evaluate(predict_proba: Callable[[list[str]], np.ndarray], name: str, root: str | Path | None = None,
             seed: int = 0, input_budget: str = "unspecified", out: str | Path | None = None,
             n_boot: int = 10_000) -> dict:
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    out = Path(out) if out else root / f"results/predictions_release/{name}_s{seed}.parquet"
    if not out.exists():
        run_predictions(predict_proba, release_items(root), out,
                        {"model": name, "seed": seed, "family": "user", "input_budget": input_budget,
                         "confidence_source": "softmax"})
    return analyse_predictions([out], root, n_boot, "release")


def analyse_predictions(files: list[Path], root: str | Path | None = None, n_boot: int = 10_000,
                        dataset: str = "release") -> dict:
    """``dataset``: "release" (0.1.0 release sets, default) or "pilot" (frozen pilot sets)."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    preds = [pd.read_parquet(f) for f in files]
    pilot = pd.read_parquet(root / f"data/processed/{dataset}_test.parquet",
                            columns=["id", "source_document_id", "perturbation_type", "original_label", "distractor_label"])
    docs = pd.read_parquet(root / "data/processed/scotus_documents.parquet", columns=["doc_id", "decision_date"])
    rob = A.robustness(preds, pilot, f"{dataset}_test", n_boot=n_boot)
    rob["contrasts"] = {re.sub(r"^H\d+b?_", "", k): v for k, v in rob["contrasts"].items()}
    return {
        "classification_test": A.classification(preds, "lexglue_test"),
        "calibration_test": A.calibration(preds, "lexglue_test"),
        "robustness": rob,
        "structure": A.structure_accuracy(preds, pilot, f"{dataset}_test"),
        "temporal": A.temporal(preds, docs, "lexglue_test"),
    }
