"""Prediction store: one parquet per (model, seed) with probabilities for every evaluation item.

Item sets
---------
``lexglue_validation`` / ``lexglue_test``  full LexGLUE splits (classification, calibration, temporal)
``pilot_dev`` / ``pilot_test``             every v0.1 challenge item (modified_text)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd


def evaluation_items(root: Path) -> pd.DataFrame:
    docs = pd.read_parquet(root / "data/processed/scotus_documents.parquet", columns=["doc_id", "lexglue_split", "text", "label"])
    parts = []
    for s in ("validation", "test"):
        d = docs[docs.lexglue_split == s]
        parts.append(pd.DataFrame({"set": f"lexglue_{s}", "item_id": d.doc_id, "text": d.text, "label": d.label}))
    for name in ("dev", "test"):
        p = pd.read_parquet(root / f"data/processed/pilot_{name}.parquet", columns=["id", "modified_text", "original_label"])
        parts.append(pd.DataFrame({"set": f"pilot_{name}", "item_id": p.id, "text": p.modified_text, "label": p.original_label}))
    return pd.concat(parts, ignore_index=True)


def release_items(root: Path) -> pd.DataFrame:
    """Items of the 0.1.0 release sets (dev and test) plus the LexGLUE validation and test documents."""
    docs = pd.read_parquet(root / "data/processed/scotus_documents.parquet", columns=["doc_id", "lexglue_split", "text", "label"])
    parts = []
    for s in ("validation", "test"):
        d = docs[docs.lexglue_split == s]
        parts.append(pd.DataFrame({"set": f"lexglue_{s}", "item_id": d.doc_id, "text": d.text, "label": d.label}))
    for name in ("dev", "test"):
        p = pd.read_parquet(root / f"data/processed/release_{name}.parquet", columns=["id", "modified_text", "original_label"])
        parts.append(pd.DataFrame({"set": f"release_{name}", "item_id": p.id, "text": p.modified_text, "label": p.original_label}))
    return pd.concat(parts, ignore_index=True)


def confirm_items(root: Path) -> pd.DataFrame:
    """Items of the v0.2 held-out challenge set (originals included) plus the LexGLUE test documents, which
    serve as an identity check against earlier predictions of the same checkpoint."""
    p = pd.read_parquet(root / "data/processed/confirm_test.parquet", columns=["id", "modified_text", "original_label"])
    docs = pd.read_parquet(root / "data/processed/scotus_documents.parquet", columns=["doc_id", "lexglue_split", "text", "label"])
    d = docs[docs.lexglue_split == "test"]
    return pd.concat([pd.DataFrame({"set": "confirm_test", "item_id": p.id, "text": p.modified_text, "label": p.original_label}),
                      pd.DataFrame({"set": "lexglue_test", "item_id": d.doc_id, "text": d.text, "label": d.label})],
                     ignore_index=True)


def run_predictions(predict_proba: Callable[[list[str]], np.ndarray], items: pd.DataFrame, out: Path,
                    meta: dict, chunk: int = 2000) -> pd.DataFrame:
    """Predict all items (deduplicating identical texts) and write ``out`` (parquet)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    uniq = items.text.drop_duplicates()
    probs = {}
    texts = uniq.tolist()
    for i in range(0, len(texts), chunk):
        p = predict_proba(texts[i : i + chunk])
        for t, row in zip(texts[i : i + chunk], p):
            probs[t] = row.astype(np.float32)
    df = items[["set", "item_id", "label"]].copy()
    df["probs"] = [probs[t].tolist() for t in items.text]
    df["pred"] = [int(np.argmax(probs[t])) for t in items.text]
    for k, v in meta.items():
        df[k] = v if not isinstance(v, (list, dict)) else str(v)
    df.to_parquet(out, index=False)
    return df


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["probs"] = df.probs.apply(np.asarray)
    return df
